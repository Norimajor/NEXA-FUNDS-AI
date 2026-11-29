import os
import logging
import math
import time
import uuid
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Literal
from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from core.data_processor import MarketDataProcessor
from core.trading_engine import TradingEngine
from core.trend_engine import MARKET_TREND_LOOKBACK
from ml.predictor import ModelPredictor

load_dotenv()

ml_router = APIRouter()
logger = logging.getLogger("uvicorn.error")
processor = MarketDataProcessor()
prediction_threshold = float(os.getenv("MODEL_THRESHOLD", "0.62"))
DEFAULT_TREND_MODEL_PATH = "models/xauusd_trend_500_directional_20261019.joblib"
ML_ZONE_CACHE_TTL_SECONDS = 300
_ml_zone_cache_lock = Lock()
_ml_zone_cache: dict[str, dict[str, Any]] = {}


def _execution_model_paths(timeframe: str) -> dict[str, str]:
    prefix = f"NEXA_{timeframe}_"
    return {
        mode: os.getenv(f"{prefix}{mode}_EXECUTION_MODEL_PATH", "")
        for mode in ("SCALP", "SWING")
    }


h1_engine = TradingEngine(ModelPredictor(
    os.getenv("NEXA_H1_MODEL_PATH", "models/xauusd_h1_pivot_reversal_20261007.joblib"),
    prediction_threshold,
    trend_path=os.getenv("NEXA_H1_TREND_MODEL_PATH", DEFAULT_TREND_MODEL_PATH),
    execution_paths=_execution_model_paths("H1"),
))
m15_engine = TradingEngine(ModelPredictor(
    os.getenv("NEXA_M15_MODEL_PATH", "models/xauusd_m15_pivot_reversal_20261007.joblib"),
    prediction_threshold,
    os.getenv("NEXA_M15_INTERVAL_MODEL_PATH", ""),
    os.getenv("NEXA_M15_TREND_MODEL_PATH", DEFAULT_TREND_MODEL_PATH),
    execution_paths=_execution_model_paths("M15"),
))
shared_trend_path = os.getenv(
    "NEXA_SHARED_TREND_MODEL_PATH",
    DEFAULT_TREND_MODEL_PATH,
)
h4_engine = TradingEngine(ModelPredictor(
    "models/__trend_only__.joblib",
    prediction_threshold,
    trend_path=os.getenv("NEXA_H4_TREND_MODEL_PATH", shared_trend_path),
    execution_paths=_execution_model_paths("H4"),
))
h1_multi_engine = TradingEngine(ModelPredictor(
    "models/__trend_only__.joblib",
    prediction_threshold,
    trend_path=os.getenv("NEXA_H1_MULTI_TREND_MODEL_PATH", shared_trend_path),
    execution_paths=_execution_model_paths("H1"),
))
m30_entry_engine = TradingEngine(ModelPredictor(
    os.getenv("NEXA_M30_ENTRY_MODEL_PATH", "models/m30_entry_20261017.joblib"),
    prediction_threshold,
    execution_paths=_execution_model_paths("M30"),
))
m15_entry_engine = TradingEngine(ModelPredictor(
    os.getenv("NEXA_M15_ENTRY_MODEL_PATH", "models/m15_entry_20261017.joblib"),
    prediction_threshold,
    execution_paths=_execution_model_paths("M15"),
))
m5_entry_engine = TradingEngine(ModelPredictor(
    os.getenv("NEXA_M5_ENTRY_MODEL_PATH", "models/m5_entry_20261017.joblib"),
    prediction_threshold,
    execution_paths=_execution_model_paths("M5"),
))
m1_entry_engine = TradingEngine(ModelPredictor(
    os.getenv("NEXA_M1_ENTRY_MODEL_PATH", "models/m1_entry_20261017.joblib"),
    prediction_threshold,
    execution_paths=_execution_model_paths("M1"),
))


def _log_execution_model_statuses() -> None:
    engines = {
        "H1": h1_multi_engine,
        "M30": m30_entry_engine,
        "M15": m15_entry_engine,
        "M5": m5_entry_engine,
        "M1": m1_entry_engine,
        "H4": h4_engine,
    }
    for timeframe, engine in engines.items():
        for mode, status in engine.predictor.execution_load_status.items():
            logger.info(
                "[MODEL_LOAD] timeframe=%s mode=%s status=%s path=%s",
                timeframe,
                mode,
                status["status"],
                status.get("path") or "<not configured>",
            )


_log_execution_model_statuses()
INGEST_API_KEY = os.getenv("INGEST_API_KEY", "")


def install_ml_request_logging(app: FastAPI) -> None:
    @app.middleware("http")
    async def log_ml_prediction_requests(request: Request, call_next):
        if request.url.path != "/api/ml/predict/consensus":
            return await call_next(request)

        request_id = uuid.uuid4().hex[:12]
        started_at = time.perf_counter()
        logger.info(
            "[ML_HTTP] request_received id=%s method=%s path=%s",
            request_id,
            request.method,
            request.url.path,
        )
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "[ML_HTTP] request_failed id=%s method=%s path=%s",
                request_id,
                request.method,
                request.url.path,
            )
            raise

        elapsed_ms = (time.perf_counter() - started_at) * 1000
        response.headers["X-Nexa-Request-ID"] = request_id
        logger.info(
            "[ML_HTTP] request_completed id=%s method=%s path=%s status=%d duration_ms=%.1f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response


def _setup_context(features: dict, direction: str) -> str:
    aligned = []
    opposed = []
    directional_features = (
        ("ema_distance_20_50", "20/50 EMA alignment"),
        ("ema_distance_50_200", "50/200 EMA alignment"),
        ("return_20", "20-bar momentum"),
        ("swing_high_change_atr", "swing-high progression"),
        ("swing_low_change_atr", "swing-low progression"),
    )
    sign = 1.0 if direction == "BUY" else -1.0
    for name, label in directional_features:
        value = float(features.get(name, 0.0) or 0.0)
        if abs(value) < 1e-8:
            continue
        (aligned if value * sign > 0 else opposed).append(f"{label} {'+' if value > 0 else '-'}")

    structure_key = "structure_bull" if direction == "BUY" else "structure_bear"
    opposite_structure_key = "structure_bear" if direction == "BUY" else "structure_bull"
    if float(features.get(structure_key, 0.0) or 0.0) > 0:
        aligned.append("swing structure agrees")
    elif float(features.get(opposite_structure_key, 0.0) or 0.0) > 0:
        opposed.append("swing structure conflicts")
    sweep_key = "sweep_low" if direction == "BUY" else "sweep_high"
    rejection_key = "bullish_rejection" if direction == "BUY" else "bearish_rejection"
    if float(features.get(sweep_key, 0.0) or 0.0) > 0:
        aligned.append("liquidity sweep")
    if float(features.get(rejection_key, 0.0) or 0.0) > 0:
        aligned.append("directional candle rejection")

    parts = []
    if aligned:
        parts.append("aligned context: " + ", ".join(aligned[:4]))
    if opposed:
        parts.append("conflicting context: " + ", ".join(opposed[:2]))
    return "; ".join(parts) if parts else "no listed context cue; classifier output is the decision basis"


class Candle(BaseModel):
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


class MultiTimeframeCandleBatch(BaseModel):
    symbol: str = Field(min_length=1, max_length=30)
    h1_candles: list[Candle] = Field(min_length=MARKET_TREND_LOOKBACK)
    m15_candles: list[Candle] = Field(min_length=260)
    h4_candles: list[Candle] | None = Field(default=None, min_length=MARKET_TREND_LOOKBACK)
    m30_candles: list[Candle] | None = Field(default=None, min_length=260)
    m5_candles: list[Candle] | None = Field(default=None, min_length=260)
    m1_candles: list[Candle] | None = Field(default=None, min_length=260)
    operating_mode: Literal["AUTO", "SCALP", "SWING"] = "AUTO"


def _prepare_and_analyze(
    candles: list[Candle],
    selected_engine: TradingEngine,
    use_structure_filters=True,
    minimum_history=260,
):
    prepared = processor.prepare([
        {
            "timestamp": candle.timestamp,
            "open": candle.open,
            "high": candle.high,
            "low": candle.low,
            "close": candle.close,
            "volume": candle.volume,
        }
        for candle in candles
    ])
    if len(prepared) < minimum_history:
        raise ValueError(
            f"At least {minimum_history} valid completed candles are required."
        )
    return selected_engine.analyze(prepared, use_structure_filters=use_structure_filters)


def verify_api_key(
    x_api_key: str | None,
    allow_loopback=False,
    client_host=None,
    api_key: str | None = None,
):
    configured_api_key = INGEST_API_KEY if api_key is None else api_key
    if configured_api_key and x_api_key != configured_api_key:
        allow_local_prediction = (
            allow_loopback
            and os.getenv("ALLOW_LOCAL_ML_PREDICTIONS", "false").lower() == "true"
            and client_host in {"127.0.0.1", "::1", "localhost", "testclient"}
        )
        if not allow_local_prediction:
            raise HTTPException(status_code=401, detail="Invalid API key.")


def _cache_ml_zone_result(result: dict[str, Any]) -> None:
    symbol = str(result.get("symbol") or "").strip().upper()
    if not symbol:
        return
    with _ml_zone_cache_lock:
        _ml_zone_cache[symbol] = {
            "received_at": datetime.now(timezone.utc).isoformat(),
            "received_monotonic": time.monotonic(),
            "result": result,
        }


def _validated_h1_aligned_zones(result: dict[str, Any]) -> list[dict[str, Any]]:
    trend = result.get("trend_direction")
    timeframes = result.get("timeframes")
    execution_modes = {
        "h4": "SWING",
        "h1": "SWING",
        "m30": "SWING",
        "m15": "SWING",
        "m5": "SCALP",
        "m1": "SCALP",
    }
    zones = []
    if isinstance(timeframes, dict) and trend in {"BUY", "SELL"}:
        for timeframe, mode in execution_modes.items():
            plan = timeframes.get(timeframe)
            if not isinstance(plan, dict):
                continue
            model_status = plan.get("execution_model_status")
            forced_unvalidated = (
                model_status == "forced_unvalidated"
                and plan.get("forced_unvalidated_override") is True
            )
            structural_unvalidated = (
                model_status == "unvalidated_structural"
                and plan.get("structural_unvalidated_override") is True
            )
            if model_status != "validated" and not forced_unvalidated and not structural_unvalidated:
                continue
            if plan.get("poi_direction") != trend:
                continue
            try:
                low = float(plan.get("poi_low") or 0.0)
                high = float(plan.get("poi_high") or 0.0)
                confidence = float(plan.get("execution_confidence") or 0.0)
            except (TypeError, ValueError):
                continue
            if (
                not math.isfinite(low)
                or not math.isfinite(high)
                or not math.isfinite(confidence)
                or low <= 0
                or high < low
            ):
                continue
            zone = {
                "timeframe": timeframe.upper(),
                "mode": mode,
                "direction": trend,
                "zone_type": "DEMAND" if trend == "BUY" else "SUPPLY",
                "low": low,
                "high": high,
                "source": plan.get("poi_source", "validated_ml_execution"),
                "confidence": confidence,
                "model_status": (
                    "forced_unvalidated" if forced_unvalidated
                    else "unvalidated_structural" if structural_unvalidated
                    else "validated"
                ),
            }
            if forced_unvalidated:
                zone["validation_status"] = plan.get("validation_status", "rejected")
                zone["forced_unvalidated_override"] = True
            elif structural_unvalidated:
                zone["validation_status"] = "not_validated"
                zone["structural_unvalidated_override"] = True
            zones.append(zone)

    structural_zones = result.get("structural_zones")
    if isinstance(structural_zones, list):
        seen_zones = {
            (zone["timeframe"], zone["direction"])
            for zone in zones
        }
        for candidate in structural_zones:
            candidate_timeframe = (
                str(candidate.get("timeframe") or "").upper()
                if isinstance(candidate, dict)
                else ""
            )
            if (
                not isinstance(candidate, dict)
                or candidate.get("model_status") != "unvalidated_structural"
                or candidate.get("structural_unvalidated_override") is not True
                or candidate_timeframe not in {
                    timeframe.upper() for timeframe in execution_modes
                }
            ):
                continue
            try:
                low = float(candidate.get("low") or 0.0)
                high = float(candidate.get("high") or 0.0)
                confidence = float(candidate.get("confidence") or 0.0)
            except (TypeError, ValueError):
                continue
            if (
                not math.isfinite(low)
                or not math.isfinite(high)
                or not math.isfinite(confidence)
                or low <= 0
                or high < low
                or candidate.get("direction") not in {"BUY", "SELL"}
                or (
                    candidate_timeframe,
                    candidate.get("direction"),
                ) in seen_zones
            ):
                continue
            zones.append({
                **candidate,
                "timeframe": candidate_timeframe,
                "validation_status": "not_validated",
            })
            seen_zones.add((
                candidate_timeframe,
                candidate["direction"],
            ))
    return zones


def _zone_generation_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    trend = str(result.get("trend_direction") or "NONE")
    trend_strength = float(result.get("trend_strength") or 0.0)
    minimum_trend_confidence = float(
        os.getenv("NEXA_TREND_MIN_CONFIDENCE", "0.55")
    )
    reasons: list[str] = []

    if trend not in {"BUY", "SELL"}:
        reasons.append("H1_MODEL_UNAVAILABLE" if trend == "RANGE" else "H1_MODEL_UNAVAILABLE")
    elif trend_strength < minimum_trend_confidence:
        reasons.append("H1_CONFIDENCE_TOO_LOW")

    scalp_signal = str(result.get("scalp_signal") or "WAIT")
    swing_signal = str(result.get("swing_signal") or "WAIT")
    if trend in {"BUY", "SELL"}:
        if scalp_signal not in {"WAIT", trend}:
            reasons.append("LOWER_TIMEFRAME_DISAGREEMENT")
        if swing_signal not in {"WAIT", trend}:
            reasons.append("LOWER_TIMEFRAME_DISAGREEMENT")

    timeframes = result.get("timeframes")
    if isinstance(timeframes, dict):
        for timeframe in ("H4", "H1", "M30", "M15", "M5", "M1"):
            plan = timeframes.get(timeframe.lower())
            if not isinstance(plan, dict):
                continue
            status = str(
                plan.get("execution_model_status")
                or "VALIDATED_EXECUTION_MODEL_UNAVAILABLE"
            )
            if status == "forced_unvalidated":
                reasons.append(f"{timeframe}:FORCED_UNVALIDATED_OVERRIDE")
                continue
            if status != "validated":
                reason_code = (
                    status
                    if status in {
                        "EXECUTION_MODEL_NOT_CONFIGURED",
                        "EXECUTION_MODEL_NOT_FOUND",
                        "EXECUTION_MODEL_VALIDATION_FAILED",
                        "EXECUTION_MODEL_SCHEMA_MISMATCH",
                        "EXECUTION_MODEL_MODE_MISMATCH",
                        "FEATURE_SCHEMA_MISMATCH",
                        "RISK_REWARD_BELOW_MINIMUM",
                        "INVALID_ENTRY_ZONE",
                    }
                    else "NO_VALID_EXECUTION_PLAN"
                )
                reasons.append(f"{timeframe}:{reason_code}")

    return {
        "h1_trend": trend,
        "h1_confidence": trend_strength,
        "minimum_h1_confidence": minimum_trend_confidence,
        "reason_codes": list(dict.fromkeys(reasons)),
    }


def _trend_direction(result: dict) -> tuple[str, float]:
    direction = result.get("trend_direction")
    if direction not in {"BUY", "SELL", "RANGE"}:
        direction = "RANGE"
    return direction, float(result.get("trend_strength", 0.0) or 0.0)


def _symbol_agnostic_direction(analysis: dict) -> tuple[str, float]:
    features = analysis.get("features") or {}
    votes = [
        float(features.get("ema_distance_20_50", 0.0) or 0.0),
        float(features.get("ema_distance_50_200", 0.0) or 0.0),
        float(features.get("price_distance_ema50", 0.0) or 0.0),
        float(features.get("return_20", 0.0) or 0.0),
        float(features.get("structure_bull", 0.0) or 0.0)
        - float(features.get("structure_bear", 0.0) or 0.0),
        float(features.get("swing_high_change_atr", 0.0) or 0.0)
        + float(features.get("swing_low_change_atr", 0.0) or 0.0),
    ]
    directional_votes = [1 if vote > 0 else -1 for vote in votes if vote != 0]
    if not directional_votes:
        return "RANGE", 0.0
    score = sum(directional_votes)
    confidence = abs(score) / len(directional_votes)
    if score >= 3:
        return "BUY", confidence
    if score <= -3:
        return "SELL", confidence
    return "RANGE", confidence


def _apply_symbol_agnostic_analysis(analyses: dict[str, dict]) -> None:
    for timeframe, analysis in analyses.items():
        direction, confidence = _symbol_agnostic_direction(analysis)
        analysis.update(
            trend_direction=direction,
            trend_strength=confidence,
            trend_reason="SYMBOL_AGNOSTIC_TECHNICAL_VOTE",
            trend_model_version="symbol_agnostic_technical_vote_v1",
        )
        signal = (
            direction
            if direction in {"BUY", "SELL"}
            and confidence >= prediction_threshold
            else "WAIT"
        )
        analysis.update(
            signal=signal,
            direction=direction if signal in {"BUY", "SELL"} else "NONE",
            confidence=confidence * 100.0 if signal in {"BUY", "SELL"} else 0.0,
            setup_type=(
                "symbol_agnostic_technical_confluence"
                if signal in {"BUY", "SELL"}
                else "no_directional_confluence"
            ),
            model_version="symbol_agnostic_technical_vote_v1",
        )


def _is_xau_symbol(symbol: str) -> bool:
    normalized = symbol.strip().upper()
    return normalized.startswith("XAUUSD") or "GOLD" in normalized


def _structural_execution_plan(
    analysis: dict,
    timeframe: str,
    mode: str,
    direction: str,
) -> dict:
    price = float(analysis.get("price") or 0.0)
    atr = float(analysis.get("atr") or 0.0)
    if (
        direction not in {"BUY", "SELL"}
        or not math.isfinite(price)
        or not math.isfinite(atr)
        or price <= 0
        or atr <= 0
    ):
        return {
            "available": False,
            "tradable": False,
            "mode": mode,
            "reason": "STRUCTURAL_ZONE_INPUTS_INVALID",
        }

    structure = analysis.get("structure") or {}
    reference_key = "last_swing_low" if direction == "BUY" else "last_swing_high"
    try:
        structural_level = float(structure.get(reference_key))
    except (TypeError, ValueError):
        structural_level = 0.0
    if not math.isfinite(structural_level):
        structural_level = 0.0

    if direction == "BUY":
        center = (
            structural_level
            if price - 3.0 * atr <= structural_level <= price
            else price - 0.25 * atr
        )
    else:
        center = (
            structural_level
            if price <= structural_level <= price + 3.0 * atr
            else price + 0.25 * atr
        )

    half_width = max(atr * 0.1, price * 1e-8)
    zone_low = center - half_width
    zone_high = center + half_width
    if not all(math.isfinite(value) for value in (zone_low, zone_high)) or zone_low <= 0:
        return {
            "available": False,
            "tradable": False,
            "mode": mode,
            "reason": "STRUCTURAL_ZONE_BOUNDS_INVALID",
        }

    stop_atr, target_atr = (0.7, 1.0) if mode == "SCALP" else (1.0, 1.5)
    stop_anchor = zone_high if direction == "BUY" else zone_low
    stop_loss = (
        stop_anchor - stop_atr * atr
        if direction == "BUY"
        else stop_anchor + stop_atr * atr
    )
    take_profit = (
        stop_anchor + target_atr * atr
        if direction == "BUY"
        else stop_anchor - target_atr * atr
    )
    if not all(math.isfinite(value) and value > 0 for value in (stop_loss, take_profit)):
        return {
            "available": False,
            "tradable": False,
            "mode": mode,
            "reason": "STRUCTURAL_EXIT_BOUNDS_INVALID",
        }
    confidence = float(analysis.get("trend_strength") or 0.0)
    if confidence <= 0:
        confidence = float(analysis.get("confidence") or 0.0) / 100.0

    return {
        "available": True,
        "tradable": True,
        "mode": mode,
        "reason": "UNVALIDATED_STRUCTURAL_PLAN",
        "direction": direction,
        "confidence": min(max(confidence, 0.0), 1.0),
        "entry_price": center,
        "entry_zone_low": zone_low,
        "entry_zone_high": zone_high,
        "entry_zone_source": f"unvalidated_structural_{mode.lower()}_execution",
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "stop_atr": stop_atr,
        "target_atr": target_atr,
        "model_version": f"structural_{timeframe.lower()}_atr_v1",
        "validation_status": "not_validated",
        "structural_unvalidated_override": True,
    }


def _structural_zone_candidates(
    analysis: dict,
    timeframe: str,
    mode: str,
) -> list[dict]:
    zones = []
    for direction in ("BUY", "SELL"):
        plan = _structural_execution_plan(analysis, timeframe, mode, direction)
        if not plan.get("tradable"):
            continue
        zones.append({
            "timeframe": timeframe,
            "mode": mode,
            "direction": direction,
            "zone_type": "DEMAND" if direction == "BUY" else "SUPPLY",
            "low": plan["entry_zone_low"],
            "high": plan["entry_zone_high"],
            "source": plan["entry_zone_source"],
            "confidence": plan["confidence"],
            "model_status": "unvalidated_structural",
            "validation_status": "not_validated",
            "structural_unvalidated_override": True,
        })
    return zones


def _default_risk_profile(mode: str, h4_aligned: bool) -> tuple[float, float]:
    if mode == "SWING":
        return 1.0, 1.5
    return (0.7, 1.0) if h4_aligned else (0.7, 0.8)


def _entry_candidate(first: dict, second: dict, trend: str) -> tuple[str, float, dict]:
    first_signal = first.get("signal", "WAIT")
    second_signal = second.get("signal", "WAIT")
    if (
        first_signal not in {"BUY", "SELL"}
        or first_signal != second_signal
        or first_signal != trend
    ):
        return "WAIT", 0.0, {}
    confidence = min(
        float(first.get("confidence", 0.0) or 0.0),
        float(second.get("confidence", 0.0) or 0.0),
    )
    if confidence < prediction_threshold * 100:
        return "WAIT", 0.0, {}
    return first_signal, confidence, first


def _analyze_multi_timeframe(batch: MultiTimeframeCandleBatch) -> dict:
    candle_sets = {
        "H4": batch.h4_candles,
        "H1": batch.h1_candles,
        "M30": batch.m30_candles,
        "M15": batch.m15_candles,
        "M5": batch.m5_candles,
        "M1": batch.m1_candles,
    }
    engines = {
        "H4": h4_engine,
        "H1": h1_multi_engine,
        "M30": m30_entry_engine,
        "M15": m15_entry_engine,
        "M5": m5_entry_engine,
        "M1": m1_entry_engine,
    }
    try:
        analyses = {
            timeframe: _prepare_and_analyze(
                candles,
                engines[timeframe],
                use_structure_filters=False,
                minimum_history=(
                    MARKET_TREND_LOOKBACK if timeframe in {"H4", "H1"} else 260
                ),
            )
            for timeframe, candles in candle_sets.items()
            if candles is not None
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    symbol_is_xau = _is_xau_symbol(batch.symbol)
    if not symbol_is_xau:
        _apply_symbol_agnostic_analysis(analyses)

    h4_direction, h4_confidence = _trend_direction(analyses["H4"])
    h1_direction, h1_confidence = _trend_direction(analyses["H1"])
    minimum_trend_confidence = float(os.getenv("NEXA_TREND_MIN_CONFIDENCE", "0.55"))
    h1_trend_usable = (
        h1_direction in {"BUY", "SELL"}
        and h1_confidence >= minimum_trend_confidence
    )
    h1_range_usable = (
        h1_direction == "RANGE"
        and h1_confidence >= minimum_trend_confidence
    )
    h4_aligned = h4_direction == h1_direction and h4_confidence >= minimum_trend_confidence
    trend = h1_direction if h1_trend_usable else "RANGE"
    scalp_signal, scalp_confidence, scalp_result = _entry_candidate(
        analyses["M1"], analyses["M5"], trend
    )
    swing_signal, swing_confidence, swing_result = _entry_candidate(
        analyses["M15"], analyses["M30"], trend
    )
    if h1_trend_usable and trend in {"BUY", "SELL"}:
        if scalp_signal in {"BUY", "SELL"} and scalp_signal != trend:
            scalp_signal, scalp_confidence, scalp_result = "WAIT", 0.0, {}
        if swing_signal in {"BUY", "SELL"} and swing_signal != trend:
            swing_signal, swing_confidence, swing_result = "WAIT", 0.0, {}

    if batch.operating_mode == "SCALP":
        mode, signal, confidence, entry_result = (
            ("SCALP", scalp_signal, scalp_confidence, scalp_result)
            if scalp_signal in {"BUY", "SELL"}
            else ("WAIT", "WAIT", 0.0, {})
        )
    elif batch.operating_mode == "SWING":
        mode, signal, confidence, entry_result = (
            ("SWING", swing_signal, swing_confidence, swing_result)
            if swing_signal in {"BUY", "SELL"}
            else ("WAIT", "WAIT", 0.0, {})
        )
    elif swing_signal in {"BUY", "SELL"}:
        mode, signal, confidence, entry_result = (
            "SWING", swing_signal, swing_confidence, swing_result
        )
    elif scalp_signal in {"BUY", "SELL"}:
        mode, signal, confidence, entry_result = (
            "SCALP", scalp_signal, scalp_confidence, scalp_result
        )
    else:
        mode, signal, confidence, entry_result = "WAIT", "WAIT", 0.0, {}

    execution_modes = {
        "H4": "SWING",
        "H1": "SWING",
        "M30": "SWING",
        "M15": "SWING",
        "M5": "SCALP",
        "M1": "SCALP",
    }
    execution_plans = {}
    for timeframe, analysis in analyses.items():
        mode_for_timeframe = execution_modes[timeframe]
        plan = (
            engines[timeframe].predictor.predict_execution_plan(
                analysis.get("features", {}),
                mode_for_timeframe,
                float(analysis.get("price") or 0.0),
                float(analysis.get("atr") or 0.0),
            )
            if symbol_is_xau
            else {}
        )
        if not plan.get("tradable"):
            plan = _structural_execution_plan(
                analysis,
                timeframe,
                mode_for_timeframe,
                trend if h1_trend_usable else "NONE",
            )
        execution_plans[timeframe] = plan
    selected_plan = {}
    if signal in {"BUY", "SELL"} and mode in {"SCALP", "SWING"}:
        primary_timeframe = "M1" if mode == "SCALP" else "M15"
        selected_plan = execution_plans.get(primary_timeframe, {})
        if h1_trend_usable and signal != trend:
            mode, signal, confidence, entry_result = "WAIT", "WAIT", 0.0, {}
            selected_plan = {}
        elif selected_plan and (
            not selected_plan.get("tradable")
            or selected_plan.get("direction") != signal
        ):
            selected_plan = {}

    if signal in {"BUY", "SELL"} and mode in {"SCALP", "SWING"} and not selected_plan:
        mode, signal, confidence = "WAIT", "WAIT", 0.0
        entry_result = {}

    setup_type = entry_result.get("setup_type", "unknown")
    model_class = entry_result.get("model_class", "unknown")
    zone_low = float(selected_plan.get("entry_zone_low") or 0.0)
    zone_high = float(selected_plan.get("entry_zone_high") or 0.0)
    candle_low = float(entry_result.get("candle_low") or 0.0)
    candle_high = float(entry_result.get("candle_high") or 0.0)
    valid_zone = zone_low > 0 and zone_high >= zone_low
    entry_triggered = bool(
        signal in {"BUY", "SELL"}
        and valid_zone
        and candle_high >= candle_low > 0
        and candle_low <= zone_high
        and candle_high >= zone_low
    )
    scalp_plan = execution_plans.get("M1", {})
    swing_plan = execution_plans.get("M15", {})
    scalp_zone_valid = (
        h1_trend_usable
        and scalp_plan.get("tradable")
        and scalp_plan.get("direction") == trend
        and float(scalp_plan.get("entry_zone_low") or 0.0) > 0
        and float(scalp_plan.get("entry_zone_high") or 0.0)
        >= float(scalp_plan.get("entry_zone_low") or 0.0)
    )
    swing_zone_valid = (
        h1_trend_usable
        and swing_plan.get("tradable")
        and swing_plan.get("direction") == trend
        and float(swing_plan.get("entry_zone_low") or 0.0) > 0
        and float(swing_plan.get("entry_zone_high") or 0.0)
        >= float(swing_plan.get("entry_zone_low") or 0.0)
    )
    stop_atr = float(selected_plan.get("stop_atr") or 0.0)
    target_atr = float(selected_plan.get("target_atr") or 0.0)
    atr = float(entry_result.get("atr") or 0.0)
    entry_price = float(selected_plan.get("entry_price") or 0.0) if valid_zone else 0.0
    timeframe_results = {}
    structural_zones_by_timeframe = {}
    for timeframe, analysis in analyses.items():
        plan = execution_plans.get(timeframe, {})
        structural_zones_by_timeframe[timeframe] = _structural_zone_candidates(
            analysis,
            timeframe,
            execution_modes[timeframe],
        )
        demand_zone = next(
            (
                zone for zone in structural_zones_by_timeframe[timeframe]
                if zone["direction"] == "BUY"
            ),
            {},
        )
        supply_zone = next(
            (
                zone for zone in structural_zones_by_timeframe[timeframe]
                if zone["direction"] == "SELL"
            ),
            {},
        )
        timeframe_results[timeframe.lower()] = {
            "signal": analysis.get("signal", "WAIT"),
            "direction": analysis.get("trend_direction", analysis.get("direction", "NONE")),
            "confidence": float(analysis.get("trend_strength", analysis.get("confidence", 0.0)) or 0.0),
            "setup_confidence": float(analysis.get("confidence", 0.0) or 0.0),
            "setup_type": analysis.get("setup_type", "unknown"),
            "model_version": analysis.get("trend_model_version", analysis.get("model_version", "unknown")),
            "poi_direction": plan.get("direction", "NONE") if plan.get("tradable") else "NONE",
            "poi_low": float(plan.get("entry_zone_low") or 0.0) if plan.get("tradable") else 0.0,
            "poi_high": float(plan.get("entry_zone_high") or 0.0) if plan.get("tradable") else 0.0,
            "poi_source": plan.get("entry_zone_source", "unavailable") if plan.get("tradable") else "unavailable",
            "stop_loss": float(plan.get("stop_loss") or 0.0) if plan.get("tradable") else 0.0,
            "take_profit": float(plan.get("take_profit") or 0.0) if plan.get("tradable") else 0.0,
            "execution_confidence": float(plan.get("confidence") or 0.0),
            "execution_model_status": (
                "forced_unvalidated"
                if plan.get("tradable") and plan.get("forced_unvalidated_override")
                else "unvalidated_structural"
                if plan.get("tradable") and plan.get("structural_unvalidated_override")
                else "validated" if plan.get("tradable")
                else plan.get("reason", "VALIDATED_EXECUTION_MODEL_UNAVAILABLE")
            ),
            "validation_status": plan.get("validation_status", "unavailable"),
            "forced_unvalidated_override": bool(
                plan.get("forced_unvalidated_override")
            ),
            "structural_unvalidated_override": bool(
                plan.get("structural_unvalidated_override")
            ),
            "demand_low": demand_zone.get("low", 0.0),
            "demand_high": demand_zone.get("high", 0.0),
            "supply_low": supply_zone.get("low", 0.0),
            "supply_high": supply_zone.get("high", 0.0),
        }
    structural_zones = [
        zone
        for timeframe_zones in structural_zones_by_timeframe.values()
        for zone in timeframe_zones
    ]
    return {
        "symbol": batch.symbol.upper(),
        "timeframe": "H4+H1+M30+M15+M5+M1",
        "signal": signal,
        "signal_reason": (
            "WAIT_FOR_H1_DIRECTION"
            if mode == "WAIT" and not h1_trend_usable
            else "WAIT_FOR_VALIDATED_ML_POI"
            if mode == "WAIT" and any(
                value in {"BUY", "SELL"} for value in (scalp_signal, swing_signal)
            )
            else f"{mode}_{'CONFIRMED' if signal in {'BUY', 'SELL'} else 'WAIT'}"
        ),
        "confidence": round(confidence, 2),
        "setup_type": setup_type,
        "direction": signal if signal in {"BUY", "SELL"} else "NONE",
        "trend_direction": trend,
        "trend_strength": round(h1_confidence, 3),
        "trend_reason": (
            f"H1 current trend {h1_direction} {h1_confidence:.3f}; "
            f"H4 overall {h4_direction} {h4_confidence:.3f}"
        ),
        "trend_model_version": analyses["H1"].get("trend_model_version", "unavailable"),
        "model_class": model_class,
        "model_class_probability": float(entry_result.get("model_class_probability", 0.0) or 0.0),
        "runner_up_class": entry_result.get("runner_up_class", "unavailable"),
        "runner_up_probability": float(entry_result.get("runner_up_probability", 0.0) or 0.0),
        "setup_reason": (
            f"{mode} entry confirmation from paired lower timeframes; "
            f"setup={setup_type}; model={entry_result.get('model_version', 'unavailable')}"
        ),
        "setup_context": (
            (
                "H1 has no directional trend; wait for H1 direction before using "
                "M1/M5 scalp confirmation or a validated ML entry POI."
            )
            if h1_range_usable
            else (
                f"H1 direction is mandatory; H4 {'agrees' if h4_aligned else 'is informational'}; "
                "paired entry models must agree with H1."
            )
        ),
        "decision_explanation": (
            (
                "H1 has no usable directional trend, so directional scalp and swing "
                "entries are blocked until H1 confirms BUY or SELL."
            )
            if h1_range_usable
            else (
                f"H1 current trend {trend} is the hard direction gate; H4 overall trend "
                f"{h4_direction} is optional; M1+M5 scalp and M15+M30 swing confluence."
            )
        ),
        "confirmation_status": (
            "WAIT_FOR_ML_POI"
            if mode == "WAIT" and signal == "WAIT" and not selected_plan
            and any(value in {"BUY", "SELL"} for value in (scalp_signal, swing_signal))
            else
            "WAIT_FOR_H1_DIRECTION"
            if h1_range_usable
            else "DIRECTION_CONFIRMED"
            if h1_trend_usable
            else "WAIT_FOR_H1_DIRECTION"
        ),
        "h4_aligned": h4_aligned,
        "recommended_mode": mode,
        "planned_direction": signal,
        "poi_direction": signal if signal in {"BUY", "SELL"} and valid_zone else "NONE",
        "poi_reason": (
            f"WARNING: unvalidated structural {mode} POI and ATR risk plan"
            if valid_zone and selected_plan.get("structural_unvalidated_override")
            else
            f"WARNING: forced unvalidated {mode} POI and exit plan from "
            f"{selected_plan.get('model_version', 'unavailable')}"
            if valid_zone and selected_plan.get("forced_unvalidated_override")
            else f"{mode} learned POI and exit plan from {selected_plan.get('model_version', 'unavailable')}"
            if valid_zone else (
                f"H1 {trend} wait: validated M1/M15 POI available, but paired lower-TF confluence is not aligned"
                if h1_trend_usable and (scalp_zone_valid or swing_zone_valid)
                else "No validated learned execution plan; structural zones are not used as POI"
            )
        ),
        "entry_direction": signal if entry_triggered else "WAIT",
        "entry_triggered": int(entry_triggered),
        "entry_status": "ZONE_TOUCHED" if entry_triggered else "WAIT_FOR_ZONE" if valid_zone else "NO_ENTRY_ZONE",
        "entry_price": entry_price,
        "entry_zone_low": zone_low if valid_zone else 0.0,
        "entry_zone_high": zone_high if valid_zone else 0.0,
        "entry_candle_low": candle_low,
        "entry_candle_high": candle_high,
        "entry_zone_source": selected_plan.get(
            "entry_zone_source",
            f"validated_ml_{mode.lower()}_execution" if valid_zone else "unavailable",
        ),
        "scalp_poi_direction": trend if scalp_zone_valid else "NONE",
        "scalp_poi_low": float(scalp_plan.get("entry_zone_low") or 0.0) if scalp_zone_valid else 0.0,
        "scalp_poi_high": float(scalp_plan.get("entry_zone_high") or 0.0) if scalp_zone_valid else 0.0,
        "scalp_poi_source": scalp_plan.get("entry_zone_source", "unavailable") if scalp_zone_valid else "unavailable",
        "scalp_poi_confidence": (
            scalp_confidence if scalp_confidence > 0 else h1_confidence * 100.0
        ) if scalp_zone_valid else 0.0,
        "scalp_stop_atr": float(scalp_plan.get("stop_atr") or 0.0) if scalp_zone_valid else 0.0,
        "scalp_target_atr": float(scalp_plan.get("target_atr") or 0.0) if scalp_zone_valid else 0.0,
        "scalp_atr": float(analyses["M1"].get("atr") or 0.0) if scalp_zone_valid else 0.0,
        "swing_poi_direction": trend if swing_zone_valid else "NONE",
        "swing_poi_low": float(swing_plan.get("entry_zone_low") or 0.0) if swing_zone_valid else 0.0,
        "swing_poi_high": float(swing_plan.get("entry_zone_high") or 0.0) if swing_zone_valid else 0.0,
        "swing_poi_source": swing_plan.get("entry_zone_source", "unavailable") if swing_zone_valid else "unavailable",
        "swing_poi_confidence": (
            swing_confidence if swing_confidence > 0 else h1_confidence * 100.0
        ) if swing_zone_valid else 0.0,
        "swing_stop_atr": float(swing_plan.get("stop_atr") or 0.0) if swing_zone_valid else 0.0,
        "swing_target_atr": float(swing_plan.get("target_atr") or 0.0) if swing_zone_valid else 0.0,
        "swing_atr": float(analyses["M15"].get("atr") or 0.0) if swing_zone_valid else 0.0,
        "stop_loss": float(selected_plan.get("stop_loss") or 0.0) if valid_zone else 0.0,
        "take_profit": float(selected_plan.get("take_profit") or 0.0) if valid_zone else 0.0,
        "execution_confidence": float(selected_plan.get("confidence") or 0.0),
        "execution_model_version": selected_plan.get("model_version", "unavailable"),
        "execution_model_status": (
            "forced_unvalidated"
            if valid_zone and selected_plan.get("forced_unvalidated_override")
            else "unvalidated_structural"
            if valid_zone and selected_plan.get("structural_unvalidated_override")
            else "validated" if valid_zone and mode in {"SCALP", "SWING"}
            else selected_plan.get("reason", "VALIDATED_EXECUTION_MODEL_UNAVAILABLE")
        ),
        "validation_status": selected_plan.get("validation_status", "unavailable"),
        "forced_unvalidated_override": bool(
            selected_plan.get("forced_unvalidated_override")
        ),
        "structural_unvalidated_override": bool(
            selected_plan.get("structural_unvalidated_override")
        ),
        "risk_stop_atr": stop_atr,
        "risk_target_atr": target_atr,
        "execution_atr": atr,
        "h4_signal": h4_direction,
        "h4_confidence": h4_confidence,
        "h1_signal": h1_direction,
        "h1_confidence": h1_confidence,
        "h1_setup_type": analyses["H1"].get("setup_type", "trend_only"),
        "h1_model_version": analyses["H1"].get("trend_model_version", "unavailable"),
        "m30_signal": analyses["M30"].get("signal", "WAIT"),
        "m15_signal": analyses["M15"].get("signal", "WAIT"),
        "m5_signal": analyses["M5"].get("signal", "WAIT"),
        "m1_signal": analyses["M1"].get("signal", "WAIT"),
        "m15_atr": atr,
        "scalp_signal": scalp_signal,
        "scalp_confidence": round(scalp_confidence, 2),
        "swing_signal": swing_signal,
        "swing_confidence": round(swing_confidence, 2),
        "timeframes": timeframe_results,
        "structural_zones": structural_zones,
        "instrument_model_status": (
            "xauusd_trained_models"
            if symbol_is_xau
            else "unvalidated_symbol_agnostic_technical_vote"
        ),
        **{
            f"{timeframe}_{zone_key}": value
            for timeframe, result in timeframe_results.items()
            for zone_key, value in result.items()
            if zone_key in {
                "poi_direction", "poi_low", "poi_high", "poi_source", "stop_loss",
                "take_profit", "execution_confidence", "execution_model_status",
                "demand_low", "demand_high", "supply_low", "supply_high",
            }
        },
        "model_version": "|".join(
            f"{tf}:{result.get('model_version', 'unknown')}"
            for tf, result in timeframe_results.items()
        ),
    }


@ml_router.post("/api/ml/predict/consensus")
def ml_predict_consensus_endpoint(
    batch: MultiTimeframeCandleBatch,
    request: Request,
    x_api_key: str | None = Header(default=None),
):
    verify_api_key(
        x_api_key,
        allow_loopback=True,
        client_host=request.client.host if request.client else None,
    )
    if all((
        batch.h4_candles,
        batch.m30_candles,
        batch.m5_candles,
        batch.m1_candles,
    )):
        result = _analyze_multi_timeframe(batch)
        _cache_ml_zone_result(result)
        return result
    try:
        h1 = _prepare_and_analyze(
            batch.h1_candles,
            h1_engine,
            use_structure_filters=False,
            minimum_history=MARKET_TREND_LOOKBACK,
        )
        m15 = _prepare_and_analyze(
            batch.m15_candles,
            m15_engine,
            use_structure_filters=False,
            minimum_history=MARKET_TREND_LOOKBACK,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    h1_signal = h1.get("signal", "WAIT")
    m15_signal = m15.get("signal", "WAIT")
    h1_setup = h1.get("setup_type", "unknown")
    m15_setup = m15.get("setup_type", "unknown")
    h1_direction = h1.get("trend_direction")
    if h1_direction not in {"BUY", "SELL", "RANGE"}:
        h1_has_learned_setup = h1_setup in {
            "continuation",
            "breakout",
            "reversal",
            "failed_breakout",
        }
        h1_direction = h1.get("direction", h1_signal)
        if (
            h1_direction not in {"BUY", "SELL"}
            or h1_signal != h1_direction
            or not h1_has_learned_setup
        ):
            h1_direction = "RANGE"
    m15_direction = m15.get("direction", m15_signal)
    if m15_direction not in {"BUY", "SELL"} or m15_signal != m15_direction:
        m15_direction = "NONE"
    m15_has_learned_setup = m15_setup in {
        "continuation",
        "breakout",
        "reversal",
        "failed_breakout",
    }
    direction_confirmed = (
        h1_direction in {"BUY", "SELL"}
        and m15_direction == h1_direction
        and m15_has_learned_setup
    )
    reversal_confirmed = (
        h1_direction in {"BUY", "SELL"}
        and m15_direction in {"BUY", "SELL"}
        and m15_direction != h1_direction
        and m15_setup in {"reversal", "failed_breakout"}
    )
    setup_confirmed = direction_confirmed or reversal_confirmed
    recommended_mode = "SWING" if setup_confirmed else "WAIT"
    signal = m15_direction if setup_confirmed else "WAIT"
    if setup_confirmed:
        m15_confidence = float(m15.get("confidence", 0.0) or 0.0)
        confidence = (
            min(float(h1.get("confidence", 0.0) or 0.0), m15_confidence)
            if h1_signal == h1_direction
            else m15_confidence
        )
    else:
        confidence = 0.0
    buy_probability = min(
        float(h1.get("probabilities", {}).get("buy", 0.0) or 0.0),
        float(m15.get("probabilities", {}).get("buy", 0.0) or 0.0),
    )
    sell_probability = min(
        float(h1.get("probabilities", {}).get("sell", 0.0) or 0.0),
        float(m15.get("probabilities", {}).get("sell", 0.0) or 0.0),
    )
    m15_probabilities = m15.get("probabilities", {}) or {}
    m15_levels = m15.get("levels", {}) or {}
    bullish_reversal = m15_levels.get("potential_bullish_reversal") or {}
    bearish_reversal = m15_levels.get("potential_bearish_reversal") or {}
    poi_direction = signal if signal in {"BUY", "SELL"} else h1_direction
    entry_zone = bullish_reversal if poi_direction == "BUY" else bearish_reversal if poi_direction == "SELL" else {}
    entry_zone_low = float(entry_zone.get("low") or 0.0)
    entry_zone_high = float(entry_zone.get("high") or 0.0)
    entry_zone_mid = float(entry_zone.get("mid") or 0.0)
    poi_source = (
        m15_levels.get("potential_bullish_reversal_source", "unavailable")
        if poi_direction == "BUY"
        else m15_levels.get("potential_bearish_reversal_source", "unavailable")
        if poi_direction == "SELL"
        else "unavailable"
    )
    entry_candle_low = float(m15.get("candle_low") or 0.0)
    entry_candle_high = float(m15.get("candle_high") or 0.0)
    valid_entry_zone = (
        entry_zone_low > 0
        and entry_zone_high >= entry_zone_low
        and entry_candle_high >= entry_candle_low > 0
    )
    entry_triggered = bool(
        recommended_mode == "SWING"
        and signal in {"BUY", "SELL"}
        and valid_entry_zone
        and entry_candle_low <= entry_zone_high
        and entry_candle_high >= entry_zone_low
    )
    entry_status = (
        "ZONE_TOUCHED" if entry_triggered
        else "WAIT_FOR_M15_CONFIRMATION" if h1_direction in {"BUY", "SELL"} and not setup_confirmed
        else "RANGE_WAIT_FOR_DIRECTION" if h1_direction == "RANGE"
        else "WAIT_FOR_ZONE" if valid_entry_zone
        else "NO_ENTRY_ZONE"
    )
    h1_version = h1.get("model_version", "unknown")
    m15_version = m15.get("model_version", "unknown")
    confirmation_status = (
        "REVERSAL_CONFIRMED" if reversal_confirmed
        else "DIRECTION_CONFIRMED" if direction_confirmed
        else "WAIT_M15_CONFIRMATION" if h1_direction in {"BUY", "SELL"}
        else "RANGE_NO_DIRECTIONAL_BIAS"
    )
    model_class = m15.get(
        "model_class",
        f"{m15_setup}_{m15_direction.lower()}" if m15_direction in {"BUY", "SELL"} else m15_setup,
    )
    model_class_probability = float(
        m15.get(
            "model_class_probability",
            m15.get("setup_probability", float(m15.get("confidence", 0.0) or 0.0) / 100.0),
        )
        or 0.0
    )
    runner_up_class = m15.get("runner_up_class", "unavailable")
    runner_up_probability = float(m15.get("runner_up_probability", 0.0) or 0.0)
    setup_reason = (
        f"M15 top class {model_class} score {model_class_probability:.3f}; "
        f"runner-up {runner_up_class} score {runner_up_probability:.3f}; "
        f"raw signal {m15_signal} ({m15.get('signal_reason', 'not supplied')})"
    )
    context_direction = m15_direction
    if context_direction not in {"BUY", "SELL"}:
        candidate_direction = m15.get("direction", "NONE")
        context_direction = candidate_direction if candidate_direction in {"BUY", "SELL"} else "NONE"
    setup_context = _setup_context(m15.get("features", {}) or {}, context_direction)
    poi_reason = (
        f"{poi_direction} structural POI from {poi_source} at "
        f"{entry_zone_low:g}-{entry_zone_high:g}"
        if poi_direction in {"BUY", "SELL"} and entry_zone_low > 0
        else "No directional structural POI available"
    )
    decision_explanation = (
        f"H1 trend {h1_direction}: {h1.get('trend_reason', 'trend evidence unavailable')}; "
        f"{setup_reason}; context {setup_context}; POI {poi_reason}; entry {entry_status}"
    )

    result = {
        "symbol": batch.symbol.upper(),
        "timeframe": "H1+M15",
        "signal": signal,
        "signal_reason": (
            "M15_REVERSAL_CONFIRMED"
            if reversal_confirmed
            else "H1_M15_DIRECTION_CONFIRMED"
            if direction_confirmed
            else "WAIT_FOR_M15_CONFIRMATION"
            if h1_direction in {"BUY", "SELL"}
            else "WAIT_FOR_MARKET_DIRECTION"
        ),
        "confidence": round(confidence, 2),
        "setup_type": m15_setup if signal != "WAIT" else "unknown",
        "direction": signal if signal != "WAIT" else "NONE",
        "trend_direction": h1_direction,
        "trend_strength": round(float(h1.get("trend_strength", 0.0) or 0.0), 3),
        "trend_reason": h1.get("trend_reason", "MODEL_OR_LEGACY_DIRECTION"),
        "trend_model_version": h1.get("trend_model_version", "unavailable"),
        "model_class": model_class,
        "model_class_probability": round(model_class_probability, 4),
        "runner_up_class": runner_up_class,
        "runner_up_probability": round(runner_up_probability, 4),
        "setup_reason": setup_reason,
        "setup_context": setup_context,
        "decision_explanation": decision_explanation,
        "confirmation_status": confirmation_status,
        "recommended_mode": recommended_mode,
        "planned_direction": signal,
        "poi_direction": poi_direction,
        "poi_reason": poi_reason,
        "entry_direction": signal if entry_triggered else "WAIT",
        "entry_triggered": int(entry_triggered),
        "entry_status": entry_status,
        "entry_price": entry_zone_mid if valid_entry_zone else 0.0,
        "entry_zone_low": entry_zone_low if valid_entry_zone else 0.0,
        "entry_zone_high": entry_zone_high if valid_entry_zone else 0.0,
        "entry_candle_low": entry_candle_low,
        "entry_candle_high": entry_candle_high,
        "entry_zone_source": poi_source,
        "setup_probability": round(confidence / 100.0, 4),
        "buy": round(buy_probability, 2),
        "sell": round(sell_probability, 2),
        "buy_probability": round(buy_probability / 100.0, 4),
        "sell_probability": round(sell_probability / 100.0, 4),
        "h1_signal": h1_signal,
        "h1_confidence": round(float(h1.get("confidence", 0.0) or 0.0), 2),
        "h1_setup_type": h1_setup,
        "h1_model_version": h1_version,
        "h1_candle_time": h1.get("timestamp", ""),
        "m15_signal": m15_signal,
        "m15_confidence": round(float(m15.get("confidence", 0.0) or 0.0), 2),
        "m15_setup_type": m15_setup,
        "m15_atr": m15.get("atr"),
        "grid_interval_buy_atr": m15.get("grid_interval_buy_atr"),
        "grid_interval_sell_atr": m15.get("grid_interval_sell_atr"),
        "swing_stop_buy_atr": m15.get("swing_stop_buy_atr"),
        "swing_target_buy_atr": m15.get("swing_target_buy_atr"),
        "swing_stop_sell_atr": m15.get("swing_stop_sell_atr"),
        "swing_target_sell_atr": m15.get("swing_target_sell_atr"),
        "m15_model_version": m15_version,
        "m15_candle_time": m15.get("timestamp", ""),
        "model_version": f"H1:{h1_version}|M15:{m15_version}",
        "probability_reversal": m15_probabilities.get("probability_reversal", 0.0),
        "probability_continuation": m15_probabilities.get("probability_continuation", 0.0),
        "probability_breakout": m15_probabilities.get("probability_breakout", 0.0),
        "probability_failed_breakout": m15_probabilities.get("probability_failed_breakout", 0.0),
        "probability_no_edge": m15_probabilities.get("probability_no_edge", 0.0),
        "probability_long": m15_probabilities.get("probability_long", 0.0),
        "probability_short": m15_probabilities.get("probability_short", 0.0),
        "probability_flat": m15_probabilities.get("probability_flat", 0.0),
        "probability_reversal_buy": m15_probabilities.get("probability_reversal_buy", 0.0),
        "probability_reversal_sell": m15_probabilities.get("probability_reversal_sell", 0.0),
        "probability_continuation_buy": m15_probabilities.get("probability_continuation_buy", 0.0),
        "probability_continuation_sell": m15_probabilities.get("probability_continuation_sell", 0.0),
        "probability_breakout_buy": m15_probabilities.get("probability_breakout_buy", 0.0),
        "probability_breakout_sell": m15_probabilities.get("probability_breakout_sell", 0.0),
        "probability_failed_breakout_buy": m15_probabilities.get("probability_failed_breakout_buy", 0.0),
        "probability_failed_breakout_sell": m15_probabilities.get("probability_failed_breakout_sell", 0.0),
        "potential_bullish_reversal_low": bullish_reversal.get("low", 0.0),
        "potential_bullish_reversal_high": bullish_reversal.get("high", 0.0),
        "potential_bearish_reversal_low": bearish_reversal.get("low", 0.0),
        "potential_bearish_reversal_high": bearish_reversal.get("high", 0.0),
        "potential_bullish_reversal_source": m15_levels.get("potential_bullish_reversal_source", "unavailable"),
        "potential_bearish_reversal_source": m15_levels.get("potential_bearish_reversal_source", "unavailable"),
        "breakout_up": m15_levels.get("breakout_up") or 0.0,
        "breakout_down": m15_levels.get("breakout_down") or 0.0,
    }
    _cache_ml_zone_result(result)
    return result


@ml_router.get("/api/ml/zones/{symbol}")
def get_latest_ml_zones(
    symbol: str,
    request: Request,
    x_api_key: str | None = Header(default=None),
):
    verify_api_key(
        x_api_key,
        allow_loopback=True,
        client_host=request.client.host if request.client else None,
    )
    normalized_symbol = symbol.strip().upper()
    with _ml_zone_cache_lock:
        snapshot = _ml_zone_cache.get(normalized_symbol)
    if snapshot is None:
        return {
            "symbol": normalized_symbol,
            "status": "no_prediction",
            "has_zones": False,
            "is_fresh": False,
            "reason": "No consensus prediction has been received for this symbol.",
            "zones": [],
        }

    result = snapshot["result"]
    age_seconds = max(0.0, time.monotonic() - snapshot["received_monotonic"])
    is_fresh = age_seconds <= ML_ZONE_CACHE_TTL_SECONDS
    zones = _validated_h1_aligned_zones(result)
    timeframe_results = result.get("timeframes")
    execution_model_statuses = {
        timeframe.upper(): (
            plan.get("execution_model_status", "unavailable")
            if isinstance(plan, dict)
            else "unavailable"
        )
        for timeframe, plan in timeframe_results.items()
    } if isinstance(timeframe_results, dict) else {}
    has_fresh_zones = is_fresh and bool(zones)
    status = (
        "stale_prediction" if not is_fresh
        else "zones_available" if zones
        else "no_aligned_ml_zones"
    )
    diagnostics = _zone_generation_diagnostics(result)
    primary_reason = (
        "WARNING: zones include unvalidated structural candle-derived zones."
        if has_fresh_zones and any(
            zone.get("model_status") == "unvalidated_structural" for zone in zones
        )
        else "WARNING: forced unvalidated execution-model zones aligned with the H1 trend."
        if has_fresh_zones and any(
            zone.get("forced_unvalidated_override") for zone in zones
        )
        else "Fresh, validated execution-model zones aligned with the H1 trend."
        if has_fresh_zones
        else "No fresh validated execution-model zone passed all consensus gates."
        if is_fresh
        else "The last prediction is stale; request a fresh consensus update."
    )
    return {
        "symbol": normalized_symbol,
        "status": status,
        "has_zones": has_fresh_zones,
        "is_fresh": is_fresh,
        "age_seconds": round(age_seconds, 1),
        "expires_after_seconds": ML_ZONE_CACHE_TTL_SECONDS,
        "updated_at": snapshot["received_at"],
        "h1_trend": result.get("trend_direction", "NONE"),
        "execution_model_statuses": execution_model_statuses,
        "diagnostics": diagnostics,
        "zones": zones if is_fresh else [],
        "last_known_zones": zones if not is_fresh else [],
        "reason": primary_reason,
    }
