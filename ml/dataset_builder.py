from __future__ import annotations

import time

import numpy as np
import pandas as pd

from core.data_processor import MarketDataProcessor
from core.feature_engine import FEATURE_NAMES, FeatureEngine
from core.market_structure import MarketStructureAnalyzer
from core.trend_engine import (
    MARKET_TREND_LOOKBACK,
    training_market_trend,
    training_trend_bias,
)
from ml.execution_levels import label_execution_plan


class DatasetBuilder:
    """Build leakage-resistant labelled examples from historical OHLCV."""

    def __init__(
        self,
        horizon=12,
        stop_atr=1.0,
        target_atr=1.5,
        grid_target_distance=None,
        include_execution_targets=False,
        execution_cost_atr=0.05,
        execution_reversal_only=False,
        report_timings=False,
        execution_modes=("SCALP", "SWING"),
    ):
        self.horizon, self.stop_atr, self.target_atr = horizon, stop_atr, target_atr
        self.grid_target_distance = grid_target_distance
        self.include_execution_targets = include_execution_targets
        self.execution_cost_atr = execution_cost_atr
        self.execution_reversal_only = execution_reversal_only
        self.report_timings = report_timings
        self.execution_modes = tuple(execution_modes)
        if not self.execution_modes or not set(self.execution_modes).issubset({"SCALP", "SWING"}):
            raise ValueError("Execution modes must include SCALP, SWING, or both.")
        if not np.isfinite(execution_cost_atr) or execution_cost_atr < 0:
            raise ValueError("execution_cost_atr must be finite and non-negative.")
        self.structure, self.features = MarketStructureAnalyzer(), FeatureEngine()
        self.processor = MarketDataProcessor()

    def _adverse_excursion_atr(self, future: pd.DataFrame, entry: float, atr: float, direction: str) -> float:
        if atr <= 0 or future.empty:
            return 0.0
        return self._adverse_excursion_arrays(
            future["high"].to_numpy(dtype=float),
            future["low"].to_numpy(dtype=float),
            entry,
            atr,
            direction,
        )

    def _adverse_excursion_arrays(self, highs, lows, entry, atr, direction):
        if atr <= 0 or len(highs) == 0:
            return 0.0
        target_distance = self.grid_target_distance or self.target_atr * atr
        target = entry + target_distance if direction == "BUY" else entry - target_distance
        if direction == "BUY":
            adverse_moves = entry - lows
            target_hits = highs >= target
        else:
            adverse_moves = highs - entry
            target_hits = lows <= target
        target_indices = np.flatnonzero(target_hits)
        last_index = int(target_indices[0]) if len(target_indices) else len(highs) - 1
        adverse_distance = max(0.0, float(np.max(adverse_moves[: last_index + 1])))
        return float(np.clip(adverse_distance / atr, 0.1, 5.0))

    def _ensure_features(self, candles: pd.DataFrame) -> pd.DataFrame:
        if candles.empty:
            raise ValueError("No candle data available for dataset construction.")
        required = {"timestamp", "open", "high", "low", "close", "volume"}
        if not required.issubset(candles.columns):
            raise ValueError("Candles must include OHLCV data.")
        if (
            "swing_high" not in candles.columns
            or "swing_high_price" not in candles.columns
            or "swing_low_price" not in candles.columns
            or "atr_14" not in candles.columns
        ):
            candles = self.processor.prepare(candles)
        return candles

    @staticmethod
    def _first_barrier(future: pd.DataFrame, entry: float, atr: float, direction: str, stop_atr: float, target_atr: float) -> str:
        return DatasetBuilder._first_barrier_arrays(
            future["high"].to_numpy(dtype=float),
            future["low"].to_numpy(dtype=float),
            entry,
            atr,
            direction,
            stop_atr,
            target_atr,
        )

    @staticmethod
    def _first_barrier_arrays(
        future_high,
        future_low,
        entry: float,
        atr: float,
        direction: str,
        stop_atr: float,
        target_atr: float,
    ) -> str:
        if atr <= 0:
            return "none"
        target = entry + target_atr * atr if direction == "BUY" else entry - target_atr * atr
        stop = entry - stop_atr * atr if direction == "BUY" else entry + stop_atr * atr
        target_hits = future_high >= target if direction == "BUY" else future_low <= target
        stop_hits = future_low <= stop if direction == "BUY" else future_high >= stop
        event_indices = np.flatnonzero(target_hits | stop_hits)
        if len(event_indices):
            first = int(event_indices[0])
            if target_hits[first] and stop_hits[first]:
                return "ambiguous"
            return "target" if target_hits[first] else "stop"
        return "none"

    def _future_context(self, hist: pd.DataFrame, future: pd.DataFrame, atr: float, entry: float):
        return self._future_context_arrays(
            hist["high"].to_numpy(dtype=float),
            hist["low"].to_numpy(dtype=float),
            hist["close"].to_numpy(dtype=float),
            future["high"].to_numpy(dtype=float),
            future["low"].to_numpy(dtype=float),
            future["close"].to_numpy(dtype=float),
            atr,
            entry,
        )

    def _future_context_arrays(
        self, hist_high, hist_low, hist_close, future_high, future_low,
        future_close, atr, entry,
    ):
        ref_high = float(np.max(hist_high[-self.horizon :]))
        ref_low = float(np.min(hist_low[-self.horizon :]))
        trend_bias, trend_move_atr = training_trend_bias(hist_close, atr)
        high_max = float(future_high.max())
        low_min = float(future_low.min())
        atr_denominator = max(atr, 1e-8)
        up_move = high_max - entry
        down_move = entry - low_min
        future_return = float((future_close[-1] - entry) / atr_denominator)
        future_peak = float((high_max - entry) / atr_denominator)
        future_trough = float((entry - low_min) / atr_denominator)
        swing_stop_buy_atr = float(np.clip((entry - low_min) / atr_denominator, 0.1, 5.0))
        swing_target_buy_atr = float(np.clip((high_max - entry) / atr_denominator, 0.1, 5.0))
        swing_stop_sell_atr = float(np.clip((high_max - entry) / atr_denominator, 0.1, 5.0))
        swing_target_sell_atr = float(np.clip((entry - low_min) / atr_denominator, 0.1, 5.0))

        breakout_up = bool(
            high_max >= ref_high + self.stop_atr * atr and future_return > self.stop_atr
        )
        breakout_down = bool(
            low_min <= ref_low - self.stop_atr * atr and future_return < -self.stop_atr
        )

        failed_up = bool(
            high_max >= ref_high + self.stop_atr * atr
            and future_close[-1] < ref_high + 0.25 * max(atr, 1e-8)
        )
        failed_down = bool(
            low_min <= ref_low - self.stop_atr * atr
            and future_close[-1] > ref_low - 0.25 * max(atr, 1e-8)
        )

        buy_barrier = self._first_barrier_arrays(
            future_high, future_low, entry, atr, "BUY", self.stop_atr, self.target_atr
        )
        sell_barrier = self._first_barrier_arrays(
            future_high, future_low, entry, atr, "SELL", self.stop_atr, self.target_atr
        )
        reversal_up = bool(trend_bias < 0 and buy_barrier == "target")
        reversal_down = bool(trend_bias > 0 and sell_barrier == "target")
        continuation_up = bool(trend_bias > 0 and buy_barrier == "target")
        continuation_down = bool(trend_bias < 0 and sell_barrier == "target")

        return {
            "trend_bias": trend_bias,
            "trend_move_atr": trend_move_atr,
            "buy_barrier": buy_barrier,
            "sell_barrier": sell_barrier,
            "up_move_atr": up_move / max(atr, 1e-8),
            "down_move_atr": down_move / max(atr, 1e-8),
            "future_return": future_return,
            "future_peak": future_peak,
            "future_trough": future_trough,
            "breakout_up": breakout_up,
            "breakout_down": breakout_down,
            "failed_up": failed_up,
            "failed_down": failed_down,
            "reversal_up": reversal_up,
            "reversal_down": reversal_down,
            "continuation_up": continuation_up,
            "continuation_down": continuation_down,
            "grid_interval_buy_atr": self._adverse_excursion_arrays(
                future_high, future_low, entry, atr, "BUY"
            ),
            "grid_interval_sell_atr": self._adverse_excursion_arrays(
                future_high, future_low, entry, atr, "SELL"
            ),
            "swing_stop_buy_atr": swing_stop_buy_atr,
            "swing_target_buy_atr": swing_target_buy_atr,
            "swing_stop_sell_atr": swing_stop_sell_atr,
            "swing_target_sell_atr": swing_target_sell_atr,
        }

    def _label_from_context(self, context: dict[str, float | bool | str]) -> tuple[int, str, str]:
        if context.get("buy_barrier") == "ambiguous" or context.get("sell_barrier") == "ambiguous":
            return 8, "no_edge", "NONE"
        if context["reversal_up"]:
            return 0, "reversal_buy", "BUY"
        if context["reversal_down"]:
            return 1, "reversal_sell", "SELL"
        if context["continuation_up"]:
            return 2, "continuation_buy", "BUY"
        if context["continuation_down"]:
            return 3, "continuation_sell", "SELL"
        if context["breakout_up"]:
            return 4, "breakout_buy", "BUY"
        if context["breakout_down"]:
            return 5, "breakout_sell", "SELL"
        if context["failed_up"]:
            return 7, "failed_breakout_sell", "SELL"
        if context["failed_down"]:
            return 6, "failed_breakout_buy", "BUY"
        return 8, "no_edge", "NONE"

    def build(self, candles: pd.DataFrame, sample_stride=1) -> pd.DataFrame:
        if sample_stride < 1:
            raise ValueError("sample_stride must be at least 1.")
        df = self._ensure_features(candles)
        arrays = {
            column: df[column].to_numpy(copy=False)
            for column in df.columns
        }
        rows: list[dict] = []
        min_index = max(250, self.horizon * 3)
        history_size = max(
            MARKET_TREND_LOOKBACK,
            self.structure.lookback,
            self.horizon,
            5,
        )
        feature_seconds = 0.0
        structure_seconds = 0.0
        feature_engine_seconds = 0.0
        label_seconds = 0.0
        execution_label_seconds = 0.0
        for i in range(min_index, len(df) - self.horizon, sample_stride):
            hist_start = max(0, i + 1 - history_size)
            hist_end = i + 1
            sample_feature_started = time.perf_counter()
            structure_started = time.perf_counter()
            structure = self.structure.analyze_arrays(
                arrays["swing_high"],
                arrays["swing_low"],
                arrays.get("swing_high_price", arrays["high"]),
                arrays.get("swing_low_price", arrays["low"]),
                hist_start,
                hist_end,
            )
            structure_seconds += time.perf_counter() - structure_started
            feature_started = time.perf_counter()
            f = self.features.build_from_arrays(
                arrays, hist_start, hist_end, structure
            )
            feature_engine_seconds += time.perf_counter() - feature_started
            atr = float(arrays["atr_14"][i] or 0.0)
            entry = float(arrays["close"][i])
            future_start = i + 1
            future_end = min(future_start + self.horizon, len(df))
            feature_seconds += time.perf_counter() - sample_feature_started
            if future_start >= future_end:
                continue
            label_started = time.perf_counter()
            context = self._future_context_arrays(
                arrays["high"][hist_start:hist_end],
                arrays["low"][hist_start:hist_end],
                arrays["close"][hist_start:hist_end],
                arrays["high"][future_start:future_end],
                arrays["low"][future_start:future_end],
                arrays["close"][future_start:future_end],
                atr,
                entry,
            )
            if hist_end - hist_start >= MARKET_TREND_LOOKBACK:
                market_trend, market_trend_move_atr = training_market_trend(
                    arrays["close"][hist_start:hist_end], atr
                )
            else:
                market_trend, market_trend_move_atr = None, None
            label_index, label_name, direction = self._label_from_context(context)
            setup_type = label_name.rsplit("_", 1)[0] if direction != "NONE" else "no_edge"
            row = {
                "timestamp": arrays["timestamp"][i],
                "entry": entry,
                "label": int(label_index),
                "label_name": label_name,
                "setup_type": setup_type,
                "direction": direction,
            }
            for key in FEATURE_NAMES:
                row[key] = float(f.get(key, 0.0))
            row.update(
                {
                    "probability_reversal": float(setup_type == "reversal"),
                    "probability_continuation": float(setup_type == "continuation"),
                    "probability_breakout": float(setup_type == "breakout"),
                    "probability_failed_breakout": float(setup_type == "failed_breakout"),
                    "probability_no_edge": float(setup_type == "no_edge"),
                    "probability_long": float(direction == "BUY"),
                    "probability_short": float(direction == "SELL"),
                    "probability_flat": float(direction == "NONE"),
                    "future_return": context["future_return"],
                    "trend_bias": context["trend_bias"],
                    "market_trend": market_trend,
                    "market_trend_move_atr": market_trend_move_atr,
                    "up_move_atr": context["up_move_atr"],
                    "down_move_atr": context["down_move_atr"],
                    "grid_interval_buy_atr": context["grid_interval_buy_atr"],
                    "grid_interval_sell_atr": context["grid_interval_sell_atr"],
                    "swing_stop_buy_atr": context["swing_stop_buy_atr"],
                    "swing_target_buy_atr": context["swing_target_buy_atr"],
                    "swing_stop_sell_atr": context["swing_stop_sell_atr"],
                    "swing_target_sell_atr": context["swing_target_sell_atr"],
                }
            )
            if self.include_execution_targets:
                future_atr = np.column_stack(
                    (
                        arrays["open"][future_start:future_end],
                        arrays["high"][future_start:future_end],
                        arrays["low"][future_start:future_end],
                        arrays["close"][future_start:future_end],
                    )
                ).astype(float, copy=False)
                future_atr = (future_atr - entry) / max(atr, 1e-8)
                row["_future_ohlc_atr"] = future_atr
                for mode in self.execution_modes:
                    execution_started = time.perf_counter()
                    plan = label_execution_plan(
                        future_atr,
                        mode,
                        self.execution_cost_atr,
                        allowed_direction=(
                            direction if setup_type == "reversal" else "NONE"
                        ) if self.execution_reversal_only else None,
                    )
                    prefix = mode.lower()
                    for key, value in plan.items():
                        row[f"{prefix}_{key}"] = value
                    execution_label_seconds += time.perf_counter() - execution_started
            rows.append(row)
            label_seconds += time.perf_counter() - label_started

        if not rows:
            raise ValueError("No valid labelled examples were generated from the available history.")
        if self.report_timings:
            print(
                f"[timing] feature/structure generation: {feature_seconds:.3f}s; "
                f"structure analysis: {structure_seconds:.3f}s; "
                f"feature engine: {feature_engine_seconds:.3f}s; "
                f"label generation: {label_seconds:.3f}s; "
                f"execution-plan labels: {execution_label_seconds:.3f}s; "
                f"rows generated: {len(rows)}"
            )
        return pd.DataFrame(rows)
