from datetime import datetime, timedelta, timezone
import unittest
from contextlib import ExitStack
from copy import deepcopy
from unittest.mock import patch

from fastapi.testclient import TestClient

from api import ml_consensus
from backend.api import app


class MlConsensusApiTests(unittest.TestCase):
    def test_zone_diagnostics_report_h1_confidence_and_missing_models(self):
        result = {
            "trend_direction": "BUY",
            "trend_strength": 0.40,
            "scalp_signal": "SELL",
            "swing_signal": "WAIT",
            "timeframes": {
                "m1": {
                    "execution_model_status": "EXECUTION_MODEL_NOT_CONFIGURED",
                }
            },
        }
        diagnostics = ml_consensus._zone_generation_diagnostics(result)
        self.assertIn("H1_CONFIDENCE_TOO_LOW", diagnostics["reason_codes"])
        self.assertIn("LOWER_TIMEFRAME_DISAGREEMENT", diagnostics["reason_codes"])
        self.assertIn("M1:EXECUTION_MODEL_NOT_CONFIGURED", diagnostics["reason_codes"])

    def test_trend_default_points_to_explicitly_selected_directional_candidate(self):
        self.assertEqual(
            ml_consensus.DEFAULT_TREND_MODEL_PATH,
            "models/xauusd_trend_500_directional_20261019.joblib",
        )

    def setUp(self):
        self.client = TestClient(app)
        with ml_consensus._ml_zone_cache_lock:
            ml_consensus._ml_zone_cache.clear()
        now = datetime.now(timezone.utc)
        candles = [
            {
                "timestamp": (now - timedelta(minutes=index)).isoformat(),
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": 1000.0,
            }
            for index in range(500)
        ]
        self.payload = {
            "symbol": "XAUUSD",
            "h1_candles": candles,
            "m15_candles": candles,
        }
        self.h1_result = {
            "signal": "BUY",
            "confidence": 74.0,
            "setup_type": "continuation",
            "probabilities": {"buy": 74.0, "sell": 10.0},
            "model_version": "gold_h1",
        }
        self.m15_result = {
            "signal": "BUY",
            "direction": "BUY",
            "confidence": 68.0,
            "setup_type": "breakout",
            "probabilities": {"buy": 68.0, "sell": 12.0},
            "model_version": "gold_m15",
            "price": 100.0,
            "atr": 0.5,
            "grid_interval_buy_atr": 1.25,
            "grid_interval_sell_atr": 1.5,
            "candle_low": 99.0,
            "candle_high": 101.0,
            "levels": {
                "potential_bullish_reversal": {
                    "low": 99.5,
                    "high": 100.5,
                    "mid": 100.0,
                },
                "potential_bearish_reversal": {
                    "low": 100.5,
                    "high": 101.5,
                    "mid": 101.0,
                },
                "potential_bullish_reversal_source": "demand_zone",
                "potential_bearish_reversal_source": "supply_zone",
            },
        }

    def _execution_plan_patches(self, direction):
        stack = ExitStack()
        timeframe_engines = (
            ml_consensus.h4_engine,
            ml_consensus.h1_multi_engine,
            ml_consensus.m30_entry_engine,
            ml_consensus.m15_entry_engine,
            ml_consensus.m5_entry_engine,
            ml_consensus.m1_entry_engine,
        )

        def plan(_features, mode, _reference_price, _atr):
            stop_atr, target_atr = (0.7, 1.0) if mode == "SCALP" else (1.0, 1.5)
            return {
                "available": True,
                "tradable": True,
                "direction": direction,
                "confidence": 0.9,
                "entry_price": 100.0,
                "entry_zone_low": 99.5,
                "entry_zone_high": 100.5,
                "entry_zone_source": f"validated_ml_{mode.lower()}_execution",
                "stop_loss": 99.0 if direction == "BUY" else 101.0,
                "take_profit": 101.5 if direction == "BUY" else 98.5,
                "stop_atr": stop_atr,
                "target_atr": target_atr,
                "model_version": f"test_{mode.lower()}_poi",
            }

        for engine in timeframe_engines:
            stack.enter_context(
                patch.object(
                    engine.predictor,
                    "predict_execution_plan",
                    side_effect=plan,
                )
            )
        return stack

    def test_consensus_route_accepts_ea_payload_and_returns_consensus_shape(self):
        self.assertIn("/api/ml/predict/consensus", app.openapi()["paths"])
        self.assertIn(
            "post",
            app.openapi()["paths"]["/api/ml/predict/consensus"],
        )

        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[self.h1_result, self.m15_result],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=self.payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["symbol"], "XAUUSD")
        self.assertEqual(result["timeframe"], "H1+M15")
        self.assertEqual(result["signal"], "BUY")
        self.assertEqual(result["direction"], "BUY")
        self.assertEqual(result["recommended_mode"], "SWING")
        self.assertEqual(result["signal_reason"], "H1_M15_DIRECTION_CONFIRMED")
        self.assertEqual(result["trend_direction"], "BUY")
        self.assertEqual(result["confirmation_status"], "DIRECTION_CONFIRMED")
        self.assertEqual(result["confidence"], 68.0)
        self.assertEqual(result["setup_type"], "breakout")
        self.assertEqual(result["h1_model_version"], "gold_h1")
        self.assertEqual(result["m15_model_version"], "gold_m15")
        self.assertIn("buy_probability", result)
        self.assertIn("sell_probability", result)
        self.assertEqual(result["planned_direction"], "BUY")
        self.assertEqual(result["entry_direction"], "BUY")
        self.assertTrue(result["entry_triggered"])
        self.assertEqual(result["entry_status"], "ZONE_TOUCHED")
        self.assertEqual(result["entry_zone_low"], 99.5)
        self.assertEqual(result["entry_zone_high"], 100.5)
        self.assertEqual(result["poi_direction"], "BUY")
        self.assertIn("M15 top class breakout_buy", result["setup_reason"])
        self.assertIn("runner-up unavailable", result["setup_reason"])
        self.assertIn("demand_zone", result["poi_reason"])
        self.assertIn("H1 trend BUY", result["decision_explanation"])
        self.assertEqual(result["grid_interval_buy_atr"], 1.25)
        self.assertEqual(result["grid_interval_sell_atr"], 1.5)

    def test_consensus_accepts_a_learned_m15_reversal_against_h1_bias(self):
        h1_result = deepcopy(self.h1_result)
        m15_result = deepcopy(self.m15_result)
        h1_result.update(signal="BUY", direction="BUY", setup_type="continuation")
        m15_result.update(
            signal="SELL",
            direction="SELL",
            setup_type="reversal",
            confidence=66.0,
        )
        m15_result["candle_low"] = 99.0
        m15_result["candle_high"] = 100.0

        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[h1_result, m15_result],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=self.payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["trend_direction"], "BUY")
        self.assertEqual(result["planned_direction"], "SELL")
        self.assertEqual(result["signal"], "SELL")
        self.assertEqual(result["confirmation_status"], "REVERSAL_CONFIRMED")
        self.assertEqual(result["signal_reason"], "M15_REVERSAL_CONFIRMED")
        self.assertEqual(result["entry_direction"], "WAIT")
        self.assertEqual(result["entry_status"], "WAIT_FOR_ZONE")

    def test_consensus_waits_for_m15_learned_confirmation(self):
        m15_result = deepcopy(self.m15_result)
        m15_result.update(signal="WAIT", direction="BUY", confidence=58.0)

        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[self.h1_result, m15_result],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=self.payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["trend_direction"], "BUY")
        self.assertEqual(result["planned_direction"], "WAIT")
        self.assertEqual(result["confirmation_status"], "WAIT_M15_CONFIRMATION")
        self.assertEqual(result["entry_status"], "WAIT_FOR_M15_CONFIRMATION")
        self.assertEqual(result["entry_direction"], "WAIT")
        self.assertEqual(result["poi_direction"], "BUY")
        self.assertGreater(result["entry_zone_low"], 0)
        self.assertIn("no listed context cue", result["setup_context"])

    def test_consensus_preserves_learned_range_instead_of_none(self):
        h1_result = deepcopy(self.h1_result)
        m15_result = deepcopy(self.m15_result)
        h1_result.update(
            signal="BUY",
            direction="BUY",
            setup_type="continuation",
            trend_direction="RANGE",
            trend_strength=0.71,
            trend_reason="ML_TREND_RANGE=0.710",
            trend_model_version="h1_trend_test",
        )
        m15_result.update(signal="SELL", direction="SELL", setup_type="reversal")

        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[h1_result, m15_result],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=self.payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["trend_direction"], "RANGE")
        self.assertEqual(result["trend_model_version"], "h1_trend_test")
        self.assertEqual(result["signal"], "WAIT")
        self.assertEqual(result["confirmation_status"], "RANGE_NO_DIRECTIONAL_BIAS")
        self.assertEqual(result["entry_status"], "RANGE_WAIT_FOR_DIRECTION")

    def test_consensus_uses_market_trend_when_h1_setup_classifier_returns_wait(self):
        h1_result = deepcopy(self.h1_result)
        m15_result = deepcopy(self.m15_result)
        h1_result.update(
            signal="WAIT",
            direction="NONE",
            setup_type="no_edge",
            trend_direction="SELL",
            trend_strength=0.86,
            trend_reason="PRICE_BELOW_BEARISH_EMA_STACK|LOWER_SWING_HIGHS_AND_LOWS",
        )
        m15_result.update(
            signal="SELL",
            direction="SELL",
            setup_type="continuation",
            confidence=67.0,
        )

        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[h1_result, m15_result],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=self.payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["trend_direction"], "SELL")
        self.assertEqual(result["trend_strength"], 0.86)
        self.assertEqual(result["signal"], "SELL")
        self.assertEqual(result["signal_reason"], "H1_M15_DIRECTION_CONFIRMED")
        self.assertEqual(result["confidence"], 67.0)

    def test_consensus_waits_until_latest_candle_touches_entry_zone(self):
        m15_result = deepcopy(self.m15_result)
        m15_result["candle_low"] = 100.6
        m15_result["candle_high"] = 101.0

        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[self.h1_result, m15_result],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=self.payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["planned_direction"], "BUY")
        self.assertEqual(result["entry_direction"], "WAIT")
        self.assertFalse(result["entry_triggered"])
        self.assertEqual(result["entry_status"], "WAIT_FOR_ZONE")

    def test_consensus_route_enforces_configured_api_key(self):
        with patch.object(ml_consensus, "INGEST_API_KEY", "configured-test-key"):
            with self.assertLogs("uvicorn.error", level="INFO") as request_logs:
                unauthorized = self.client.post(
                    "/api/ml/predict/consensus",
                    json=self.payload,
                )
                rejected = self.client.post(
                    "/api/ml/predict/consensus",
                    json=self.payload,
                    headers={"X-API-Key": "incorrect-key"},
                )
            with patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[self.h1_result, self.m15_result],
            ):
                authorized = self.client.post(
                    "/api/ml/predict/consensus",
                    json=self.payload,
                    headers={"X-API-Key": "configured-test-key"},
                )

        self.assertEqual(unauthorized.status_code, 401)
        self.assertEqual(rejected.status_code, 401)
        self.assertEqual(authorized.status_code, 200, authorized.text)
        self.assertTrue(unauthorized.headers["X-Nexa-Request-ID"])
        self.assertTrue(rejected.headers["X-Nexa-Request-ID"])
        logged_requests = "\n".join(request_logs.output)
        self.assertIn("request_received", logged_requests)
        self.assertIn("request_completed", logged_requests)
        self.assertIn("status=401", logged_requests)
        self.assertNotIn("configured-test-key", logged_requests)
        self.assertNotIn("incorrect-key", logged_requests)

    def test_six_timeframe_route_uses_h4_h1_bias_and_m1_m5_scalp_pair(self):
        candle = self.payload["h1_candles"]
        payload = {
            **self.payload,
            "h4_candles": candle,
            "m30_candles": candle,
            "m5_candles": candle,
            "m1_candles": candle,
            "operating_mode": "SCALP",
        }
        trend = {
            "trend_direction": "BUY",
            "trend_strength": 0.82,
            "trend_model_version": "pooled_trend",
            "signal": "WAIT",
        }
        entry = deepcopy(self.m15_result)
        entry.update(signal="BUY", direction="BUY", confidence=72.0, atr=0.25)
        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            self._execution_plan_patches("BUY"),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[trend, trend, entry, entry, entry, entry],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["timeframe"], "H4+H1+M30+M15+M5+M1")
        self.assertEqual(result["trend_direction"], "BUY")
        self.assertEqual(result["recommended_mode"], "SCALP")
        self.assertEqual(result["signal"], "BUY")
        self.assertEqual(result["risk_stop_atr"], 0.7)
        self.assertEqual(result["risk_target_atr"], 1.0)
        self.assertEqual(result["execution_atr"], 0.25)
        self.assertTrue(result["entry_triggered"])
        self.assertEqual(result["scalp_poi_direction"], "BUY")
        self.assertEqual(result["scalp_poi_source"], "validated_ml_scalp_execution")
        self.assertEqual(result["scalp_poi_low"], 99.5)
        self.assertEqual(result["scalp_stop_atr"], 0.7)
        self.assertEqual(result["swing_poi_direction"], "BUY")
        self.assertEqual(result["swing_poi_source"], "validated_ml_swing_execution")
        self.assertEqual(result["swing_poi_low"], 99.5)
        self.assertEqual(result["swing_stop_atr"], 1.0)

    def test_non_xau_pair_gets_explicitly_unvalidated_structural_zones(self):
        candle = self.payload["h1_candles"]
        payload = {
            **self.payload,
            "symbol": "GBPUSD",
            "h4_candles": candle,
            "m30_candles": candle,
            "m5_candles": candle,
            "m1_candles": candle,
            "operating_mode": "AUTO",
        }
        analysis = deepcopy(self.m15_result)
        analysis.update(
            price=100.0,
            atr=0.5,
            candle_low=99.5,
            candle_high=100.5,
            features={
                "ema_distance_20_50": 1.0,
                "ema_distance_50_200": 1.0,
                "price_distance_ema50": 1.0,
                "return_20": 1.0,
                "structure_bull": 1.0,
                "structure_bear": 0.0,
                "swing_high_change_atr": 1.0,
                "swing_low_change_atr": 1.0,
            },
            structure={"last_swing_low": 99.8, "last_swing_high": 100.2},
        )
        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[deepcopy(analysis) for _ in range(6)],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["symbol"], "GBPUSD")
        self.assertEqual(result["trend_direction"], "BUY")
        self.assertEqual(result["recommended_mode"], "SWING")
        self.assertEqual(result["execution_model_status"], "unvalidated_structural")
        self.assertEqual(result["validation_status"], "not_validated")
        self.assertEqual(
            result["entry_zone_source"],
            "unvalidated_structural_swing_execution",
        )
        self.assertGreater(result["entry_zone_low"], 0)
        self.assertGreater(result["entry_zone_high"], result["entry_zone_low"])
        self.assertGreaterEqual(len(result["structural_zones"]), 2)
        self.assertTrue(all(
            zone["model_status"] == "unvalidated_structural"
            and zone["validation_status"] == "not_validated"
            for zone in result["structural_zones"]
        ))

        with patch.object(ml_consensus, "INGEST_API_KEY", ""):
            zones_response = self.client.get("/api/ml/zones/GBPUSD")
        self.assertEqual(zones_response.status_code, 200, zones_response.text)
        zones_result = zones_response.json()
        self.assertTrue(zones_result["has_zones"])
        self.assertIn("unvalidated structural", zones_result["reason"])
        self.assertTrue(any(
            zone["model_status"] == "unvalidated_structural"
            for zone in zones_result["zones"]
        ))

    def test_non_xau_range_still_publishes_both_structural_zone_sides(self):
        candle = self.payload["h1_candles"]
        payload = {
            **self.payload,
            "symbol": "EURUSD",
            "h4_candles": candle,
            "m30_candles": candle,
            "m5_candles": candle,
            "m1_candles": candle,
        }
        analysis = deepcopy(self.m15_result)
        analysis.update(
            price=1.1,
            atr=0.01,
            features={},
            structure={"last_swing_low": 1.095, "last_swing_high": 1.105},
        )
        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[deepcopy(analysis) for _ in range(6)],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["trend_direction"], "RANGE")
        self.assertEqual(result["recommended_mode"], "WAIT")
        self.assertTrue(result["structural_zones"])
        self.assertGreater(result["m15_demand_low"], 0)
        self.assertGreater(result["m15_supply_low"], 0)
        directions = {zone["direction"] for zone in result["structural_zones"]}
        self.assertEqual(directions, {"BUY", "SELL"})
        with patch.object(ml_consensus, "INGEST_API_KEY", ""):
            zones_response = self.client.get("/api/ml/zones/EURUSD")
        self.assertEqual(zones_response.status_code, 200, zones_response.text)
        self.assertTrue(zones_response.json()["has_zones"])

    def test_directional_h1_shows_poi_while_lower_timeframe_waits(self):
        candle = self.payload["h1_candles"]
        payload = {
            **self.payload,
            "h4_candles": candle,
            "m30_candles": candle,
            "m5_candles": candle,
            "m1_candles": candle,
            "operating_mode": "AUTO",
        }
        h1_sell = deepcopy(self.h1_result)
        h1_sell.update(trend_direction="SELL", trend_strength=0.8, signal="SELL", direction="SELL", confidence=72.0)
        h4_sell = deepcopy(h1_sell)
        m30_wait = deepcopy(self.m15_result)
        m30_wait.update(signal="WAIT", direction="NONE", confidence=40.0)
        m15_wait = deepcopy(m30_wait)
        m5_wait = deepcopy(m30_wait)
        m1_wait = deepcopy(m30_wait)
        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            self._execution_plan_patches("SELL"),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[h4_sell, h1_sell, m30_wait, m15_wait, m5_wait, m1_wait],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["trend_direction"], "SELL")
        self.assertEqual(result["recommended_mode"], "WAIT")
        self.assertEqual(result["signal"], "WAIT")
        self.assertEqual(result["scalp_poi_direction"], "SELL")
        self.assertGreater(result["scalp_poi_low"], 0.0)
        self.assertEqual(result["swing_poi_direction"], "SELL")
        self.assertGreater(result["swing_poi_low"], 0.0)
        self.assertIn("lower-TF confluence is not aligned", result["poi_reason"])

    def test_six_timeframe_range_blocks_scalp_until_h1_has_direction(self):
        candle = self.payload["h1_candles"]
        payload = {
            **self.payload,
            "h4_candles": candle,
            "m30_candles": candle,
            "m5_candles": candle,
            "m1_candles": candle,
            "operating_mode": "SCALP",
        }
        range_trend = {
            "trend_direction": "RANGE",
            "trend_strength": 0.8,
            "signal": "WAIT",
            "supply_demand_zones": [
                {"type": "demand", "low": 97.0, "high": 98.0, "mid": 97.5, "distance": 2.5},
                {"type": "supply", "low": 102.0, "high": 103.0, "mid": 102.5, "distance": 2.5},
            ],
        }
        m1 = deepcopy(self.m15_result)
        m1.update(
            signal="BUY",
            direction="BUY",
            confidence=72.0,
            price=100.0,
            atr=0.25,
            candle_low=99.8,
            candle_high=100.2,
            supply_demand_zones=[],
        )
        m5 = deepcopy(m1)
        m15 = deepcopy(self.m15_result)
        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            self._execution_plan_patches("BUY"),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[range_trend, range_trend, range_trend, m15, m5, m1],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["trend_direction"], "RANGE")
        self.assertEqual(result["recommended_mode"], "WAIT")
        self.assertEqual(result["signal"], "WAIT")
        self.assertEqual(result["signal_reason"], "WAIT_FOR_H1_DIRECTION")
        self.assertEqual(result["confirmation_status"], "WAIT_FOR_H1_DIRECTION")
        self.assertEqual(result["entry_zone_source"], "unavailable")
        self.assertEqual(result["entry_zone_low"], 0.0)
        self.assertEqual(result["entry_zone_high"], 0.0)
        self.assertEqual(result["scalp_poi_direction"], "NONE")
        self.assertEqual(result["swing_poi_direction"], "NONE")
        self.assertFalse(result["entry_triggered"])
        self.assertEqual(result["timeframes"]["h4"]["demand_low"], 0.0)
        self.assertEqual(result["timeframes"]["h4"]["supply_high"], 0.0)
        self.assertEqual(result["poi_direction"], "NONE")
        self.assertEqual(result["m1_poi_direction"], "BUY")

    def test_six_timeframe_range_waits_for_h1_direction_even_without_poi(self):
        candle = self.payload["h1_candles"]
        payload = {
            **self.payload,
            "h4_candles": candle,
            "m30_candles": candle,
            "m5_candles": candle,
            "m1_candles": candle,
            "operating_mode": "SCALP",
        }
        range_trend = {"trend_direction": "RANGE", "trend_strength": 0.8, "signal": "WAIT"}
        m1 = deepcopy(self.m15_result)
        m1.update(
            signal="BUY",
            direction="BUY",
            confidence=72.0,
            price=100.0,
            atr=0.25,
            supply_demand_zones=[
                {"type": "demand", "low": 98.0, "high": 99.0, "mid": 98.5, "distance": 1.0}
            ],
        )
        m5 = deepcopy(m1)
        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[range_trend, range_trend, range_trend, m1, m5, m1],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["recommended_mode"], "WAIT")
        self.assertEqual(result["signal"], "WAIT")
        self.assertEqual(result["signal_reason"], "WAIT_FOR_H1_DIRECTION")
        self.assertEqual(result["confirmation_status"], "WAIT_FOR_H1_DIRECTION")
        self.assertEqual(result["poi_direction"], "NONE")
        self.assertEqual(result["entry_zone_low"], 0.0)
        self.assertEqual(result["entry_status"], "NO_ENTRY_ZONE")
        self.assertEqual(
            result["m1_demand_low"],
            result["timeframes"]["m1"]["demand_low"],
        )

    def test_six_timeframe_route_allows_h1_direction_when_optional_h4_disagrees(self):
        candle = self.payload["h1_candles"]
        payload = {
            **self.payload,
            "h4_candles": candle,
            "m30_candles": candle,
            "m5_candles": candle,
            "m1_candles": candle,
            "operating_mode": "SCALP",
        }
        h4 = {"trend_direction": "BUY", "trend_strength": 0.8, "signal": "WAIT"}
        h1 = {"trend_direction": "SELL", "trend_strength": 0.8, "signal": "WAIT"}
        entry = deepcopy(self.m15_result)
        entry.update(signal="SELL", direction="SELL", confidence=72.0)
        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            self._execution_plan_patches("SELL"),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[h4, h1, entry, entry, entry, entry],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["trend_direction"], "SELL")
        self.assertFalse(result["h4_aligned"])
        self.assertEqual(result["recommended_mode"], "SCALP")
        self.assertEqual(result["signal"], "SELL")
        self.assertEqual(result["poi_direction"], "SELL")
        self.assertEqual(result["entry_zone_source"], "validated_ml_scalp_execution")
        self.assertEqual(result["entry_zone_low"], 99.5)
        self.assertEqual(result["entry_zone_high"], 100.5)
        self.assertEqual(result["scalp_poi_direction"], "SELL")
        self.assertEqual(result["swing_poi_direction"], "SELL")
        self.assertEqual(result["scalp_poi_source"], "validated_ml_scalp_execution")
        self.assertEqual(result["swing_poi_source"], "validated_ml_swing_execution")
        self.assertEqual(result["risk_target_atr"], 1.0)

    def test_six_timeframe_route_blocks_entries_against_h1_even_when_h4_agrees(self):
        candle = self.payload["h1_candles"]
        payload = {
            **self.payload,
            "h4_candles": candle,
            "m30_candles": candle,
            "m5_candles": candle,
            "m1_candles": candle,
            "operating_mode": "SCALP",
        }
        trend = {"trend_direction": "BUY", "trend_strength": 0.8, "signal": "WAIT"}
        countertrend_entry = deepcopy(self.m15_result)
        countertrend_entry.update(signal="SELL", direction="SELL", confidence=72.0)
        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[trend, trend, countertrend_entry, countertrend_entry,
                             countertrend_entry, countertrend_entry],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["trend_direction"], "BUY")
        self.assertEqual(result["recommended_mode"], "WAIT")
        self.assertEqual(result["signal"], "WAIT")

    def test_six_timeframe_route_uses_wider_swing_risk_profile(self):
        candle = self.payload["h1_candles"]
        payload = {
            **self.payload,
            "h4_candles": candle,
            "m30_candles": candle,
            "m5_candles": candle,
            "m1_candles": candle,
            "operating_mode": "SWING",
        }
        trend = {"trend_direction": "BUY", "trend_strength": 0.8, "signal": "WAIT"}
        entry = deepcopy(self.m15_result)
        entry.update(signal="BUY", direction="BUY", confidence=75.0, atr=0.5)
        with (
            patch.object(ml_consensus, "INGEST_API_KEY", ""),
            self._execution_plan_patches("BUY"),
            patch.object(
                ml_consensus,
                "_prepare_and_analyze",
                side_effect=[trend, trend, entry, entry, entry, entry],
            ),
        ):
            response = self.client.post("/api/ml/predict/consensus", json=payload)

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["recommended_mode"], "SWING")
        self.assertEqual(result["risk_stop_atr"], 1.0)
        self.assertEqual(result["risk_target_atr"], 1.5)
        self.assertEqual(result["execution_atr"], 0.5)

    def test_ml_zones_endpoint_returns_only_fresh_validated_h1_aligned_pois(self):
        ml_consensus._cache_ml_zone_result({
            "symbol": "TESTPAIR",
            "trend_direction": "BUY",
            "timeframes": {
                "h1": {
                    "execution_model_status": "validated",
                    "poi_direction": "BUY",
                    "poi_low": 99.0,
                    "poi_high": 100.0,
                    "poi_source": "validated_ml_swing_execution",
                    "execution_confidence": 0.8,
                },
                "m15": {
                    "execution_model_status": "unavailable",
                    "poi_direction": "BUY",
                    "poi_low": 98.0,
                    "poi_high": 99.0,
                },
                "m5": {
                    "execution_model_status": "validated",
                    "poi_direction": "SELL",
                    "poi_low": 101.0,
                    "poi_high": 102.0,
                },
            },
        })

        with patch.object(ml_consensus, "INGEST_API_KEY", ""):
            response = self.client.get("/api/ml/zones/testpair")

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["status"], "zones_available")
        self.assertTrue(result["has_zones"])
        self.assertTrue(result["is_fresh"])
        self.assertEqual(result["execution_model_statuses"]["H1"], "validated")
        self.assertEqual(result["execution_model_statuses"]["M15"], "unavailable")
        self.assertEqual(
            result["zones"],
            [{
                "timeframe": "H1",
                "mode": "SWING",
                "direction": "BUY",
                "zone_type": "DEMAND",
                "low": 99.0,
                "high": 100.0,
                "source": "validated_ml_swing_execution",
                "confidence": 0.8,
                "model_status": "validated",
            }],
        )

    def test_ml_zones_endpoint_labels_forced_unvalidated_zones_with_warning(self):
        ml_consensus._cache_ml_zone_result({
            "symbol": "XAUUSD",
            "trend_direction": "BUY",
            "timeframes": {
                "m15": {
                    "execution_model_status": "forced_unvalidated",
                    "forced_unvalidated_override": True,
                    "validation_status": "rejected",
                    "poi_direction": "BUY",
                    "poi_low": 2338.0,
                    "poi_high": 2340.0,
                    "poi_source": "forced_unvalidated_ml_swing_execution",
                    "execution_confidence": 0.75,
                },
                "m5": {
                    "execution_model_status": "forced_unvalidated",
                    "forced_unvalidated_override": True,
                    "validation_status": "rejected",
                    "poi_direction": "BUY",
                    "poi_low": 2340.0,
                    "poi_high": 2342.0,
                    "poi_source": "forced_unvalidated_ml_scalp_execution",
                    "execution_confidence": 0.8,
                },
            },
        })

        with patch.object(ml_consensus, "INGEST_API_KEY", ""):
            response = self.client.get("/api/ml/zones/XAUUSD")

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["status"], "zones_available")
        self.assertTrue(result["has_zones"])
        self.assertEqual(
            result["execution_model_statuses"]["M5"], "forced_unvalidated"
        )
        self.assertEqual(
            result["execution_model_statuses"]["M15"], "forced_unvalidated"
        )
        self.assertIn("WARNING", result["reason"])
        swing_zone = next(
            zone for zone in result["zones"] if zone["timeframe"] == "M15"
        )
        self.assertEqual(swing_zone["model_status"], "forced_unvalidated")
        self.assertEqual(swing_zone["validation_status"], "rejected")
        self.assertTrue(swing_zone["forced_unvalidated_override"])

    def test_ml_zones_endpoint_reports_when_symbol_has_no_prediction(self):
        with patch.object(ml_consensus, "INGEST_API_KEY", ""):
            response = self.client.get("/api/ml/zones/UNKNOWNPAIR")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "no_prediction")
        self.assertFalse(response.json()["has_zones"])

    def test_ml_zones_endpoint_does_not_report_expired_zones_as_current(self):
        ml_consensus._cache_ml_zone_result({
            "symbol": "STALEPAIR",
            "trend_direction": "SELL",
            "timeframes": {
                "m5": {
                    "execution_model_status": "validated",
                    "poi_direction": "SELL",
                    "poi_low": 101.0,
                    "poi_high": 102.0,
                    "execution_confidence": 0.75,
                },
            },
        })
        with ml_consensus._ml_zone_cache_lock:
            ml_consensus._ml_zone_cache["STALEPAIR"]["received_monotonic"] = (
                ml_consensus.time.monotonic()
                - ml_consensus.ML_ZONE_CACHE_TTL_SECONDS
                - 1
            )

        with patch.object(ml_consensus, "INGEST_API_KEY", ""):
            response = self.client.get("/api/ml/zones/stalepair")

        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["status"], "stale_prediction")
        self.assertFalse(result["is_fresh"])
        self.assertFalse(result["has_zones"])
        self.assertEqual(len(result["zones"]), 0)
        self.assertEqual(len(result["last_known_zones"]), 1)
