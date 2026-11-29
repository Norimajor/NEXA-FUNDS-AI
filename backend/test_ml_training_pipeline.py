import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from ml.dataset_builder import DatasetBuilder
from ml.predictor import ModelPredictor
from ml.walk_forward import WalkForwardValidator
from core.data_processor import MarketDataProcessor
from core.trading_engine import TradingEngine


class DummyMulticlassModel:
    classes_ = np.array(["reversal", "continuation", "breakout", "failed_breakout", "no_edge"], dtype=object)

    def predict_proba(self, X):
        return np.array([[0.55, 0.20, 0.10, 0.10, 0.05]], dtype=float)


class DummyDirectionalModel:
    classes_ = np.array([
        "reversal_buy", "reversal_sell", "continuation_buy", "continuation_sell",
        "breakout_buy", "breakout_sell", "failed_breakout_buy", "failed_breakout_sell", "no_edge",
    ])

    def predict_proba(self, X):
        return np.array([[0.55, 0.10, 0.10, 0.05, 0.05, 0.03, 0.02, 0.03, 0.07]], dtype=float)


class ConstantIntervalModel:
    def __init__(self, value):
        self.value = value

    def predict(self, X):
        return np.array([self.value])


class MultiClassModelPipelineTests(unittest.TestCase):
    def _make_candles(self, length=400):
        rows = []
        price = 100.0
        for i in range(length):
            open_ = price
            drift = 0.15 if i % 6 < 3 else -0.1
            close = open_ + drift
            high = max(open_, close) + 0.8
            low = min(open_, close) - 0.8
            rows.append({
                "timestamp": pd.Timestamp("2020-01-01") + pd.Timedelta(minutes=15 * i),
                "open": float(open_),
                "high": float(high),
                "low": float(low),
                "close": float(close),
                "volume": 1200.0,
            })
            price = close
        return pd.DataFrame(rows)

    def test_dataset_builder_emits_market_structure_probabilities(self):
        from core.feature_engine import FEATURE_NAMES

        builder = DatasetBuilder(horizon=6, stop_atr=1.0, target_atr=1.5)
        feature_values = {name: 0.0 for name in FEATURE_NAMES}
        with (
            patch.object(builder.structure, 'analyze_arrays', return_value={'structure': 'NEUTRAL'}),
            patch.object(builder.features, 'build_from_arrays', return_value=feature_values),
        ):
            dataset = builder.build(self._make_candles(420))
        self.assertGreater(len(dataset), 0)
        for key in [
            "label",
            "label_name",
            "market_trend",
            "market_trend_move_atr",
            "probability_reversal",
            "probability_continuation",
            "probability_breakout",
            "probability_failed_breakout",
            "probability_no_edge",
            "probability_long",
            "probability_short",
            "probability_flat",
            "grid_interval_buy_atr",
            "grid_interval_sell_atr",
            "swing_stop_buy_atr",
            "swing_target_buy_atr",
            "swing_stop_sell_atr",
            "swing_target_sell_atr",
            "pivot_high_distance_atr",
            "pivot_low_distance_atr",
            "double_top_similarity_atr",
            "double_bottom_similarity_atr",
            "sweep_high",
            "sweep_low",
        ]:
            self.assertIn(key, dataset.columns)

    def test_dataset_builder_samples_labels_at_requested_stride(self):
        from core.feature_engine import FEATURE_NAMES

        builder = DatasetBuilder(horizon=3)
        timestamps = pd.date_range('2024-01-01', periods=300, freq='15min')
        candles = pd.DataFrame({
            'timestamp': timestamps,
            'open': np.full(300, 100.0),
            'high': np.full(300, 101.0),
            'low': np.full(300, 99.0),
            'close': np.full(300, 100.0),
            'volume': np.full(300, 1200.0),
            'atr_14': np.ones(300),
            'swing_high': np.zeros(300, dtype=bool),
            'swing_low': np.zeros(300, dtype=bool),
        })
        feature_values = {name: 0.0 for name in FEATURE_NAMES}
        with (
            patch.object(builder.structure, 'analyze_arrays', return_value={'structure': 'NEUTRAL'}),
            patch.object(builder.features, 'build_from_arrays', return_value=feature_values),
        ):
            dataset = builder.build(candles, sample_stride=10)

        expected_timestamps = pd.to_datetime(timestamps[250:297:10], utc=True)
        self.assertEqual(dataset['timestamp'].tolist(), list(expected_timestamps))
        self.assertTrue(dataset['market_trend'].isna().all())

    def test_execution_reversal_only_targets_no_trade_outside_reversal_setups(self):
        from core.feature_engine import FEATURE_NAMES

        builder = DatasetBuilder(
            horizon=3,
            include_execution_targets=True,
            execution_reversal_only=True,
        )
        feature_values = {name: 0.0 for name in FEATURE_NAMES}
        setup_labels = iter([
            (0, "reversal_buy", "BUY"),
            (8, "no_edge", "NONE"),
            (2, "continuation_buy", "BUY"),
            (1, "reversal_sell", "SELL"),
        ])

        def capture_label_direction(_future, _mode, _cost, *, allowed_direction):
            return {
                "action": allowed_direction if allowed_direction != "NONE" else "NO_TRADE",
                "entry_offset_atr": 0.0,
                "zone_width_atr": 0.0,
                "stop_atr": 0.0,
                "target_atr": 0.0,
                "oracle_net_atr": 0.0,
            }

        with (
            patch.object(builder.structure, "analyze_arrays", return_value={"structure": "NEUTRAL"}),
            patch.object(builder.features, "build_from_arrays", return_value=feature_values),
            patch.object(builder, "_label_from_context", side_effect=lambda _context: next(setup_labels)),
            patch("ml.dataset_builder.label_execution_plan", side_effect=capture_label_direction) as label_plan,
        ):
            dataset = builder.build(self._make_candles(257))

        self.assertEqual(
            [call.kwargs["allowed_direction"] for call in label_plan.call_args_list],
            ["BUY", "BUY", "NONE", "NONE", "NONE", "NONE", "SELL", "SELL"],
        )
        self.assertEqual(dataset["scalp_action"].tolist(), [
            "BUY", "NO_TRADE", "NO_TRADE", "SELL",
        ])
        self.assertEqual(dataset["swing_action"].tolist(), [
            "BUY", "NO_TRADE", "NO_TRADE", "SELL",
        ])

    def test_execution_dataset_can_skip_unrequested_mode_without_changing_labels(self):
        from core.feature_engine import FEATURE_NAMES

        prepared = DatasetBuilder(
            horizon=3,
            include_execution_targets=True,
            execution_reversal_only=True,
        ).processor.prepare(self._make_candles(270))
        shared_patches = (
            patch(
                "ml.dataset_builder.MarketStructureAnalyzer.analyze_arrays",
                return_value={"structure": "NEUTRAL"},
            ),
            patch(
                "ml.dataset_builder.FeatureEngine.build_from_arrays",
                return_value={name: 0.0 for name in FEATURE_NAMES},
            ),
        )
        with shared_patches[0], shared_patches[1]:
            all_modes = DatasetBuilder(
                horizon=3,
                include_execution_targets=True,
                execution_reversal_only=True,
            ).build(prepared)
        with (
            patch(
                "ml.dataset_builder.MarketStructureAnalyzer.analyze_arrays",
                return_value={"structure": "NEUTRAL"},
            ),
            patch(
                "ml.dataset_builder.FeatureEngine.build_from_arrays",
                return_value={name: 0.0 for name in FEATURE_NAMES},
            ),
        ):
            scalp_only = DatasetBuilder(
                horizon=3,
                include_execution_targets=True,
                execution_reversal_only=True,
                execution_modes=("SCALP",),
            ).build(prepared)

        self.assertEqual(all_modes["scalp_action"].tolist(), scalp_only["scalp_action"].tolist())
        self.assertEqual(
            all_modes["scalp_entry_offset_atr"].tolist(),
            scalp_only["scalp_entry_offset_atr"].tolist(),
        )
        self.assertNotIn("swing_action", scalp_only.columns)

    def test_execution_plan_can_be_restricted_to_reversal_direction(self):
        from ml.execution_levels import label_execution_plan

        future = np.tile([0.0, 1.6, -0.6, 1.2], (12, 1))
        buy_plan = label_execution_plan(
            future, "SCALP", cost_atr=0.0, allowed_direction="BUY"
        )
        no_trade = label_execution_plan(
            future, "SCALP", cost_atr=0.0, allowed_direction="NONE"
        )

        self.assertEqual(buy_plan["action"], "BUY")
        self.assertEqual(no_trade["action"], "NO_TRADE")

    def test_vectorized_execution_simulation_matches_original_bar_loop(self):
        from ml.execution_levels import _simulate_plan

        rng = np.random.default_rng(20261129)
        for _ in range(100):
            future = np.empty((12, 4), dtype=float)
            future[:, 0] = rng.normal(0.0, 0.4, size=12)
            future[:, 3] = future[:, 0] + rng.normal(0.0, 0.4, size=12)
            spans = rng.uniform(0.05, 0.8, size=12)
            future[:, 1] = np.maximum(future[:, 0], future[:, 3]) + spans
            future[:, 2] = np.minimum(future[:, 0], future[:, 3]) - spans
            direction = "BUY" if rng.random() < 0.5 else "SELL"
            offset = float(rng.choice([-0.5, -0.25, 0.0, 0.25, 0.5]))
            width = float(rng.choice([0.08, 0.16]))
            stop = float(rng.choice([0.35, 0.5, 0.75]))
            target = float(rng.choice([0.75, 1.0, 1.5, 2.0]))
            cost = 0.05

            half_width = width / 2.0
            zone_low = offset - half_width
            zone_high = offset + half_width
            entry = zone_high if direction == "BUY" else zone_low
            stop_price = entry - stop if direction == "BUY" else entry + stop
            target_price = entry + target if direction == "BUY" else entry - target
            filled = False
            reference = (0.0, False)
            for _, high, low, close in future:
                if not filled:
                    if low <= zone_high and high >= zone_low:
                        filled = True
                    else:
                        continue
                stop_hit = low <= stop_price if direction == "BUY" else high >= stop_price
                target_hit = high >= target_price if direction == "BUY" else low <= target_price
                if stop_hit:
                    reference = (-stop - cost, True)
                    break
                if target_hit:
                    reference = (target - cost, True)
                    break
            if filled and not reference[1]:
                final_close = float(future[-1, 3])
                gross = final_close - entry if direction == "BUY" else entry - final_close
                reference = (gross - cost, True)

            optimized = _simulate_plan(
                future, direction, offset, width, stop, target, cost
            )
            self.assertEqual(optimized[1], reference[1])
            self.assertAlmostEqual(optimized[0], reference[0])

    def test_batched_execution_labels_match_per_plan_reference(self):
        from ml.execution_levels import (
            MODE_LIMITS,
            NO_TRADE,
            _simulate_plan,
            label_execution_plan,
        )

        rng = np.random.default_rng(20261130)
        for mode in ("SCALP", "SWING"):
            for allowed_direction in ("BUY", "SELL", None):
                future = np.empty((12, 4), dtype=float)
                future[:, 0] = rng.normal(0.0, 0.4, size=12)
                future[:, 3] = future[:, 0] + rng.normal(0.0, 0.4, size=12)
                spans = rng.uniform(0.05, 0.8, size=12)
                future[:, 1] = np.maximum(future[:, 0], future[:, 3]) + spans
                future[:, 2] = np.minimum(future[:, 0], future[:, 3]) - spans

                entry_offsets = (-0.5, -0.25, 0.0) if mode == "SCALP" else (-0.75, -0.375, 0.0)
                widths = (0.08, 0.16)
                stops = (0.35, 0.5, 0.75) if mode == "SCALP" else (0.5, 0.75, 1.0)
                targets = (0.75, 1.0, 1.25, 1.5, 2.0) if mode == "SCALP" else (1.0, 1.5, 2.0, 2.5, 3.0)
                directions = (allowed_direction,) if allowed_direction else ("BUY", "SELL")
                candidates = []
                filled_count = positive_count = negative_count = cost_count = 0
                for direction in directions:
                    offsets = entry_offsets if direction == "BUY" else tuple(-value for value in entry_offsets)
                    for offset in offsets:
                        for width in widths:
                            for stop in stops:
                                if stop > MODE_LIMITS[mode]["max_stop_atr"]:
                                    continue
                                for target in targets:
                                    if target < stop * MODE_LIMITS[mode]["min_reward_risk"]:
                                        continue
                                    net, filled = _simulate_plan(
                                        future, direction, offset, width, stop, target, 0.05
                                    )
                                    if not filled:
                                        continue
                                    filled_count += 1
                                    if net <= 0:
                                        if net + 0.05 > 0:
                                            cost_count += 1
                                        else:
                                            negative_count += 1
                                        continue
                                    positive_count += 1
                                    candidates.append(
                                        (net, direction, offset, width, stop, target)
                                    )

                actual = label_execution_plan(
                    future, mode, 0.05, allowed_direction=allowed_direction
                )
                self.assertEqual(actual["filled_plan_count"], filled_count)
                self.assertEqual(actual["positive_plan_count"], positive_count)
                self.assertEqual(actual["negative_plan_count"], negative_count)
                self.assertEqual(actual["cost_rejected_plan_count"], cost_count)
                if candidates:
                    best = max(candidates, key=lambda candidate: candidate[0])
                    self.assertEqual(actual["action"], best[1])
                    self.assertEqual(actual["entry_offset_atr"], best[2])
                    self.assertEqual(actual["zone_width_atr"], best[3])
                    self.assertEqual(actual["stop_atr"], best[4])
                    self.assertEqual(actual["target_atr"], best[5])
                    self.assertAlmostEqual(actual["oracle_net_atr"], best[0])
                    self.assertEqual(actual["outcome"], "positive_after_cost")
                else:
                    self.assertEqual(actual["action"], NO_TRADE)

    def test_execution_outcome_diagnostics_distinguish_cost_and_missing_fill(self):
        from ml.execution_levels import label_execution_plan

        future = np.tile([0.0, 0.2, -0.5, 0.0], (12, 1))
        cost_rejected = label_execution_plan(
            future, "SCALP", cost_atr=0.5, allowed_direction="BUY"
        )
        negative = future.copy()
        negative[:, 3] = -1.0
        negative_result = label_execution_plan(
            negative, "SCALP", cost_atr=0.0, allowed_direction="BUY"
        )
        no_fill = label_execution_plan(
            np.tile([10.0, 10.1, 9.9, 10.0], (12, 1)),
            "SCALP",
            cost_atr=0.05,
            allowed_direction="BUY",
        )

        self.assertEqual(cost_rejected["outcome"], "cost_rejected")
        self.assertGreater(cost_rejected["cost_rejected_plan_count"], 0)
        self.assertEqual(negative_result["outcome"], "negative_after_cost")
        self.assertGreater(negative_result["negative_plan_count"], 0)
        self.assertEqual(no_fill["outcome"], "no_future_fill")
        self.assertEqual(no_fill["filled_plan_count"], 0)

    def test_optimized_future_labels_match_original_candle_loops(self):
        rng = np.random.default_rng(42)
        builder = DatasetBuilder(horizon=12)

        def reference_adverse(future, entry, atr, direction):
            target_distance = builder.grid_target_distance or builder.target_atr * atr
            target = entry + target_distance if direction == "BUY" else entry - target_distance
            adverse_distance = 0.0
            for candle in future.itertuples():
                if direction == "BUY":
                    adverse_distance = max(adverse_distance, entry - float(candle.low))
                    target_reached = float(candle.high) >= target
                else:
                    adverse_distance = max(adverse_distance, float(candle.high) - entry)
                    target_reached = float(candle.low) <= target
                if target_reached:
                    break
            return float(np.clip(adverse_distance / atr, 0.1, 5.0))

        def reference_barrier(highs, lows, entry, atr, direction, stop_atr, target_atr):
            target = entry + target_atr * atr if direction == "BUY" else entry - target_atr * atr
            stop = entry - stop_atr * atr if direction == "BUY" else entry + stop_atr * atr
            for high, low in zip(highs, lows):
                target_hit = high >= target if direction == "BUY" else low <= target
                stop_hit = low <= stop if direction == "BUY" else high >= stop
                if target_hit and stop_hit:
                    return "ambiguous"
                if target_hit:
                    return "target"
                if stop_hit:
                    return "stop"
            return "none"

        for _ in range(40):
            lows = rng.normal(100.0, 0.8, size=12)
            highs = lows + rng.uniform(0.05, 1.2, size=12)
            closes = rng.uniform(lows, highs)
            future = pd.DataFrame({"high": highs, "low": lows, "close": closes})
            entry = 100.0
            atr = 0.8
            for direction in ("BUY", "SELL"):
                self.assertEqual(
                    builder._adverse_excursion_atr(future, entry, atr, direction),
                    reference_adverse(future, entry, atr, direction),
                )
                self.assertEqual(
                    builder._first_barrier_arrays(
                        highs, lows, entry, atr, direction, 1.0, 1.5
                    ),
                    reference_barrier(
                        highs, lows, entry, atr, direction, 1.0, 1.5
                    ),
                )

    def test_execution_dataset_labels_match_reference_pandas_pipeline(self):
        from core.trend_engine import training_trend_bias
        from ml.execution_levels import label_execution_plan

        builder = DatasetBuilder(
            horizon=6,
            include_execution_targets=True,
            execution_cost_atr=0.05,
            execution_reversal_only=True,
        )
        prepared = builder.processor.prepare(self._make_candles(330))
        optimized = builder.build(prepared)

        def reference_barrier(future, entry, atr, direction):
            target = (
                entry + builder.target_atr * atr
                if direction == "BUY"
                else entry - builder.target_atr * atr
            )
            stop = (
                entry - builder.stop_atr * atr
                if direction == "BUY"
                else entry + builder.stop_atr * atr
            )
            for candle in future.itertuples():
                target_hit = (
                    candle.high >= target
                    if direction == "BUY"
                    else candle.low <= target
                )
                stop_hit = (
                    candle.low <= stop
                    if direction == "BUY"
                    else candle.high >= stop
                )
                if target_hit and stop_hit:
                    return "ambiguous"
                if target_hit:
                    return "target"
                if stop_hit:
                    return "stop"
            return "none"

        def reference_adverse(future, entry, atr, direction):
            target = entry + builder.target_atr * atr if direction == "BUY" else entry - builder.target_atr * atr
            adverse = 0.0
            for candle in future.itertuples():
                if direction == "BUY":
                    adverse = max(adverse, entry - candle.low)
                    reached = candle.high >= target
                else:
                    adverse = max(adverse, candle.high - entry)
                    reached = candle.low <= target
                if reached:
                    break
            return float(np.clip(adverse / atr, 0.1, 5.0))

        for row_offset, index in enumerate(range(250, len(prepared) - builder.horizon)):
            hist = prepared.iloc[: index + 1]
            future = prepared.iloc[index + 1 : index + 1 + builder.horizon]
            atr = float(hist.iloc[-1]["atr_14"])
            entry = float(hist.iloc[-1]["close"])
            ref_high = hist["high"].iloc[-builder.horizon :].max()
            ref_low = hist["low"].iloc[-builder.horizon :].min()
            trend_bias, _ = training_trend_bias(hist["close"], atr)
            high_max = float(future["high"].max())
            low_min = float(future["low"].min())
            future_return = float((future["close"].iloc[-1] - entry) / max(atr, 1e-8))
            buy_barrier = reference_barrier(future, entry, atr, "BUY")
            sell_barrier = reference_barrier(future, entry, atr, "SELL")
            context = {
                "buy_barrier": buy_barrier,
                "sell_barrier": sell_barrier,
                "reversal_up": bool(trend_bias < 0 and buy_barrier == "target"),
                "reversal_down": bool(trend_bias > 0 and sell_barrier == "target"),
                "continuation_up": bool(trend_bias > 0 and buy_barrier == "target"),
                "continuation_down": bool(trend_bias < 0 and sell_barrier == "target"),
                "breakout_up": bool(
                    high_max >= ref_high + builder.stop_atr * atr
                    and future_return > builder.stop_atr
                ),
                "breakout_down": bool(
                    low_min <= ref_low - builder.stop_atr * atr
                    and future_return < -builder.stop_atr
                ),
                "failed_up": bool(
                    high_max >= ref_high + builder.stop_atr * atr
                    and future["close"].iloc[-1]
                    < ref_high + 0.25 * max(atr, 1e-8)
                ),
                "failed_down": bool(
                    low_min <= ref_low - builder.stop_atr * atr
                    and future["close"].iloc[-1]
                    > ref_low - 0.25 * max(atr, 1e-8)
                ),
            }
            label, label_name, direction = builder._label_from_context(context)
            actual = optimized.iloc[row_offset]
            self.assertEqual(int(actual["label"]), label)
            self.assertEqual(actual["label_name"], label_name)
            self.assertEqual(actual["direction"], direction)
            allowed_direction = (
                direction if label_name.startswith("reversal_") else "NONE"
            )
            future_atr = (
                future[["open", "high", "low", "close"]].to_numpy(dtype=float)
                - entry
            ) / max(atr, 1e-8)
            for mode in ("SCALP", "SWING"):
                plan = label_execution_plan(
                    future_atr,
                    mode,
                    builder.execution_cost_atr,
                    allowed_direction=allowed_direction,
                )
                for key, expected in plan.items():
                    actual_value = actual[f"{mode.lower()}_{key}"]
                    if isinstance(expected, (float, int)):
                        self.assertAlmostEqual(float(actual_value), float(expected))
                    else:
                        self.assertEqual(actual_value, expected)
            for direction_name in ("BUY", "SELL"):
                self.assertEqual(
                    reference_adverse(future, entry, atr, direction_name),
                    builder._adverse_excursion_atr(
                        future, entry, atr, direction_name
                    ),
                )

    def test_grid_interval_labels_measure_adverse_move_until_target(self):
        builder = DatasetBuilder(horizon=2, target_atr=1.5, grid_target_distance=1.5)
        future = pd.DataFrame({
            "high": [101.0, 102.0],
            "low": [99.5, 98.0],
            "close": [100.5, 100.0],
        })

        buy_interval = builder._adverse_excursion_atr(future, 100.0, 1.0, "BUY")
        sell_interval = builder._adverse_excursion_atr(future, 100.0, 1.0, "SELL")

        self.assertEqual(buy_interval, 2.0)
        self.assertEqual(sell_interval, 2.0)

    def test_dataset_builder_bounded_history_preserves_sample_features(self):
        from core.feature_engine import FEATURE_NAMES

        builder = DatasetBuilder(horizon=6)
        candles = self._make_candles(257)
        prepared = builder._ensure_features(candles.copy())
        actual = builder.build(prepared)

        hist = prepared.iloc[:251].copy()
        structure = builder.structure.analyze(hist)
        expected_features = builder.features.build(hist, structure)
        expected_context = builder._future_context(
            hist,
            prepared.iloc[251:257],
            float(hist.iloc[-1]['atr_14']),
            float(hist.iloc[-1].close),
        )
        expected_label = builder._label_from_context(expected_context)

        self.assertEqual(len(actual), 1)
        self.assertEqual(actual.iloc[0]['label'], expected_label[0])
        self.assertEqual(actual.iloc[0]['label_name'], expected_label[1])
        np.testing.assert_allclose(
            actual.iloc[0][FEATURE_NAMES].to_numpy(dtype=float),
            [expected_features.get(name, 0.0) for name in FEATURE_NAMES],
        )

    def test_fractal_pivot_is_available_only_after_confirmation(self):
        from core.data_processor import MarketDataProcessor
        from core.market_structure import MarketStructureAnalyzer

        candles = self._make_candles(300)
        candles.loc[:, "open"] = 10.0
        candles.loc[:, "close"] = 10.0
        candles.loc[:, "high"] = 11.0
        candles.loc[:, "low"] = 9.0
        candles.loc[28:29, "high"] = 12.0
        candles.loc[30, "high"] = 15.0
        candles.loc[31:32, "high"] = 12.0
        candles.loc[48:49, "low"] = 8.0
        candles.loc[50, "low"] = 5.0
        candles.loc[51:52, "low"] = 8.0

        prepared = MarketDataProcessor().prepare(candles)

        self.assertFalse(bool(prepared.loc[30, "swing_high"]))
        self.assertTrue(bool(prepared.loc[32, "swing_high"]))
        self.assertEqual(prepared.loc[32, "swing_high_price"], 15.0)
        self.assertFalse(bool(prepared.loc[50, "swing_low"]))
        self.assertTrue(bool(prepared.loc[52, "swing_low"]))
        self.assertEqual(prepared.loc[52, "swing_low_price"], 5.0)
        structure = MarketStructureAnalyzer(lookback=300).analyze(prepared)
        self.assertEqual(structure["last_swing_high"], 15.0)
        self.assertEqual(structure["last_swing_low"], 5.0)

    def test_reversal_barrier_labels_require_target_before_stop(self):
        builder = DatasetBuilder(horizon=3, stop_atr=1.0, target_atr=1.5)
        target_first = pd.DataFrame({"high": [101.0, 101.6], "low": [99.5, 99.2]})
        stop_first = pd.DataFrame({"high": [100.5, 100.7], "low": [98.9, 99.5]})
        ambiguous = pd.DataFrame({"high": [101.6], "low": [98.9]})

        self.assertEqual(builder._first_barrier(target_first, 100.0, 1.0, "BUY", 1.0, 1.5), "target")
        self.assertEqual(builder._first_barrier(stop_first, 100.0, 1.0, "BUY", 1.0, 1.5), "stop")
        self.assertEqual(builder._first_barrier(ambiguous, 100.0, 1.0, "BUY", 1.0, 1.5), "ambiguous")
        label = builder._label_from_context({
            "buy_barrier": "ambiguous",
            "sell_barrier": "target",
            "reversal_up": True,
            "reversal_down": False,
            "continuation_up": False,
            "continuation_down": False,
            "breakout_up": False,
            "breakout_down": False,
            "failed_up": False,
            "failed_down": False,
        })
        self.assertEqual(label, (8, "no_edge", "NONE"))

    def test_feature_engine_encodes_repeated_swing_similarity_and_rejection(self):
        from core.feature_engine import FEATURE_NAMES, FeatureEngine

        frame = pd.DataFrame({
            "open": [100.0, 100.0, 100.0, 100.0, 100.0],
            "high": [101.0, 101.0, 102.0, 102.0, 103.0],
            "low": [99.0, 98.0, 99.0, 98.0, 96.0],
            "close": [100.0, 100.0, 101.0, 100.0, 102.0],
            "ema_20": [100.0] * 5,
            "ema_50": [100.0] * 5,
            "ema_200": [100.0] * 5,
            "rsi_14": [50.0] * 5,
            "macd_hist": [0.0] * 5,
            "atr_14": [1.0] * 5,
            "volume_ratio": [1.0] * 5,
            "return_5": [0.0] * 5,
            "return_20": [0.0] * 5,
            "body_ratio": [0.5] * 5,
            "upper_wick": [0.0, 0.0, 0.0, 0.0, 1.0],
            "lower_wick": [0.0, 0.0, 0.0, 0.0, 4.0],
            "swing_high": [False, False, True, True, False],
            "swing_high_price": [np.nan, np.nan, 105.0, 104.9, np.nan],
            "swing_low": [False, True, False, False, True],
            "swing_low_price": [np.nan, 98.0, np.nan, np.nan, 98.2],
        })

        features = FeatureEngine().build(frame, {"structure": "NEUTRAL"})

        self.assertEqual(set(FEATURE_NAMES) - set(features), set())
        self.assertAlmostEqual(features["double_top_similarity_atr"], 0.1)
        self.assertGreater(features["equal_high_cluster"], 0.0)
        self.assertEqual(features["sweep_low"], 1.0)
        self.assertEqual(features["bullish_rejection"], 1.0)

    def test_training_feature_set_includes_pivot_patterns(self):
        from core.feature_engine import FEATURE_NAMES, TRAINING_FEATURE_NAMES

        self.assertIn("double_top_similarity_atr", TRAINING_FEATURE_NAMES)
        self.assertIn("double_bottom_similarity_atr", TRAINING_FEATURE_NAMES)
        self.assertIn("sweep_high", TRAINING_FEATURE_NAMES)
        self.assertIn("sweep_low", TRAINING_FEATURE_NAMES)
        self.assertNotIn("channel_score", TRAINING_FEATURE_NAMES)
        self.assertNotIn("demand_distance_atr", TRAINING_FEATURE_NAMES)
        self.assertEqual(FEATURE_NAMES, TRAINING_FEATURE_NAMES)

    def test_predictor_aggregates_multiclass_model_output(self):
        predictor = ModelPredictor.__new__(ModelPredictor)
        predictor.threshold = 0.5
        predictor.bundle = {
            "model": DummyMulticlassModel(),
            "feature_names": ["open", "close", "volume"],
            "class_names": ["reversal", "continuation", "breakout", "failed_breakout", "no_edge"],
            "version": "v_test",
        }
        result = predictor.predict(np.array([[100.0, 100.2, 1200.0]], dtype=float), ["open", "close", "volume"])
        self.assertIn("probability_reversal", result)
        self.assertIn("probability_continuation", result)
        self.assertIn("probability_breakout", result)
        self.assertIn("probability_failed_breakout", result)
        self.assertIn("probability_no_edge", result)
        self.assertIn("probability_long", result)
        self.assertIn("probability_short", result)
        self.assertIn("probability_flat", result)
        self.assertEqual(result["direction"], "NONE")
        self.assertEqual(result["signal"], "WAIT")

    def test_predictor_returns_setup_type_and_direction(self):
        class_names = list(DummyDirectionalModel.classes_)
        predictor = ModelPredictor.__new__(ModelPredictor)
        predictor.threshold = 0.5
        predictor.bundle = {
            "model": DummyDirectionalModel(),
            "class_names": class_names,
            "version": "directional_test",
        }

        result = predictor.predict(np.array([[1.0, 2.0]], dtype=float))

        self.assertEqual(result["setup_type"], "reversal")
        self.assertEqual(result["direction"], "BUY")
        self.assertEqual(result["signal"], "BUY")
        self.assertEqual(result["model_class"], "reversal_buy")
        self.assertEqual(result["runner_up_class"], "reversal_sell")
        self.assertAlmostEqual(result["runner_up_probability"], 0.10)
        self.assertEqual(result["setup_probability"], 0.55)
        self.assertAlmostEqual(result["probability_reversal"], 0.65)
        self.assertAlmostEqual(result["buy_probability"], 0.72)
        self.assertAlmostEqual(result["sell_probability"], 0.21)

    def test_market_trend_remains_detectable_when_setup_model_says_no_edge(self):
        candles = []
        for index in range(320):
            close = 200.0 - index * 0.25 + np.sin(index / 4) * 0.3
            open_ = close + 0.08
            candles.append({
                "timestamp": pd.Timestamp("2025-01-01") + pd.Timedelta(hours=index),
                "open": open_,
                "high": max(open_, close) + 0.35,
                "low": min(open_, close) - 0.35,
                "close": close,
                "volume": 1000.0,
            })

        class NoEdgePredictor:
            def predict_trend(self, features):
                return {
                    "direction": "SELL",
                    "confidence": 0.91,
                    "reason": "ML_TREND_SELL",
                    "model_version": "trend_test",
                }

            def predict(self, X, features):
                return {
                    "setup_type": "no_edge",
                    "direction": "NONE",
                    "signal": "WAIT",
                    "setup_probability": 0.3,
                    "probability_no_edge": 0.7,
                    "threshold": 0.62,
                }

        result = TradingEngine(NoEdgePredictor()).analyze(
            MarketDataProcessor().prepare(candles),
            use_structure_filters=False,
        )

        self.assertEqual(result["signal"], "WAIT")
        self.assertEqual(result["direction"], "NONE")
        self.assertEqual(result["trend_direction"], "SELL")
        self.assertEqual(result["trend_strength"], 0.91)
        self.assertEqual(result["trend_model_version"], "trend_test")
        self.assertEqual(result["channels"], [])
        self.assertEqual(result["supply_demand_zones"], [])
        self.assertNotIn("channel_score", result["features"])
        self.assertNotIn("demand_distance_atr", result["features"])

    def test_market_trend_training_label_uses_trailing_price_path(self):
        from core.trend_engine import training_market_trend

        downtrend = np.linspace(200.0, 150.0, 500)
        uptrend = np.linspace(150.0, 200.0, 500)
        ranging = 175.0 + np.sin(np.arange(500) / 3.0) * 0.2

        self.assertEqual(training_market_trend(downtrend, 1.0)[0], "SELL")
        self.assertEqual(training_market_trend(uptrend, 1.0)[0], "BUY")
        self.assertEqual(training_market_trend(ranging, 1.0)[0], "RANGE")
        self.assertEqual(training_market_trend(downtrend[-499:], 1.0)[0], "RANGE")
        self.assertEqual(training_market_trend(downtrend[-20:], 1.0)[0], "RANGE")

    def test_predictor_returns_a_learned_trend_class_without_none(self):
        class TrendModel:
            classes_ = np.array(["BUY", "RANGE", "SELL"])

            def predict_proba(self, X):
                return np.array([[0.10, 0.15, 0.75]])

        predictor = ModelPredictor.__new__(ModelPredictor)
        predictor.trend_bundle = {
            "trend_model": TrendModel(),
            "trend_class_names": list(TrendModel.classes_),
            "feature_names": ["return_20"],
            "trend_lookback": 500,
            "version": "trend_test",
        }
        result = predictor.predict_trend({"return_20": -0.02})

        self.assertEqual(result["direction"], "SELL")
        self.assertEqual(result["confidence"], 0.75)
        self.assertEqual(result["model_version"], "trend_test")

    def test_trend_predictor_rejects_artifact_trained_with_old_lookback(self):
        predictor = ModelPredictor.__new__(ModelPredictor)
        predictor.trend_bundle = {
            "trend_model": object(),
            "trend_lookback": 50,
            "version": "old_trend",
        }

        result = predictor.predict_trend({"return_20": -0.02})

        self.assertEqual(result["direction"], "RANGE")
        self.assertEqual(result["confidence"], 0.0)
        self.assertIn("TREND_MODEL_LOOKBACK_MISMATCH", result["reason"])

    def test_trend_predictor_uses_range_when_model_bundle_is_unavailable(self):
        predictor = ModelPredictor.__new__(ModelPredictor)
        predictor.trend_bundle = None

        result = predictor.predict_trend({"return_20": 0.0})

        self.assertEqual(result["direction"], "RANGE")
        self.assertNotEqual(result["direction"], "NONE")

    def test_trend_model_trainer_saves_separate_classifier_and_holdout_metrics(self):
        from tempfile import TemporaryDirectory
        from ml.model_trainer import ModelTrainer

        rng = np.random.default_rng(42)
        X = rng.normal(size=(600, 4))
        y = np.where(X[:, 0] > 0.7, "BUY", np.where(X[:, 0] < -0.7, "SELL", "RANGE"))
        with TemporaryDirectory() as model_dir:
            result = ModelTrainer(model_dir=model_dir).train_trend(
                X, y, ["f1", "f2", "f3", "f4"], "trend_test"
            )
            bundle = joblib.load(result["path"])

        self.assertIn("trend_model", bundle)
        self.assertEqual(set(bundle["trend_class_names"]), {"BUY", "SELL", "RANGE"})
        self.assertEqual(bundle["trend_lookback"], 500)
        self.assertEqual(result["metrics"]["trend_lookback"], 500)
        self.assertGreater(result["metrics"]["balanced_accuracy"], 0.5)
        self.assertEqual(result["metrics"]["chronological_test_samples"], 120)
        self.assertEqual(result["metrics"]["trend_class_weight"], "balanced")
        self.assertEqual(bundle["trend_model"].get_params()["class_weight"], "balanced")

    def test_trend_model_trainer_supports_natural_class_frequencies(self):
        from tempfile import TemporaryDirectory
        from ml.model_trainer import ModelTrainer

        rng = np.random.default_rng(7)
        X = rng.normal(size=(600, 4))
        y = np.where(X[:, 0] > 0.7, "BUY", np.where(X[:, 0] < -0.7, "SELL", "RANGE"))
        with TemporaryDirectory() as model_dir:
            result = ModelTrainer(model_dir=model_dir).train_trend(
                X, y, ["f1", "f2", "f3", "f4"], "trend_unweighted_test",
                class_weight=None,
            )
            bundle = joblib.load(result["path"])

        self.assertEqual(result["metrics"]["trend_class_weight"], "none")
        self.assertIsNone(bundle["trend_model"].get_params()["class_weight"])

    def test_trend_model_trainer_scales_range_weight_without_removing_range_class(self):
        from tempfile import TemporaryDirectory
        from ml.model_trainer import ModelTrainer

        rng = np.random.default_rng(11)
        X = rng.normal(size=(600, 4))
        y = np.where(X[:, 0] > 0.7, "BUY", np.where(X[:, 0] < -0.7, "SELL", "RANGE"))
        with TemporaryDirectory() as model_dir:
            result = ModelTrainer(model_dir=model_dir).train_trend(
                X, y, ["f1", "f2", "f3", "f4"], "trend_scaled_range_test",
                range_weight_scale=0.25,
            )
            bundle = joblib.load(result["path"])

        weights = bundle["trend_model"].get_params()["class_weight"]
        self.assertIn("RANGE", bundle["trend_class_names"])
        self.assertIsNone(weights)
        self.assertAlmostEqual(
            bundle["trend_class_weights"]["RANGE"]
            / (len(y) / (3 * np.sum(y == "RANGE"))),
            0.25,
        )
        self.assertEqual(result["metrics"]["trend_range_weight_scale"], 0.25)

    def test_trend_model_trainer_purges_context_within_each_group(self):
        from tempfile import TemporaryDirectory
        from ml.model_trainer import ModelTrainer

        rng = np.random.default_rng(42)
        X = rng.normal(size=(1200, 4))
        y = np.where(X[:, 0] > 0.7, "BUY", np.where(X[:, 0] < -0.7, "SELL", "RANGE"))
        groups = np.repeat(["EURUSD_H1", "XAUUSD_H1"], 600)
        with TemporaryDirectory() as model_dir:
            result = ModelTrainer(model_dir=model_dir).train_trend(
                X, y, ["f1", "f2", "f3", "f4"], "grouped_trend_test", groups=groups
            )

        metrics = result["metrics"]
        self.assertEqual(metrics["purged_samples"], 10)
        self.assertEqual(metrics["training_samples"], 950)
        self.assertEqual(metrics["chronological_test_samples"], 240)
        self.assertEqual(set(metrics["holdout_by_group"]), {"EURUSD_H1", "XAUUSD_H1"})
        self.assertTrue(all(
            item["samples"] == 120
            for item in metrics["holdout_by_group"].values()
        ))

    def test_predictor_maps_expanded_features_to_legacy_model_schema(self):
        class ShapeCheckingModel:
            classes_ = np.array(["no_edge", "reversal_buy"])

            def predict_proba(self, X):
                if X.shape != (1, 2):
                    raise AssertionError(f"Unexpected model input shape: {X.shape}")
                np.testing.assert_allclose(X, [[2.0, 1.0]])
                return np.array([[0.2, 0.8]])

        predictor = ModelPredictor.__new__(ModelPredictor)
        predictor.threshold = 0.5
        predictor.bundle = {
            "model": ShapeCheckingModel(),
            "feature_names": ["legacy_second", "legacy_first"],
            "class_names": ["no_edge", "reversal_buy"],
            "version": "legacy_schema_test",
        }

        result = predictor.predict(
            np.array([[99.0, 98.0, 97.0]]),
            {"legacy_first": 1.0, "legacy_second": 2.0, "new_swing_feature": 3.0},
        )

        self.assertEqual(result["direction"], "BUY")

    def test_missing_execution_model_returns_not_configured_diagnostic(self):
        predictor = ModelPredictor(
            "models/__does_not_exist__.joblib",
            threshold=0.62,
        )
        predictor.execution_paths = {}
        predictor.execution_bundles = {}
        predictor.execution_load_status = {
            "SCALP": {
                "status": "EXECUTION_MODEL_NOT_CONFIGURED",
                "path": None,
            }
        }
        result = predictor.predict_execution_plan(
            {"feature": 1.0}, "SCALP", reference_price=100.0, atr=1.0
        )
        self.assertFalse(result["tradable"])
        self.assertEqual(result["reason"], "EXECUTION_MODEL_NOT_CONFIGURED")

    def test_predictor_marks_execution_zone_as_validated_ml_poi(self):
        from ml.execution_levels import EXECUTION_LEVEL_SCHEMA

        class ExecutionActionModel:
            classes_ = np.array(["NO_TRADE", "BUY", "SELL"])

            def predict_proba(self, X):
                return np.array([[0.1, 0.8, 0.1]], dtype=float)

        predictor = ModelPredictor.__new__(ModelPredictor)
        predictor.execution_bundles = {
            "SCALP": {
                "schema_version": EXECUTION_LEVEL_SCHEMA,
                "mode": "SCALP",
                "validation_status": "passed",
                "feature_names": ["feature"],
                "classifier": ExecutionActionModel(),
                "classes": ["NO_TRADE", "BUY", "SELL"],
                "minimum_confidence": 0.65,
                "version": "validated_scalp_test",
                "side_models": {
                    "BUY": {
                        "entry_offset_atr": ConstantIntervalModel(-0.25),
                        "zone_width_atr": ConstantIntervalModel(0.2),
                        "stop_atr": ConstantIntervalModel(0.35),
                        "target_atr": ConstantIntervalModel(0.75),
                    },
                },
            },
        }

        result = predictor.predict_execution_plan(
            {"feature": 1.0}, "SCALP", reference_price=100.0, atr=1.0
        )

        self.assertTrue(result["tradable"])
        self.assertEqual(result["entry_zone_source"], "validated_ml_scalp_execution")
        self.assertAlmostEqual(result["entry_zone_low"], 99.65)
        self.assertAlmostEqual(result["entry_zone_high"], 99.85)

    def test_rejected_execution_candidate_requires_explicit_forced_override(self):
        from ml.execution_levels import EXECUTION_LEVEL_SCHEMA

        class ExecutionActionModel:
            classes_ = np.array(["NO_TRADE", "BUY", "SELL"])

            def predict_proba(self, X):
                return np.array([[0.1, 0.8, 0.1]], dtype=float)

        bundle = {
            "schema_version": EXECUTION_LEVEL_SCHEMA,
            "mode": "SCALP",
            "validation_status": "rejected",
            "deployment_override": {"forced_unvalidated": True},
            "feature_names": ["feature"],
            "classifier": ExecutionActionModel(),
            "classes": ["NO_TRADE", "BUY", "SELL"],
            "minimum_confidence": 0.65,
            "version": "rejected_scalp_override_test",
            "metrics": {"validation_rejections": ["negative holdout return"]},
            "side_models": {
                "BUY": {
                    "entry_offset_atr": ConstantIntervalModel(-0.25),
                    "zone_width_atr": ConstantIntervalModel(0.08),
                    "stop_atr": ConstantIntervalModel(0.35),
                    "target_atr": ConstantIntervalModel(2.0),
                },
            },
        }

        with TemporaryDirectory() as temp_dir:
            artifact = Path(temp_dir) / "rejected.joblib"
            artifact.write_bytes(b"test artifact")

            blocked = ModelPredictor.__new__(ModelPredictor)
            blocked.path = Path(temp_dir) / "missing.joblib"
            blocked.interval_path = None
            blocked.trend_path = None
            blocked.execution_paths = {"SCALP": artifact}
            blocked.allow_unvalidated_execution_models = False
            blocked.execution_bundles = {}
            blocked.execution_load_status = {}
            with patch("ml.predictor.joblib.load", return_value=bundle):
                blocked._load()
            rejected_result = blocked.predict_execution_plan(
                {"feature": 1.0}, "SCALP", reference_price=100.0, atr=1.0
            )
            self.assertFalse(rejected_result["tradable"])
            self.assertEqual(
                rejected_result["reason"], "EXECUTION_MODEL_VALIDATION_FAILED"
            )

            forced = ModelPredictor.__new__(ModelPredictor)
            forced.path = Path(temp_dir) / "missing.joblib"
            forced.interval_path = None
            forced.trend_path = None
            forced.execution_paths = {"SCALP": artifact}
            forced.allow_unvalidated_execution_models = True
            forced.execution_bundles = {}
            forced.execution_load_status = {}
            with patch("ml.predictor.joblib.load", return_value=bundle):
                forced._load()
            result = forced.predict_execution_plan(
                {"feature": 1.0}, "SCALP", reference_price=100.0, atr=1.0
            )

        self.assertTrue(result["tradable"])
        self.assertEqual(result["reason"], "FORCED_UNVALIDATED_ML_PLAN")
        self.assertEqual(result["validation_status"], "rejected")
        self.assertTrue(result["forced_unvalidated_override"])
        self.assertEqual(
            result["entry_zone_source"],
            "forced_unvalidated_ml_scalp_execution",
        )
        self.assertEqual(
            forced.execution_load_status["SCALP"]["status"],
            "FORCED_UNVALIDATED",
        )

    def test_rejected_swing_candidate_loads_only_with_explicit_override(self):
        from ml.execution_levels import EXECUTION_LEVEL_SCHEMA

        class ExecutionActionModel:
            classes_ = np.array(["NO_TRADE", "BUY", "SELL"])

            def predict_proba(self, X):
                return np.array([[0.1, 0.8, 0.1]], dtype=float)

        bundle = {
            "schema_version": EXECUTION_LEVEL_SCHEMA,
            "mode": "SWING",
            "validation_status": "rejected",
            "deployment_override": {"forced_unvalidated": True},
            "feature_names": ["feature"],
            "classifier": ExecutionActionModel(),
            "classes": ["NO_TRADE", "BUY", "SELL"],
            "minimum_confidence": 0.65,
            "version": "rejected_swing_override_test",
            "metrics": {"validation_rejections": ["negative holdout return"]},
            "side_models": {
                "BUY": {
                    "entry_offset_atr": ConstantIntervalModel(-0.25),
                    "zone_width_atr": ConstantIntervalModel(0.08),
                    "stop_atr": ConstantIntervalModel(0.35),
                    "target_atr": ConstantIntervalModel(2.0),
                },
            },
        }

        with TemporaryDirectory() as temp_dir:
            artifact = Path(temp_dir) / "rejected_swing.joblib"
            artifact.write_bytes(b"test artifact")
            predictor = ModelPredictor.__new__(ModelPredictor)
            predictor.path = Path(temp_dir) / "missing.joblib"
            predictor.interval_path = None
            predictor.trend_path = None
            predictor.execution_paths = {"SWING": artifact}
            predictor.allow_unvalidated_execution_models = True
            predictor.execution_bundles = {}
            predictor.execution_load_status = {}
            with patch("ml.predictor.joblib.load", return_value=bundle):
                predictor._load()
            result = predictor.predict_execution_plan(
                {"feature": 1.0}, "SWING", reference_price=100.0, atr=1.0
            )

        self.assertTrue(result["tradable"])
        self.assertEqual(result["mode"], "SWING")
        self.assertEqual(result["reason"], "FORCED_UNVALIDATED_ML_PLAN")
        self.assertEqual(result["validation_status"], "rejected")
        self.assertTrue(result["forced_unvalidated_override"])
        self.assertEqual(
            result["entry_zone_source"],
            "forced_unvalidated_ml_swing_execution",
        )
        self.assertEqual(
            predictor.execution_load_status["SWING"]["status"],
            "FORCED_UNVALIDATED",
        )

    def test_predictor_returns_direction_specific_interval_estimates(self):
        predictor = ModelPredictor.__new__(ModelPredictor)
        predictor.threshold = 0.5
        predictor.bundle = {
            "model": DummyDirectionalModel(),
            "class_names": list(DummyDirectionalModel.classes_),
            "version": "interval_test",
            "grid_interval_models": {
                "buy": ConstantIntervalModel(1.25),
                "sell": ConstantIntervalModel(8.0),
            },
            "swing_exit_models": {
                "buy_stop": ConstantIntervalModel(1.0),
                "buy_target": ConstantIntervalModel(2.0),
                "sell_stop": ConstantIntervalModel(1.5),
                "sell_target": ConstantIntervalModel(2.5),
            },
        }

        result = predictor.predict(np.array([[1.0, 2.0]], dtype=float))

        self.assertEqual(result["grid_interval_buy_atr"], 1.25)
        self.assertEqual(result["grid_interval_sell_atr"], 5.0)
        self.assertEqual(result["swing_stop_buy_atr"], 1.0)
        self.assertEqual(result["swing_target_buy_atr"], 2.0)
        self.assertEqual(result["swing_stop_sell_atr"], 1.5)
        self.assertEqual(result["swing_target_sell_atr"], 2.5)

    def test_predictor_loads_interval_heads_from_sidecar_without_replacing_classifier(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as model_dir:
            classifier_path = f"{model_dir}/classifier.joblib"
            interval_path = f"{model_dir}/intervals.joblib"
            joblib.dump({
                "model": DummyDirectionalModel(),
                "class_names": list(DummyDirectionalModel.classes_),
                "version": "classifier",
            }, classifier_path)
            joblib.dump({
                "grid_interval_models": {
                    "buy": ConstantIntervalModel(0.8),
                    "sell": ConstantIntervalModel(1.1),
                },
                "swing_exit_models": {
                    "buy_stop": ConstantIntervalModel(0.6),
                    "buy_target": ConstantIntervalModel(1.8),
                    "sell_stop": ConstantIntervalModel(0.7),
                    "sell_target": ConstantIntervalModel(1.9),
                },
            }, interval_path)

            predictor = ModelPredictor(classifier_path, 0.5, interval_path)
            result = predictor.predict(np.array([[1.0, 2.0]], dtype=float))

        self.assertEqual(predictor.bundle["version"], "classifier")
        self.assertEqual(result["grid_interval_buy_atr"], 0.8)
        self.assertEqual(result["grid_interval_sell_atr"], 1.1)
        self.assertEqual(result["swing_stop_buy_atr"], 0.6)
        self.assertEqual(result["swing_target_buy_atr"], 1.8)

    def test_model_trainer_fits_chronological_interval_regressors(self):
        from tempfile import TemporaryDirectory
        from ml.model_trainer import ModelTrainer

        rng = np.random.default_rng(42)
        X = rng.normal(size=(225, 3))
        y = np.tile(np.array(["buy", "sell", "flat"]), 75)
        targets = np.column_stack((np.linspace(0.2, 2.0, len(X)), np.linspace(0.3, 2.5, len(X))))
        with TemporaryDirectory() as model_dir:
            result = ModelTrainer(model_dir=model_dir).train(
                X, y, ["f1", "f2", "f3"], "interval_test", targets
            )
            bundle = joblib.load(result["path"])

        self.assertEqual(set(bundle["grid_interval_models"]), {"buy", "sell"})
        self.assertEqual(set(result["metrics"]["grid_interval_mae_atr"]), {"buy", "sell"})

    def test_classifier_training_fits_and_validates_swing_exit_heads(self):
        from tempfile import TemporaryDirectory
        from ml.model_trainer import ModelTrainer

        rng = np.random.default_rng(18)
        X = rng.normal(size=(225, 3))
        y = np.tile(np.array(["buy", "sell", "flat"]), 75)
        interval_targets = np.column_stack((
            np.linspace(0.2, 2.0, len(X)),
            np.linspace(0.3, 2.5, len(X)),
        ))
        swing_targets = np.column_stack([
            np.linspace(0.2 + index * 0.1, 2.0 + index * 0.1, len(X))
            for index in range(4)
        ])
        with TemporaryDirectory() as model_dir:
            result = ModelTrainer(model_dir=model_dir).train(
                X,
                y,
                ["f1", "f2", "f3"],
                "classifier_with_exits_test",
                interval_targets,
                swing_targets=swing_targets,
            )
            bundle = joblib.load(result["path"])

        self.assertEqual(
            set(bundle["swing_exit_models"]),
            {"buy_stop", "buy_target", "sell_stop", "sell_target"},
        )
        self.assertEqual(
            set(result["metrics"]["swing_exit_mae_atr"]),
            set(bundle["swing_exit_models"]),
        )
        self.assertEqual(result["metrics"]["purged_samples"], 12)
        self.assertEqual(result["metrics"]["training_samples"], 168)
        self.assertEqual(result["metrics"]["chronological_test_samples"], 45)

    def test_interval_only_training_saves_sidecar_without_classifier(self):
        from tempfile import TemporaryDirectory
        from ml.model_trainer import ModelTrainer

        rng = np.random.default_rng(7)
        X = rng.normal(size=(225, 3))
        targets = np.column_stack((np.linspace(0.2, 1.5, len(X)), np.linspace(0.4, 2.0, len(X))))
        exit_targets = np.column_stack([np.linspace(0.2 + index * 0.1, 2.0 + index * 0.1, len(X)) for index in range(4)])
        with TemporaryDirectory() as model_dir:
            result = ModelTrainer(model_dir=model_dir).train_intervals(
                X, targets, ["f1", "f2", "f3"], "interval_sidecar_test", exit_targets
            )
            bundle = joblib.load(result["path"])

        self.assertNotIn("model", bundle)
        self.assertEqual(set(bundle["grid_interval_models"]), {"buy", "sell"})
        self.assertEqual(set(bundle["swing_exit_models"]), {"buy_stop", "buy_target", "sell_stop", "sell_target"})
        self.assertEqual(set(result["metrics"]["swing_exit_mae_atr"]), set(bundle["swing_exit_models"]))
        self.assertEqual(result["metrics"]["samples"], len(X))

    def test_model_trainer_exposes_multiclass_roc_auc(self):
        from ml.model_trainer import ModelTrainer

        rng = np.random.default_rng(42)
        X = np.column_stack([
            rng.normal(0, 1, 225),
            rng.normal(0, 1, 225),
            rng.normal(0, 1, 225),
        ])
        y = np.array([
            "reversal_buy", "reversal_sell", "continuation_buy", "continuation_sell",
            "breakout_buy", "breakout_sell", "failed_breakout_buy", "failed_breakout_sell", "no_edge",
        ] * 25)

        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as model_dir:
            trainer = ModelTrainer(model_dir=model_dir)
            result = trainer.train(X, y, ['f1', 'f2', 'f3'], version='roc_auc_regression_test')
            bundle = joblib.load(result['path'])

        self.assertIn('roc_auc', result['metrics'])
        self.assertGreaterEqual(float(result['metrics']['roc_auc']), 0.0)
        self.assertIn('reversal_buy', result['metrics']['classes'])
        self.assertEqual(bundle['model'].get_params()['class_weight'], 'balanced')
        self.assertEqual(
            set(result['metrics']['class_recall']),
            set(result['metrics']['classes']),
        )
        self.assertEqual(
            set(result['metrics']['class_precision']),
            set(result['metrics']['classes']),
        )

    def test_model_promotion_requires_reversal_class_quality(self):
        from ml.model_metrics import model_promotion_rejection_reasons

        walk_forward = {"mean_balanced_accuracy": 0.60}
        metrics = {
            "balanced_accuracy": 0.60,
            "roc_auc": 0.70,
            "class_support": {"reversal_buy": 30, "reversal_sell": 30},
            "class_recall": {"reversal_buy": 0.40, "reversal_sell": 0.10},
            "class_precision": {"reversal_buy": 0.50, "reversal_sell": 0.50},
        }

        self.assertEqual(
            model_promotion_rejection_reasons(walk_forward, metrics),
            ["reversal_sell recall below 0.20"],
        )

    def test_walk_forward_bounds_fits_with_expanding_chronological_windows(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(2000, 4))
        y = np.tile(np.array([
            'reversal_buy', 'reversal_sell', 'continuation_buy', 'continuation_sell',
            'breakout_buy', 'breakout_sell', 'failed_breakout_buy', 'failed_breakout_sell', 'no_edge',
        ]), 223)[:2000]

        result = WalkForwardValidator().validate(X, y)
        windows = result['windows']

        self.assertEqual(len(windows), 5)
        self.assertEqual(windows[0]['train_end'], 988)
        self.assertEqual(windows[0]['test_start'], 1000)
        self.assertEqual(windows[-1]['test_end'], len(X))
        for previous, current in zip(windows, windows[1:]):
            self.assertEqual(current['test_start'], previous['test_end'])
            self.assertLessEqual(current['train_end'], current['test_start'] - 12)
            self.assertGreater(current['test_end'], previous['test_end'])


if __name__ == "__main__":
    unittest.main()
