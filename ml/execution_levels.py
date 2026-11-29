from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits


EXECUTION_LEVEL_SCHEMA = 1
NO_TRADE = "NO_TRADE"
ACTION_CLASSES = (NO_TRADE, "BUY", "SELL")
LEVEL_NAMES = ("entry_offset_atr", "zone_width_atr", "stop_atr", "target_atr")
MODE_LIMITS = {
    "SCALP": {"max_stop_atr": 0.75, "min_reward_risk": 1.5},
    "SWING": {"max_stop_atr": 1.0, "min_reward_risk": 1.5},
}


def _simulate_plan(
    future_atr: np.ndarray,
    direction: str,
    entry_offset_atr: float,
    zone_width_atr: float,
    stop_atr: float,
    target_atr: float,
    cost_atr: float,
) -> tuple[float, bool]:
    half_width = zone_width_atr / 2.0
    zone_low = entry_offset_atr - half_width
    zone_high = entry_offset_atr + half_width
    entry_price = zone_high if direction == "BUY" else zone_low
    stop_price = entry_price - stop_atr if direction == "BUY" else entry_price + stop_atr
    target_price = entry_price + target_atr if direction == "BUY" else entry_price - target_atr
    highs = future_atr[:, 1]
    lows = future_atr[:, 2]
    fill_indices = np.flatnonzero((lows <= zone_high) & (highs >= zone_low))
    if not len(fill_indices):
        return 0.0, False
    first_fill = int(fill_indices[0])
    if direction == "BUY":
        stop_hits = lows[first_fill:] <= stop_price
        target_hits = highs[first_fill:] >= target_price
    else:
        stop_hits = highs[first_fill:] >= stop_price
        target_hits = lows[first_fill:] <= target_price
    event_indices = np.flatnonzero(stop_hits | target_hits)
    if len(event_indices):
        first_event = int(event_indices[0])
        if stop_hits[first_event]:
            return -stop_atr - cost_atr, True
        return target_atr - cost_atr, True

    final_close = float(future_atr[-1, 3])
    gross = final_close - entry_price if direction == "BUY" else entry_price - final_close
    return gross - cost_atr, True


def label_execution_plan(
    future_atr: np.ndarray,
    mode: str,
    cost_atr: float,
    allowed_direction: str | None = None,
) -> dict[str, float | int | str]:
    if mode not in MODE_LIMITS:
        raise ValueError(f"Unsupported execution mode: {mode}")
    if allowed_direction not in {None, "BUY", "SELL", "NONE"}:
        raise ValueError("Allowed execution direction must be BUY, SELL, NONE, or None.")
    candles = np.asarray(future_atr, dtype=float)
    if candles.ndim != 2 or candles.shape[1] != 4 or len(candles) == 0:
        raise ValueError("Future execution candles must be a non-empty OHLC array in ATR units.")
    if not np.isfinite(candles).all() or not np.isfinite(cost_atr) or cost_atr < 0:
        raise ValueError("Execution candles and cost must be finite; cost cannot be negative.")

    limits = MODE_LIMITS[mode]
    if allowed_direction == "NONE":
        return {
            "action": NO_TRADE,
            "entry_offset_atr": 0.0,
            "zone_width_atr": 0.0,
            "stop_atr": 0.0,
            "target_atr": 0.0,
            "oracle_net_atr": 0.0,
            "outcome": "not_eligible",
            "filled_plan_count": 0,
            "positive_plan_count": 0,
            "negative_plan_count": 0,
            "cost_rejected_plan_count": 0,
        }
    entry_offsets = (-0.5, -0.25, 0.0) if mode == "SCALP" else (-0.75, -0.375, 0.0)
    widths = (0.08, 0.16)
    stops = (0.35, 0.5, 0.75) if mode == "SCALP" else (0.5, 0.75, 1.0)
    targets = (0.75, 1.0, 1.25, 1.5, 2.0) if mode == "SCALP" else (1.0, 1.5, 2.0, 2.5, 3.0)
    best: dict[str, float | int | str] | None = None
    filled_plan_count = 0
    positive_plan_count = 0
    negative_plan_count = 0
    cost_rejected_plan_count = 0

    directions = (allowed_direction,) if allowed_direction else ("BUY", "SELL")
    candidates: list[tuple[str, float, float, float, float]] = []
    for direction in directions:
        offsets = entry_offsets if direction == "BUY" else tuple(-value for value in entry_offsets)
        for offset in offsets:
            for width in widths:
                for stop in stops:
                    if stop > limits["max_stop_atr"]:
                        continue
                    for target in targets:
                        if target < stop * limits["min_reward_risk"]:
                            continue
                        candidates.append((direction, offset, width, stop, target))

    candidate_directions = np.asarray([item[0] for item in candidates])
    offsets_array = np.asarray([item[1] for item in candidates], dtype=float)
    widths_array = np.asarray([item[2] for item in candidates], dtype=float)
    stops_array = np.asarray([item[3] for item in candidates], dtype=float)
    targets_array = np.asarray([item[4] for item in candidates], dtype=float)
    half_widths = widths_array / 2.0
    zone_lows = offsets_array - half_widths
    zone_highs = offsets_array + half_widths
    buy_mask = candidate_directions == "BUY"
    entries = np.where(buy_mask, zone_highs, zone_lows)
    stop_prices = np.where(
        buy_mask, entries - stops_array, entries + stops_array
    )
    target_prices = np.where(
        buy_mask, entries + targets_array, entries - targets_array
    )
    highs = candles[:, 1]
    lows = candles[:, 2]
    fill_matrix = (
        (lows[np.newaxis, :] <= zone_highs[:, np.newaxis])
        & (highs[np.newaxis, :] >= zone_lows[:, np.newaxis])
    )
    filled = fill_matrix.any(axis=1)
    first_fill = fill_matrix.argmax(axis=1)
    future_steps = np.arange(len(candles))[np.newaxis, :]
    after_fill = future_steps >= first_fill[:, np.newaxis]
    stop_hits = np.where(
        buy_mask[:, np.newaxis],
        lows[np.newaxis, :] <= stop_prices[:, np.newaxis],
        highs[np.newaxis, :] >= stop_prices[:, np.newaxis],
    ) & after_fill
    target_hits = np.where(
        buy_mask[:, np.newaxis],
        highs[np.newaxis, :] >= target_prices[:, np.newaxis],
        lows[np.newaxis, :] <= target_prices[:, np.newaxis],
    ) & after_fill
    event_matrix = stop_hits | target_hits
    has_event = event_matrix.any(axis=1)
    first_event = event_matrix.argmax(axis=1)
    row_indices = np.arange(len(candidates))
    stop_first = has_event & stop_hits[row_indices, first_event]
    final_gross = np.where(
        buy_mask,
        float(candles[-1, 3]) - entries,
        entries - float(candles[-1, 3]),
    )
    net_returns = np.where(
        stop_first,
        -stops_array - cost_atr,
        np.where(has_event, targets_array - cost_atr, final_gross - cost_atr),
    )
    filled_plan_count = int(np.count_nonzero(filled))
    positive = filled & (net_returns > 0)
    negative_or_filtered = filled & (net_returns <= 0)
    cost_filtered = negative_or_filtered & (net_returns + cost_atr > 0)
    cost_rejected_plan_count = int(np.count_nonzero(cost_filtered))
    negative_plan_count = int(np.count_nonzero(negative_or_filtered & ~cost_filtered))
    positive_plan_count = int(np.count_nonzero(positive))
    if positive_plan_count:
        best_index = int(np.argmax(np.where(positive, net_returns, -np.inf)))
        direction, offset, width, stop, target = candidates[best_index]
        best = {
            "action": direction,
            "entry_offset_atr": float(offset),
            "zone_width_atr": float(width),
            "stop_atr": float(stop),
            "target_atr": float(target),
            "oracle_net_atr": float(net_returns[best_index]),
            "outcome": "positive_after_cost",
        }

    if best is not None:
        best["filled_plan_count"] = filled_plan_count
        best["positive_plan_count"] = positive_plan_count
        best["negative_plan_count"] = negative_plan_count
        best["cost_rejected_plan_count"] = cost_rejected_plan_count
        return best
    if filled_plan_count == 0:
        outcome = "no_future_fill"
    elif cost_rejected_plan_count:
        outcome = "cost_rejected"
    else:
        outcome = "negative_after_cost"
    return {
        "action": NO_TRADE,
        "entry_offset_atr": 0.0,
        "zone_width_atr": 0.0,
        "stop_atr": 0.0,
        "target_atr": 0.0,
        "oracle_net_atr": 0.0,
        "outcome": outcome,
        "filled_plan_count": filled_plan_count,
        "positive_plan_count": positive_plan_count,
        "negative_plan_count": negative_plan_count,
        "cost_rejected_plan_count": cost_rejected_plan_count,
    }


def _max_drawdown(returns: list[float]) -> float:
    equity = 0.0
    peak = 0.0
    drawdown = 0.0
    for value in returns:
        equity += value
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    return float(drawdown)


class ExecutionLevelTrainer:
    """Train and hold out a no-trade gate plus mode-specific POI/exit heads."""

    minimum_holdout_trades = 20
    minimum_confidence = 0.65

    @staticmethod
    def _classifier():
        return HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=60,
            max_leaf_nodes=15,
            min_samples_leaf=15,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=42,
        )

    @staticmethod
    def _regressor():
        return HistGradientBoostingRegressor(
            loss="absolute_error",
            learning_rate=0.04,
            max_iter=60,
            max_leaf_nodes=15,
            min_samples_leaf=15,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )

    def train(
        self,
        features: np.ndarray,
        actions: np.ndarray,
        levels: np.ndarray,
        future_candles_atr: np.ndarray,
        feature_names: list[str],
        mode: str,
        version: str,
        model_dir: str | Path = "models",
        purge: int = 12,
        cost_atr: float = 0.05,
    ) -> dict:
        X = np.asarray(features, dtype=float)
        y = np.asarray(actions, dtype=str)
        target = np.asarray(levels, dtype=float)
        future = np.asarray(future_candles_atr, dtype=float)
        if mode not in MODE_LIMITS:
            raise ValueError(f"Unsupported execution mode: {mode}")
        if (
            len(X) < 250
            or X.ndim != 2
            or y.shape != (len(X),)
            or target.shape != (len(X), len(LEVEL_NAMES))
            or future.ndim != 3
            or future.shape[0] != len(X)
            or future.shape[2] != 4
            or not np.isfinite(X).all()
            or not np.isfinite(target).all()
            or not np.isfinite(future).all()
            or not np.isfinite(cost_atr)
            or cost_atr < 0
        ):
            raise ValueError("Execution training requires 250+ aligned, finite features, labels, levels, and OHLC futures.")
        if not set(y).issubset(ACTION_CLASSES) or NO_TRADE not in set(y):
            raise ValueError("Execution actions must use BUY, SELL, and NO_TRADE labels.")
        test_start = int(len(X) * 0.8)
        validation_boundary = int(len(X) * 0.6)
        purge_size = max(purge, future.shape[1])
        train_end = validation_boundary - purge_size
        validation_start = validation_boundary
        validation_end = test_start - purge_size
        holdout_start = test_start
        if (
            train_end < 100
            or validation_end - validation_start < self.minimum_holdout_trades
            or len(X) - holdout_start < self.minimum_holdout_trades
        ):
            raise ValueError(
                "Insufficient samples for purged chronological training, validation, and holdout splits."
            )
        train_actions = y[:train_end]
        for side in ("BUY", "SELL"):
            if int(np.sum(train_actions == side)) < 30:
                raise ValueError(f"Execution model needs at least 30 {side} training plans for {mode}.")

        training_started = time.perf_counter()
        classifier = self._classifier()
        fit_started = time.perf_counter()
        with threadpool_limits(limits=1, user_api="openmp"):
            classifier.fit(X[:train_end], train_actions)
        print(
            f"[timing] {mode} action classifier fit: "
            f"{time.perf_counter() - fit_started:.3f}s "
            f"({train_end} chronological training samples)"
        )
        side_models: dict[str, dict[str, HistGradientBoostingRegressor]] = {}
        for side in ("BUY", "SELL"):
            mask = train_actions == side
            side_models[side] = {}
            for index, name in enumerate(LEVEL_NAMES):
                regressor = self._regressor()
                fit_started = time.perf_counter()
                with threadpool_limits(limits=1, user_api="openmp"):
                    regressor.fit(X[:train_end][mask], target[:train_end][mask, index])
                print(
                    f"[timing] {mode} {side} {name} regressor fit: "
                    f"{time.perf_counter() - fit_started:.3f}s "
                    f"({int(mask.sum())} samples)"
                )
                side_models[side][name] = regressor
        training_seconds = time.perf_counter() - training_started

        def evaluate(start: int, end: int) -> dict:
            eval_features = X[start:end]
            with threadpool_limits(limits=1, user_api="openmp"):
                probabilities = classifier.predict_proba(eval_features)
            classes = np.asarray(classifier.classes_, dtype=str)
            predicted_indices = probabilities.argmax(axis=1)
            predicted_actions = classes[predicted_indices]
            confidence = probabilities[np.arange(len(probabilities)), predicted_indices]
            executed_returns: list[float] = []
            plan_labels: list[str] = []
            for side in ("BUY", "SELL"):
                selected_rows = np.flatnonzero(
                    (predicted_actions == side)
                    & (confidence >= self.minimum_confidence)
                )
                if not len(selected_rows):
                    continue
                side_features = eval_features[selected_rows]
                with threadpool_limits(limits=1, user_api="openmp"):
                    predictions = {
                        name: model.predict(side_features)
                        for name, model in side_models[side].items()
                    }
                for position, local_index in enumerate(selected_rows):
                    entry_offset = float(np.clip(
                        predictions["entry_offset_atr"][position], -0.75, 0.75
                    ))
                    width = float(np.clip(
                        predictions["zone_width_atr"][position], 0.05, 0.5
                    ))
                    stop = float(np.clip(
                        predictions["stop_atr"][position],
                        0.2,
                        MODE_LIMITS[mode]["max_stop_atr"],
                    ))
                    target_distance = float(np.clip(
                        predictions["target_atr"][position], 0.3, 3.0
                    ))
                    if target_distance < stop * MODE_LIMITS[mode]["min_reward_risk"]:
                        continue
                    net, filled = _simulate_plan(
                        future[start + local_index],
                        side,
                        entry_offset,
                        width,
                        stop,
                        target_distance,
                        cost_atr,
                    )
                    if filled:
                        executed_returns.append(net)
                        plan_labels.append(side)
            actual_actions = y[start:end]
            return {
                "sample_count": end - start,
                "classifier_balanced_accuracy": float(
                    balanced_accuracy_score(actual_actions, predicted_actions)
                ),
                "returns": executed_returns,
                "plan_labels": plan_labels,
                "actual_action_counts": {
                    action: int(np.sum(actual_actions == action))
                    for action in ACTION_CLASSES
                },
                "predicted_action_counts": {
                    action: int(np.sum(predicted_actions == action))
                    for action in ACTION_CLASSES
                },
            }

        validation_started = time.perf_counter()
        validation = evaluate(validation_start, validation_end)
        holdout = evaluate(holdout_start, len(X))
        validation_seconds = time.perf_counter() - validation_started
        executed_returns = holdout["returns"]
        holdout_plan_labels = holdout["plan_labels"]

        validation_returns = validation["returns"]
        profitable_returns = [value for value in executed_returns if value > 0]
        losing_returns = [value for value in executed_returns if value < 0]
        gross_profit = float(sum(profitable_returns))
        gross_loss = float(abs(sum(losing_returns)))
        validation_wins = [value for value in validation_returns if value > 0]
        validation_losses = [value for value in validation_returns if value < 0]
        validation_gross_loss = float(abs(sum(validation_losses)))
        metrics = {
            "schema_version": EXECUTION_LEVEL_SCHEMA,
            "mode": mode,
            "classifier_estimator": type(classifier).__name__,
            "regressor_estimator": type(
                side_models["BUY"]["entry_offset_atr"]
            ).__name__,
            "classifier_max_iter": classifier.get_params()["max_iter"],
            "regressor_max_iter": side_models["BUY"]["entry_offset_atr"].get_params()[
                "max_iter"
            ],
            "internal_random_early_stopping": False,
            "samples": int(len(X)),
            "training_samples": int(train_end),
            "validation_samples": int(validation["sample_count"]),
            "holdout_samples": int(holdout["sample_count"]),
            "purged_samples": int(
                validation_start - train_end + holdout_start - validation_end
            ),
            "chronological_test_samples": int(holdout["sample_count"]),
            "training_action_counts": {
                action: int(np.sum(train_actions == action))
                for action in ACTION_CLASSES
            },
            "validation_action_counts": validation["actual_action_counts"],
            "holdout_action_counts": holdout["actual_action_counts"],
            "holdout_predicted_action_counts": holdout["predicted_action_counts"],
            "validation_classifier_balanced_accuracy": validation[
                "classifier_balanced_accuracy"
            ],
            "validation_trades": len(validation_returns),
            "validation_net_atr": float(sum(validation_returns)),
            "validation_win_rate": (
                float(np.mean(np.asarray(validation_returns) > 0))
                if validation_returns else 0.0
            ),
            "validation_profit_factor": (
                float(sum(validation_wins) / validation_gross_loss)
                if validation_gross_loss > 0 else None
            ),
            "validation_risk_reward": (
                float(
                    np.mean(validation_wins) / abs(np.mean(validation_losses))
                )
                if validation_wins and validation_losses else None
            ),
            "validation_max_drawdown_atr": _max_drawdown(validation_returns),
            "validation_trade_counts": {
                side: validation["plan_labels"].count(side)
                for side in ("BUY", "SELL")
            },
            "classifier_balanced_accuracy": holdout[
                "classifier_balanced_accuracy"
            ],
            "minimum_confidence": self.minimum_confidence,
            "modeled_cost_atr": float(cost_atr),
            "holdout_trades": len(executed_returns),
            "holdout_net_atr": float(sum(executed_returns)),
            "holdout_profit_factor": (
                float(gross_profit / gross_loss) if gross_loss > 0 else None
            ),
            "holdout_risk_reward": (
                float(
                    np.mean(profitable_returns) / abs(np.mean(losing_returns))
                )
                if profitable_returns and losing_returns else None
            ),
            "holdout_mean_net_atr": float(np.mean(executed_returns)) if executed_returns else 0.0,
            "holdout_win_rate": (
                float(np.mean(np.asarray(executed_returns) > 0))
                if executed_returns else 0.0
            ),
            "holdout_max_drawdown_atr": _max_drawdown(executed_returns),
            "holdout_trade_counts": {
                side: holdout_plan_labels.count(side) for side in ("BUY", "SELL")
            },
            "max_stop_atr": MODE_LIMITS[mode]["max_stop_atr"],
            "minimum_reward_risk": MODE_LIMITS[mode]["min_reward_risk"],
            "training_seconds": float(training_seconds),
            "validation_seconds": float(validation_seconds),
            "training_date_range": None,
            "validation_date_range": None,
            "holdout_date_range": None,
        }
        print(
            f"[timing] {mode} validation: {validation_seconds:.3f}s; "
            f"train/validation/holdout samples: {train_end}/"
            f"{validation['sample_count']}/{holdout['sample_count']}"
        )
        rejections = []
        if metrics["classifier_balanced_accuracy"] < 0.55:
            rejections.append("chronological execution-action balanced accuracy below 0.55")
        if metrics["holdout_trades"] < self.minimum_holdout_trades:
            rejections.append("fewer than 20 filled holdout executions")
        if metrics["holdout_net_atr"] <= 0:
            rejections.append("holdout net return after modeled costs is not positive")
        if metrics["holdout_win_rate"] < 0.45:
            rejections.append("holdout win rate below 0.45")
        if metrics["holdout_max_drawdown_atr"] > MODE_LIMITS[mode]["max_stop_atr"] * 3:
            rejections.append("holdout drawdown exceeds three maximum stop distances")
        metrics["validation_rejections"] = rejections
        metrics["validation_status"] = "passed" if not rejections else "rejected"

        if not rejections:
            refit_started = time.perf_counter()
            classifier = self._classifier()
            with threadpool_limits(limits=1, user_api="openmp"):
                classifier.fit(X, y)
                for side in ("BUY", "SELL"):
                    mask = y == side
                    side_models[side] = {}
                    for index, name in enumerate(LEVEL_NAMES):
                        regressor = self._regressor()
                        regressor.fit(X[mask], target[mask, index])
                        side_models[side][name] = regressor
            metrics["final_refit_seconds"] = float(
                time.perf_counter() - refit_started
            )
        bundle = {
            "schema_version": EXECUTION_LEVEL_SCHEMA,
            "mode": mode,
            "classifier": classifier,
            "classes": [str(label) for label in classifier.classes_],
            "side_models": side_models,
            "feature_names": list(feature_names),
            "minimum_confidence": self.minimum_confidence,
            "validation_status": metrics["validation_status"],
            "metrics": metrics,
            "version": version,
        }
        directory = Path(model_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{version}.joblib"
        joblib.dump(bundle, path)
        path.with_suffix(".json").write_text(json.dumps(metrics, indent=2))
        return {"path": str(path), "version": version, "metrics": metrics}
