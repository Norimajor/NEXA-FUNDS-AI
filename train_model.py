"""Train a NexaFunds model from one or many CSV files exported from MT5.
CSV columns: timestamp,open,high,low,close,volume
"""
import argparse
import ctypes
import json
import math
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from core.data_processor import MarketDataProcessor
from core.feature_engine import TRAINING_FEATURE_NAMES, FeatureEngine
from core.market_structure import MarketStructureAnalyzer
from core.trend_engine import MARKET_TREND_LOOKBACK, training_market_trend
from ml.dataset_builder import DatasetBuilder
from ml.execution_levels import ExecutionLevelTrainer
from ml.model_metrics import model_promotion_rejection_reasons
from ml.model_registry import ModelRegistry
from ml.model_trainer import ModelTrainer
from ml.walk_forward import WalkForwardValidator


def _process_memory_mb():
    if not hasattr(ctypes, "windll"):
        return None

    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory_info.argtypes = (
        wintypes.HANDLE,
        ctypes.POINTER(ProcessMemoryCounters),
        wintypes.DWORD,
    )
    get_memory_info.restype = wintypes.BOOL
    if not get_memory_info(get_process(), ctypes.byref(counters), counters.cb):
        return None
    return counters.WorkingSetSize / (1024 * 1024)


def _memory_label():
    memory_mb = _process_memory_mb()
    return f"{memory_mb:.1f} MiB RSS" if memory_mb is not None else "memory metric unavailable"


def load_trend_dataset_from_csvs(paths, max_rows_per_file=1000):
    rows = []
    feature_engine = FeatureEngine()
    structure_analyzer = MarketStructureAnalyzer(lookback=MARKET_TREND_LOOKBACK)
    csv_paths = []
    for path in paths:
        candidate = Path(path)
        csv_paths.extend(sorted(candidate.glob('*.csv')) if candidate.is_dir() else [candidate])

    seen = set()
    for csv_path in csv_paths:
        if not csv_path.exists() or csv_path.suffix.lower() != '.csv':
            continue
        resolved = csv_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        parts = csv_path.stem.split('_m_')
        if len(parts) != 2:
            parts = csv_path.stem.rsplit('_', 1)
        if len(parts) != 2:
            print(
                f'warning: skipped {csv_path.name}: expected SYMBOL_m_TIMEFRAME '
                'or SYMBOL_TIMEFRAME filename'
            )
            continue
        symbol, timeframe = parts[0].upper(), parts[1].upper()
        try:
            prepared = MarketDataProcessor().prepare(pd.read_csv(csv_path))
        except Exception as exc:
            print(f'warning: skipped {csv_path.name}: {exc}')
            continue

        first_index = MARKET_TREND_LOOKBACK - 1
        eligible_count = len(prepared) - first_index
        if eligible_count <= 0:
            print(f'warning: skipped {csv_path.name}: fewer than {MARKET_TREND_LOOKBACK} valid candles')
            continue
        sample_count = min(
            max_rows_per_file,
            max(2, eligible_count // (MARKET_TREND_LOOKBACK // 5)),
        )
        indices = np.unique(
            np.linspace(first_index, len(prepared) - 1, sample_count, dtype=int)
        )
        file_rows = []
        for index in indices:
            history = prepared.iloc[index - MARKET_TREND_LOOKBACK + 1 : index + 1]
            current = history.iloc[-1]
            atr = float(current['atr_14'])
            label, move_atr = training_market_trend(history['close'], atr)
            features = feature_engine.build(
                history,
                structure_analyzer.analyze(history),
            )
            if not np.isfinite([features.get(name, 0.0) for name in TRAINING_FEATURE_NAMES]).all():
                continue
            file_rows.append({
                'timestamp': current['timestamp'],
                'instrument': symbol,
                'timeframe': timeframe,
                'trend_label': label,
                'trend_move_atr': move_atr,
                **{name: float(features.get(name, 0.0)) for name in TRAINING_FEATURE_NAMES},
            })
        rows.extend(file_rows)
        print(
            f'loaded {csv_path.name}: {len(file_rows)} trend rows '
            f'from {len(prepared)} valid candles'
        )

    if not rows:
        raise SystemExit('No usable trend-training rows were produced from the supplied CSV files.')
    return (
        pd.DataFrame(rows)
        .sort_values('timestamp', kind='mergesort')
        .reset_index(drop=True)
    )


def load_dataset_from_csvs(
    paths,
    max_rows_per_file=50000,
    sample_stride=1,
    horizon=12,
    stop_atr=1.0,
    target_atr=1.5,
    grid_target_distance=None,
    include_execution_targets=False,
    execution_cost_atr=0.05,
    execution_reversal_only=False,
    diagnostic_rows=None,
    execution_modes=("SCALP", "SWING"),
):
    rows = []
    csv_paths = []
    for path in paths:
        candidate = Path(path)
        if candidate.is_dir():
            csv_paths.extend(sorted(candidate.glob('*.csv')))
        else:
            csv_paths.append(candidate)

    seen = set()
    sampling_strides = {}
    data_coverage = {}
    for csv_path in csv_paths:
        if not csv_path.exists() or csv_path.suffix.lower() != '.csv':
            continue
        if csv_path.resolve() in seen:
            continue
        seen.add(csv_path.resolve())
        try:
            read_started = time.perf_counter()
            df = pd.read_csv(csv_path)
            read_seconds = time.perf_counter() - read_started
        except Exception as exc:
            print(f'warning: skipped {csv_path.name}: {exc}')
            continue
        if {'timestamp', 'open', 'high', 'low', 'close', 'volume'}.issubset(df.columns):
            try:
                prepare_started = time.perf_counter()
                prepared = MarketDataProcessor().prepare(df)
                prepare_seconds = time.perf_counter() - prepare_started
                valid_candles = len(prepared)
                data_coverage[csv_path.name] = {
                    "raw_candles": int(len(df)),
                    "valid_candles": int(valid_candles),
                    "first_valid_timestamp": str(prepared["timestamp"].iloc[0]),
                    "last_valid_timestamp": str(prepared["timestamp"].iloc[-1]),
                }
                if diagnostic_rows is not None:
                    if diagnostic_rows < 1000:
                        raise ValueError('--diagnostic-rows must be at least 1000.')
                    prepared = prepared.tail(diagnostic_rows).reset_index(drop=True)
                    print(
                        f'diagnostic subset: latest {len(prepared)} chronological candles '
                        f'from {prepared.iloc[0]["timestamp"]} through {prepared.iloc[-1]["timestamp"]}'
                    )
                builder = DatasetBuilder(
                    horizon=horizon,
                    stop_atr=stop_atr,
                    target_atr=target_atr,
                    grid_target_distance=grid_target_distance,
                    include_execution_targets=include_execution_targets,
                    execution_cost_atr=execution_cost_atr,
                    execution_reversal_only=execution_reversal_only,
                    report_timings=True,
                    execution_modes=execution_modes,
                )
                first_index = max(MARKET_TREND_LOOKBACK, builder.horizon * 3)
                eligible_rows = max(0, len(prepared) - first_index - builder.horizon)
                file_stride = max(sample_stride, math.ceil(eligible_rows / max_rows_per_file))
                sampling_strides[csv_path.name] = file_stride
                print(
                    f'[timing] {csv_path.name}: read {len(df)} raw rows in {read_seconds:.3f}s; '
                    f'prepared {valid_candles} valid candles in {prepare_seconds:.3f}s; '
                    f'using stride {file_stride}; {_memory_label()}'
                )
                build_started = time.perf_counter()
                dataset = builder.build(prepared, sample_stride=file_stride)
                build_seconds = time.perf_counter() - build_started
                if len(dataset) > max_rows_per_file:
                    dataset = dataset.sample(n=max_rows_per_file, random_state=42).reset_index(drop=True)
                rows.append(dataset)
                labels_generated = len(dataset) * (
                    len(execution_modes) if include_execution_targets else 1
                )
                print(
                    f'[timing] loaded {csv_path.name}: {len(dataset)} valid samples, '
                    f'{labels_generated} labels in '
                    f'{build_seconds:.3f}s; dates {dataset["timestamp"].iloc[0]} through '
                    f'{dataset["timestamp"].iloc[-1]}; {_memory_label()}'
                )
            except Exception as exc:
                print(f'warning: skipped {csv_path.name}: {exc}')

    if not rows:
        raise SystemExit('No usable training rows were produced from the supplied CSV files.')
    combined = pd.concat(rows, ignore_index=True)
    combined = (
        combined[combined['label'].notna()]
        .sort_values('timestamp', kind='mergesort')
        .reset_index(drop=True)
    )
    combined.attrs["sampling_strides"] = sampling_strides
    combined.attrs["data_coverage"] = data_coverage
    return combined


p = argparse.ArgumentParser()
p.add_argument('paths', nargs='+', help='One or more CSV files or directories to train on.')
p.add_argument('--version', default='model_001')
p.add_argument('--sample-stride', type=int, default=1, help='Use every Nth labeled candle per file (default: 1).')
p.add_argument('--max-rows-per-file', type=int, default=50000, help='Maximum labeled examples per file (default: 50000).')
p.add_argument('--horizon', type=int, default=12, help='Future candles used to label each setup.')
p.add_argument('--stop-atr', type=float, default=1.0, help='Stop barrier distance in ATR units.')
p.add_argument('--target-atr', type=float, default=1.5, help='Target barrier distance in ATR units.')
p.add_argument('--grid-take-profit-distance', type=float, help='Optional price-distance target for direction-specific grid interval labels.')
p.add_argument('--interval-only', action='store_true', help='Train only grid spacing regressors; do not replace or promote a direction classifier.')
p.add_argument('--execution-levels', action='store_true', help='Train separate safety-gated ML scalp and swing POI/SL/TP models; saves candidates without promotion.')
p.add_argument('--execution-mode', choices=('BOTH', 'SCALP', 'SWING'), default='BOTH', help='Execution profile(s) to train when --execution-levels is set.')
p.add_argument('--execution-setup', choices=('ALL', 'REVERSAL'), default='ALL', help='Limit execution-level training labels to profitable reversal setups.')
p.add_argument('--execution-cost-atr', type=float, default=0.05, help='Conservative spread/commission/slippage cost assumption in ATR units for execution labels and validation.')
p.add_argument('--diagnostic-rows', type=int, help='Use only the latest chronological N candles for an isolated, temporary execution-pipeline diagnostic.')
p.add_argument('--trend-only', action='store_true', help='Train a separate BUY/SELL/RANGE trend classifier without changing the setup model.')
p.add_argument('--max-trend-rows-per-file', type=int, default=1000, help='Evenly sampled trend examples per input file (default: 1000).')
p.add_argument('--trend-class-weight', choices=('balanced', 'none'), default='balanced', help='Trend class weighting; use none to preserve natural label frequencies.')
p.add_argument('--trend-range-weight-scale', type=float, default=1.0, help='Scale the balanced RANGE class weight from 0 (exclusive) to 1; lower values emphasize BUY/SELL classification.')
p.add_argument('--candidate-only', action='store_true', help='Save model and metrics without registering or promoting it.')
p.add_argument(
    '--force-promote',
    action='store_true',
    help='Promote even when validation gates fail; metrics and failed gates are saved with the candidate.',
)
args = p.parse_args()

csv_paths = [Path(p) for p in args.paths]
if not csv_paths:
    raise SystemExit('At least one CSV path is required.')

if args.sample_stride < 1:
    raise SystemExit('--sample-stride must be at least 1.')
if args.max_rows_per_file < 200:
    raise SystemExit('--max-rows-per-file must be at least 200.')
if args.horizon < 1:
    raise SystemExit('--horizon must be at least 1.')
if args.stop_atr <= 0 or args.target_atr <= 0:
    raise SystemExit('--stop-atr and --target-atr must be greater than zero.')
if args.grid_take_profit_distance is not None and args.grid_take_profit_distance <= 0:
    raise SystemExit('--grid-take-profit-distance must be greater than zero.')
if args.interval_only and args.trend_only:
    raise SystemExit('--interval-only and --trend-only cannot be used together.')
if args.execution_levels and (args.interval_only or args.trend_only):
    raise SystemExit('--execution-levels cannot be combined with --interval-only or --trend-only.')
if args.execution_setup != 'ALL' and not args.execution_levels:
    raise SystemExit('--execution-setup requires --execution-levels.')
if args.execution_cost_atr < 0 or not math.isfinite(args.execution_cost_atr):
    raise SystemExit('--execution-cost-atr must be finite and non-negative.')
if args.diagnostic_rows is not None and not args.execution_levels:
    raise SystemExit('--diagnostic-rows requires --execution-levels.')
if args.diagnostic_rows is not None and args.diagnostic_rows < 1000:
    raise SystemExit('--diagnostic-rows must be at least 1000.')
if args.diagnostic_rows is not None and args.candidate_only:
    raise SystemExit('--diagnostic-rows is already isolated and cannot be combined with --candidate-only.')
if args.execution_levels and (
    len(csv_paths) != 1 or not csv_paths[0].is_file() or csv_paths[0].suffix.lower() != '.csv'
):
    raise SystemExit('--execution-levels requires one timeframe-specific CSV file; train each symbol/timeframe separately.')
if not 0 < args.trend_range_weight_scale <= 1:
    raise SystemExit('--trend-range-weight-scale must be greater than 0 and at most 1.')

if args.trend_only:
    trend_dataset = load_trend_dataset_from_csvs(
        csv_paths, max_rows_per_file=args.max_trend_rows_per_file
    )
    if len(trend_dataset) < 200:
        raise SystemExit(
            f'Only {len(trend_dataset)} trend examples were produced; supply more historical data.'
        )
    label_counts = trend_dataset['trend_label'].value_counts().sort_index()
    print('Trend label distribution:')
    print(label_counts.to_string())
    groups = (
        trend_dataset['instrument'] + '_' + trend_dataset['timeframe']
    ).to_numpy()
    result = ModelTrainer().train_trend(
        trend_dataset[TRAINING_FEATURE_NAMES].to_numpy(dtype=float),
        trend_dataset['trend_label'].to_numpy(),
        TRAINING_FEATURE_NAMES,
        args.version,
        groups=groups,
        class_weight=None if args.trend_class_weight == 'none' else args.trend_class_weight,
        range_weight_scale=args.trend_range_weight_scale,
    )
    result['metrics']['training_configuration'] = {
        'trend_lookback': MARKET_TREND_LOOKBACK,
        'trend_class_weight': args.trend_class_weight,
        'trend_range_weight_scale': args.trend_range_weight_scale,
        'max_trend_rows_per_file': args.max_trend_rows_per_file,
        'sampled_examples': len(trend_dataset),
        'input_files': len({
            f"{symbol}_{timeframe}"
            for symbol, timeframe in zip(
                trend_dataset['instrument'], trend_dataset['timeframe']
            )
        }),
        'instruments': sorted(trend_dataset['instrument'].unique().tolist()),
        'timeframes': sorted(trend_dataset['timeframe'].unique().tolist()),
    }
    Path(result['path']).with_suffix('.json').write_text(
        json.dumps(result['metrics'], indent=2)
    )
    if args.candidate_only:
        result['metrics']['validation_status'] = 'candidate_only'
        Path(result['path']).with_suffix('.json').write_text(
            json.dumps(result['metrics'], indent=2)
        )
    print('Chronological trend-model holdout:', json.dumps(result['metrics'], indent=2))
    print(f'Trend model saved separately: {result["path"]}')
    raise SystemExit(0)

execution_modes = (
    ('SCALP', 'SWING') if args.execution_mode == 'BOTH'
    else (args.execution_mode,)
)
dataset = load_dataset_from_csvs(
    csv_paths,
    max_rows_per_file=args.max_rows_per_file,
    sample_stride=args.sample_stride,
    horizon=args.horizon,
    stop_atr=args.stop_atr,
    target_atr=args.target_atr,
    grid_target_distance=args.grid_take_profit_distance,
    include_execution_targets=args.execution_levels,
    execution_cost_atr=args.execution_cost_atr,
    execution_reversal_only=args.execution_setup == 'REVERSAL',
    diagnostic_rows=args.diagnostic_rows,
    execution_modes=execution_modes,
)
if len(dataset) < 200:
    raise SystemExit(f'Only {len(dataset)} labelled examples were produced; supply more historical data.')

if args.execution_levels:
    training_started = time.perf_counter()
    features = dataset[TRAINING_FEATURE_NAMES].to_numpy(dtype=float)
    future_candles = np.stack(dataset['_future_ohlc_atr'].to_numpy())
    print(
        f'execution training coverage: {dataset["timestamp"].iloc[0]} through '
        f'{dataset["timestamp"].iloc[-1]} ({len(dataset)} chronological samples); '
        f'sample strides: {json.dumps(dataset.attrs.get("sampling_strides", {}))}'
    )
    print(
        f'execution training input: {len(dataset)} samples, {features.shape[1]} features, '
        f'{future_candles.shape[1]} future bars per sample; {_memory_label()}'
    )
    trainer = ExecutionLevelTrainer()
    modes = execution_modes
    diagnostic = args.diagnostic_rows is not None
    with (
        tempfile.TemporaryDirectory(prefix="nexa_execution_diagnostic_")
        if diagnostic
        else nullcontext(None)
    ) as temp_dir:
        model_dir = temp_dir if diagnostic else "models"
        for mode in modes:
            prefix = mode.lower()
            print(
                f'{mode} execution label counts ({args.execution_setup}):\n'
                + dataset[f'{prefix}_action'].value_counts().sort_index().to_string()
            )
            outcome_column = f'{prefix}_outcome'
            if outcome_column in dataset:
                outcomes = dataset[outcome_column].value_counts()
                side_counts = dataset[f'{prefix}_action'].value_counts()
                action_distribution = {
                    action: int(side_counts.get(action, 0))
                    for action in ('NO_TRADE', 'BUY', 'SELL')
                }
                side_min = int(side_counts.get('BUY', 0))
                side_max = int(side_counts.get('SELL', 0))
                trade_direction_counts = [value for value in (side_min, side_max) if value > 0]
                imbalance_ratio = (
                    max(trade_direction_counts) / min(trade_direction_counts)
                    if len(trade_direction_counts) == 2 else None
                )
                positive_class_counts = [
                    count for count in action_distribution.values() if count > 0
                ]
                class_imbalance_ratio = (
                    max(positive_class_counts) / min(positive_class_counts)
                    if positive_class_counts else None
                )
                filled_plans = int(dataset[f'{prefix}_filled_plan_count'].sum())
                positive_plans = int(dataset[f'{prefix}_positive_plan_count'].sum())
                negative_plans = int(dataset[f'{prefix}_negative_plan_count'].sum())
                cost_rejected_plans = int(
                    dataset[f'{prefix}_cost_rejected_plan_count'].sum()
                )
                print(
                    f'{mode} label quality: positive samples={int(outcomes.get("positive_after_cost", 0))}, '
                    f'negative samples={int(outcomes.get("negative_after_cost", 0))}, '
                    f'cost-filtered samples={int(outcomes.get("cost_rejected", 0))}, '
                    f'no valid future fill={int(outcomes.get("no_future_fill", 0))}, '
                    f'not eligible for reversal={int(outcomes.get("not_eligible", 0))}; '
                    f'filled candidate plans={filled_plans} '
                    f'(positive={positive_plans}, negative={negative_plans}), '
                    f'cost-rejected candidate plans={cost_rejected_plans}, '
                    f'cost-rejection fraction={cost_rejected_plans / filled_plans:.3f}'
                    if filled_plans else
                    f'{mode} label quality: {outcomes.to_dict()}; no candidate plans filled'
                )
                print(
                    f'{mode} action-class distribution: {action_distribution}; '
                    f'overall majority/minority ratio='
                    f'{class_imbalance_ratio if class_imbalance_ratio is not None else "not defined"}; '
                    f'BUY/SELL ratio={imbalance_ratio if imbalance_ratio is not None else "not defined"}'
                )
            result = trainer.train(
                features,
                dataset[f'{prefix}_action'].to_numpy(dtype=str),
                dataset[
                    [f'{prefix}_{name}' for name in (
                        'entry_offset_atr', 'zone_width_atr', 'stop_atr', 'target_atr'
                    )]
                ].to_numpy(dtype=float),
                future_candles,
                TRAINING_FEATURE_NAMES,
                mode,
                f'{args.version}_{prefix}',
                model_dir=model_dir,
                purge=args.horizon,
                cost_atr=args.execution_cost_atr,
            )
            action_counts = dataset[f'{prefix}_action'].value_counts()
            outcome_column = f'{prefix}_outcome'
            outcome_counts = (
                dataset[outcome_column].value_counts()
                if outcome_column in dataset
                else pd.Series(dtype=int)
            )
            action_distribution = {
                action: int(action_counts.get(action, 0))
                for action in ('NO_TRADE', 'BUY', 'SELL')
            }
            positive_action_counts = [
                count for count in action_distribution.values() if count > 0
            ]
            direction_counts = [
                action_distribution[side] for side in ('BUY', 'SELL')
                if action_distribution[side] > 0
            ]
            filled_plan_count = int(dataset[f'{prefix}_filled_plan_count'].sum())
            positive_plan_count = int(dataset[f'{prefix}_positive_plan_count'].sum())
            negative_plan_count = int(dataset[f'{prefix}_negative_plan_count'].sum())
            cost_rejected_plan_count = int(
                dataset[f'{prefix}_cost_rejected_plan_count'].sum()
            )
            result['metrics']['training_configuration'] = {
                'horizon': args.horizon,
                'sample_strides_by_file': dataset.attrs.get("sampling_strides", {}),
                'data_coverage_by_file': dataset.attrs.get("data_coverage", {}),
                'execution_cost_atr': args.execution_cost_atr,
                'execution_setup': args.execution_setup,
                'input_file': csv_paths[0].name,
                'diagnostic_rows': args.diagnostic_rows,
                'label_diagnostics': {
                    'action_distribution': action_distribution,
                    'sample_outcome_distribution': {
                        str(outcome): int(count)
                        for outcome, count in outcome_counts.items()
                    },
                    'majority_to_minority_class_ratio': (
                        max(positive_action_counts) / min(positive_action_counts)
                        if positive_action_counts else None
                    ),
                    'buy_to_sell_ratio': (
                        max(direction_counts) / min(direction_counts)
                        if len(direction_counts) == 2 else None
                    ),
                    'candidate_plans_filled': filled_plan_count,
                    'candidate_plans_positive_after_cost': positive_plan_count,
                    'candidate_plans_negative_after_cost': negative_plan_count,
                    'candidate_plans_rejected_by_cost': cost_rejected_plan_count,
                    'candidate_plan_cost_rejection_rate': (
                        cost_rejected_plan_count / filled_plan_count
                        if filled_plan_count else None
                    ),
                },
                'objective': (
                    'positive after-cost reversal-only holdout return subject to stop and drawdown gates'
                    if args.execution_setup == 'REVERSAL'
                    else 'positive after-cost holdout return subject to stop and drawdown gates'
                ),
            }
            count = len(dataset)
            train_end = int(count * 0.6) - max(
                args.horizon, future_candles.shape[1]
            )
            validation_start = int(count * 0.6)
            validation_end = int(count * 0.8) - max(
                args.horizon, future_candles.shape[1]
            )
            holdout_start = int(count * 0.8)
            result['metrics']['training_date_range'] = [
                str(dataset['timestamp'].iloc[0]),
                str(dataset['timestamp'].iloc[train_end - 1]),
            ]
            result['metrics']['validation_date_range'] = [
                str(dataset['timestamp'].iloc[validation_start]),
                str(dataset['timestamp'].iloc[validation_end - 1]),
            ]
            result['metrics']['holdout_date_range'] = [
                str(dataset['timestamp'].iloc[holdout_start]),
                str(dataset['timestamp'].iloc[-1]),
            ]
            result['metrics']['holdout_net_return_after_cost_atr'] = (
                result['metrics']['holdout_net_atr']
            )
            if diagnostic:
                bundle = joblib.load(result['path'])
                if bundle['feature_names'] != TRAINING_FEATURE_NAMES:
                    raise SystemExit(f'{mode} diagnostic feature schema did not match the trainer schema.')
                last_probabilities = bundle['classifier'].predict_proba(features[-1:])
                classes = np.asarray(bundle['classifier'].classes_, dtype=str)
                selected = int(last_probabilities[0].argmax())
                predicted_side = str(classes[selected])
                confidence = float(last_probabilities[0, selected])
                candidate_plan = {
                    'action': predicted_side,
                    'confidence': confidence,
                    'validation_status': result['metrics']['validation_status'],
                    'production_eligible': False,
                }
                if predicted_side in {'BUY', 'SELL'}:
                    side_models = bundle['side_models'][predicted_side]
                    for name in (
                        'entry_offset_atr', 'zone_width_atr', 'stop_atr', 'target_atr'
                    ):
                        candidate_plan[name] = float(
                            side_models[name].predict(features[-1:])[0]
                        )
                print(f'{mode} diagnostic inference / candidate plan:', json.dumps(candidate_plan))
            Path(result['path']).with_suffix('.json').write_text(
                json.dumps(result['metrics'], indent=2)
            )
            print(f'{mode} execution candidate:', json.dumps(result['metrics'], indent=2))
            if diagnostic:
                print(f'{mode} diagnostic artifact stored temporarily; no production registration performed.')
            else:
                print(f'Execution model saved separately: {result["path"]}')
    print(
        f'[timing] execution dataset, training, and validation total: '
        f'{time.perf_counter() - training_started:.3f}s; {_memory_label()}'
    )
    raise SystemExit(0)

print('Label distribution:')
print(dataset['label_name'].value_counts().sort_index().to_string())

X = dataset[TRAINING_FEATURE_NAMES].values
y = dataset.label_name.values
interval_targets = dataset[['grid_interval_buy_atr', 'grid_interval_sell_atr']].values
exit_targets = dataset[[
    'swing_stop_buy_atr', 'swing_target_buy_atr',
    'swing_stop_sell_atr', 'swing_target_sell_atr',
]].values
if args.interval_only:
    result = ModelTrainer().train_intervals(
        X, interval_targets, TRAINING_FEATURE_NAMES, args.version, exit_targets
    )
    print('Interval model:', result)
    raise SystemExit(0)
wf = WalkForwardValidator().validate(X, y)
print('Walk-forward:', wf)
result = ModelTrainer().train(
    X,
    y,
    TRAINING_FEATURE_NAMES,
    args.version,
    interval_targets,
    swing_targets=exit_targets,
)
print('Training:', result)
result['metrics']['training_configuration'] = {
    'horizon': args.horizon,
    'stop_atr': args.stop_atr,
    'target_atr': args.target_atr,
    'sample_stride': args.sample_stride,
    'max_rows_per_file': args.max_rows_per_file,
}
promotion_rejections = model_promotion_rejection_reasons(wf, result['metrics'])
result['metrics']['promotion_status'] = (
    'forced' if promotion_rejections and args.force_promote
    else 'passed' if not promotion_rejections
    else 'rejected'
)
result['metrics']['forced_promotion'] = bool(promotion_rejections and args.force_promote)
result['metrics']['promotion_rejections'] = promotion_rejections
Path(result['path']).with_suffix('.json').write_text(json.dumps(result['metrics'], indent=2))
if args.candidate_only:
    result['metrics']['validation_status'] = 'passed' if not promotion_rejections else 'rejected'
    result['metrics']['promotion_status'] = 'candidate_only'
    Path(result['path']).with_suffix('.json').write_text(json.dumps(result['metrics'], indent=2))
    print(f'Candidate saved without registry changes: {result["path"]}')
    raise SystemExit(0)
ModelRegistry().register(args.version, result['metrics'])
if not promotion_rejections or args.force_promote:
    if promotion_rejections:
        print('WARNING: forcing promotion despite failed validation: ' + '; '.join(promotion_rejections))
    ModelRegistry().promote(args.version)
    print('Model promoted to models/current.joblib')
else:
    print('Model NOT promoted: ' + '; '.join(promotion_rejections))
