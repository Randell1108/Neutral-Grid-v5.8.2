"""
HMM training module - offline training with full metadata and evaluation.

This module handles ONLY training (fitting). Inference is in inference.py.

Design principles:
- Reproducible training with full provenance tracking
- Uses same feature extraction as inference (from data/features.py)
- Saves artifacts with complete metadata
- Separates training from inference (AFML-aligned)
"""

from __future__ import annotations

import logging
import hashlib
from importlib.metadata import version as package_version
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Dict, Any, cast
import numpy as np
import pandas as pd

from neutralgrid import __version__ as PIPELINE_VERSION
from neutralgrid.core.config import get_config

logger = logging.getLogger(__name__)
from neutralgrid.data.features import compute_hmm_features
from neutralgrid.data.binance_vision.store import normalize_kline_rows
from neutralgrid.data.binance_vision.validate import INTERVAL_MS
from neutralgrid.models.hmm.sequences import prepare_feature_sequences, require_tolerance_convergence, causal_posteriors
from neutralgrid.models.hmm.contracts import snapshot_hmm_runtime_config, validate_runtime_config, runtime_source_hashes, training_source_hashes
from neutralgrid.models.hmm.schema import (
    FEATURE_NAMES,
    get_feature_schema,
    infer_state_mapping,
    compute_state_groups,
)
from neutralgrid.models.hmm.uncertainty import compute_regime_uncertainty_profile
from neutralgrid.models.artifacts import (
    save_artifact,
    ArtifactMetadata,
    get_git_commit,
)


def train_hmm_global(
    per_symbol_dfs: List[pd.DataFrame],
    n_components: int = 4,
    covariance_type: str = "diag",
    n_iter: int = 200,
    tol: float = 1e-3,
    random_state: int = 7,
    min_sequence_length: int = 60,
    input_symbol_names: Optional[List[str]] = None,
    timeframe: str = "15m",
    availability_cutoff: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Train global HMM on multiple symbol sequences.

    Args:
        per_symbol_dfs: List of OHLCV DataFrames (one per symbol)
        n_components: Number of HMM states
        covariance_type: Covariance type ("diag", "full", "spherical", "tied")
        n_iter: Maximum EM iterations
        tol: Convergence tolerance
        random_state: Random seed for reproducibility
        min_sequence_length: Minimum sequence length to include
        input_symbol_names: Optional list of all input symbol names (for
            detecting symbols dropped during feature extraction / filtering)

    Returns:
        Dictionary with:
        - model: Trained GaussianHMM
        - scaler: Fitted RobustScaler
        - state_means_unscaled: Unscaled state means
        - trend_state: State index for trend regime
        - range_state: State index for range regime
        - training_stats: Statistics about training data
        - effective_n_components: n_components after direction-aware coercion
        - symbols_dropped: List of symbols dropped during filtering

    Raises:
        ValueError: If insufficient training data
    """
    from hmmlearn.hmm import GaussianHMM
    from sklearn.preprocessing import RobustScaler

    # Enforce minimum components for direction-aware mode
    _cfg = get_config()
    frozen_config = snapshot_hmm_runtime_config(_cfg)
    source_receipts = runtime_source_hashes()
    training_sources = training_source_hashes()
    if input_symbol_names is not None and (len(input_symbol_names) != len(per_symbol_dfs) or len(set(input_symbol_names)) != len(input_symbol_names)):
        raise ValueError("Input symbol names must be unique and aligned with datasets")
    available_at = pd.Timestamp(availability_cutoff or datetime.now(timezone.utc))
    if not isinstance(available_at, pd.Timestamp) or available_at.tzinfo is None:
        raise ValueError("availability_cutoff must be timezone-aware")
    if timeframe != "15m":
        raise ValueError("HMM feature/artifact contract requires timeframe 15m")
    if _cfg.hmm.direction_aware and n_components < 4:
        logger.warning(
            "HMM_DIRECTION_AWARE=True requires n_components>=4, "
            "overriding %d -> 4", n_components,
        )
        n_components = 4

    # Extract features from all sequences
    sequences: List[np.ndarray] = []
    exogenous_frames: List[pd.DataFrame] = []
    symbols_used: List[str] = []
    exogenous_columns = tuple(_cfg.hmm.exogenous_signal_columns)
    dataset_receipts: Dict[str, Any] = {}

    for i, df in enumerate(per_symbol_dfs):
        if df is None or df.empty:
            continue
        df_local = normalize_kline_rows(df)
        symbol = input_symbol_names[i] if input_symbol_names is not None else (
            str(df_local["symbol"].iloc[0]) if "symbol" in df_local else f"symbol_{i}")
        if symbol in dataset_receipts:
            raise ValueError("Repeated input symbol")
        if "symbol" in df_local and set(df_local["symbol"].astype(str)) != {symbol}:
            raise ValueError("Mixed or mismatched input symbol column")
        frame_hash = hashlib.sha256(cast(bytes, df_local.to_parquet(index=False))).hexdigest()
        complete = df_local["open_time"] + pd.Timedelta(milliseconds=INTERVAL_MS[timeframe]) <= available_at
        ready = df_local.loc[complete].reset_index(drop=True)
        segments, coverage = prepare_feature_sequences(ready, interval=timeframe, feature_fn=compute_hmm_features, min_length=min_sequence_length)
        coverage.update({"input_rows": len(df), "exact_duplicates_removed": len(df)-len(df_local),
                         "uncompleted_rows_excluded": len(df_local)-len(ready), "frame_sha256": frame_hash,
                         "hash_encoding": "normalized_frame_parquet_bytes_not_original_source_file",
                         "raw_start_utc": df_local["open_time"].iloc[0].isoformat(),
                         "raw_end_utc": df_local["open_time"].iloc[-1].isoformat()})
        dataset_receipts[symbol] = coverage
        if not segments:
            continue
        coverage.update({"used_start_utc": segments[0].frame["open_time"].iloc[0].isoformat(),
                         "used_end_utc": segments[-1].frame["open_time"].iloc[-1].isoformat(),
                         "completed_end_utc": (segments[-1].frame["open_time"].iloc[-1]+pd.Timedelta(milliseconds=INTERVAL_MS[timeframe])).isoformat()})
        symbols_used.append(symbol)
        for segment in segments:
            sequences.append(segment.values)
            if exogenous_columns:
                exog = pd.DataFrame(index=np.arange(len(segment.values)))
                for col in exogenous_columns:
                    exog[col] = pd.to_numeric(segment.frame[col], errors="coerce") if col in segment.frame else np.nan
                exogenous_frames.append(exog)

    # Stack sequences
    if len(symbols_used) < 3:
        raise ValueError(
            f"Insufficient distinct symbols for training: {len(symbols_used)} (need at least 3)"
        )

    X_stacked = np.vstack(sequences)
    lengths = [len(seq) for seq in sequences]

    # Gate 3: Boundary-safe check — verify per-symbol lengths track the
    # stacked data shape so no cross-symbol transitions are inadvertently
    # used by downstream operations (e.g. uncertainty profile, state
    # assignments).  The uncertainty profile is intentionally GLOBAL
    # (computed across all symbols combined); this assertion guards against
    # accidental length drift, not against the global-vs-per-symbol design.
    assert sum(lengths) == X_stacked.shape[0], (
        f"Sequence boundary mismatch: sum(lengths)={sum(lengths)} != "
        f"X_stacked.shape[0]={X_stacked.shape[0]}"
    )
    logger.info(
        "Boundary check OK: %d sequences, sum(lengths)=%d == stacked rows=%d",
        len(lengths), sum(lengths), X_stacked.shape[0],
    )

    if X_stacked.shape[0] < 200:
        raise ValueError(
            f"Insufficient total samples for training: {X_stacked.shape[0]} "
            f"(need at least 200)"
        )

    # Fit scaler
    scaler = RobustScaler(quantile_range=(25, 75))
    X_scaled = scaler.fit_transform(X_stacked)

    # Train HMM
    model = GaussianHMM(
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        tol=tol,
        random_state=random_state,
    )

    # Fit on multiple sequences
    model.fit(X_scaled, lengths=lengths)
    convergence = require_tolerance_convergence(model)
    validate_runtime_config(frozen_config, get_config())
    if runtime_source_hashes() != source_receipts or training_source_hashes() != training_sources:
        raise ValueError("HMM source changed during fitting")

    # Unscale state means for interpretability
    state_means_unscaled = scaler.inverse_transform(model.means_)

    # Infer state mapping (pass transmat to avoid labelling dead states as range)
    trend_state, range_state = infer_state_mapping(
        state_means_unscaled, transmat=model.transmat_
    )

    # Non-stationary uncertainty profile:
    # state-conditional moments, excess kurtosis, empirical-vs-parametric tails,
    # and low/medium/high volatility tier partition.
    # Fix 3: Boundary-safe posteriors — pass lengths so each symbol's
    # posteriors are computed with proper initial state probabilities,
    # preventing cross-symbol transition leakage.
    posteriors = model.predict_proba(X_scaled, lengths=lengths)
    state_assignments = np.asarray(np.argmax(posteriors, axis=1), dtype=int)

    exogenous_stacked = None
    if exogenous_frames:
        stacked = cast(pd.DataFrame, pd.concat(exogenous_frames, ignore_index=True))
        has_signal = bool(cast(pd.DataFrame, stacked.notna()).to_numpy().any())
        if (
            stacked.shape[0] == X_stacked.shape[0]
            and not stacked.empty
            and has_signal
        ):
            exogenous_stacked = stacked

    regime_uncertainty = compute_regime_uncertainty_profile(
        feature_matrix_unscaled=X_stacked,
        state_assignments=state_assignments,
        state_means_unscaled=state_means_unscaled,
        transmat=getattr(model, "transmat_", None),
        feature_names=list(FEATURE_NAMES),
        exogenous_signals=exogenous_stacked,
    )

    # Gate 3: Tag the uncertainty profile as a GLOBAL profile computed across
    # all symbols combined (not per-symbol).  Downstream consumers (runtime
    # tail correction, uncertainty analytics) must be aware that per-state
    # moments are averaged across symbol boundaries.
    regime_uncertainty["profile_scope"] = "global"
    regime_uncertainty["profile_scope_detail"] = (
        "Uncertainty profile computed on X_stacked (all symbols concatenated). "
        "Per-state moments reflect cross-symbol averages, not single-symbol "
        "characteristics.  This is intentional for global regime detection."
    )
    regime_uncertainty["sequence_boundary_metadata"] = {
        "num_sequences": len(lengths),
        "sequence_lengths": lengths,
        "total_rows": int(X_stacked.shape[0]),
    }

    # Fix 4: Detect symbols dropped during feature extraction / filtering
    symbols_dropped: List[str] = []
    if input_symbol_names is not None:
        symbols_used_set = set(symbols_used)
        symbols_dropped = [s for s in input_symbol_names if s not in symbols_used_set]
        if symbols_dropped:
            logger.warning(
                "train_hmm_global: %d symbol(s) dropped during filtering: %s",
                len(symbols_dropped), symbols_dropped,
            )
        else:
            logger.info(
                "train_hmm_global: all %d input symbols survived filtering",
                len(input_symbol_names),
            )

    # Training statistics
    training_stats = {
        "num_sequences": len(sequences),
        "num_symbols": len(symbols_used),
        "total_samples": X_stacked.shape[0],
        "sequence_lengths": lengths,
        "features_used": list(FEATURE_NAMES),
        "convergence_monitor": convergence,
        "runtime_config": frozen_config,
        "training_manifest": {
            "version": 1, "timeframe": timeframe, "availability_cutoff_utc": available_at.isoformat(),
            "symbols": dataset_receipts, "trained_symbols": symbols_used,
            "total_samples": int(X_stacked.shape[0]), "sequence_lengths": lengths,
            "convergence_monitor": convergence,
            "runtime_config": frozen_config, "runtime_sources": source_receipts,
            "training_sources": training_sources,
            "fit_feature_sha256": hashlib.sha256(np.asarray(X_stacked, dtype="<f8", order="C").tobytes()).hexdigest(),
            "fit_feature_encoding": {"dtype": "<f8", "order": "C", "shape": list(X_stacked.shape)},
            "library_versions": {name: package_version(name) for name in ("numpy", "pandas", "scikit-learn", "hmmlearn", "scipy", "joblib")},
            "pipeline_version": PIPELINE_VERSION, "code_commit": get_git_commit(),
        },
        "non_stationary_mode": {
            "rolling_window_training": True,
            "adaptive_transitions": bool(_cfg.hmm.adaptive_transitions),
            "adaptive_transition_window": int(_cfg.hmm.adaptive_transition_window),
            "adaptive_transition_weight": float(_cfg.hmm.adaptive_transition_weight),
            "tail_adjusted_posteriors": bool(_cfg.hmm.tail_correction_enabled),
            "cornish_fisher_var": True,
            "kurtosis_aware_tiers": True,
        },
        "volatility_tiers": regime_uncertainty.get("volatility_tiers", {}),
    }

    return {
        "model": model,
        "scaler": scaler,
        "state_means_unscaled": state_means_unscaled,
        "trend_state": trend_state,
        "range_state": range_state,
        "training_stats": training_stats,
        "symbols_used": symbols_used,
        "regime_uncertainty": regime_uncertainty,
        "effective_n_components": n_components,
        "symbols_dropped": symbols_dropped,
    }


def _walk_forward_bar_pass(
    *,
    pass_mode: str,
    bar_range: np.ndarray,
    bar_trend: np.ndarray,
    bar_range_agg: np.ndarray,
    bar_trend_agg: np.ndarray,
    range_prob_threshold: float,
    trend_prob_threshold: float,
    range_dominance_min: float,
    dominance_eps: float,
) -> np.ndarray:
    """Compute per-bar pass/fail matching the runtime gate logic.

    This mirrors the pass-mode branching in ``RegimeValidator.check_hmm_regime``
    (regime_validator.py) so that walk-forward evaluation tests exactly the
    same semantics as the production gate.

    Supported modes:
    - ``hard``: single-state range_prob >= threshold AND trend_prob <= threshold.
    - ``dominance``: range_dominance(agg) >= min AND trend_prob_agg <= threshold.
    - ``soft``: always passes (downstream uses continuous regime_conf).
    - ``hybrid``: hard AND utility (utility unavailable in walk-forward, so
      degrades to hard-threshold only with a warning).
    - ``utility``: utility-only (unavailable in walk-forward, always passes
      with a warning).
    """
    n = bar_range.shape[0]

    if pass_mode == "soft":
        return np.ones(n, dtype=bool)

    if pass_mode == "dominance":
        bar_dominance = bar_range_agg / (bar_range_agg + bar_trend_agg + dominance_eps)
        return (bar_dominance >= range_dominance_min) & (bar_trend_agg <= trend_prob_threshold)

    if pass_mode == "utility":
        # Utility scoring requires grid params unavailable during walk-forward;
        # pass unconditionally so the walk-forward result reflects data quality
        # without masking it behind missing grid assumptions.
        return np.ones(n, dtype=bool)

    if pass_mode == "hybrid":
        # Hybrid = hard AND utility.  Utility is unavailable here, so degrade
        # to hard-threshold only (conservative: the hard gate is stricter than
        # "always pass" from the utility leg).
        return (bar_range >= range_prob_threshold) & (bar_trend <= trend_prob_threshold)

    # Default: "hard"
    return (bar_range >= range_prob_threshold) & (bar_trend <= trend_prob_threshold)


def _equal_symbol_mean(values: List[float], symbols: List[int], rows: List[int]) -> float:
    """Pool bars within each symbol, then give each evaluated symbol one vote."""
    return float(np.mean([
        np.average([value for value, label in zip(values, symbols) if label == symbol],
                   weights=[count for count, label in zip(rows, symbols) if label == symbol])
        for symbol in sorted(set(symbols))
    ]))


def walk_forward_evaluate(
    per_symbol_dfs: List[pd.DataFrame],
    n_splits: int = 3,
    n_components: int = 4,
    covariance_type: str = "diag",
    n_iter: int = 200,
    tol: float = 1e-3,
    random_state: int = 7,
    range_prob_threshold: Optional[float] = None,
    trend_prob_threshold: Optional[float] = None,
    timeframe: str = "15m",
    availability_cutoff: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Walk-forward diagnostic of static-base HMM regime admission.

    Splits data temporally, trains on earlier folds, evaluates on later folds.
    Uses causal features/filtering and training-only scalers. This admission
    diagnostic does not establish predictive skill or model the full adaptive,
    temperature-scaled, tail-adjusted production inference path.
    Each test segment starts from the fitted initial-state distribution;
    the diagnostic does not carry a filtered training-prefix state forward.

    Gate 2 alignment: pass criteria now match the production gate in
    ``regime_validator.py`` for ALL pass modes (hard, dominance, soft,
    hybrid, utility), not just hard-threshold.  When ``pass_mode`` is
    ``dominance``, aggregated state-group probabilities are used.

    Args:
        per_symbol_dfs: List of OHLCV DataFrames per symbol
        n_splits: Number of time-ordered splits
        n_components: HMM components
        covariance_type: HMM covariance type
        n_iter: Max EM iterations
        tol: Convergence tolerance
        random_state: Random seed
        range_prob_threshold: Min range_prob to pass (default: config.HMM_RANGE_PROB_MIN)
        trend_prob_threshold: Max trend_prob to pass (default: config.HMM_TREND_PROB_MAX)

    Returns:
        Dictionary with:
        - num_splits: Number of evaluation splits
        - mean_pass_rate: Average pass rate across splits
        - std_pass_rate: Std dev of pass rates
        - mean_range_prob: Mean range probability on test sets
        - mean_trend_prob: Mean trend probability on test sets
        - pass_mode: Which pass mode was used for evaluation
        - splits: Per-split metrics
    """
    from hmmlearn.hmm import GaussianHMM
    from sklearn.preprocessing import RobustScaler

    # Read thresholds from config to match production gate (regime_validator.py)
    _cfg = get_config()
    frozen_config = snapshot_hmm_runtime_config(_cfg)
    available_at = pd.Timestamp(availability_cutoff or datetime.now(timezone.utc))
    if not isinstance(available_at, pd.Timestamp) or available_at.tzinfo is None or timeframe != "15m":
        raise ValueError("Walk-forward requires aware availability cutoff and timeframe 15m")
    step = pd.Timedelta(milliseconds=INTERVAL_MS[timeframe])
    if range_prob_threshold is None:
        range_prob_threshold = float(_cfg.hmm.range_prob_min)
    if trend_prob_threshold is None:
        trend_prob_threshold = float(_cfg.hmm.trend_prob_max)

    # Gate 2: Read pass_mode from config — same source as regime_validator.py
    pass_mode = str(_cfg.hmm.pass_mode).lower()
    range_dominance_min = float(_cfg.hmm.range_dominance_min)
    dominance_eps = float(_cfg.hmm.dominance_eps)
    soft_gating = bool(_cfg.hmm.soft_gating)

    # Soft gating overrides pass_mode (same precedence as regime_validator.py)
    effective_pass_mode = "soft" if soft_gating else pass_mode

    if effective_pass_mode in ("utility", "hybrid"):
        logger.info(
            "Walk-forward using pass_mode=%s: utility scoring is unavailable "
            "during walk-forward (no grid params); %s",
            effective_pass_mode,
            "degrading to hard-threshold" if effective_pass_mode == "hybrid"
            else "passing unconditionally for utility leg",
        )

    logger.info(
        "Walk-forward evaluation: effective_pass_mode=%s, "
        "range_prob_threshold=%.4f, trend_prob_threshold=%.4f, "
        "range_dominance_min=%.4f",
        effective_pass_mode, range_prob_threshold, trend_prob_threshold,
        range_dominance_min,
    )

    # ── Within-symbol temporal splits ──────────────────────────────────────
    # For each symbol, compute features and keep in temporal order.
    # Each fold splits every symbol at a temporal boundary: early -> train,
    # late -> test.  This tests within-symbol drift, not cross-symbol
    # generalization.

    symbol_features = []
    coverage_reports = []
    seen_symbols = set()

    for df in per_symbol_dfs:
        if df is None or df.empty:
            continue
        normalized = normalize_kline_rows(df)
        if "symbol" in normalized:
            identities = set(normalized["symbol"].astype(str))
            if len(identities) != 1 or identities & seen_symbols:
                raise ValueError("Mixed or repeated walk-forward symbol identity")
            seen_symbols.update(identities)
        ready = normalized.loc[normalized["open_time"] + step <= available_at].reset_index(drop=True)
        segments, coverage = prepare_feature_sequences(ready, interval=timeframe, feature_fn=compute_hmm_features)
        coverage["uncompleted_rows_excluded"] = len(normalized)-len(ready)
        coverage_reports.append(coverage)
        if sum(len(s.values) for s in segments) >= 60:
            symbol_features.append(segments)

    empty_result: Dict[str, Any] = {
        "num_splits": 0,
        "mean_pass_rate": 0.0,
        "std_pass_rate": 0.0,
        "mean_range_prob": 0.0,
        "mean_trend_prob": 0.0,
        "pass_mode": effective_pass_mode,
        "splits": [],
        "metric_definition": "causal_regime_admission_rate_not_predictive_accuracy",
        "weighting": "equal_symbol_then_equal_fold; bars_weighted_within_symbol",
        "coverage": coverage_reports,
    }

    if len(symbol_features) < 3:
        return empty_result

    split_results: List[Dict[str, Any]] = []
    first = min(s.frame["open_time"].iloc[0] + step for group in symbol_features for s in group)
    last = max(s.frame["open_time"].iloc[-1] + step for group in symbol_features for s in group)

    for fold in range(n_splits):
        # Expanding split ratio: fold 0 -> 50/50, fold 1 -> 66/33, ...
        train_frac = (fold + 1) / (n_splits + 1)

        train_seqs: List[np.ndarray] = []
        test_seqs: List[np.ndarray] = []
        test_symbols: List[int] = []
        train_times, test_times = [], []
        trained_symbols = 0
        cutoff = first + (last-first)*train_frac
        for symbol_index, group in enumerate(symbol_features):
            has_train = False
            group_tests = []
            group_test_times = []
            for segment in group:
                completed = segment.frame["open_time"] + step
                before = np.asarray(completed <= cutoff, dtype=bool)
                after = ~before
                if int(before.sum()) >= 30:
                    train_seqs.append(segment.values[before])
                    train_times.append(completed.loc[before].iloc[-1])
                    has_train = True
                if int(after.sum()) >= 10:
                    group_tests.append(segment.values[after])
                    group_test_times.append(completed.loc[after].iloc[0])
            # This diagnostic reports only symbols represented in the fit.
            if has_train:
                test_seqs.extend(group_tests)
                test_times.extend(group_test_times)
                test_symbols.extend([symbol_index]*len(group_tests))
            trained_symbols += int(has_train)

        if trained_symbols < 3 or len(test_seqs) < 1:
            continue

        # Stack training sequences
        X_train = np.vstack(train_seqs)
        train_lengths = [len(s) for s in train_seqs]

        if X_train.shape[0] < 100:
            continue

        # Fit scaler and model on train set
        scaler = RobustScaler(quantile_range=(25, 75))
        X_train_scaled = scaler.fit_transform(X_train)

        model = GaussianHMM(
            n_components=n_components,
            covariance_type=covariance_type,
            n_iter=n_iter,
            tol=tol,
            random_state=random_state,
        )
        model.fit(X_train_scaled, lengths=train_lengths)
        convergence = require_tolerance_convergence(model)
        validate_runtime_config(frozen_config, get_config())

        # Infer state mapping (pass transmat to avoid labelling dead states)
        state_means_unscaled = scaler.inverse_transform(model.means_)
        trend_state, range_state = infer_state_mapping(
            state_means_unscaled, transmat=model.transmat_
        )

        # Gate 2: Compute state groups for aggregated probabilities
        # (mirrors inference.py HMMRegimePredictor.__init__)
        groups = compute_state_groups(state_means_unscaled)
        range_states = groups["range_states"]
        trend_states = groups["trend_states"]

        # Evaluate on test sequences (later portion of each symbol)
        # Compute per-bar pass rates across the FULL test sequence,
        # not just the last bar, for an admission diagnostic.
        range_probs: List[float] = []
        trend_probs: List[float] = []
        range_probs_agg_list: List[float] = []
        trend_probs_agg_list: List[float] = []
        dominance_list: List[float] = []
        passes: List[float] = []

        for X_test in test_seqs:
            if X_test.shape[0] < 10:
                continue
            X_test_scaled = scaler.transform(X_test)
            posteriors = causal_posteriors(model, np.asarray(X_test_scaled, dtype=float))

            # Per-bar single-state probabilities
            bar_range = posteriors[:, range_state]
            bar_trend = posteriors[:, trend_state]

            # Per-bar aggregated state-group probabilities
            bar_range_agg = np.sum(posteriors[:, range_states], axis=1)
            bar_trend_agg = np.sum(posteriors[:, trend_states], axis=1)

            # Per-bar dominance (for diagnostics)
            bar_dominance = bar_range_agg / (bar_range_agg + bar_trend_agg + dominance_eps)

            # Apply configured admission thresholds to static-base posteriors.
            bar_pass = _walk_forward_bar_pass(
                pass_mode=effective_pass_mode,
                bar_range=bar_range,
                bar_trend=bar_trend,
                bar_range_agg=bar_range_agg,
                bar_trend_agg=bar_trend_agg,
                range_prob_threshold=range_prob_threshold,
                trend_prob_threshold=trend_prob_threshold,
                range_dominance_min=range_dominance_min,
                dominance_eps=dominance_eps,
            )

            range_probs.append(float(np.mean(bar_range)))
            trend_probs.append(float(np.mean(bar_trend)))
            range_probs_agg_list.append(float(np.mean(bar_range_agg)))
            trend_probs_agg_list.append(float(np.mean(bar_trend_agg)))
            dominance_list.append(float(np.mean(bar_dominance)))
            passes.append(float(np.mean(bar_pass)))

        if not passes:
            continue

        fold_metrics: Dict[str, Any] = {
            "fold": fold,
            "train_frac": round(train_frac, 3),
            "train_sequences": len(train_seqs),
            "test_sequences": len(test_seqs),
            "n_train": len(X_train), "n_test": sum(len(s) for s in test_seqs),
            "train_end_utc": max(train_times).isoformat(),
            "test_start_utc": min(test_times).isoformat(),
            "timestamp_basis": "completed_at", "shared_cutoff_utc": cutoff.isoformat(),
            "convergence_monitor": convergence,
            "evaluated_symbols": len(set(test_symbols)),
            "weighting": "equal_symbol; bars_weighted_within_symbol",
            "pass_rate": _equal_symbol_mean(passes, test_symbols, [len(s) for s in test_seqs]),
            "mean_range_prob": _equal_symbol_mean(range_probs, test_symbols, [len(s) for s in test_seqs]),
            "mean_trend_prob": _equal_symbol_mean(trend_probs, test_symbols, [len(s) for s in test_seqs]),
            "mean_range_prob_agg": _equal_symbol_mean(range_probs_agg_list, test_symbols, [len(s) for s in test_seqs]),
            "mean_trend_prob_agg": _equal_symbol_mean(trend_probs_agg_list, test_symbols, [len(s) for s in test_seqs]),
            "mean_range_dominance": _equal_symbol_mean(dominance_list, test_symbols, [len(s) for s in test_seqs]),
            "pass_mode": effective_pass_mode,
            "range_states": range_states,
            "trend_states": trend_states,
        }
        split_results.append(fold_metrics)

    if not split_results:
        return empty_result

    pass_rates = [s["pass_rate"] for s in split_results]
    range_probs_all = [s["mean_range_prob"] for s in split_results]
    trend_probs_all = [s["mean_trend_prob"] for s in split_results]

    return {
        "num_splits": len(split_results),
        "mean_pass_rate": float(np.mean(pass_rates)),
        "std_pass_rate": float(np.std(pass_rates)),
        "mean_range_prob": float(np.mean(range_probs_all)),
        "mean_trend_prob": float(np.mean(trend_probs_all)),
        "pass_mode": effective_pass_mode,
        "splits": split_results,
        "metric_definition": "causal_regime_admission_rate_not_predictive_accuracy",
        "weighting": "equal_symbol_then_equal_fold; bars_weighted_within_symbol",
        "coverage": coverage_reports,
    }


def save_trained_model(
    artifact_dir: Path,
    model: Any,
    scaler: Any,
    state_means_unscaled: np.ndarray,
    trend_state: int,
    range_state: int,
    training_stats: Dict[str, Any],
    symbols_used: List[str],
    training_window: Optional[Dict[str, str]] = None,
    eval_metrics: Optional[Dict[str, Any]] = None,
    version: Optional[str] = None,
    canonical_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Save trained HMM model with complete metadata.

    Args:
        artifact_dir: Directory to save artifacts
        model: Trained HMM model
        scaler: Fitted scaler
        state_means_unscaled: Unscaled state means
        trend_state: Trend state index
        range_state: Range state index
        training_stats: Training statistics
        symbols_used: List of symbols in training set
        training_window: Optional dict with start_utc and end_utc
        eval_metrics: Optional evaluation metrics
        version: Optional version string (default: timestamp)
        canonical_metadata: Optional canonical provenance dict.  When
            provided, its fields are merged into the artifact metadata
            for truthful audit: ``selection_time_utc``,
            ``target_end_utc``, ``common_start_utc``, ``common_end_utc``,
            ``timestamp_basis``, ``accepted_symbols``, ``probe_count``,
            ``accepted_count``, ``trained_count``, ``canonical_source``,
            ``frozen_slice_dir``.

    Returns:
        Path to artifact directory
    """
    # Generate version if not provided
    if version is None:
        version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # Record effective_n_components from the model itself, not the caller's
    # requested value (they may differ if e.g. direction_aware override applied).
    effective_n_components = int(model.n_components)

    # Extract model parameters
    model_params = {
        "n_components": effective_n_components,
        "covariance_type": str(model.covariance_type),
        "n_iter": int(model.n_iter),
        "tol": float(model.tol),
        "random_state": int(model.random_state) if model.random_state is not None else None,
        "effective_n_components": effective_n_components,
    }

    # Create metadata
    _cfg = get_config()
    frozen_config = training_stats.get("runtime_config")
    validate_runtime_config(frozen_config, _cfg)
    manifest = training_stats.get("training_manifest")
    if not isinstance(manifest, dict) or manifest.get("runtime_sources") != runtime_source_hashes() or manifest.get("training_sources") != training_source_hashes():
        raise ValueError("HMM fitted source receipt differs before artifact publication")
    canonical_section = dict(canonical_metadata) if canonical_metadata is not None else None
    if canonical_section is not None:
        canonical_section["trained_symbols"] = list(symbols_used)
        canonical_section["trained_count"] = len(symbols_used)
        canonical_section = {key: str(value) if isinstance(value, Path) else value for key, value in canonical_section.items()}
    metadata = ArtifactMetadata(
        artifact_version=version,
        trained_at_utc=datetime.now(timezone.utc).isoformat(),
        pipeline_version=PIPELINE_VERSION,
        code_commit=get_git_commit(),
        training_start_utc=training_window.get("start_utc") if training_window else None,
        training_end_utc=training_window.get("end_utc") if training_window else None,
        symbols_used=symbols_used,
        num_sequences=training_stats.get("num_sequences"),
        total_samples=training_stats.get("total_samples"),
        features=list(FEATURE_NAMES),
        timeframes_used=["15m"],
        transform_type="RobustScaler",
        transform_params={"quantile_range": [25, 75]},
        feature_schema=_cfg.hmm.feature_schema,
        model_type="GaussianHMM",
        model_params=model_params,
        eval_metrics=eval_metrics,
        state_mapping={"range": range_state, "trend": trend_state},
        hmm_contract_version=1,
        canonical_metadata=canonical_section,
        training_manifest=manifest,
    )

    # Get feature schema
    feature_schema = get_feature_schema()
    feature_schema["runtime_config"] = frozen_config

    # Add training stats to schema
    feature_schema["training_stats"] = training_stats

    # Save artifact
    artifact_path = save_artifact(
        artifact_dir=artifact_dir,
        model=model,
        scaler=scaler,
        metadata=metadata,
        feature_schema=feature_schema,
        eval_metrics=eval_metrics,
        state_means_unscaled=state_means_unscaled,
    )

    return artifact_path


async def train_from_market_data(
    client,
    symbols: List[str],
    artifact_dir: Path,
    timeframe: str = "15m",
    limit: int = 500,
    n_components: int = 4,
    covariance_type: str = "diag",
    n_iter: int = 200,
    tol: float = 1e-3,
    random_state: int = 7,
    cache_dir: Optional[Path] = None,
    version: Optional[str] = None,
    override_datasets: Optional[Dict[str, pd.DataFrame]] = None,
    _btc_df: Optional[pd.DataFrame] = None,  # DEPRECATED: kept for signature compat
    canonical_mode: bool = False,
    canonical_metadata: Optional[Dict[str, Any]] = None,
) -> tuple[Path, Dict[str, pd.DataFrame]]:
    """
    Complete training pipeline: fetch data, train model, save artifact.

    This is the main entry point for offline training.

    Args:
        client: Binance API client
        symbols: List of symbols to train on
        artifact_dir: Directory to save trained model
        timeframe: Timeframe to use (default: "15m")
        limit: Number of bars per symbol
        n_components: Number of HMM states
        covariance_type: HMM covariance type
        n_iter: Maximum EM iterations
        tol: Convergence tolerance
        random_state: Random seed
        cache_dir: Optional cache directory for fetched data
        version: Optional version string
        override_datasets: Optional pre-fetched datasets keyed by symbol
        _btc_df: DEPRECATED — kept for signature compat
        canonical_mode: When True, ALL requested symbols must be present
            in override_datasets and survive filtering.  No fallback to
            fetch_training_dataset() for missing symbols.  Raises
            ValueError if any symbol is missing or dropped.

    Returns:
        Tuple of (artifact_path, datasets dict)

    Example:
        >>> from api.binance_client import BinanceClient
        >>> client = BinanceClient()
        >>> artifact_path = await train_from_market_data(
        ...     client,
        ...     symbols=["BTCUSDT", "ETHUSDT", "ADAUSDT"],
        ...     artifact_dir=Path("artifacts/hmm/rolling_180d_20260215_120000"),
        ...     limit=500,
        ... )
        >>> print(f"Model saved to: {artifact_path}")
    """
    if timeframe != "15m":
        raise ValueError("HMM feature/artifact contract requires timeframe 15m")
    from neutralgrid.data.market_data import fetch_training_dataset

    # Fix 1: canonical_mode — fail closed if any accepted symbol is missing
    if canonical_mode:
        if not override_datasets:
            raise ValueError(
                "canonical_mode=True requires override_datasets to be provided"
            )
        missing = [s for s in symbols if s not in override_datasets]
        if missing:
            raise ValueError(
                f"Canonical mode: {len(missing)} symbol(s) missing from "
                f"override_datasets: {missing}"
            )
        datasets = {s: override_datasets[s] for s in symbols}
        logger.info(
            "Canonical mode: all %d symbols present in frozen slice",
            len(symbols),
        )
    elif override_datasets and set(symbols).issubset(override_datasets.keys()):
        datasets = {s: override_datasets[s] for s in symbols if s in override_datasets}
        logger.info("Using %d pre-fetched dataset(s), skipping API fetch", len(datasets))
    else:
        # Fetch training data
        logger.info("Fetching training data for %d symbols...", len(symbols))
        datasets = await fetch_training_dataset(
            client=client,
            symbols=symbols,
            timeframe=timeframe,
            limit=limit,
            cache_dir=cache_dir,
            strict=True,
        )

        logger.info("Fetched %d symbols successfully", len(datasets))

        # Merge override datasets (e.g. extended BTC history from Binance Vision)
        if override_datasets:
            for sym, df_override in override_datasets.items():
                datasets[sym] = df_override
            logger.info("Applied %d dataset override(s)", len(override_datasets))

    # Train model
    logger.info("Training HMM model...")
    available_at = datetime.now(timezone.utc)
    if canonical_mode and canonical_metadata is not None and canonical_metadata.get("selection_time_utc"):
        selected = pd.Timestamp(canonical_metadata["selection_time_utc"])
        if not isinstance(selected, pd.Timestamp) or selected.tzinfo is None or selected > cast(pd.Timestamp, pd.Timestamp(available_at)):
            raise ValueError("Canonical selection time must be aware and no later than fitting")
        available_at = selected.to_pydatetime()
    dfs = list(datasets.values())
    result = train_hmm_global(
        per_symbol_dfs=dfs,
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        tol=tol,
        random_state=random_state,
        input_symbol_names=list(datasets.keys()),
        timeframe=timeframe,
        availability_cutoff=available_at,
    )

    logger.info("Training complete: %d sequences, %d total samples",
                result['training_stats']['num_sequences'],
                result['training_stats']['total_samples'])

    # Fix 4: Check if symbols were dropped during training
    dropped = result.get("symbols_dropped", [])
    if dropped:
        if canonical_mode:
            raise ValueError(
                f"Canonical mode: trained basket ({len(result['symbols_used'])}) "
                f"!= accepted basket ({len(symbols)}). "
                f"Dropped: {dropped}"
            )
        else:
            logger.warning(
                "Symbols dropped during training: %s (trained %d / requested %d)",
                dropped, len(result['symbols_used']), len(symbols),
            )

    # Fix 2: Use effective n_components (after direction-aware coercion)
    effective_n_components = result.get("effective_n_components", n_components)
    if effective_n_components != n_components:
        logger.info(
            "Effective n_components after direction-aware coercion: %d",
            effective_n_components,
        )

    # Walk-forward evaluation — use effective n_components, not caller's
    logger.info("Running walk-forward evaluation...")
    eval_metrics = walk_forward_evaluate(
        per_symbol_dfs=dfs,
        n_splits=3,
        n_components=effective_n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        tol=tol,
        random_state=random_state,
        timeframe=timeframe,
        availability_cutoff=available_at,
    )
    regime_uncertainty = result.get("regime_uncertainty")
    if regime_uncertainty:
        eval_metrics = dict(eval_metrics)
        eval_metrics["regime_uncertainty"] = regime_uncertainty

    logger.info("Evaluation complete: %d splits, mean_pass_rate=%.2f%%",
                eval_metrics['num_splits'],
                eval_metrics['mean_pass_rate'] * 100)

    # Determine training window using open_time exclusively so the
    # declared timestamp basis is consistent ("open_time" for both
    # start and end).  Previously end used close_time which mixed
    # two different timestamp semantics.
    manifest = result["training_stats"]["training_manifest"]
    receipts = [manifest["symbols"][symbol] for symbol in result["symbols_used"]]
    training_window = {
        "start_utc": min(item["used_start_utc"] for item in receipts),
        "end_utc": max(item["used_end_utc"] for item in receipts),
        "timestamp_basis": "open_time",
    }

    # Save artifact
    logger.info("Saving artifact to %s...", artifact_dir)
    artifact_path = save_trained_model(
        artifact_dir=artifact_dir,
        model=result["model"],
        scaler=result["scaler"],
        state_means_unscaled=result["state_means_unscaled"],
        trend_state=result["trend_state"],
        range_state=result["range_state"],
        training_stats=result["training_stats"],
        symbols_used=result["symbols_used"],
        training_window=training_window,
        eval_metrics=eval_metrics,
        version=version,
        canonical_metadata=canonical_metadata,
    )

    logger.info("Model saved successfully to: %s", artifact_path)

    return artifact_path, datasets
