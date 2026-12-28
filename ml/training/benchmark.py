"""3개 평가 트랙 × 최대 8종(규칙·비지도·선형·GBDT 3종 Optuna·PyTorch·GBDT 블렌드) 벤치마크.

실행 예시:
    python -m ml.training.benchmark

평가 트랙 구성:
1) ulb_real_world        : 실제 유럽 카드 사기 284,807건 (전체 행 100% 학습/검증/테스트)
2) paysim_strict_pre_tx  : PaySim 송금·인출 277만 건 (사전 잔액·행동 피처 20개)
3) paysim_behavior_only  : PaySim 잔액·날짜 드리프트 피처 배제 Ablation (행동·시간·금액 12개)

공정 비교 원칙:
- 모든 하이퍼파라미터 탐색(Optuna), 조기 종료, 임계치(F1·비용) 탐색, 블렌드 가중치 최적화,
  최종 우승 모델 선정은 오직 검증셋(VAL)만 사용합니다. 테스트셋(TEST)은 최종 평가 1회만 수행합니다.
"""

from __future__ import annotations

import gc
import json
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.evaluation.metrics import (
    benchmark_single_row_latency,
    compute_classification_metrics,
    find_optimal_thresholds,
)
from ml.training.pytorch_model import PyTorchFraudClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
ARTIFACTS_DIR = REPO_ROOT / "docs" / "artifacts"
BENCHMARK_JSON_PATH = ARTIFACTS_DIR / "phase2_benchmark_results.json"
MANIFEST_JSON_PATH = MODELS_DIR / "registry_manifest.json"

# 잔액 기반 시뮬레이터 아티팩트와 day_of_month(절대 날짜 드리프트 PSI=11.27)를 모두 뺀 12개 피처
PAYSIM_BEHAVIOR_ONLY_FEATURES = [
    "type_is_transfer",
    "amount",
    "amount_log1p",
    "hour_of_day",
    "is_night_hour",
    "hour_sin",
    "hour_cos",
    "orig_prior_tx_count",
    "dest_prior_tx_count",
    "dest_prior_amount_sum_log1p",
    "dest_prior_mean_amount_log1p",
    "amount_vs_train_type_median",
]

RANDOM_SEED = 42


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _stratified_subsample(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_neg: int,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(neg_idx) > max_neg:
        neg_idx = rng.choice(neg_idx, size=max_neg, replace=False)
    keep = np.sort(np.concatenate([pos_idx, neg_idx]))
    return X[keep], y[keep]


def _rule_score_ulb(X: np.ndarray, feature_cols: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(feature_cols)}
    v17 = X[:, idx["V17"]]
    v14 = X[:, idx["V14"]]
    v12 = X[:, idx["V12"]]
    night = X[:, idx["is_night_hour"]]
    amt_z = X[:, idx["amount_zscore_train"]]

    score = (
        0.35 * (v17 < -2.0).astype(np.float32)
        + 0.30 * (v14 < -2.5).astype(np.float32)
        + 0.20 * (v12 < -2.5).astype(np.float32)
        + 0.10 * (night == 1).astype(np.float32)
        + 0.05 * (amt_z > 2.0).astype(np.float32)
    )
    tie_break = 0.01 * np.clip(-(v17 + v14 + v12) / 30.0, 0.0, 1.0)
    return np.clip(score + tie_break, 0.0, 1.0).astype(np.float32)


def _rule_score_paysim(X: np.ndarray, feature_cols: list[str], *, use_balance: bool) -> np.ndarray:
    idx = {c: i for i, c in enumerate(feature_cols)}
    amt_log = X[:, idx["amount_log1p"]]
    is_tr = X[:, idx["type_is_transfer"]]
    night = X[:, idx["is_night_hour"]]
    med_ratio = X[:, idx["amount_vs_train_type_median"]]

    base = (
        0.30 * (med_ratio >= 3.0).astype(np.float32)
        + 0.25 * (is_tr == 1).astype(np.float32)
        + 0.15 * (night == 1).astype(np.float32)
        + 0.10 * (amt_log >= np.log1p(500_000)).astype(np.float32)
    )
    if use_balance:
        drain = X[:, idx["exact_drain_request"]]
        base = 0.55 * drain + 0.45 * base
    tie_break = 0.02 * np.clip(amt_log / 20.0, 0.0, 1.0)
    return np.clip(base + tie_break, 0.0, 1.0).astype(np.float32)


def _tune_lightgbm_optuna(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    n_trials: int,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    sampler = optuna.samplers.TPESampler(seed=seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 95),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.10, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 25.0, log=True),
        }
        model = lgb.LGBMClassifier(
            n_estimators=700,
            metric="average_precision",
            subsample_freq=1,
            n_jobs=4,
            random_state=seed,
            verbose=-1,
            **params,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        val_prob = model.predict_proba(X_va)[:, 1]
        return float(average_precision_score(y_va, val_prob))

    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


def _tune_xgboost_optuna(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    n_trials: int,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    sampler = optuna.samplers.TPESampler(seed=seed + 17)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.10, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
            "max_delta_step": trial.suggest_float("max_delta_step", 0.0, 5.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 25.0, log=True),
        }
        model = xgb.XGBClassifier(
            n_estimators=700,
            tree_method="hist",
            eval_metric="logloss",
            early_stopping_rounds=40,
            n_jobs=4,
            random_state=seed,
            **params,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        val_prob = model.predict_proba(X_va)[:, 1]
        return float(average_precision_score(y_va, val_prob))

    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


def _tune_catboost_optuna(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    n_trials: int,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    sampler = optuna.samplers.TPESampler(seed=seed + 31)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "depth": trial.suggest_int("depth", 4, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 25.0, log=True),
        }
        model = CatBoostClassifier(
            iterations=600,
            loss_function="Logloss",
            eval_metric="PRAUC",
            thread_count=4,
            random_seed=seed,
            verbose=0,
            **params,
        )
        model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=40, verbose=False)
        val_prob = model.predict_proba(X_va)[:, 1]
        return float(average_precision_score(y_va, val_prob))

    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


def _optimize_blend_weights(
    y_val: np.ndarray,
    p_lgb: np.ndarray,
    p_xgb: np.ndarray,
    p_cb: np.ndarray,
) -> tuple[float, float, float, float]:
    best_ap = -1.0
    best_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    steps = np.linspace(0.0, 1.0, 21)
    for w1 in steps:
        for w2 in steps:
            if w1 + w2 > 1.0 + 1e-9:
                continue
            w3 = max(0.0, 1.0 - w1 - w2)
            blend = w1 * p_lgb + w2 * p_xgb + w3 * p_cb
            ap = float(average_precision_score(y_val, blend))
            if ap > best_ap:
                best_ap = ap
                best_w = (float(w1), float(w2), float(w3))
    return best_w[0], best_w[1], best_w[2], best_ap


def _evaluate_and_log(
    *,
    track_name: str,
    model_name: str,
    family: str,
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    train_sec: float,
    latency_info: dict[str, float],
    extra_params: dict[str, Any] | None = None,
    train_note: str = "전체 Train 100% 사용",
) -> dict[str, Any]:
    val_pr_auc = float(average_precision_score(y_val, val_scores))
    thrs = find_optimal_thresholds(y_val, val_scores, cost_fn=100.0, cost_fp=5.0)
    val_metrics = compute_classification_metrics(
        y_val,
        val_scores,
        threshold_f1=thrs["threshold_f1"],
        threshold_cost=thrs["threshold_cost"],
        cost_fn=100.0,
        cost_fp=5.0,
    )
    metrics = compute_classification_metrics(
        y_test,
        test_scores,
        threshold_f1=thrs["threshold_f1"],
        threshold_cost=thrs["threshold_cost"],
        cost_fn=100.0,
        cost_fp=5.0,
    )

    record: dict[str, Any] = {
        "model": model_name,
        "family": family,
        "val_pr_auc": round(val_pr_auc, 5),
        "val_brier_score": val_metrics["brier_score"],
        "val_ece": val_metrics["ece"],
        "val_expected_cost_per_10k_tx": val_metrics["expected_cost_per_10k_tx"],
        **metrics,
        "train_time_sec": round(train_sec, 2),
        "latency_ms": latency_info,
        "train_note": train_note,
    }
    if extra_params:
        record["best_params"] = extra_params

    with mlflow.start_run(run_name=f"{track_name}__{model_name}"):
        mlflow.log_params(
            {
                "track": track_name,
                "model": model_name,
                "family": family,
                "train_note": train_note,
                **{f"hp_{k}": v for k, v in (extra_params or {}).items()},
            }
        )
        mlflow.log_metrics(
            {
                "val_pr_auc": record["val_pr_auc"],
                "test_pr_auc": record["pr_auc"],
                "test_roc_auc": record["roc_auc"],
                "recall_at_fpr_1pct": record["recall_at_fpr_1pct"],
                "precision_at_fpr_1pct": record["precision_at_fpr_1pct"],
                "recall_at_fpr_0_5pct": record["recall_at_fpr_0_5pct"],
                "f1_at_val_threshold": record["f1_at_val_threshold"],
                "expected_cost_per_10k_tx": record["expected_cost_per_10k_tx"],
                "train_time_sec": record["train_time_sec"],
                "single_p99_ms": latency_info["p99_ms"],
            }
        )

    print(
        f"  [{model_name:22s}] val_PR={val_pr_auc:.5f} | test_PR={metrics['pr_auc']:.5f} "
        f"| ROC={metrics['roc_auc']:.5f} | Rec@1%FPR={metrics['recall_at_fpr_1pct']:.4f} "
        f"| F1={metrics['f1_at_val_threshold']:.4f} | Cost/10k={metrics['expected_cost_per_10k_tx']:.1f} "
        f"| p99={latency_info['p99_ms']:.3f}ms | {train_sec:.1f}s"
    )
    return record


def _run_track(
    *,
    track_name: str,
    data_dir: Path,
    feature_cols: list[str],
    target_col: str,
    rule_fn: Callable[[np.ndarray, list[str]], np.ndarray],
    include_pytorch: bool,
    lgb_xgb_trials: int,
    cb_trials: int,
    hpo_max_neg: int | None,
    iso_max_neg: int | None,
    pt_max_neg: int | None,
    pt_epochs: int,
    pt_hidden: int,
    pt_batch_size: int,
    pt_max_pos_weight: float,
    artifact_prefix: str,
) -> dict[str, Any]:
    print(f"\n================ [{track_name}] 벤치마크 시작 (피처 {len(feature_cols)}개) ================")
    tr_df = pd.read_parquet(data_dir / "train.parquet", columns=feature_cols + [target_col])
    va_df = pd.read_parquet(data_dir / "val.parquet", columns=feature_cols + [target_col])
    te_df = pd.read_parquet(data_dir / "test.parquet", columns=feature_cols + [target_col])

    X_train = tr_df[feature_cols].to_numpy(dtype=np.float32)
    y_train = tr_df[target_col].to_numpy(dtype=np.int8)
    X_val = va_df[feature_cols].to_numpy(dtype=np.float32)
    y_val = va_df[target_col].to_numpy(dtype=np.int8)
    X_test = te_df[feature_cols].to_numpy(dtype=np.float32)
    y_test = te_df[target_col].to_numpy(dtype=np.int8)

    del tr_df, va_df, te_df
    gc.collect()

    neg_cnt = max(1, int(len(y_train) - int(y_train.sum())))
    latency_samples = X_test[:512]
    results: list[dict[str, Any]] = []
    fitted_gbdt: dict[str, Any] = {}
    val_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}

    # 1. 도메인 규칙
    t0 = time.perf_counter()
    val_rule = rule_fn(X_val, feature_cols)
    test_rule = rule_fn(X_test, feature_cols)
    t_rule = time.perf_counter() - t0
    lat_rule = benchmark_single_row_latency(lambda x: rule_fn(x, feature_cols), latency_samples, n_iters=300)
    results.append(
        _evaluate_and_log(
            track_name=track_name,
            model_name="rule_baseline",
            family="Rule",
            y_val=y_val,
            val_scores=val_rule,
            y_test=y_test,
            test_scores=test_rule,
            train_sec=t_rule,
            latency_info=lat_rule,
            train_note="도메인 휴리스틱(학습 없음)",
        )
    )

    # 2. 비지도 IsolationForest
    if iso_max_neg is not None and neg_cnt > iso_max_neg:
        X_iso, _ = _stratified_subsample(X_train, y_train, max_neg=iso_max_neg)
        iso_note = f"결정적 샘플링(사기 전체 + 정상 {iso_max_neg:,}건)"
    else:
        X_iso = X_train
        iso_note = "전체 Train 100% 사용"

    t0 = time.perf_counter()
    iso_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", IsolationForest(n_estimators=150, contamination=0.005, n_jobs=4, random_state=RANDOM_SEED)),
        ]
    )
    iso_pipe.fit(X_iso)
    t_iso = time.perf_counter() - t0
    val_iso = _sigmoid(-iso_pipe.decision_function(X_val) * 6.0)
    test_iso = _sigmoid(-iso_pipe.decision_function(X_test) * 6.0)
    lat_iso = benchmark_single_row_latency(lambda x: iso_pipe.decision_function(x), latency_samples, n_iters=200)
    results.append(
        _evaluate_and_log(
            track_name=track_name,
            model_name="isolation_forest",
            family="Unsupervised",
            y_val=y_val,
            val_scores=val_iso,
            y_test=y_test,
            test_scores=test_iso,
            train_sec=t_iso,
            latency_info=lat_iso,
            train_note=iso_note,
        )
    )

    # 3. 선형 LogisticRegression
    t0 = time.perf_counter()
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=400, random_state=RANDOM_SEED)),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    t_lr = time.perf_counter() - t0
    val_lr = lr_pipe.predict_proba(X_val)[:, 1]
    test_lr = lr_pipe.predict_proba(X_test)[:, 1]
    lat_lr = benchmark_single_row_latency(lambda x: lr_pipe.predict_proba(x), latency_samples, n_iters=400)
    results.append(
        _evaluate_and_log(
            track_name=track_name,
            model_name="logistic_regression",
            family="Linear",
            y_val=y_val,
            val_scores=val_lr,
            y_test=y_test,
            test_scores=test_lr,
            train_sec=t_lr,
            latency_info=lat_lr,
        )
    )

    if hpo_max_neg is not None and neg_cnt > hpo_max_neg:
        X_hpo, y_hpo = _stratified_subsample(X_train, y_train, max_neg=hpo_max_neg)
    else:
        X_hpo, y_hpo = X_train, y_train

    # 4. LightGBM (Optuna, scale_pos_weight 포함 탐색 -> 전체 Train 재학습)
    t0 = time.perf_counter()
    best_lgb_params = _tune_lightgbm_optuna(X_hpo, y_hpo, X_val, y_val, n_trials=lgb_xgb_trials)
    lgb_model = lgb.LGBMClassifier(
        n_estimators=1200,
        metric="average_precision",
        subsample_freq=1,
        n_jobs=4,
        random_state=RANDOM_SEED,
        verbose=-1,
        **best_lgb_params,
    )
    lgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    t_lgb = time.perf_counter() - t0
    val_lgb = lgb_model.predict_proba(X_val)[:, 1]
    test_lgb = lgb_model.predict_proba(X_test)[:, 1]
    lat_lgb = benchmark_single_row_latency(lambda x: lgb_model.predict_proba(x), latency_samples, n_iters=400)
    fitted_gbdt["lightgbm"] = lgb_model
    val_probs["lightgbm"] = val_lgb
    test_probs["lightgbm"] = test_lgb
    results.append(
        _evaluate_and_log(
            track_name=track_name,
            model_name="lightgbm",
            family="GBDT",
            y_val=y_val,
            val_scores=val_lgb,
            y_test=y_test,
            test_scores=test_lgb,
            train_sec=t_lgb,
            latency_info=lat_lgb,
            extra_params={k: round(float(v), 5) if isinstance(v, float) else v for k, v in best_lgb_params.items()},
            train_note=f"Optuna {lgb_xgb_trials}회 탐색 후 전체 Train 100% 재학습",
        )
    )

    # 5. XGBoost (Optuna, scale_pos_weight 포함 탐색 -> 전체 Train 재학습)
    t0 = time.perf_counter()
    best_xgb_params = _tune_xgboost_optuna(X_hpo, y_hpo, X_val, y_val, n_trials=lgb_xgb_trials)
    xgb_model = xgb.XGBClassifier(
        n_estimators=1200,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=60,
        n_jobs=4,
        random_state=RANDOM_SEED,
        **best_xgb_params,
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    t_xgb = time.perf_counter() - t0
    val_xgb = xgb_model.predict_proba(X_val)[:, 1]
    test_xgb = xgb_model.predict_proba(X_test)[:, 1]
    lat_xgb = benchmark_single_row_latency(lambda x: xgb_model.predict_proba(x), latency_samples, n_iters=400)
    fitted_gbdt["xgboost"] = xgb_model
    val_probs["xgboost"] = val_xgb
    test_probs["xgboost"] = test_xgb
    results.append(
        _evaluate_and_log(
            track_name=track_name,
            model_name="xgboost",
            family="GBDT",
            y_val=y_val,
            val_scores=val_xgb,
            y_test=y_test,
            test_scores=test_xgb,
            train_sec=t_xgb,
            latency_info=lat_xgb,
            extra_params={
                **{k: round(float(v), 5) if isinstance(v, float) else v for k, v in best_xgb_params.items()},
                "best_iteration": int(xgb_model.best_iteration),
            },
            train_note=f"Optuna {lgb_xgb_trials}회 탐색 후 전체 Train 100% 재학습",
        )
    )

    # 6. CatBoost (Optuna, scale_pos_weight 포함 탐색 -> 전체 Train 재학습)
    t0 = time.perf_counter()
    best_cb_params = _tune_catboost_optuna(X_hpo, y_hpo, X_val, y_val, n_trials=cb_trials)
    cb_model = CatBoostClassifier(
        iterations=1000,
        loss_function="Logloss",
        eval_metric="PRAUC",
        thread_count=4,
        random_seed=RANDOM_SEED,
        verbose=0,
        **best_cb_params,
    )
    cb_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=60, verbose=False)
    t_cb = time.perf_counter() - t0
    val_cb = cb_model.predict_proba(X_val)[:, 1]
    test_cb = cb_model.predict_proba(X_test)[:, 1]
    lat_cb = benchmark_single_row_latency(lambda x: cb_model.predict_proba(x), latency_samples, n_iters=400)
    fitted_gbdt["catboost"] = cb_model
    val_probs["catboost"] = val_cb
    test_probs["catboost"] = test_cb
    results.append(
        _evaluate_and_log(
            track_name=track_name,
            model_name="catboost",
            family="GBDT",
            y_val=y_val,
            val_scores=val_cb,
            y_test=y_test,
            test_scores=test_cb,
            train_sec=t_cb,
            latency_info=lat_cb,
            extra_params={
                **{k: round(float(v), 5) if isinstance(v, float) else v for k, v in best_cb_params.items()},
                "best_iteration": int(cb_model.get_best_iteration()),
            },
            train_note=f"Optuna {cb_trials}회 탐색 후 전체 Train 100% 재학습",
        )
    )

    # 7. PyTorch TabularResNet (확장 학습)
    pt_model_path: str | None = None
    if include_pytorch:
        if pt_max_neg is not None and neg_cnt > pt_max_neg:
            X_pt, y_pt = _stratified_subsample(X_train, y_train, max_neg=pt_max_neg)
            pt_note = f"CPU 샘플링(사기 전체 + 정상 {pt_max_neg:,}건, {pt_epochs}에폭)"
        else:
            X_pt, y_pt = X_train, y_train
            pt_note = f"전체 Train 100% 사용 (CPU, {pt_epochs}에폭)"

        t0 = time.perf_counter()
        pt_clf = PyTorchFraudClassifier(
            in_features=len(feature_cols),
            hidden_dim=pt_hidden,
            dropout=0.25,
            lr=8e-4,
            weight_decay=3e-4,
            batch_size=pt_batch_size,
            epochs=pt_epochs,
            patience=7,
            max_pos_weight=pt_max_pos_weight,
            seed=RANDOM_SEED,
        )
        pt_clf.fit(X_pt, y_pt, X_val, y_val, verbose=False)
        t_pt = time.perf_counter() - t0
        val_pt = pt_clf.predict_proba(X_val)
        test_pt = pt_clf.predict_proba(X_test)
        lat_pt = benchmark_single_row_latency(lambda x: pt_clf.predict_proba(x), latency_samples, n_iters=200)
        results.append(
            _evaluate_and_log(
                track_name=track_name,
                model_name="pytorch_tabular_resnet",
                family="DeepLearning",
                y_val=y_val,
                val_scores=val_pt,
                y_test=y_test,
                test_scores=test_pt,
                train_sec=t_pt,
                latency_info=lat_pt,
                extra_params={"hidden_dim": pt_hidden, "epochs_ran": len(pt_clf.history), "max_pos_weight": pt_max_pos_weight},
                train_note=pt_note,
            )
        )
        if track_name == "ulb_real_world":
            save_pt = MODELS_DIR / "pytorch_ulb.pt"
            pt_clf.save(save_pt)
            pt_model_path = str(save_pt)

    # 8. GBDT 3종 블렌드 앙상블 (VAL PR-AUC 기준 가중치 탐색)
    w_l, w_x, w_c, _ = _optimize_blend_weights(y_val, val_lgb, val_xgb, val_cb)
    val_blend = w_l * val_lgb + w_x * val_xgb + w_c * val_cb
    test_blend = w_l * test_lgb + w_x * test_xgb + w_c * test_cb
    blend_p99 = round(lat_lgb["p99_ms"] * (w_l > 0) + lat_xgb["p99_ms"] * (w_x > 0) + lat_cb["p99_ms"] * (w_c > 0), 4)
    results.append(
        _evaluate_and_log(
            track_name=track_name,
            model_name="gbdt_blend_ensemble",
            family="Ensemble",
            y_val=y_val,
            val_scores=val_blend,
            y_test=y_test,
            test_scores=test_blend,
            train_sec=0.05,
            latency_info={"p50_ms": blend_p99, "p95_ms": blend_p99, "p99_ms": blend_p99, "mean_ms": blend_p99},
            extra_params={"w_lgb": round(w_l, 2), "w_xgb": round(w_x, 2), "w_cb": round(w_c, 2)},
            train_note="VAL PR-AUC 기준 3종 가중 평균",
        )
    )

    # 단일 ONNX 서빙 호환성을 위해 단일 GBDT 최고 모델과 전체(앙상블 포함) 최고 모델을 함께 기록
    def _val_rank_key(row: dict[str, Any]) -> tuple[float, float, float]:
        return (
            round(float(row["val_pr_auc"]), 5),
            -float(row["val_expected_cost_per_10k_tx"]),
            -float(row["val_brier_score"]),
        )

    gbdt_results = [r for r in results if r["family"] == "GBDT"]
    best_gbdt = max(gbdt_results, key=_val_rank_key)
    best_overall = max(results, key=_val_rank_key)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    gbdt_artifact_path = MODELS_DIR / f"best_{artifact_prefix}.joblib"
    joblib.dump(
        {
            "track": track_name,
            "model_name": best_gbdt["model"],
            "feature_cols": feature_cols,
            "target_col": target_col,
            "model": fitted_gbdt[best_gbdt["model"]],
            "threshold_f1": best_gbdt["threshold_f1"],
            "threshold_cost": best_gbdt["threshold_cost"],
        },
        gbdt_artifact_path,
    )

    print(
        f"  => [{track_name}] 단일 GBDT 선정: {best_gbdt['model']} (val_PR={best_gbdt['val_pr_auc']:.5f}, test_PR={best_gbdt['pr_auc']:.5f}) | "
        f"전체 최고: {best_overall['model']} (val_PR={best_overall['val_pr_auc']:.5f}, test_PR={best_overall['pr_auc']:.5f})"
    )

    return {
        "track": track_name,
        "feature_count": len(feature_cols),
        "feature_cols": feature_cols,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "test_fraud_count": int(y_test.sum()),
        "best_model": best_gbdt["model"],
        "best_overall_model": best_overall["model"],
        "best_gbdt_model": best_gbdt["model"],
        "best_gbdt_artifact": str(gbdt_artifact_path),
        "pytorch_artifact": pt_model_path,
        "models": results,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    mlruns_dir = REPO_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow_uri = f"sqlite:///{mlruns_dir / 'mlflow.db'}"
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("finguard-phase2-model-benchmark")

    ulb_meta = json.loads((DATA_DIR / "ulb" / "metadata.json").read_text(encoding="utf-8"))
    ps_meta = json.loads((DATA_DIR / "paysim" / "metadata.json").read_text(encoding="utf-8"))

    tracks: dict[str, Any] = {}

    tracks["ulb_real_world"] = _run_track(
        track_name="ulb_real_world",
        data_dir=DATA_DIR / "ulb",
        feature_cols=ulb_meta["feature_cols"],
        target_col=ulb_meta["target_col"],
        rule_fn=_rule_score_ulb,
        include_pytorch=True,
        lgb_xgb_trials=24,
        cb_trials=12,
        hpo_max_neg=None,
        iso_max_neg=None,
        pt_max_neg=None,
        pt_epochs=28,
        pt_hidden=192,
        pt_batch_size=512,
        pt_max_pos_weight=8.0,
        artifact_prefix="ulb",
    )
    gc.collect()

    tracks["paysim_strict_pre_tx"] = _run_track(
        track_name="paysim_strict_pre_tx",
        data_dir=DATA_DIR / "paysim",
        feature_cols=ps_meta["strict_pre_tx_features"],
        target_col=ps_meta["target_col"],
        rule_fn=lambda X, cols: _rule_score_paysim(X, cols, use_balance=True),
        include_pytorch=True,
        lgb_xgb_trials=10,
        cb_trials=6,
        hpo_max_neg=350_000,
        iso_max_neg=200_000,
        pt_max_neg=250_000,
        pt_epochs=20,
        pt_hidden=128,
        pt_batch_size=1024,
        pt_max_pos_weight=10.0,
        artifact_prefix="paysim_strict",
    )
    gc.collect()

    tracks["paysim_behavior_only"] = _run_track(
        track_name="paysim_behavior_only",
        data_dir=DATA_DIR / "paysim",
        feature_cols=PAYSIM_BEHAVIOR_ONLY_FEATURES,
        target_col=ps_meta["target_col"],
        rule_fn=lambda X, cols: _rule_score_paysim(X, cols, use_balance=False),
        include_pytorch=True,
        lgb_xgb_trials=18,
        cb_trials=10,
        hpo_max_neg=400_000,
        iso_max_neg=200_000,
        pt_max_neg=350_000,
        pt_epochs=22,
        pt_hidden=192,
        pt_batch_size=1024,
        pt_max_pos_weight=10.0,
        artifact_prefix="paysim_behavior",
    )

    payload = {
        "experiment": "finguard-phase2-model-benchmark",
        "mlflow_tracking_uri": mlflow_uri,
        "cost_assumptions": {"fn_cost": 100.0, "fp_cost": 5.0},
        "selection_metric": "val_pr_auc",
        "tracks": tracks,
    }
    BENCHMARK_JSON_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest = {
        k: {
            "best_model": v["best_model"],
            "best_overall_model": v["best_overall_model"],
            "best_gbdt_model": v["best_gbdt_model"],
            "best_gbdt_artifact": v["best_gbdt_artifact"],
            "pytorch_artifact": v["pytorch_artifact"],
            "feature_cols": v["feature_cols"],
        }
        for k, v in tracks.items()
    }
    MANIFEST_JSON_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n[전체 완료] 벤치마크 결과 JSON 저장: {BENCHMARK_JSON_PATH}")
    print(f"[전체 완료] 모델 레지스트리 매니페스트 저장: {MANIFEST_JSON_PATH}")


if __name__ == "__main__":
    main()
