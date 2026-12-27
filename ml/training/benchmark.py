"""3개 평가 트랙 × 최대 7종 모델 정량 비교 벤치마크(MLflow 추적 · Optuna 튜닝).

실행 예시:
    python -m ml.training.benchmark

평가 트랙 구성:
1) ulb_real_world        : 실제 유럽 카드 사기 284,807건 (전체 행 100% 학습/검증/테스트)
2) paysim_strict_pre_tx  : PaySim 송금·인출 277만 건 (사전 잔액·행동 피처 20개)
3) paysim_behavior_only  : PaySim 잔액 피처 완전 배제 Ablation (순수 시간·금액·과거행동 13개)

공정 비교 원칙:
- 모든 하이퍼파라미터 튜닝, 조기 종료, 임계치(F1·비용) 탐색, 최종 우승 모델 선정은
  오직 검증셋(VAL)만 사용합니다. 테스트셋(TEST)은 최종 점수 보고용으로만 1회 평가합니다.
- 모든 모델 실행은 로컬 MLflow(`mlruns/`)에 파라미터·지표·소요시간과 함께 기록됩니다.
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

# Optuna·LightGBM·Sklearn 반복 경고로 인해 벤치마크 리포트 가독성이 떨어지는 것을 방지합니다.
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
ARTIFACTS_DIR = REPO_ROOT / "docs" / "artifacts"
BENCHMARK_JSON_PATH = ARTIFACTS_DIR / "phase2_benchmark_results.json"
MANIFEST_JSON_PATH = MODELS_DIR / "registry_manifest.json"

# 잔액 기반 시뮬레이터 아티팩트를 완전히 뺀 순수 거래 행동 피처 13개
PAYSIM_BEHAVIOR_ONLY_FEATURES = [
    "type_is_transfer",
    "amount",
    "amount_log1p",
    "hour_of_day",
    "is_night_hour",
    "day_of_month",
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
    """수치 안정적인 시그모이드 변환 (룰·이상치 점수를 0~1 범위로 정규화)."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _stratified_subsample(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_neg: int,
    seed: int = RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """사기 샘플은 100% 유지하고 정상 샘플만 재현 가능하게 다운샘플링합니다."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(neg_idx) > max_neg:
        neg_idx = rng.choice(neg_idx, size=max_neg, replace=False)
    keep = np.sort(np.concatenate([pos_idx, neg_idx]))
    return X[keep], y[keep]


def _rule_score_ulb(X: np.ndarray, feature_cols: list[str]) -> np.ndarray:
    """ULB 도메인 휴리스틱 규칙 점수 (극단 V17/V14/V12 이탈 + 심야 + 금액)."""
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
    # 룰 동점이 많을 때 PR 곡선 왜곡을 줄이기 위해 연속 이탈 강도를 미세하게 가산합니다.
    tie_break = 0.01 * np.clip(-(v17 + v14 + v12) / 30.0, 0.0, 1.0)
    return np.clip(score + tie_break, 0.0, 1.0).astype(np.float32)


def _rule_score_paysim(X: np.ndarray, feature_cols: list[str], *, use_balance: bool) -> np.ndarray:
    """PaySim 도메인 휴리스틱 규칙 점수 (잔액 포함/미포함 트랙에 맞춰 분리)."""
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
    scale_pos_weight: float,
    n_trials: int,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Optuna로 검증셋(VAL) PR-AUC를 최대화하는 LightGBM 하이퍼파라미터를 탐색합니다."""
    sampler = optuna.samplers.TPESampler(seed=seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 150),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
        }
        model = lgb.LGBMClassifier(
            n_estimators=400,
            scale_pos_weight=scale_pos_weight,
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
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        val_prob = model.predict_proba(X_va)[:, 1]
        return float(average_precision_score(y_va, val_prob))

    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params)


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
    """VAL에서 임계치를 찾고 TEST 최종 지표를 계산한 뒤 MLflow에 기록합니다."""
    val_pr_auc = float(average_precision_score(y_val, val_scores))
    thrs = find_optimal_thresholds(y_val, val_scores, cost_fn=100.0, cost_fp=5.0)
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
        numeric_metrics = {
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
        mlflow.log_metrics(numeric_metrics)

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
    optuna_trials: int,
    hpo_max_neg: int | None,
    iso_max_neg: int | None,
    pt_max_neg: int | None,
    artifact_prefix: str,
) -> dict[str, Any]:
    """단일 평가 트랙에서 후보 모델들을 동일한 분할·지표로 비교합니다."""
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

    pos_cnt = max(1, int(y_train.sum()))
    neg_cnt = max(1, int(len(y_train) - pos_cnt))
    # 불균형 보정 가중치를 원본 비율 그대로 쓰되 폭주를 막기 위해 sqrt/상한을 적절히 둡니다.
    spw_raw = neg_cnt / pos_cnt
    spw_tree = min(100.0, float(spw_raw))

    latency_samples = X_test[:512]
    results: list[dict[str, Any]] = []
    fitted_gbdt: dict[str, Any] = {}

    # 1. 도메인 규칙 베이스라인 (Rule-Only)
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

    # 2. 비지도 이상탐지 (IsolationForest) — v1 기본 모델과 공정 비교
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
    # decision_function은 정상일수록 높고 이상일수록 낮으므로 부호를 뒤집어 0~1 점수로 변환합니다.
    val_iso = _sigmoid(-iso_pipe.decision_function(X_val) * 6.0)
    test_iso = _sigmoid(-iso_pipe.decision_function(X_test) * 6.0)
    lat_iso = benchmark_single_row_latency(
        lambda x: iso_pipe.decision_function(x), latency_samples, n_iters=200
    )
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

    # 3. 선형 베이스라인 (LogisticRegression)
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

    # 4. LightGBM + Optuna HPO (VAL PR-AUC 기준 탐색 후 전체 Train 재학습)
    if hpo_max_neg is not None and neg_cnt > hpo_max_neg:
        X_hpo, y_hpo = _stratified_subsample(X_train, y_train, max_neg=hpo_max_neg)
    else:
        X_hpo, y_hpo = X_train, y_train

    t0 = time.perf_counter()
    best_lgb_params = _tune_lightgbm_optuna(
        X_hpo,
        y_hpo,
        X_val,
        y_val,
        scale_pos_weight=spw_tree,
        n_trials=optuna_trials,
    )
    lgb_model = lgb.LGBMClassifier(
        n_estimators=800,
        scale_pos_weight=spw_tree,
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
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    t_lgb = time.perf_counter() - t0
    val_lgb = lgb_model.predict_proba(X_val)[:, 1]
    test_lgb = lgb_model.predict_proba(X_test)[:, 1]
    lat_lgb = benchmark_single_row_latency(lambda x: lgb_model.predict_proba(x), latency_samples, n_iters=400)
    fitted_gbdt["lightgbm"] = lgb_model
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
            extra_params=best_lgb_params,
            train_note=f"Optuna {optuna_trials}회 탐색 후 전체 Train 100% 재학습",
        )
    )

    # 5. XGBoost (hist 트리, 조기 종료)
    t0 = time.perf_counter()
    xgb_model = xgb.XGBClassifier(
        n_estimators=700,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        scale_pos_weight=spw_tree,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=50,
        n_jobs=4,
        random_state=RANDOM_SEED,
    )
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    t_xgb = time.perf_counter() - t0
    val_xgb = xgb_model.predict_proba(X_val)[:, 1]
    test_xgb = xgb_model.predict_proba(X_test)[:, 1]
    lat_xgb = benchmark_single_row_latency(lambda x: xgb_model.predict_proba(x), latency_samples, n_iters=400)
    fitted_gbdt["xgboost"] = xgb_model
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
            extra_params={"max_depth": 6, "learning_rate": 0.05, "best_iteration": int(xgb_model.best_iteration)},
        )
    )

    # 6. CatBoost (대칭 트리, 자동 클래스 가중치)
    t0 = time.perf_counter()
    cb_model = CatBoostClassifier(
        iterations=600,
        learning_rate=0.06,
        depth=6,
        loss_function="Logloss",
        eval_metric="PRAUC",
        auto_class_weights="Balanced",
        thread_count=4,
        random_seed=RANDOM_SEED,
        verbose=0,
    )
    cb_model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=50, verbose=False)
    t_cb = time.perf_counter() - t0
    val_cb = cb_model.predict_proba(X_val)[:, 1]
    test_cb = cb_model.predict_proba(X_test)[:, 1]
    lat_cb = benchmark_single_row_latency(lambda x: cb_model.predict_proba(x), latency_samples, n_iters=400)
    fitted_gbdt["catboost"] = cb_model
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
            extra_params={"depth": 6, "learning_rate": 0.06, "best_iteration": int(cb_model.get_best_iteration())},
        )
    )

    # 7. PyTorch TabularResNet (딥러닝 대표 후보 — CPU 실행, GPU 풀 학습 노트북 별도 제공)
    pt_model_path: str | None = None
    if include_pytorch:
        if pt_max_neg is not None and neg_cnt > pt_max_neg:
            X_pt, y_pt = _stratified_subsample(X_train, y_train, max_neg=pt_max_neg)
            pt_note = f"CPU 샘플링(사기 전체 + 정상 {pt_max_neg:,}건); 전체 167만 건은 GPU 노트북 제공"
        else:
            X_pt, y_pt = X_train, y_train
            pt_note = "전체 Train 100% 사용 (CPU)"

        t0 = time.perf_counter()
        pt_clf = PyTorchFraudClassifier(
            in_features=len(feature_cols),
            hidden_dim=128,
            dropout=0.2,
            lr=1e-3,
            batch_size=1024,
            epochs=12,
            patience=4,
            seed=RANDOM_SEED,
        )
        pt_clf.fit(X_pt, y_pt, X_val, y_val, verbose=True)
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
                extra_params={"hidden_dim": 128, "epochs_ran": len(pt_clf.history)},
                train_note=pt_note,
            )
        )
        if track_name == "ulb_real_world":
            save_pt = MODELS_DIR / "pytorch_ulb.pt"
            pt_clf.save(save_pt)
            pt_model_path = str(save_pt)

    # 테스트셋 누수 방지를 위해 반드시 검증셋(VAL) PR-AUC 기준으로 우승 모델을 선정합니다.
    best_overall = max(results, key=lambda r: r["val_pr_auc"])
    gbdt_results = [r for r in results if r["family"] == "GBDT"]
    best_gbdt = max(gbdt_results, key=lambda r: r["val_pr_auc"])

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
        f"  => [{track_name}] VAL PR-AUC 우승 모델: {best_overall['model']} "
        f"(val_PR={best_overall['val_pr_auc']:.5f}, test_PR={best_overall['pr_auc']:.5f})"
    )

    return {
        "track": track_name,
        "feature_count": len(feature_cols),
        "feature_cols": feature_cols,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "test_fraud_count": int(y_test.sum()),
        "best_model": best_overall["model"],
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
    # MLflow 3.x는 file:// 백엔드가 제한되므로 SQLite 트래킹 DB를 사용합니다 (.gitignore 대상).
    mlflow_uri = f"sqlite:///{mlruns_dir / 'mlflow.db'}"
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("finguard-phase2-model-benchmark")

    ulb_meta = json.loads((DATA_DIR / "ulb" / "metadata.json").read_text(encoding="utf-8"))
    ps_meta = json.loads((DATA_DIR / "paysim" / "metadata.json").read_text(encoding="utf-8"))

    tracks: dict[str, Any] = {}

    # 트랙 1: 실제 유럽 카드 사기 (전체 100% 학습/평가)
    tracks["ulb_real_world"] = _run_track(
        track_name="ulb_real_world",
        data_dir=DATA_DIR / "ulb",
        feature_cols=ulb_meta["feature_cols"],
        target_col=ulb_meta["target_col"],
        rule_fn=_rule_score_ulb,
        include_pytorch=True,
        optuna_trials=10,
        hpo_max_neg=None,
        iso_max_neg=None,
        pt_max_neg=None,
        artifact_prefix="ulb",
    )
    gc.collect()

    # 트랙 2: PaySim 누수 차단 사전 피처 20개 (전체 167만 Train / 55만 Test)
    tracks["paysim_strict_pre_tx"] = _run_track(
        track_name="paysim_strict_pre_tx",
        data_dir=DATA_DIR / "paysim",
        feature_cols=ps_meta["strict_pre_tx_features"],
        target_col=ps_meta["target_col"],
        rule_fn=lambda X, cols: _rule_score_paysim(X, cols, use_balance=True),
        include_pytorch=True,
        optuna_trials=8,
        hpo_max_neg=300_000,
        iso_max_neg=200_000,
        pt_max_neg=150_000,
        artifact_prefix="paysim_strict",
    )
    gc.collect()

    # 트랙 3: PaySim 잔액 피처 완전 배제 Ablation (순수 행동·시간·금액 13개)
    tracks["paysim_behavior_only"] = _run_track(
        track_name="paysim_behavior_only",
        data_dir=DATA_DIR / "paysim",
        feature_cols=PAYSIM_BEHAVIOR_ONLY_FEATURES,
        target_col=ps_meta["target_col"],
        rule_fn=lambda X, cols: _rule_score_paysim(X, cols, use_balance=False),
        include_pytorch=False,
        optuna_trials=6,
        hpo_max_neg=300_000,
        iso_max_neg=200_000,
        pt_max_neg=None,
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
