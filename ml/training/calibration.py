"""Phase 5 확률 캘리브레이션(Platt Scaling / Isotonic Regression) 및 보정 앙상블 검증 스크립트.

원칙:
- 모든 캘리브레이터 비교·선택(5-fold Stratified OOF), 앙상블 가중치 탐색, 임계치 탐색은 검증셋(VAL)만 사용합니다.
- 테스트셋(TEST)은 최종 성능 보고용으로 1회만 평가합니다.
- `paysim_behavior_only` 서빙 모델용 캘리브레이터는 NumPy만으로 추론 가능한 경량 JSON으로 저장합니다.

실행 예시:
    PYTHONPATH=backend:. .venv/bin/python -u -m ml.training.calibration
"""

from __future__ import annotations

import gc
import json
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from ml.evaluation.metrics import (
    compute_calibration_metrics,
    compute_classification_metrics,
    find_optimal_thresholds,
)
from ml.training.benchmark import PAYSIM_BEHAVIOR_ONLY_FEATURES, RANDOM_SEED
from ml.training.pytorch_model import PyTorchFraudClassifier

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
ARTIFACTS_DIR = REPO_ROOT / "docs" / "artifacts"
BENCH_JSON = ARTIFACTS_DIR / "phase2_benchmark_results.json"
REPORT_JSON = ARTIFACTS_DIR / "phase5_calibration_report.json"
SERVING_CAL_JSON = MODELS_DIR / "paysim_behavior_calibrator.json"


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _fit_platt(p_tr: np.ndarray, y_tr: np.ndarray) -> dict[str, float]:
    lr = LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_SEED)
    lr.fit(_logit(p_tr).reshape(-1, 1), y_tr.astype(np.int8))
    return {
        "coef": float(lr.coef_[0, 0]),
        "intercept": float(lr.intercept_[0]),
    }


def _apply_platt(p: np.ndarray, params: dict[str, float]) -> np.ndarray:
    z = params["coef"] * _logit(p) + params["intercept"]
    return np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), 0.0, 1.0)


def _beta_features(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.column_stack([np.log(pc), -np.log(1.0 - pc)])


def _fit_beta(p_tr: np.ndarray, y_tr: np.ndarray) -> dict[str, float]:
    lr = LogisticRegression(C=1.0, max_iter=500, random_state=RANDOM_SEED)
    lr.fit(_beta_features(p_tr), y_tr.astype(np.int8))
    return {
        "a": float(lr.coef_[0, 0]),
        "b": float(lr.coef_[0, 1]),
        "intercept": float(lr.intercept_[0]),
    }


def _apply_beta(p: np.ndarray, params: dict[str, float]) -> np.ndarray:
    feats = _beta_features(p)
    z = params["a"] * feats[:, 0] + params["b"] * feats[:, 1] + params["intercept"]
    return np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), 0.0, 1.0)


def _fit_isotonic(p_tr: np.ndarray, y_tr: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.clip(p_tr, 0.0, 1.0), y_tr.astype(np.float64))
    return iso


def _export_isotonic_json(iso: IsotonicRegression) -> dict[str, Any]:
    return {
        "x_thresholds": [round(float(x), 8) for x in iso.X_thresholds_],
        "y_thresholds": [round(float(y), 8) for y in iso.y_thresholds_],
    }


def _evaluate_oof_calibrators(
    y_val: np.ndarray,
    p_val: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    *,
    cost_fn: float = 100.0,
    cost_fp: float = 5.0,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, dict[str, Any]]:
    """VAL 내부 5-fold OOF로 Raw vs Platt vs Beta vs Isotonic을 비교·선정하고 TEST 지표를 반환합니다."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_platt = np.zeros_like(p_val, dtype=np.float64)
    oof_beta = np.zeros_like(p_val, dtype=np.float64)
    oof_iso = np.zeros_like(p_val, dtype=np.float64)

    for tr_idx, va_idx in skf.split(p_val.reshape(-1, 1), y_val):
        pl_p = _fit_platt(p_val[tr_idx], y_val[tr_idx])
        oof_platt[va_idx] = _apply_platt(p_val[va_idx], pl_p)

        bt_p = _fit_beta(p_val[tr_idx], y_val[tr_idx])
        oof_beta[va_idx] = _apply_beta(p_val[va_idx], bt_p)

        iso = _fit_isotonic(p_val[tr_idx], y_val[tr_idx])
        oof_iso[va_idx] = np.clip(iso.predict(p_val[va_idx]), 0.0, 1.0)

    full_platt = _fit_platt(p_val, y_val)
    test_platt = _apply_platt(p_test, full_platt)

    full_beta = _fit_beta(p_val, y_val)
    test_beta = _apply_beta(p_test, full_beta)

    full_iso = _fit_isotonic(p_val, y_val)
    test_iso = np.clip(full_iso.predict(p_test), 0.0, 1.0)

    def _summarize(val_oof: np.ndarray, test_p: np.ndarray) -> dict[str, Any]:
        thrs = find_optimal_thresholds(y_val, val_oof, cost_fn=cost_fn, cost_fp=cost_fp)
        vm = compute_classification_metrics(
            y_val, val_oof, threshold_f1=thrs["threshold_f1"], threshold_cost=thrs["threshold_cost"], cost_fn=cost_fn, cost_fp=cost_fp
        )
        tm = compute_classification_metrics(
            y_test, test_p, threshold_f1=thrs["threshold_f1"], threshold_cost=thrs["threshold_cost"], cost_fn=cost_fn, cost_fp=cost_fp
        )
        return {
            "val_pr_auc": vm["pr_auc"],
            "val_brier_score": vm["brier_score"],
            "val_ece": vm["ece"],
            "val_cost_per_10k": vm["expected_cost_per_10k_tx"],
            "test_pr_auc": tm["pr_auc"],
            "test_roc_auc": tm["roc_auc"],
            "test_brier_score": tm["brier_score"],
            "test_ece": tm["ece"],
            "test_f1": tm["f1_at_val_threshold"],
            "test_recall_at_fpr_1pct": tm["recall_at_fpr_1pct"],
            "test_cost_per_10k": tm["expected_cost_per_10k_tx"],
            "threshold_f1": thrs["threshold_f1"],
            "threshold_cost": thrs["threshold_cost"],
        }

    methods = {
        "raw": _summarize(p_val, p_test),
        "platt": _summarize(oof_platt, test_platt),
        "beta": _summarize(oof_beta, test_beta),
        "isotonic": _summarize(oof_iso, test_iso),
    }

    # 이산형 계단 보정(Isotonic)은 비교 기준선으로만 보고하고, 운영 선정은 순위를 보존하는 단조 연속형 후보(Raw/Platt/Beta)로 제한
    selected = min(
        ("raw", "platt", "beta"),
        key=lambda m: (
            round(methods[m]["val_brier_score"], 5),
            round(methods[m]["val_ece"], 5),
            methods[m]["val_cost_per_10k"],
        ),
    )

    anchors = {
        "base_rate": round(float(np.mean(y_val)), 8),
        "threshold_cost": float(methods[selected]["threshold_cost"]),
        "threshold_f1": float(methods[selected]["threshold_f1"]),
    }
    if selected == "platt":
        export_payload: dict[str, Any] = {"method": "platt", **full_platt, **anchors}
    elif selected == "beta":
        export_payload = {"method": "beta", **full_beta, **anchors}
    elif selected == "isotonic":
        export_payload = {"method": "isotonic", **_export_isotonic_json(full_iso), **anchors}
    else:
        export_payload = {"method": "raw", **anchors}

    # 앙상블은 연속형(Platt vs Beta) 중 VAL Brier가 낮은 보정 확률 사용
    best_smooth = min(("platt", "beta"), key=lambda m: (methods[m]["val_brier_score"], methods[m]["val_cost_per_10k"]))
    smooth_oof = oof_platt if best_smooth == "platt" else oof_beta
    smooth_test = test_platt if best_smooth == "platt" else test_beta

    return (
        {
            "selected_method": selected,
            "smooth_blend_method": best_smooth,
            "methods": methods,
        },
        smooth_oof,
        smooth_test,
        export_payload,
    )


def _search_calibrated_blend(
    names: list[str],
    val_oof_map: dict[str, np.ndarray],
    test_map: dict[str, np.ndarray],
    y_val: np.ndarray,
    y_test: np.ndarray,
    *,
    step: float = 0.05,
) -> dict[str, Any]:
    """보정된(Platt OOF) 확률 위에서 볼록 가중치 격자 탐색으로 앙상블을 구성합니다."""
    n = len(names)
    ticks = int(round(1.0 / step))
    mats = [val_oof_map[k] for k in names]

    best_key: tuple[float, float] = (-1.0, -1e9)
    best_w = [1.0 / n] * n

    if n == 3:
        for i in range(ticks + 1):
            w0 = i * step
            for j in range(ticks - i + 1):
                w1 = j * step
                w2 = max(0.0, 1.0 - w0 - w1)
                p = w0 * mats[0] + w1 * mats[1] + w2 * mats[2]
                ap = float(average_precision_score(y_val, p))
                brier = float(np.mean((p - y_val) ** 2))
                key = (round(ap, 6), -brier)
                if key > best_key:
                    best_key = key
                    best_w = [round(w0, 4), round(w1, 4), round(w2, 4)]
    elif n == 4:
        # 4개 모델(GBDT 3종 + PyTorch)은 step=0.10으로 빠른 격자 탐색
        s4 = 0.10
        t4 = int(round(1.0 / s4))
        for i in range(t4 + 1):
            for j in range(t4 - i + 1):
                for k in range(t4 - i - j + 1):
                    l = t4 - i - j - k
                    w0, w1, w2, w3 = i * s4, j * s4, k * s4, l * s4
                    p = w0 * mats[0] + w1 * mats[1] + w2 * mats[2] + w3 * mats[3]
                    ap = float(average_precision_score(y_val, p))
                    brier = float(np.mean((p - y_val) ** 2))
                    key = (round(ap, 6), -brier)
                    if key > best_key:
                        best_key = key
                        best_w = [round(w0, 4), round(w1, 4), round(w2, 4), round(w3, 4)]
    else:
        raise ValueError(f"지원하지 않는 블렌드 모델 수: {n}")

    val_blend = sum(best_w[idx] * val_oof_map[names[idx]] for idx in range(n))
    test_blend = sum(best_w[idx] * test_map[names[idx]] for idx in range(n))

    thrs = find_optimal_thresholds(y_val, val_blend, cost_fn=100.0, cost_fp=5.0)
    vm = compute_classification_metrics(
        y_val, val_blend, threshold_f1=thrs["threshold_f1"], threshold_cost=thrs["threshold_cost"]
    )
    tm = compute_classification_metrics(
        y_test, test_blend, threshold_f1=thrs["threshold_f1"], threshold_cost=thrs["threshold_cost"]
    )
    return {
        "weights": {names[i]: best_w[i] for i in range(n)},
        "val_pr_auc": vm["pr_auc"],
        "val_brier_score": vm["brier_score"],
        "val_ece": vm["ece"],
        "val_cost_per_10k": vm["expected_cost_per_10k_tx"],
        "test_pr_auc": tm["pr_auc"],
        "test_roc_auc": tm["roc_auc"],
        "test_brier_score": tm["brier_score"],
        "test_ece": tm["ece"],
        "test_f1": tm["f1_at_val_threshold"],
        "test_recall_at_fpr_1pct": tm["recall_at_fpr_1pct"],
        "test_cost_per_10k": tm["expected_cost_per_10k_tx"],
    }


def _strip_meta_params(params: dict[str, Any] | None) -> dict[str, Any]:
    if not params:
        return {}
    return {k: v for k, v in params.items() if k not in ("best_iteration",)}


def _fit_gbdt_models(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    track_meta: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    hp_map = {m["model"]: _strip_meta_params(m.get("best_params")) for m in track_meta["models"]}
    val_map: dict[str, np.ndarray] = {}
    test_map: dict[str, np.ndarray] = {}

    lgb_m = lgb.LGBMClassifier(
        n_estimators=1200,
        metric="average_precision",
        subsample_freq=1,
        n_jobs=4,
        random_state=RANDOM_SEED,
        verbose=-1,
        **hp_map.get("lightgbm", {}),
    )
    lgb_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(60, verbose=False)])
    val_map["lightgbm"] = lgb_m.predict_proba(X_va)[:, 1].astype(np.float64)
    test_map["lightgbm"] = lgb_m.predict_proba(X_te)[:, 1].astype(np.float64)

    # eval_metric="logloss"를 사용해 포화 트랙(paysim_strict_pre_tx)에서 조기 과소학습 방지
    xgb_m = xgb.XGBClassifier(
        n_estimators=1200,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=40,
        n_jobs=4,
        random_state=RANDOM_SEED,
        **hp_map.get("xgboost", {}),
    )
    xgb_m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    val_map["xgboost"] = xgb_m.predict_proba(X_va)[:, 1].astype(np.float64)
    test_map["xgboost"] = xgb_m.predict_proba(X_te)[:, 1].astype(np.float64)

    cb_m = CatBoostClassifier(
        iterations=1000,
        loss_function="Logloss",
        eval_metric="PRAUC",
        thread_count=4,
        random_seed=RANDOM_SEED,
        verbose=0,
        **hp_map.get("catboost", {}),
    )
    cb_m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=60, verbose=False)
    val_map["catboost"] = cb_m.predict_proba(X_va)[:, 1].astype(np.float64)
    test_map["catboost"] = cb_m.predict_proba(X_te)[:, 1].astype(np.float64)

    return val_map, test_map


def run_track_calibration(track_name: str, bench: dict[str, Any]) -> dict[str, Any]:
    track_meta = bench["tracks"][track_name]
    data_dir = DATA_DIR / ("ulb" if track_name == "ulb_real_world" else "paysim")
    feat_cols = PAYSIM_BEHAVIOR_ONLY_FEATURES if track_name == "paysim_behavior_only" else track_meta["feature_cols"]
    target_col = "Class" if track_name == "ulb_real_world" else "isFraud"

    print(f"\n[캘리브레이션] {track_name} (피처 {len(feat_cols)}개)")
    tr_df = pd.read_parquet(data_dir / "train.parquet", columns=feat_cols + [target_col])
    va_df = pd.read_parquet(data_dir / "val.parquet", columns=feat_cols + [target_col])
    te_df = pd.read_parquet(data_dir / "test.parquet", columns=feat_cols + [target_col])

    X_tr = tr_df[feat_cols].to_numpy(np.float32)
    y_tr = tr_df[target_col].to_numpy(np.int8)
    X_va = va_df[feat_cols].to_numpy(np.float32)
    y_va = va_df[target_col].to_numpy(np.int8)
    X_te = te_df[feat_cols].to_numpy(np.float32)
    y_te = te_df[target_col].to_numpy(np.int8)
    del tr_df, va_df, te_df
    gc.collect()

    val_map, test_map = _fit_gbdt_models(X_tr, y_tr, X_va, y_va, X_te, track_meta)

    if track_name == "ulb_real_world":
        pt_path = MODELS_DIR / "pytorch_ulb.pt"
        if pt_path.is_file():
            pt_clf = PyTorchFraudClassifier.load(pt_path, device="cpu")
            val_map["pytorch_tabular_resnet"] = pt_clf.predict_proba(X_va).astype(np.float64)
            test_map["pytorch_tabular_resnet"] = pt_clf.predict_proba(X_te).astype(np.float64)

    models_out: dict[str, Any] = {}
    oof_platt_map: dict[str, np.ndarray] = {}
    test_platt_map: dict[str, np.ndarray] = {}
    exports: dict[str, dict[str, Any]] = {}

    for mname in val_map:
        res, oof_pl, te_pl, exp_payload = _evaluate_oof_calibrators(y_va, val_map[mname], y_te, test_map[mname])
        models_out[mname] = res
        oof_platt_map[mname] = oof_pl
        test_platt_map[mname] = te_pl
        exports[mname] = exp_payload
        raw_m = res["methods"]["raw"]
        sel_m = res["methods"][res["selected_method"]]
        print(
            f"  - {mname:22s} | best={res['selected_method']:8s} | "
            f"Brier {raw_m['test_brier_score']:.6f} -> {sel_m['test_brier_score']:.6f} | "
            f"ECE {raw_m['test_ece']:.6f} -> {sel_m['test_ece']:.6f} | "
            f"F1 {raw_m['test_f1']:.4f} -> {sel_m['test_f1']:.4f} | "
            f"Cost/10k {raw_m['test_cost_per_10k']:.1f} -> {sel_m['test_cost_per_10k']:.1f}"
        )

    gbdt_names = ["lightgbm", "xgboost", "catboost"]
    cal_gbdt_blend = _search_calibrated_blend(gbdt_names, oof_platt_map, test_platt_map, y_va, y_te, step=0.05)
    print(
        f"  => calibrated_gbdt_blend  | w={cal_gbdt_blend['weights']} | "
        f"VAL_PR={cal_gbdt_blend['val_pr_auc']:.5f} | TEST_PR={cal_gbdt_blend['test_pr_auc']:.5f} | "
        f"Brier={cal_gbdt_blend['test_brier_score']:.6f} | Cost/10k={cal_gbdt_blend['test_cost_per_10k']:.1f}"
    )

    cal_full_blend = None
    if "pytorch_tabular_resnet" in oof_platt_map:
        all_names = gbdt_names + ["pytorch_tabular_resnet"]
        cal_full_blend = _search_calibrated_blend(all_names, oof_platt_map, test_platt_map, y_va, y_te)
        print(
            f"  => calibrated_all_blend   | w={cal_full_blend['weights']} | "
            f"VAL_PR={cal_full_blend['val_pr_auc']:.5f} | TEST_PR={cal_full_blend['test_pr_auc']:.5f} | "
            f"Brier={cal_full_blend['test_brier_score']:.6f} | Cost/10k={cal_full_blend['test_cost_per_10k']:.1f}"
        )

    if track_name == "paysim_behavior_only":
        serving_winner = track_meta["best_gbdt_model"]
        cal_payload = {
            "track": track_name,
            "model_name": serving_winner,
            "feature_count": len(feat_cols),
            **exports[serving_winner],
        }
        SERVING_CAL_JSON.write_text(json.dumps(cal_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [저장] 실시간 서빙용 캘리브레이터: {SERVING_CAL_JSON} (method={cal_payload['method']})")

    best_single = max(
        gbdt_names,
        key=lambda m: (
            round(models_out[m]["methods"][models_out[m]["selected_method"]]["val_pr_auc"], 5),
            -models_out[m]["methods"][models_out[m]["selected_method"]]["val_cost_per_10k"],
            -models_out[m]["methods"][models_out[m]["selected_method"]]["val_brier_score"],
        ),
    )

    out: dict[str, Any] = {
        "track": track_name,
        "feature_count": len(feat_cols),
        "best_calibrated_gbdt": best_single,
        "models": models_out,
        "calibrated_gbdt_blend": cal_gbdt_blend,
    }
    if cal_full_blend is not None:
        out["calibrated_gbdt_pt_blend"] = cal_full_blend
    return out


def main() -> None:
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    report = {
        "method": "5-fold Stratified OOF inside VAL (Raw vs Platt vs Beta vs Isotonic, PR-AUC/cost guardrails) + Calibrated Simplex Blend",
        "cost_assumptions": {"fn_cost": 100.0, "fp_cost": 5.0},
        "tracks": {
            t: run_track_calibration(t, bench)
            for t in ("ulb_real_world", "paysim_strict_pre_tx", "paysim_behavior_only")
        },
    }
    REPORT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[완료] Phase 5 캘리브레이션 리포트 저장: {REPORT_JSON}")


if __name__ == "__main__":
    main()
