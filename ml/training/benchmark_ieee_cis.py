"""IEEE-CIS 실제 전자상거래 결제 사기(590,540건) 벤치마크, 확률 보정, ONNX 서빙 및 SHAP/PSI 분석.

비교 모델:
1. rule_baseline (금액·심야·신규카드·이메일 불일치·결측률 규칙)
2. logistic_regression (StandardScaler + L2)
3. lightgbm (Optuna 12회, VAL PR-AUC 기준)
4. xgboost (Optuna 10회, VAL PR-AUC 기준)
5. catboost (Optuna 8회, VAL PR-AUC 기준)
6. pytorch_tabular_resnet (TabularResNet, 18에폭)
7. calibrated_gbdt_blend / calibrated_gbdt_pt_blend (VAL 단조 보정 OOF 가중치 탐색)

실행 예시:
    PYTHONPATH=backend:. .venv/bin/python -u -m ml.training.benchmark_ieee_cis
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import optuna
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostClassifier
from onnxmltools import convert_lightgbm, convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType as OnnxFloatTensorType
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.evaluation.metrics import compute_classification_metrics
from ml.training.calibration import _apply_beta, _apply_platt, _evaluate_oof_calibrators
from ml.training.pytorch_model import PyTorchFraudClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "processed" / "ieee_cis"
MODELS_DIR = REPO_ROOT / "models"
ARTIFACTS_DIR = REPO_ROOT / "docs" / "artifacts"
REPORT_PATH = ARTIFACTS_DIR / "phase6_ieee_cis_report.json"
SAMPLE_OUT_PATH = REPO_ROOT / "backend" / "app" / "data" / "sample_ieee_transactions.json"

COST_FN = 100.0
COST_FP = 2.0
SEED = 42


def _compute_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10, eps: float = 1e-6) -> float:
    exp = np.asarray(ref, dtype=np.float64)
    act = np.asarray(cur, dtype=np.float64)
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    exp_fin = exp[np.isfinite(exp)]
    act_fin = act[np.isfinite(act)]
    exp_miss = int(len(exp) - len(exp_fin))
    act_miss = int(len(act) - len(act_fin))
    uniq_exp = np.unique(exp_fin) if len(exp_fin) > 0 else np.array([], dtype=np.float64)
    if len(uniq_exp) == 0 and exp_miss == 0:
        return 0.0
    if len(uniq_exp) <= bins:
        rc_list = [int(np.sum(exp_fin == v)) for v in uniq_exp]
        cc_list = [int(np.sum(act_fin == v)) for v in uniq_exp]
        unseen = int(np.sum(~np.isin(act_fin, uniq_exp))) if len(act_fin) > 0 else 0
        if unseen > 0:
            rc_list.append(0)
            cc_list.append(unseen)
        if exp_miss > 0 or act_miss > 0:
            rc_list.append(exp_miss)
            cc_list.append(act_miss)
        if len(rc_list) < 2:
            return 0.0
        rc = np.asarray(rc_list, dtype=np.float64)
        cc = np.asarray(cc_list, dtype=np.float64)
    else:
        edges = np.unique(np.quantile(exp_fin, np.linspace(0.0, 1.0, bins + 1)))
        if len(edges) < 3:
            lo, hi = float(np.min(exp_fin)), float(np.max(exp_fin))
            if hi <= lo:
                return 0.0
            edges = np.linspace(lo, hi, bins + 1)
        edges[0] = -np.inf
        edges[-1] = np.inf
        rc_h, _ = np.histogram(exp_fin, bins=edges)
        cc_h, _ = np.histogram(act_fin, bins=edges)
        rc = rc_h.astype(np.float64)
        cc = cc_h.astype(np.float64)
        if exp_miss > 0 or act_miss > 0:
            rc = np.append(rc, float(exp_miss))
            cc = np.append(cc, float(act_miss))
    rp = np.clip(rc / max(1.0, float(len(exp))), eps, 1.0)
    cp = np.clip(cc / max(1.0, float(len(act))), eps, 1.0)
    return float(np.sum((cp - rp) * np.log(cp / rp)))


def _rule_score(X: np.ndarray, feat_cols: list[str]) -> np.ndarray:
    idx = {c: i for i, c in enumerate(feat_cols)}
    amt_log = X[:, idx["TransactionAmt_log1p"]]
    night = X[:, idx["is_night_hour"]]
    new_c = 1.0 - X[:, idx["card1_has_prev"]]
    email_mm = 1.0 - X[:, idx["email_domain_match"]]
    miss_v = X[:, idx["missing_count_v"]]
    ratio = X[:, idx["card1_amt_vs_prior_mean"]]
    raw = (
        0.25 * (ratio >= 2.5).astype(np.float32)
        + 0.20 * (amt_log >= np.log1p(250.0)).astype(np.float32)
        + 0.15 * night
        + 0.15 * new_c
        + 0.10 * email_mm
        + 0.15 * (miss_v >= 150).astype(np.float32)
    )
    return np.clip(raw, 0.0, 1.0).astype(np.float64)


def _export_ieee_onnx(name: str, model: Any, X_te: np.ndarray) -> dict[str, Any]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = MODELS_DIR / f"ieee_cis__{name}.onnx"
    if name == "catboost":
        model.save_model(str(onnx_path), format="onnx")
    elif name == "xgboost":
        model.get_booster().feature_names = [f"f{i}" for i in range(X_te.shape[1])]
        om = convert_xgboost(model, initial_types=[("float_input", OnnxFloatTensorType([None, X_te.shape[1]]))])
        onnx_path.write_bytes(om.SerializeToString())
    else:
        om = convert_lightgbm(model, initial_types=[("float_input", OnnxFloatTensorType([None, X_te.shape[1]]))])
        onnx_path.write_bytes(om.SerializeToString())

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    nat_p = np.asarray(model.predict_proba(X_te)[:, 1], dtype=np.float32)
    ort_raw = sess.run(None, {inp: X_te})
    prob_out = ort_raw[1] if len(ort_raw) > 1 else ort_raw[0]
    if isinstance(prob_out, list) and prob_out and isinstance(prob_out[0], dict):
        ort_p = np.asarray([d[1] for d in prob_out], dtype=np.float32)
    else:
        arr = np.asarray(prob_out, dtype=np.float32)
        ort_p = arr[:, 1] if arr.ndim == 2 and arr.shape[1] >= 2 else arr.reshape(-1)
    max_diff = float(np.max(np.abs(nat_p - ort_p)))

    n = min(300, len(X_te))
    for i in range(20):
        sess.run(None, {inp: X_te[i % n : (i % n) + 1]})
    ms = []
    for i in range(n):
        t0 = time.perf_counter()
        sess.run(None, {inp: X_te[i : i + 1]})
        ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "model_name": name,
        "onnx_file": str(onnx_path.relative_to(REPO_ROOT)),
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "max_abs_diff_vs_native": round(max_diff, 6),
        "parity_passed": max_diff < 1e-2,
        "single_p50_ms": round(float(np.percentile(ms, 50)), 4),
        "single_p99_ms": round(float(np.percentile(ms, 99)), 4),
    }


def _find_opt_blend(val_preds: dict[str, np.ndarray], y_val: np.ndarray, keys: list[str], step: float = 0.1) -> dict[str, float]:
    best_pr = -1.0
    best_w = {k: 1.0 / len(keys) for k in keys}
    ticks = int(round(1.0 / step))

    def _rec(idx: int, rem: int, cur: list[int]) -> None:
        nonlocal best_pr, best_w
        if idx == len(keys) - 1:
            ws = [c * step for c in cur] + [rem * step]
            p = sum(ws[i] * val_preds[keys[i]] for i in range(len(keys)))
            pr = float(average_precision_score(y_val, p))
            if pr > best_pr:
                best_pr = pr
                best_w = {keys[i]: round(ws[i], 4) for i in range(len(keys))}
            return
        for k in range(rem + 1):
            _rec(idx + 1, rem - k, cur + [k])

    _rec(0, ticks, [])
    return best_w


def _save_preds(cache_dir: Path, name: str, val_p: np.ndarray, te_p: np.ndarray, sec: float) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_dir / f"{name}.npz", val=val_p.astype(np.float64), te=te_p.astype(np.float64), sec=np.array([sec], dtype=np.float64))


def _load_preds(cache_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray, float]:
    d = np.load(cache_dir / f"{name}.npz")
    return d["val"].astype(np.float64), d["te"].astype(np.float64), float(d["sec"][0])


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", help="all | base | lgb | xgb | cb | pt | report")
    args = parser.parse_args()

    t_all = time.perf_counter()
    cache_dir = DATA_DIR / "preds_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((DATA_DIR / "metadata.json").read_text(encoding="utf-8"))
    feat_cols: list[str] = meta["feature_cols"]
    tr_df = pd.read_parquet(DATA_DIR / "train.parquet")
    va_df = pd.read_parquet(DATA_DIR / "val.parquet")
    te_df = pd.read_parquet(DATA_DIR / "test.parquet")

    X_tr = tr_df[feat_cols].to_numpy(np.float32)
    y_tr = tr_df["isFraud"].to_numpy(np.int8)
    X_va = va_df[feat_cols].to_numpy(np.float32)
    y_va = va_df["isFraud"].to_numpy(np.int8)
    X_te = te_df[feat_cols].to_numpy(np.float32)
    y_te = te_df["isFraud"].to_numpy(np.int8)

    print(
        f"[IEEE-CIS stage={args.stage}] train={len(X_tr):,} ({y_tr.mean()*100:.2f}%), "
        f"val={len(X_va):,} ({y_va.mean()*100:.2f}%), "
        f"test={len(X_te):,} ({y_te.mean()*100:.2f}%), feats={len(feat_cols)}"
    )

    stages = ["base", "lgb", "xgb", "cb", "pt", "report"] if args.stage == "all" else [args.stage]
    val_raw: dict[str, np.ndarray] = {}
    te_raw: dict[str, np.ndarray] = {}
    fitted: dict[str, Any] = {}
    train_sec: dict[str, float] = {}

    if "base" in stages:
        t0 = time.perf_counter()
        vr_rule, tr_rule = _rule_score(X_va, feat_cols), _rule_score(X_te, feat_cols)
        _save_preds(cache_dir, "rule_baseline", vr_rule, tr_rule, round(time.perf_counter() - t0, 2))
        print("[학습] Logistic Regression...")
        t0 = time.perf_counter()
        lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.3, max_iter=300, class_weight="balanced", random_state=SEED))])
        lr.fit(X_tr, y_tr)
        vr_lr = lr.predict_proba(X_va)[:, 1].astype(np.float64)
        tr_lr = lr.predict_proba(X_te)[:, 1].astype(np.float64)
        sec_lr = round(time.perf_counter() - t0, 2)
        _save_preds(cache_dir, "logistic_regression", vr_lr, tr_lr, sec_lr)
        print(f"  -> LR VAL PR={average_precision_score(y_va, vr_lr):.5f} ({sec_lr}s)")

    if "lgb" in stages:
        print("[학습] LightGBM (Optuna 12 trials)...")
        t0 = time.perf_counter()
        def _obj_lgb(trial: optuna.Trial) -> float:
            p = {
                "num_leaves": trial.suggest_int("num_leaves", 31, 127),
                "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.08, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 40, 220),
                "subsample": trial.suggest_float("subsample", 0.7, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 8.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 15.0, log=True),
            }
            m = lgb.LGBMClassifier(n_estimators=700, subsample_freq=1, n_jobs=4, random_state=SEED, verbose=-1, **p)
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
            return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

        st_lgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        st_lgb.optimize(_obj_lgb, n_trials=12, show_progress_bar=False)
        m_lgb = lgb.LGBMClassifier(n_estimators=1200, subsample_freq=1, n_jobs=4, random_state=SEED, verbose=-1, **st_lgb.best_params)
        m_lgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
        vr = m_lgb.predict_proba(X_va)[:, 1].astype(np.float64)
        tr = m_lgb.predict_proba(X_te)[:, 1].astype(np.float64)
        sec = round(time.perf_counter() - t0, 2)
        _save_preds(cache_dir, "lightgbm", vr, tr, sec)
        joblib.dump(m_lgb, cache_dir / "lightgbm.joblib")
        print(f"  -> LGB VAL PR={average_precision_score(y_va, vr):.5f} ({sec}s)")

    if "xgb" in stages:
        print("[학습] XGBoost (Optuna 8 trials)...")
        t0 = time.perf_counter()
        def _obj_xgb(trial: optuna.Trial) -> float:
            p = {
                "max_depth": trial.suggest_int("max_depth", 5, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.08, log=True),
                "min_child_weight": trial.suggest_float("min_child_weight", 3.0, 25.0, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.9),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 8.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 15.0, log=True),
            }
            m = xgb.XGBClassifier(
                n_estimators=600, eval_metric="aucpr", early_stopping_rounds=40,
                tree_method="hist", n_jobs=4, random_state=SEED, **p,
            )
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

        st_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        st_xgb.optimize(_obj_xgb, n_trials=8, show_progress_bar=False)
        m_xgb = xgb.XGBClassifier(
            n_estimators=1000, eval_metric="aucpr", early_stopping_rounds=50,
            tree_method="hist", n_jobs=4, random_state=SEED, **st_xgb.best_params,
        )
        m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        vr = m_xgb.predict_proba(X_va)[:, 1].astype(np.float64)
        tr = m_xgb.predict_proba(X_te)[:, 1].astype(np.float64)
        sec = round(time.perf_counter() - t0, 2)
        _save_preds(cache_dir, "xgboost", vr, tr, sec)
        joblib.dump(m_xgb, cache_dir / "xgboost.joblib")
        print(f"  -> XGB VAL PR={average_precision_score(y_va, vr):.5f} ({sec}s)")

    if "cb" in stages:
        print("[학습] CatBoost (Optuna 5 trials)...")
        t0 = time.perf_counter()
        def _obj_cb(trial: optuna.Trial) -> float:
            p = {
                "depth": trial.suggest_int("depth", 5, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.035, 0.09, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            }
            m = CatBoostClassifier(iterations=500, eval_metric="PRAUC", random_seed=SEED, verbose=False, thread_count=4, **p)
            m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=45, verbose=False)
            return float(average_precision_score(y_va, m.predict_proba(X_va)[:, 1]))

        st_cb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        st_cb.optimize(_obj_cb, n_trials=5, show_progress_bar=False)
        m_cb = CatBoostClassifier(iterations=900, eval_metric="PRAUC", random_seed=SEED, verbose=False, thread_count=4, **st_cb.best_params)
        m_cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=60, verbose=False)
        vr = m_cb.predict_proba(X_va)[:, 1].astype(np.float64)
        tr = m_cb.predict_proba(X_te)[:, 1].astype(np.float64)
        sec = round(time.perf_counter() - t0, 2)
        _save_preds(cache_dir, "catboost", vr, tr, sec)
        joblib.dump(m_cb, cache_dir / "catboost.joblib")
        print(f"  -> CB  VAL PR={average_precision_score(y_va, vr):.5f} ({sec}s)")

    if "pt" in stages:
        import torch

        torch.set_num_threads(4)
        print("[학습] PyTorch TabularResNet...")
        t0 = time.perf_counter()
        pt = PyTorchFraudClassifier(
            in_features=len(feat_cols),
            hidden_dim=192,
            dropout=0.25,
            lr=1.0e-3,
            weight_decay=3e-4,
            batch_size=1024,
            epochs=16,
            patience=4,
            max_pos_weight=12.0,
            seed=SEED,
        )
        pt.fit(X_tr, y_tr, X_va, y_va, verbose=True)
        vr = pt.predict_proba(X_va).astype(np.float64)
        tr = pt.predict_proba(X_te).astype(np.float64)
        sec = round(time.perf_counter() - t0, 2)
        _save_preds(cache_dir, "pytorch_tabular_resnet", vr, tr, sec)
        print(f"  -> PT  VAL PR={average_precision_score(y_va, vr):.5f} ({sec}s)")

    if "report" not in stages:
        print(f"[단계 완료] {args.stage} 캐시 저장 완료 ({time.perf_counter() - t_all:.1f}s)")
        return

    for m_name in ("rule_baseline", "logistic_regression", "lightgbm", "xgboost", "catboost", "pytorch_tabular_resnet"):
        val_raw[m_name], te_raw[m_name], train_sec[m_name] = _load_preds(cache_dir, m_name)
    for g_name in ("lightgbm", "xgboost", "catboost"):
        fitted[g_name] = joblib.load(cache_dir / f"{g_name}.joblib")

    # 모델별 5-fold OOF 단조 확률 보정 (VAL 내부 적합)
    print("\n[보정] VAL 5-fold OOF 단조 보정(Raw vs Platt vs Beta, Isotonic 비교 기준치)")
    model_rows: list[dict[str, Any]] = []
    cal_reports: list[dict[str, Any]] = []
    smooth_val: dict[str, np.ndarray] = {}
    smooth_te: dict[str, np.ndarray] = {}
    cal_artifacts: dict[str, dict[str, Any]] = {}

    for name in ("rule_baseline", "logistic_regression", "lightgbm", "xgboost", "catboost", "pytorch_tabular_resnet"):
        rep, oof_cal, te_cal, cal_json = _evaluate_oof_calibrators(
            y_va, val_raw[name], y_te, te_raw[name], cost_fn=COST_FN, cost_fp=COST_FP
        )
        sel = rep["selected_method"]
        cal_artifacts[name] = cal_json
        if name in ("lightgbm", "xgboost", "catboost", "pytorch_tabular_resnet"):
            smooth_val[name] = oof_cal
            smooth_te[name] = te_cal
        m_raw = rep["methods"]["raw"]
        m_sel = rep["methods"][sel]
        model_rows.append(
            {
                "model": name,
                "calibrator_method": sel,
                "val_pr_auc": m_sel["val_pr_auc"],
                "test_pr_auc": m_sel["test_pr_auc"],
                "test_roc_auc": m_sel["test_roc_auc"],
                "test_recall_at_fpr_1pct": m_sel["test_recall_at_fpr_1pct"],
                "test_f1": m_sel["test_f1"],
                "raw_brier": m_raw["test_brier_score"],
                "cal_brier": m_sel["test_brier_score"],
                "raw_ece": m_raw["test_ece"],
                "cal_ece": m_sel["test_ece"],
                "raw_cost_per_10k": m_raw["test_cost_per_10k"],
                "cal_cost_per_10k": m_sel["test_cost_per_10k"],
                "train_time_sec": train_sec[name],
            }
        )
        cal_reports.append({"model": name, "selected_method": sel, "methods": rep["methods"]})
        print(
            f"  - {name:24s} ({sel:5s}) | tePR={m_sel['test_pr_auc']:.5f} | "
            f"Brier={m_raw['test_brier_score']:.5f}->{m_sel['test_brier_score']:.5f} | "
            f"Cost={m_raw['test_cost_per_10k']:.1f}->{m_sel['test_cost_per_10k']:.1f} (iso={rep['methods']['isotonic']['test_cost_per_10k']:.1f})"
        )

    # 보정 앙상블 2종 (VAL 기준 최적화)
    from ml.evaluation.metrics import find_optimal_thresholds

    w_gbdt = _find_opt_blend(smooth_val, y_va, ["lightgbm", "xgboost", "catboost"], step=0.1)
    b_g_val = sum(w_gbdt[k] * smooth_val[k] for k in w_gbdt)
    b_g_te = sum(w_gbdt[k] * smooth_te[k] for k in w_gbdt)
    th_g = find_optimal_thresholds(y_va, b_g_val, cost_fn=COST_FN, cost_fp=COST_FP)
    mg = compute_classification_metrics(y_te, b_g_te, threshold_f1=th_g["threshold_f1"], threshold_cost=th_g["threshold_cost"], cost_fn=COST_FN, cost_fp=COST_FP)
    model_rows.append(
        {
            "model": "calibrated_gbdt_blend",
            "calibrator_method": "ensemble",
            "blend_weights": w_gbdt,
            "val_pr_auc": round(float(average_precision_score(y_va, b_g_val)), 5),
            "test_pr_auc": mg["pr_auc"],
            "test_roc_auc": mg["roc_auc"],
            "test_recall_at_fpr_1pct": mg["recall_at_fpr_1pct"],
            "test_f1": mg["f1_at_val_threshold"],
            "raw_brier": mg["brier_score"],
            "cal_brier": mg["brier_score"],
            "raw_ece": mg["ece"],
            "cal_ece": mg["ece"],
            "raw_cost_per_10k": mg["expected_cost_per_10k_tx"],
            "cal_cost_per_10k": mg["expected_cost_per_10k_tx"],
            "train_time_sec": 0.0,
        }
    )

    w_all = _find_opt_blend(smooth_val, y_va, ["lightgbm", "xgboost", "catboost", "pytorch_tabular_resnet"], step=0.1)
    b_a_val = sum(w_all[k] * smooth_val[k] for k in w_all)
    b_a_te = sum(w_all[k] * smooth_te[k] for k in w_all)
    th_a = find_optimal_thresholds(y_va, b_a_val, cost_fn=COST_FN, cost_fp=COST_FP)
    ma = compute_classification_metrics(y_te, b_a_te, threshold_f1=th_a["threshold_f1"], threshold_cost=th_a["threshold_cost"], cost_fn=COST_FN, cost_fp=COST_FP)
    model_rows.append(
        {
            "model": "calibrated_gbdt_pt_blend",
            "calibrator_method": "ensemble",
            "blend_weights": w_all,
            "val_pr_auc": round(float(average_precision_score(y_va, b_a_val)), 5),
            "test_pr_auc": ma["pr_auc"],
            "test_roc_auc": ma["roc_auc"],
            "test_recall_at_fpr_1pct": ma["recall_at_fpr_1pct"],
            "test_f1": ma["f1_at_val_threshold"],
            "raw_brier": ma["brier_score"],
            "cal_brier": ma["brier_score"],
            "raw_ece": ma["ece"],
            "cal_ece": ma["ece"],
            "raw_cost_per_10k": ma["expected_cost_per_10k_tx"],
            "cal_cost_per_10k": ma["expected_cost_per_10k_tx"],
            "train_time_sec": 0.0,
        }
    )
    print(f"  - calibrated_gbdt_blend    | {w_gbdt} | tePR={mg['pr_auc']:.5f} | Cost={mg['expected_cost_per_10k_tx']:.1f}")
    print(f"  - calibrated_gbdt_pt_blend | {w_all} | tePR={ma['pr_auc']:.5f} | Cost={ma['expected_cost_per_10k_tx']:.1f}")

    # 우승 단일 GBDT 선정 -> ONNX 변환 + TreeSHAP + PSI 드리프트
    win_gbdt_row = max([r for r in model_rows if r["model"] in fitted], key=lambda r: r["val_pr_auc"])
    win_name = win_gbdt_row["model"]
    win_model = fitted[win_name]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model_name": win_name, "model": win_model, "feature_cols": feat_cols}, MODELS_DIR / "best_ieee_cis.joblib")
    (MODELS_DIR / "ieee_cis_calibrator.json").write_text(
        json.dumps(cal_artifacts[win_name], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    onnx_info = _export_ieee_onnx(win_name, win_model, X_te)
    print(f"\n[ONNX] {onnx_info['onnx_file']} | diff={onnx_info['max_abs_diff_vs_native']:.2e} | p99={onnx_info['single_p99_ms']:.4f}ms")

    explainer = shap.TreeExplainer(win_model)
    sv = explainer.shap_values(X_te[: min(1500, len(X_te))])
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.mean(np.abs(np.asarray(sv, dtype=np.float64)), axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:10]
    global_shap = [{"feature": feat_cols[int(i)], "mean_abs_shap": round(float(mean_abs[int(i)]), 5)} for i in top_idx]

    score_psi = _compute_psi(smooth_val[win_name], smooth_te[win_name])
    feat_psis = []
    for f_name in [g["feature"] for g in global_shap[:8]]:
        j = feat_cols.index(f_name)
        feat_psis.append({"feature": f_name, "psi_train_vs_test": round(_compute_psi(X_tr[:, j], X_te[:, j]), 4)})
    feat_psis.sort(key=lambda x: x["psi_train_vs_test"], reverse=True)

    # 실시간 추론 테스트용 실제 테스트 거래 12건 (사기 4 / 경계 4 / 정상 4)
    win_cal = cal_artifacts[win_name]
    win_method = str(win_cal.get("method", "raw"))
    if win_method == "platt":
        win_cal_te = _apply_platt(te_raw[win_name], win_cal)
    elif win_method == "beta":
        win_cal_te = _apply_beta(te_raw[win_name], win_cal)
    else:
        win_cal_te = np.clip(te_raw[win_name], 0.0, 1.0)
    win_thr = float(win_cal.get("threshold_cost", 0.05))
    pos_i = np.where(y_te == 1)[0]
    neg_i = np.where(y_te == 0)[0]
    pos_sort = pos_i[np.argsort(win_cal_te[pos_i])[::-1]]
    neg_mid = neg_i[np.argsort(np.abs(win_cal_te[neg_i] - win_thr))]
    neg_low = neg_i[np.argsort(win_cal_te[neg_i])]
    picks = [
        *[("실제 사기", int(i)) for i in pos_sort[:2]],
        *[("실제 사기", int(i)) for i in pos_sort[len(pos_sort) // 3 : len(pos_sort) // 3 + 2]],
        *[("경계 거래", int(i)) for i in neg_mid[:4]],
        *[("정상 거래", int(i)) for i in neg_low[:4]],
    ]
    samples = []
    for tag, idx in picks:
        row_v = X_te[idx]
        sv_r = explainer.shap_values(row_v.reshape(1, -1))
        if isinstance(sv_r, list):
            sv_r = sv_r[1]
        sv_1d = np.asarray(sv_r, dtype=np.float64).reshape(-1)
        ti = np.argsort(np.abs(sv_1d))[::-1][:5]
        samples.append(
            {
                "sample_id": f"TX-{int(te_df.iloc[idx]['TransactionID'])}",
                "group_tag": tag,
                "true_fraud": int(y_te[idx]),
                "amount_usd": round(float(te_df.iloc[idx]["TransactionAmt"]), 2),
                "product_cd": str(te_df.iloc[idx]["ProductCD_raw"]),
                "card_network": str(te_df.iloc[idx]["card4_raw"]),
                "email_domain": str(te_df.iloc[idx]["P_emaildomain_raw"]),
                "device_type": str(te_df.iloc[idx]["DeviceType_raw"]),
                "cached_cal_prob": round(float(win_cal_te[idx]), 5),
                "features": {feat_cols[j]: float(row_v[j]) for j in range(len(feat_cols))},
                "top_contributors": [{"feature": feat_cols[int(j)], "value": round(float(row_v[int(j)]), 4), "contribution": round(float(sv_1d[int(j)]), 4)} for j in ti],
            }
        )
    SAMPLE_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_OUT_PATH.write_text(
        json.dumps(
            {
                "model_name": win_name,
                "onnx_file": onnx_info["onnx_file"],
                "calibrator": cal_artifacts[win_name],
                "feature_cols": feat_cols,
                "samples": samples,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    best_overall = max(model_rows, key=lambda r: r["val_pr_auc"])
    report = {
        "experiment": "finguard-ieee-cis-real-fraud",
        "dataset": {
            "source": meta["source"],
            "total_rows": meta["total_rows"],
            "total_fraud": meta["total_fraud"],
            "identity_join_pct": meta["identity_join_pct"],
            "temporal_span_days": meta["temporal_span_days"],
            "feature_count": len(feat_cols),
            "splits": meta["splits"],
        },
        "cost_matrix": {"fn_cost": COST_FN, "fp_cost": COST_FP},
        "best_overall_model": best_overall["model"],
        "best_gbdt_model": win_name,
        "models": model_rows,
        "calibration_details": cal_reports,
        "global_top_10_shap": global_shap,
        "drift_audit": {
            "prediction_score_psi_val_to_test": round(score_psi, 4),
            "status": "안정" if score_psi < 0.10 else ("주의" if score_psi < 0.25 else "심각"),
            "top_feature_psis": feat_psis,
        },
        "onnx_serving": onnx_info,
        "total_time_sec": round(time.perf_counter() - t_all, 2),
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[완료] IEEE-CIS 리포트 저장: {REPORT_PATH} ({report['total_time_sec']}초)")


if __name__ == "__main__":
    main()
