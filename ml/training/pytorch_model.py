"""정형 금융 이상거래 데이터를 위한 PyTorch TabularResNet 분류기.

왜 단순 MLP 대신 TabularResNet(잔차 연결 + LayerNorm + SiLU)을 쓰나요?
- 정형 금융 피처는 스케일 편차가 크고 비선형 상호작용이 강합니다.
- LayerNorm과 잔차 연결(Skip Connection)을 두면 그래디언트 소실을 줄이고
  CPU/GPU 환경 모두에서 안정적으로 수렴합니다.
- 로컬 PC(RTX 4060 Ti)나 Google Colab GPU에서는 CUDA + AMP(혼합 정밀도)가 자동 활성화되며,
  클라우드 CPU 환경에서도 동일한 코드로 학습·검증·ONNX 변환까지 재현할 수 있습니다.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class _ResidualTabularBlock(nn.Module):
    """정형 데이터용 잔차 블록 (Linear -> LayerNorm -> SiLU -> Dropout -> Linear + Skip)."""

    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class TabularResNet(nn.Module):
    """입력 투영층 + 2개 잔차 블록 + 이진 로짓 헤드로 구성된 경량 TabularResNet."""

    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res1 = _ResidualTabularBlock(hidden_dim, dropout=dropout)
        self.res2 = _ResidualTabularBlock(hidden_dim, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


class _OnnxExportWrapper(nn.Module):
    """ONNX 서빙 시 스케일링 + 로짓 + 시그모이드 확률 변환을 한 그래프로 묶는 래퍼."""

    def __init__(self, model: TabularResNet, mean: np.ndarray, scale: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = (x - self.mean) / self.scale
        logits = self.model(normalized)
        return torch.sigmoid(logits)


class PyTorchFraudClassifier:
    """스케일러·불균형 가중치·조기종료·ONNX 내보내기를 캡슐화한 PyTorch 분류기."""

    def __init__(
        self,
        in_features: int,
        *,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 1024,
        epochs: int = 12,
        patience: int = 4,
        max_pos_weight: float = 25.0,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.max_pos_weight = max_pos_weight
        self.seed = seed

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.scaler = StandardScaler()
        self.model = TabularResNet(in_features=in_features, hidden_dim=hidden_dim, dropout=dropout).to(
            self.device
        )
        self.history: list[dict[str, float]] = []
        self.best_val_pr_auc: float = 0.0

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        *,
        verbose: bool = True,
    ) -> PyTorchFraudClassifier:
        """Train 분할에만 스케일러를 적합한 뒤 VAL PR-AUC 기준 조기 종료로 학습합니다."""
        X_tr = self.scaler.fit_transform(np.asarray(X_train, dtype=np.float32)).astype(np.float32)
        y_tr = np.asarray(y_train, dtype=np.float32)
        X_va = self.scaler.transform(np.asarray(X_val, dtype=np.float32)).astype(np.float32)
        y_va = np.asarray(y_val, dtype=np.int8)

        # 극단 불균형에서 원본 비율(예: 500)을 그대로 넣으면 오탐이 폭증하므로 상한(max_pos_weight)으로 완화합니다.
        pos_cnt = float(max(1.0, y_tr.sum()))
        neg_cnt = float(max(1.0, len(y_tr) - pos_cnt))
        pos_weight_val = min(self.max_pos_weight, max(1.0, neg_cnt / pos_cnt))
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=self.device)
        )

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
            batch_size=self.batch_size,
            shuffle=True,
        )

        use_amp = self.device.type == "cuda"
        best_state = copy.deepcopy(self.model.state_dict())
        best_pr = -1.0
        bad_epochs = 0

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            loss_sum = 0.0
            steps = 0

            for xb, yb in loader:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    logits = self.model(xb)
                    loss = criterion(logits, yb)

                loss.backward()
                # 극단 이상치 배치에서 기울기 폭주를 막기 위해 노름 클리핑을 적용합니다.
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                optimizer.step()
                loss_sum += float(loss.item())
                steps += 1

            scheduler.step()
            val_probs = self._predict_scaled(X_va)
            val_pr = float(average_precision_score(y_va, val_probs))
            avg_loss = loss_sum / max(1, steps)
            self.history.append({"epoch": epoch, "train_loss": round(avg_loss, 5), "val_pr_auc": round(val_pr, 5)})

            if verbose:
                print(
                    f"  [PyTorch {self.device}] 에포크 {epoch:02d}/{self.epochs} "
                    f"| loss={avg_loss:.4f} | val_pr_auc={val_pr:.5f}"
                )

            if val_pr > best_pr + 1e-5:
                best_pr = val_pr
                best_state = copy.deepcopy(self.model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    if verbose:
                        print(f"  [조기 종료] VAL PR-AUC 개선 정체 ({self.patience} 에포크)")
                    break

        self.model.load_state_dict(best_state)
        self.best_val_pr_auc = round(best_pr, 5)
        return self

    def _predict_scaled(self, X_scaled: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        """이미 표준화된 float32 배열을 배치 단위로 추론해 확률을 반환합니다."""
        self.model.eval()
        outputs: list[np.ndarray] = []
        n = len(X_scaled)
        with torch.no_grad():
            for start in range(0, n, batch_size):
                xb = torch.from_numpy(X_scaled[start : start + batch_size]).to(self.device)
                probs = torch.sigmoid(self.model(xb)).cpu().numpy().astype(np.float32)
                outputs.append(probs)
        return np.concatenate(outputs, axis=0) if outputs else np.empty(0, dtype=np.float32)

    def predict_proba(self, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        """원본 피처 배열을 받아 사기 확률 [0, 1] (float32)를 반환합니다."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        X_scaled = self.scaler.transform(arr).astype(np.float32)
        return self._predict_scaled(X_scaled, batch_size=batch_size)

    def save(self, path: Path) -> None:
        """모델 가중치·스케일러 통계·하이퍼파라미터를 하나의 체크포인트 파일(.pt)로 저장합니다."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "in_features": self.in_features,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "scaler_mean": self.scaler.mean_.astype(np.float32),
            "scaler_scale": self.scaler.scale_.astype(np.float32),
            "state_dict": self.model.cpu().state_dict(),
            "best_val_pr_auc": self.best_val_pr_auc,
            "history": self.history,
        }
        torch.save(payload, path)
        self.model.to(self.device)

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> PyTorchFraudClassifier:
        """저장된 체크포인트(.pt)를 복원합니다."""
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(
            in_features=int(ckpt["in_features"]),
            hidden_dim=int(ckpt["hidden_dim"]),
            dropout=float(ckpt["dropout"]),
            device=device,
        )
        obj.model.load_state_dict(ckpt["state_dict"])
        obj.model.to(obj.device)
        obj.scaler.mean_ = ckpt["scaler_mean"].astype(np.float64)
        obj.scaler.scale_ = ckpt["scaler_scale"].astype(np.float64)
        obj.scaler.var_ = obj.scaler.scale_ ** 2
        obj.scaler.n_features_in_ = obj.in_features
        obj.best_val_pr_auc = float(ckpt.get("best_val_pr_auc", 0.0))
        obj.history = ckpt.get("history", [])
        return obj

    def export_onnx(self, onnx_path: Path) -> Path:
        """스케일러를 그래프 내부에 포함시켜 단일 ONNX 파일(opset 17)로 내보냅니다."""
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        scale_safe = np.where(self.scaler.scale_ == 0, 1.0, self.scaler.scale_).astype(np.float32)
        wrapper = _OnnxExportWrapper(
            model=copy.deepcopy(self.model).cpu().eval(),
            mean=self.scaler.mean_.astype(np.float32),
            scale=scale_safe,
        ).eval()

        dummy = torch.zeros((1, self.in_features), dtype=torch.float32)
        # PyTorch 2.x 기본 dynamo exporter는 환경에 따라 onnxscript 의존성이 필요할 수 있어
        # 호환성이 가장 높은 legacy TorchScript exporter(dynamo=False)를 명시합니다.
        torch.onnx.export(
            wrapper,
            dummy,
            str(onnx_path),
            input_names=["features"],
            output_names=["fraud_prob"],
            dynamic_axes={"features": {0: "batch_size"}, "fraud_prob": {0: "batch_size"}},
            opset_version=17,
            dynamo=False,
        )
        return onnx_path
