"""A small PyTorch multilayer perceptron with an explicit training loop, wrapped as scikit-learn estimators.

The wrappers (:class:`TorchMLPClassifier`, :class:`TorchMLPRegressor`) implement ``fit`` / ``predict`` /
``predict_proba`` and ``get_params`` so the network can sit at the end of the same ``Pipeline`` as the
scikit-learn models and go through the identical split / CV / search / test protocol.

The loop is written out by hand on purpose (``Dataset`` + ``DataLoader``, forward pass, loss, backward
pass, optimizer step, validation loop, best-checkpoint tracking, early stopping) because this module is
also the laboratory's reference example of a correct training loop.

GPU note: device selection supports CUDA, but this code path has only ever been executed on CPU in the
project's test environment. Treat GPU training as untested.
"""

from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split
from sklearn.utils.validation import check_is_fitted

from eval_engine.classical_ml.config import MLConfigError, MLUnavailableError

try:  # torch is an optional extra; the rest of the laboratory works without it
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only on installs without the torch extra
    TORCH_AVAILABLE = False

# torch.manual_seed() seeds a process-global generator (weight init and dropout draw from it). Two
# trainings running in different threads would interleave their draws and lose reproducibility, so seeded
# training is serialized within the process.
_TRAIN_LOCK = threading.Lock()
ACTIVATIONS = ("relu", "tanh", "gelu")


def torch_unavailable_reason() -> str | None:
    if TORCH_AVAILABLE:
        return None
    return "PyTorch is not installed; install the optional extra with `uv sync --extra torch`"


def select_device(requested: str = "auto") -> str:
    """Resolve ``auto`` / ``cpu`` / ``cuda`` to a concrete device, failing clearly when it is missing."""
    reason = torch_unavailable_reason()
    if reason:
        raise MLUnavailableError(reason)
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise MLUnavailableError("device 'cuda' was requested but no CUDA GPU is available on this host")
        return requested
    raise MLConfigError(f"unknown device '{requested}' (use auto, cpu or cuda)")


if TORCH_AVAILABLE:

    class ArrayDataset(Dataset):  # type: ignore[type-arg]
        """Feature / target arrays as a map-style ``Dataset``."""

        def __init__(self, features: np.ndarray, targets: np.ndarray, *, classification: bool) -> None:
            self.features = torch.as_tensor(np.asarray(features, dtype=np.float32))
            self.targets = torch.as_tensor(
                np.asarray(targets), dtype=torch.long if classification else torch.float32
            )

        def __len__(self) -> int:
            return int(self.features.shape[0])

        def __getitem__(self, index: int) -> tuple[Any, Any]:
            return self.features[index], self.targets[index]

    class MLP(nn.Module):
        """Fully connected network: ``[Linear -> activation -> dropout] * len(hidden) -> Linear``."""

        def __init__(
            self,
            n_inputs: int,
            hidden_sizes: tuple[int, ...],
            n_outputs: int,
            activation: str,
            dropout: float,
        ) -> None:
            super().__init__()
            act: dict[str, type[nn.Module]] = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}
            layers: list[nn.Module] = []
            width = n_inputs
            for size in hidden_sizes:
                layers += [nn.Linear(width, size), act[activation]()]
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
                width = size
            layers.append(nn.Linear(width, n_outputs))
            self.net = nn.Sequential(*layers)

        def forward(self, x: Any) -> Any:
            return self.net(x)


class _TorchMLPBase(BaseEstimator):  # type: ignore[misc]
    _classification: bool = False

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] | list[int] = (64, 32),
        activation: str = "relu",
        dropout: float = 0.0,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        batch_size: int = 32,
        max_epochs: int = 100,
        patience: int = 10,
        min_delta: float = 1e-4,
        validation_fraction: float = 0.15,
        lr_scheduler: str = "plateau",
        device: str = "auto",
        random_state: int = 0,
        checkpoint_dir: str | None = None,
    ) -> None:
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.min_delta = min_delta
        self.validation_fraction = validation_fraction
        self.lr_scheduler = lr_scheduler
        self.device = device
        self.random_state = random_state
        self.checkpoint_dir = checkpoint_dir

    # ------------------------------------------------------------------------------------ validation
    def _check_params(self) -> tuple[int, ...]:
        hidden = tuple(int(h) for h in self.hidden_sizes)
        if not hidden or any(h < 1 for h in hidden) or len(hidden) > 6:
            raise MLConfigError("mlp.hidden_sizes must contain 1-6 positive layer widths")
        if self.activation not in ACTIVATIONS:
            raise MLConfigError(f"mlp.activation must be one of {ACTIVATIONS}")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise MLConfigError("mlp.dropout must be in [0, 1)")
        if not 0.0 <= float(self.validation_fraction) < 0.5:
            raise MLConfigError("mlp.validation_fraction must be in [0, 0.5)")
        if self.lr_scheduler not in ("plateau", "none"):
            raise MLConfigError("mlp.lr_scheduler must be 'plateau' or 'none'")
        if int(self.max_epochs) < 1 or int(self.batch_size) < 1 or int(self.patience) < 1:
            raise MLConfigError("mlp.max_epochs, batch_size and patience must be >= 1")
        return hidden

    # ----------------------------------------------------------------------------------- training loop
    def _fit(self, X: Any, y_encoded: np.ndarray, n_outputs: int) -> None:
        hidden = self._check_params()
        device_name = select_device(self.device)
        features = np.asarray(X, dtype=np.float32)
        if features.ndim != 2:
            raise MLConfigError("the MLP expects a 2-D feature matrix")
        self.n_features_in_ = int(features.shape[1])
        seed = int(self.random_state)

        # Inner validation split used ONLY for early stopping / checkpoint selection. It is carved out of
        # the data passed to fit(), so the outer validation and test sets are never seen by the loop.
        n = features.shape[0]
        n_val = round(n * float(self.validation_fraction))
        train_idx, val_idx = np.arange(n), np.array([], dtype=int)
        if n_val >= 2 and n - n_val >= 2:
            stratify = None
            if self._classification and np.bincount(y_encoded).min() >= 2 and n_val >= n_outputs:
                stratify = y_encoded
            train_idx, val_idx = train_test_split(
                np.arange(n), test_size=n_val, random_state=seed, stratify=stratify
            )
        has_val = val_idx.size > 0

        with _TRAIN_LOCK:
            saved_rng = torch.get_rng_state()
            saved_threads = torch.get_num_threads()
            try:
                # These networks are tiny: intra-op thread pools cost more in synchronisation than they
                # gain, and a single thread also removes any run-to-run variation in reduction order.
                if device_name == "cpu":
                    torch.set_num_threads(1)
                torch.manual_seed(seed)  # deterministic weight initialisation and dropout masks
                device = torch.device(device_name)
                model = MLP(self.n_features_in_, hidden, n_outputs, self.activation, float(self.dropout)).to(
                    device
                )
                criterion: nn.Module = nn.CrossEntropyLoss() if self._classification else nn.MSELoss()
                optimizer = torch.optim.Adam(
                    model.parameters(), lr=float(self.learning_rate), weight_decay=float(self.weight_decay)
                )
                scheduler = None
                if self.lr_scheduler == "plateau" and has_val:
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer, mode="min", factor=0.5, patience=3
                    )

                train_ds = ArrayDataset(
                    features[train_idx], y_encoded[train_idx], classification=self._classification
                )
                # A dedicated generator makes the shuffling order a function of the seed alone.
                loader_rng = torch.Generator().manual_seed(seed)
                train_loader = DataLoader(
                    train_ds, batch_size=int(self.batch_size), shuffle=True, generator=loader_rng
                )
                val_loader = None
                if has_val:
                    val_ds = ArrayDataset(
                        features[val_idx], y_encoded[val_idx], classification=self._classification
                    )
                    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

                history: list[dict[str, Any]] = []
                best_loss = float("inf")
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = 0
                epochs_without_improvement = 0
                stopped_early = False
                checkpoint_path = None
                if self.checkpoint_dir:
                    Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)
                    checkpoint_path = Path(self.checkpoint_dir) / "best.pt"

                for epoch in range(1, int(self.max_epochs) + 1):
                    model.train()
                    running, seen = 0.0, 0
                    for xb, yb in train_loader:
                        xb, yb = xb.to(device), yb.to(device)
                        optimizer.zero_grad()
                        output = model(xb)  # forward pass
                        loss = criterion(output if self._classification else output.squeeze(-1), yb)
                        loss.backward()  # backpropagation
                        optimizer.step()
                        running += float(loss.item()) * xb.shape[0]
                        seen += int(xb.shape[0])
                    train_loss = running / seen

                    val_loss: float | None = None
                    val_metric: float | None = None
                    if val_loader is not None:
                        val_loss, val_metric = self._validate(model, val_loader, criterion, device)
                    lr = float(optimizer.param_groups[0]["lr"])
                    monitored = val_loss if val_loss is not None else train_loss
                    improved = monitored < best_loss - float(self.min_delta)
                    if improved:
                        best_loss, best_epoch, epochs_without_improvement = monitored, epoch, 0
                        best_state = copy.deepcopy(
                            model.state_dict()
                        )  # in-memory checkpoint of the best model
                        if checkpoint_path is not None:
                            torch.save(
                                {"epoch": epoch, "model_state": best_state, "monitored_loss": monitored},
                                checkpoint_path,
                            )
                    else:
                        epochs_without_improvement += 1
                    history.append(
                        {
                            "epoch": epoch,
                            "train_loss": train_loss,
                            "val_loss": val_loss,
                            "val_metric": val_metric,
                            "lr": lr,
                            "is_best": improved,
                        }  # fmt: skip
                    )
                    if scheduler is not None and val_loss is not None:
                        scheduler.step(val_loss)
                    # Early stopping needs a validation signal; without one we train for max_epochs.
                    if has_val and epochs_without_improvement >= int(self.patience):
                        stopped_early = True
                        break

                model.load_state_dict(best_state)  # restore the best checkpoint, not the last epoch
                model.to("cpu").eval()  # keep the fitted module on CPU so the pickle loads anywhere
            finally:
                torch.set_rng_state(saved_rng)
                torch.set_num_threads(saved_threads)

        self.module_ = model
        self.history_ = history
        self.best_epoch_ = best_epoch
        self.n_epochs_run_ = len(history)
        self.stopped_early_ = stopped_early
        self.device_ = device_name
        self.n_train_samples_ = int(train_idx.size)
        self.n_validation_samples_ = int(val_idx.size)
        self.val_metric_name_ = ("accuracy" if self._classification else "r2") if has_val else None
        self.checkpoint_path_ = str(checkpoint_path) if checkpoint_path is not None else None

    def _validate(self, model: Any, loader: Any, criterion: Any, device: Any) -> tuple[float, float]:
        """Validation loop: no gradients, eval mode (dropout off). Returns (mean loss, metric)."""
        model.eval()
        total, seen = 0.0, 0
        outputs: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        with torch.no_grad():
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                output = model(xb)
                loss = criterion(output if self._classification else output.squeeze(-1), yb)
                total += float(loss.item()) * xb.shape[0]
                seen += int(xb.shape[0])
                outputs.append(output.cpu().numpy())
                targets.append(yb.cpu().numpy())
        out, target = np.concatenate(outputs), np.concatenate(targets)
        if self._classification:
            metric = float(np.mean(out.argmax(axis=1) == target))
        else:
            residual = float(np.sum((target - out.squeeze(-1)) ** 2))
            total_ss = float(np.sum((target - target.mean()) ** 2))
            metric = 1.0 - residual / total_ss if total_ss > 0 else 0.0
        return total / seen, metric

    def _forward(self, X: Any) -> np.ndarray:
        check_is_fitted(self, "module_")
        features = np.asarray(X, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != self.n_features_in_:
            raise ValueError(f"expected {self.n_features_in_} features, got shape {features.shape}")
        self.module_.eval()
        with torch.no_grad():
            out: np.ndarray = self.module_(torch.as_tensor(features)).numpy()
        return out

    def training_summary(self) -> dict[str, Any]:
        check_is_fitted(self, "module_")
        return {
            "device": self.device_,
            "gpu_path_tested": False,
            "epochs_run": self.n_epochs_run_,
            "max_epochs": int(self.max_epochs),
            "best_epoch": self.best_epoch_,
            "stopped_early": self.stopped_early_,
            "patience": int(self.patience),
            "n_train_samples": self.n_train_samples_,
            "n_validation_samples": self.n_validation_samples_,
            "val_metric": self.val_metric_name_,
            "n_parameters": int(sum(p.numel() for p in self.module_.parameters())),
            "loss": "cross_entropy" if self._classification else "mse_on_standardized_target",
        }


class TorchMLPClassifier(ClassifierMixin, _TorchMLPBase):  # type: ignore[misc]
    """MLP classifier trained with cross-entropy and Adam."""

    _classification = True

    def fit(self, X: Any, y: Any) -> TorchMLPClassifier:
        y_arr = np.asarray(y)
        self.classes_, encoded = np.unique(y_arr, return_inverse=True)
        if self.classes_.size < 2:
            raise MLConfigError("the MLP classifier needs at least two classes in the training data")
        self._fit(X, encoded.astype(np.int64), int(self.classes_.size))
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        logits = self._forward(X).astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        out: np.ndarray = exp / exp.sum(axis=1, keepdims=True)
        return out

    def predict(self, X: Any) -> np.ndarray:
        out: np.ndarray = self.classes_[self._forward(X).argmax(axis=1)]
        return out


class TorchMLPRegressor(RegressorMixin, _TorchMLPBase):  # type: ignore[misc]
    """MLP regressor trained with MSE on a standardized target (statistics from the fitting data only)."""

    _classification = False

    def fit(self, X: Any, y: Any) -> TorchMLPRegressor:
        y_arr = np.asarray(y, dtype=np.float64)
        self.y_mean_ = float(y_arr.mean())
        self.y_std_ = float(y_arr.std()) or 1.0
        self._fit(X, ((y_arr - self.y_mean_) / self.y_std_).astype(np.float32), 1)
        return self

    def predict(self, X: Any) -> np.ndarray:
        out: np.ndarray = self._forward(X).squeeze(-1).astype(np.float64) * self.y_std_ + self.y_mean_
        return out
