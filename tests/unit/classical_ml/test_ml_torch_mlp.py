"""The PyTorch MLP: training loop behaviour, early stopping, checkpointing, determinism (CPU only)."""

from __future__ import annotations

import itertools
import pickle
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from eval_engine.classical_ml import (  # noqa: E402
    MLConfigError,
    MLUnavailableError,
    TorchMLPClassifier,
    TorchMLPRegressor,
    select_device,
)

pytestmark = pytest.mark.torch


def _blobs(n: int = 240, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    centres = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
    return centres[y] + rng.normal(0, 0.7, (n, 2)), y


def test_classifier_learns_and_records_history() -> None:
    X, y = _blobs()
    model = TorchMLPClassifier(
        hidden_sizes=(16,), max_epochs=40, patience=40, learning_rate=0.01, random_state=1
    ).fit(X, y)
    assert model.score(X, y) > 0.95
    proba = model.predict_proba(X)
    assert proba.shape == (240, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_array_equal(model.predict(X), model.classes_[proba.argmax(axis=1)])

    history = model.history_
    assert len(history) == model.n_epochs_run_ == 40
    assert [h["epoch"] for h in history] == list(range(1, 41))
    assert set(history[0]) == {"epoch", "train_loss", "val_loss", "val_metric", "lr", "is_best"}
    assert history[-1]["train_loss"] < history[0]["train_loss"] * 0.5  # the loss actually went down
    assert all(0.0 <= h["val_metric"] <= 1.0 for h in history)
    summary = model.training_summary()
    assert summary["device"] == "cpu" and summary["gpu_path_tested"] is False
    assert summary["n_train_samples"] + summary["n_validation_samples"] == 240
    assert summary["n_parameters"] == (2 * 16 + 16) + (16 * 3 + 3)


def test_best_checkpoint_is_restored_and_early_stopping_uses_patience(tmp_path: Path) -> None:
    X, y = _blobs(seed=3)
    rng = np.random.default_rng(0)
    y_noisy = np.where(rng.random(y.size) < 0.35, rng.integers(0, 3, y.size), y)  # label noise -> overfitting
    model = TorchMLPClassifier(
        hidden_sizes=(64, 64), max_epochs=300, patience=5, learning_rate=0.02, lr_scheduler="none", random_state=0,
        checkpoint_dir=str(tmp_path / "ckpt"),
    ).fit(X, y_noisy)  # fmt: skip
    history = model.history_
    assert model.stopped_early_ is True and model.n_epochs_run_ < 300
    # stopped exactly `patience` epochs after the last improvement
    assert model.n_epochs_run_ == model.best_epoch_ + 5
    best = history[model.best_epoch_ - 1]
    assert best["is_best"] and best["val_loss"] == min(h["val_loss"] for h in history if h["is_best"])
    assert all(not h["is_best"] for h in history[model.best_epoch_ :])

    # the on-disk checkpoint is the best epoch, and the fitted module carries exactly those weights
    checkpoint = torch.load(tmp_path / "ckpt" / "best.pt", weights_only=True)
    assert checkpoint["epoch"] == model.best_epoch_
    assert checkpoint["monitored_loss"] == pytest.approx(best["val_loss"])
    for name, tensor in model.module_.state_dict().items():
        assert torch.equal(tensor, checkpoint["model_state"][name])


def test_training_is_deterministic_for_a_seed_and_differs_across_seeds() -> None:
    X, y = _blobs()
    kwargs = {"hidden_sizes": (8,), "max_epochs": 8, "dropout": 0.2}
    a = TorchMLPClassifier(random_state=3, **kwargs).fit(X, y)
    torch.manual_seed(999)  # unrelated global RNG activity must not matter
    torch.rand(10)
    b = TorchMLPClassifier(random_state=3, **kwargs).fit(X, y)
    c = TorchMLPClassifier(random_state=4, **kwargs).fit(X, y)
    assert a.history_ == b.history_
    np.testing.assert_array_equal(a.predict_proba(X), b.predict_proba(X))
    assert a.history_ != c.history_


def test_fit_restores_global_torch_state() -> None:
    X, y = _blobs(60)
    torch.manual_seed(123)
    threads = torch.get_num_threads()
    expected = torch.rand(3)
    torch.manual_seed(123)
    TorchMLPClassifier(hidden_sizes=(4,), max_epochs=2).fit(X, y)
    assert torch.equal(torch.rand(3), expected)
    assert torch.get_num_threads() == threads


def test_lr_scheduler_reduces_the_learning_rate_on_plateau() -> None:
    X, y = _blobs(seed=3)
    rng = np.random.default_rng(1)
    y_noisy = np.where(rng.random(y.size) < 0.4, rng.integers(0, 3, y.size), y)
    model = TorchMLPClassifier(
        hidden_sizes=(64,), max_epochs=60, patience=60, learning_rate=0.05, random_state=0
    ).fit(X, y_noisy)
    rates = [h["lr"] for h in model.history_]
    assert rates[0] == pytest.approx(0.05) and min(rates) < 0.05
    assert all(later <= earlier for earlier, later in itertools.pairwise(rates))


def test_regressor_fits_a_nonlinear_function_and_unstandardizes_predictions() -> None:
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (400, 1))
    y = 500.0 + 100.0 * np.sin(2 * X[:, 0]) + rng.normal(0, 5, 400)
    model = TorchMLPRegressor(
        hidden_sizes=(32, 32), max_epochs=150, patience=30, learning_rate=0.01, random_state=0
    ).fit(X, y)
    assert model.score(X, y) > 0.9  # R^2 in original units; a linear fit only reaches about 0.1 here
    assert 350 < model.predict(X).mean() < 650
    assert model.training_summary()["val_metric"] == "r2"


def test_no_validation_split_means_no_early_stopping() -> None:
    X, y = _blobs(60)
    model = TorchMLPClassifier(hidden_sizes=(4,), max_epochs=5, patience=1, validation_fraction=0.0).fit(X, y)
    assert model.n_epochs_run_ == 5 and model.stopped_early_ is False
    assert all(h["val_loss"] is None and h["val_metric"] is None for h in model.history_)
    assert model.training_summary()["n_validation_samples"] == 0


def test_pickle_round_trip_preserves_predictions() -> None:
    X, y = _blobs(90)
    model = TorchMLPClassifier(hidden_sizes=(8,), max_epochs=5).fit(X, y)
    clone = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(clone.predict_proba(X), model.predict_proba(X))


def test_device_selection_and_parameter_errors() -> None:
    assert select_device("cpu") == "cpu"
    assert select_device("auto") in ("cpu", "cuda")
    with pytest.raises(MLConfigError, match="unknown device"):
        select_device("quantum")
    if not torch.cuda.is_available():
        with pytest.raises(MLUnavailableError, match="no CUDA GPU"):
            select_device("cuda")
        with pytest.raises(MLUnavailableError):
            TorchMLPClassifier(device="cuda", max_epochs=1).fit(*_blobs(30))
    X, y = _blobs(30)
    for bad in (
        {"hidden_sizes": ()},
        {"activation": "swish"},
        {"dropout": 1.5},
        {"validation_fraction": 0.9},
        {"lr_scheduler": "cosine"},
        {"max_epochs": 0},
    ):
        with pytest.raises(MLConfigError):
            TorchMLPClassifier(**bad).fit(X, y)
    with pytest.raises(MLConfigError, match="two classes"):
        TorchMLPClassifier(max_epochs=1).fit(X, np.zeros(30, dtype=int))
    fitted = TorchMLPClassifier(hidden_sizes=(4,), max_epochs=1).fit(X, y)
    with pytest.raises(ValueError, match="expected 2 features"):
        fitted.predict(np.zeros((3, 5)))
