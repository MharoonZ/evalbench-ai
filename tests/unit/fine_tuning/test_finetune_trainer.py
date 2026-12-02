"""The training loop: schedules, accumulation, checkpoints, resume, early stopping, cancellation.

A 2-parameter linear regression stands in for the language model so every property can be checked
exactly and in milliseconds; the loop itself does not know what it is training.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from eval_engine.core.cancel import CancellationToken  # noqa: E402
from eval_engine.fine_tuning import FineTuningError, TrainingConfig, lr_multiplier, plan_steps, train_loop  # noqa: E402
from eval_engine.fine_tuning.trainer import (  # noqa: E402
    STATE_FILE,
    CheckpointInfo,
    StepRecord,
    directory_digest,
    epoch_order,
    list_checkpoints,
    micro_batch,
    resolve_resume,
)


class Problem:
    """y = 2x - 1 with a little fixed noise; validation loss is the MSE on held-out points."""

    def __init__(self, n: int = 32, seed: int = 0, dropout: float = 0.0) -> None:
        g = torch.Generator().manual_seed(123)
        self.x = torch.randn(n, 1, generator=g)
        self.y = 2 * self.x - 1 + 0.01 * torch.randn(n, 1, generator=g)
        self.vx = torch.randn(16, 1, generator=g)
        self.vy = 2 * self.vx - 1
        torch.manual_seed(seed)
        self.model = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(1, 1))
        self.seen: list[list[int]] = []

    def loss(self, indices: list[int]) -> Any:
        self.seen.append(list(indices))
        return torch.nn.functional.mse_loss(self.model(self.x[indices]), self.y[indices])

    def eval_loss(self) -> float:
        with torch.no_grad():
            return float(torch.nn.functional.mse_loss(self.model(self.vx), self.vy))

    def save(self, path: Path) -> None:
        torch.save(self.model.state_dict(), path / "weights.pt")

    def load(self, path: Path) -> None:
        self.model.load_state_dict(torch.load(path / "weights.pt", weights_only=True))

    def run(self, cfg: TrainingConfig, root: Path, **kwargs: Any) -> Any:
        return train_loop(
            self.model, n_examples=len(self.x), loss_fn=self.loss, eval_fn=self.eval_loss, cfg=cfg, checkpoint_root=root,
            save_weights=self.save, load_weights=self.load, seed=5, **kwargs,
        )  # fmt: skip


def config(**overrides: Any) -> TrainingConfig:
    base: dict[str, Any] = {"learning_rate": 0.3, "batch_size": 8, "num_epochs": 5, "eval_steps": 5, "save_steps": 5, "warmup_ratio": 0.0, "lr_scheduler": "constant"}
    return TrainingConfig(**{**base, **overrides})


# -------------------------------------------------------------------------------- schedule + plan


def test_lr_multiplier_reference_values() -> None:
    kw = {"total_steps": 10, "warmup_steps": 2}
    # linear warm-up reaches the peak on the first post-warm-up step and never starts at exactly zero
    assert [lr_multiplier(s, schedule="constant", **kw) for s in range(4)] == pytest.approx([1 / 3, 2 / 3, 1.0, 1.0])
    assert [lr_multiplier(s, schedule="linear", **kw) for s in (2, 4, 6, 10)] == pytest.approx([1.0, 0.75, 0.5, 0.0])
    cosine = [lr_multiplier(s, schedule="cosine", **kw) for s in (2, 4, 6, 8, 10)]
    assert cosine == pytest.approx([1.0, 0.5 * (1 + math.cos(math.pi / 4)), 0.5, 0.5 * (1 + math.cos(3 * math.pi / 4)), 0.0])
    assert lr_multiplier(0, total_steps=5, warmup_steps=0, schedule="cosine") == 1.0
    with pytest.raises(ValueError, match="unknown lr schedule"):
        lr_multiplier(3, total_steps=5, warmup_steps=0, schedule="exotic")


def test_cosine_schedule_matches_transformers_after_warmup() -> None:
    from transformers import get_cosine_schedule_with_warmup

    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    reference = get_cosine_schedule_with_warmup(opt, num_warmup_steps=0, num_training_steps=20)
    expected = []
    for _ in range(20):
        expected.append(opt.param_groups[0]["lr"])
        opt.step()
        reference.step()
    assert [lr_multiplier(s, total_steps=20, warmup_steps=0, schedule="cosine") for s in range(20)] == pytest.approx(expected)


def test_plan_steps() -> None:
    plan = plan_steps(100, TrainingConfig(batch_size=16, num_epochs=3, gradient_accumulation_steps=2, warmup_ratio=0.1))
    assert (plan.batches_per_epoch, plan.total_steps, plan.warmup_steps, plan.effective_batch_size) == (7, 11, 1, 32)
    assert plan_steps(100, TrainingConfig(max_steps=4, warmup_steps=50)).warmup_steps == 3, "warm-up can never swallow the whole run"
    assert plan_steps(5, TrainingConfig(batch_size=16, num_epochs=0.1)).total_steps == 1
    with pytest.raises(FineTuningError, match="empty dataset"):
        plan_steps(0, TrainingConfig())


def test_batches_cover_every_example_once_per_epoch_and_depend_only_on_seed() -> None:
    assert sorted(epoch_order(10, seed=1, epoch=0)) == list(range(10))
    assert epoch_order(10, 1, 0) == epoch_order(10, 1, 0)
    assert epoch_order(10, 1, 0) != epoch_order(10, 1, 1) and epoch_order(10, 1, 0) != epoch_order(10, 2, 0)
    torch.manual_seed(999)  # the global RNG must not influence the data order
    first_epoch = [micro_batch(10, 4, 1, i) for i in range(3)]
    assert [len(b) for b, _ in first_epoch] == [4, 4, 2] and {e for _, e in first_epoch} == {0}
    assert sorted(i for b, _ in first_epoch for i in b) == list(range(10))
    assert micro_batch(10, 4, 1, 3)[1] == 1


# ------------------------------------------------------------------------------------------ loop


def test_training_reduces_loss_and_records_every_step(tmp_path: Path) -> None:
    problem = Problem()
    logged: list[StepRecord] = []
    outcome = problem.run(config(lr_scheduler="cosine", warmup_steps=2), tmp_path, on_log=logged.append)
    assert outcome.final_step == outcome.plan.total_steps == 20 and outcome.epochs_completed == 5.0
    assert [r.step for r in outcome.history] == list(range(1, 21)) and logged == outcome.history
    assert outcome.history[-1].train_loss < 0.1 * outcome.history[0].train_loss
    assert [r.step for r in outcome.history if r.eval_loss is not None] == [5, 10, 15, 20]
    lrs = [r.learning_rate for r in outcome.history]
    assert lrs[:3] == pytest.approx([0.3 / 3, 0.3 * 2 / 3, 0.3]) and lrs[-1] < lrs[10] < lrs[3]
    assert outcome.best_step == 20 and outcome.best_eval_loss == pytest.approx(problem.eval_loss())
    assert outcome.stop_reason == "completed" and not outcome.stopped_early
    assert outcome.mixed_precision == {"requested": "off", "applied": False, "dtype": None, "reason": "not requested"}
    assert all(sorted(i for batch in problem.seen[e * 4 : e * 4 + 4] for i in batch) == list(range(32)) for e in range(5))


def test_mixed_precision_is_reported_as_not_applied_on_cpu(tmp_path: Path) -> None:
    outcome = Problem().run(config(mixed_precision="fp16", num_epochs=1), tmp_path, device="cpu")
    assert outcome.mixed_precision["requested"] == "fp16" and outcome.mixed_precision["applied"] is False
    assert "only applied on CUDA" in outcome.mixed_precision["reason"]


def test_gradient_accumulation_equals_a_larger_batch(tmp_path: Path) -> None:
    """Two accumulated micro-batches of 4 must give the same update as one batch of 8 with the same examples."""
    big, small = Problem(), Problem()
    out_big = big.run(config(batch_size=8, gradient_accumulation_steps=1, num_epochs=1, max_grad_norm=None), tmp_path / "a")
    # replay the big run's batches as two halves each
    halves = [half for batch in big.seen for half in (batch[:4], batch[4:])]
    queue = iter(halves)
    small_out = train_loop(
        small.model, n_examples=32, loss_fn=lambda _: small.loss(next(queue)), eval_fn=None, checkpoint_root=tmp_path / "b",
        cfg=config(batch_size=4, gradient_accumulation_steps=2, num_epochs=1, max_grad_norm=None), save_weights=small.save, load_weights=small.load,
    )  # fmt: skip
    assert small_out.final_step == out_big.final_step == 4 and small_out.plan.effective_batch_size == 8
    for a, b in zip(big.model.parameters(), small.model.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-6)
    assert [r.train_loss for r in small_out.history] == pytest.approx([r.train_loss for r in out_big.history], abs=1e-5)


def test_checkpoints_retention_best_and_digest(tmp_path: Path) -> None:
    problem = Problem()
    seen: list[CheckpointInfo] = []
    outcome = problem.run(config(keep_last_k=2), tmp_path, on_checkpoint=seen.append)
    assert [c.step for c in seen] == [5, 10, 15, 20]
    assert [c.step for c in outcome.checkpoints] == [15, 20], "only the K newest survive (the best one is step 20 here)"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["checkpoint-15", "checkpoint-20"]
    best = outcome.checkpoints[-1]
    assert best.is_best and not outcome.checkpoints[0].is_best and best.metrics["eval_loss"] == outcome.best_eval_loss
    size, sha = directory_digest(Path(best.path))
    assert (size, sha) == (best.size_bytes, best.sha256) and len(sha) == 64
    assert [c.model_dump() for c in list_checkpoints(tmp_path)] == [c.model_dump() for c in outcome.checkpoints]
    # the digest covers weights only, so it is reproducible across runs with identical weights
    again = Problem().run(config(keep_last_k=2), tmp_path / "again")
    assert again.checkpoints[-1].sha256 == best.sha256


def scripted(problem: Problem, losses: list[float], cfg: TrainingConfig, root: Path) -> Any:
    """Run with a scripted validation curve so that 'best' and 'patience' are fully controlled."""
    queue = iter(losses)
    return train_loop(
        problem.model, n_examples=32, loss_fn=problem.loss, eval_fn=lambda: next(queue), cfg=cfg, checkpoint_root=root,
        save_weights=problem.save, load_weights=problem.load, seed=5,
    )  # fmt: skip


def test_best_checkpoint_survives_retention_and_is_restored(tmp_path: Path) -> None:
    problem = Problem()
    outcome = scripted(problem, [1.0, 0.4, 0.7, 0.9], config(keep_last_k=1, save_steps=None), tmp_path / "a")
    assert (outcome.best_step, outcome.best_eval_loss, outcome.final_step) == (10, 0.4, 20)
    assert [(c.step, c.is_best) for c in outcome.checkpoints] == [(10, True), (20, False)], "the best checkpoint is exempt from keep_last_k"
    assert outcome.loaded_best
    best_weights = torch.load(tmp_path / "a" / "checkpoint-10" / "weights.pt", weights_only=True)
    assert all(torch.equal(v, best_weights[k]) for k, v in problem.model.state_dict().items())

    last = Problem()
    kept = scripted(last, [1.0, 0.4, 0.7, 0.9], config(keep_last_k=1, save_steps=None, load_best_at_end=False), tmp_path / "b")
    assert not kept.loaded_best
    assert not all(torch.equal(v, best_weights[k]) for k, v in last.model.state_dict().items())

    untracked = scripted(Problem(), [1.0, 0.4, 0.7, 0.9], config(keep_last_k=1, save_steps=None, save_best=False), tmp_path / "c")
    assert [c.step for c in untracked.checkpoints] == [20] and not untracked.loaded_best, "save_best=False keeps no best checkpoint to go back to"


def test_early_stopping(tmp_path: Path) -> None:
    curve = [1.0, 0.5, 0.6, 0.495, 0.55, 0.52, 0.51, 0.3]
    stopped = scripted(Problem(), curve, config(num_epochs=10, early_stopping_patience=2), tmp_path / "a")
    assert stopped.stopped_early and "did not improve for 2 evaluation(s)" in stopped.stop_reason
    assert (stopped.best_step, stopped.final_step, stopped.plan.total_steps) == (20, 30, 40), "patience counts evaluations, not steps"
    assert stopped.checkpoints[-1].step == 30 and stopped.loaded_best
    # with min_delta the tiny improvement 0.5 -> 0.495 does not reset the counter, so the run stops earlier
    strict = scripted(Problem(), curve, config(num_epochs=10, early_stopping_patience=2, early_stopping_min_delta=0.01), tmp_path / "b")
    assert (strict.best_step, strict.final_step) == (10, 20)
    patient = scripted(Problem(), curve, config(num_epochs=10), tmp_path / "c")
    assert not patient.stopped_early and patient.final_step == 40 and patient.best_step == 40


def test_resume_reproduces_an_uninterrupted_run_exactly(tmp_path: Path) -> None:
    cfg = {"lr_scheduler": "cosine", "warmup_steps": 3, "num_epochs": 5, "save_steps": 10, "weight_decay": 0.01}
    straight = Problem(dropout=0.2)
    full = straight.run(config(**cfg), tmp_path / "straight")

    interrupted = Problem(dropout=0.2)
    stop = CancellationToken()
    part = interrupted.run(config(**cfg), tmp_path / "resumed", cancel=stop, on_log=lambda r: stop.cancel() if r.step == 13 else None)
    assert part.cancelled and part.final_step == 13 and [c.step for c in part.checkpoints] == [5, 10]

    resumed = Problem(dropout=0.2, seed=77)  # different init: everything must come from the checkpoint
    torch.manual_seed(4242)
    out = resumed.run(config(**cfg, resume_from_checkpoint="latest"), tmp_path / "resumed")
    assert out.resumed_at_step == 10 and out.resumed_from.endswith("checkpoint-10") and out.final_step == 20
    for a, b in zip(straight.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(a, b), "resumed weights must be bit-identical on CPU"
    assert [(r.step, r.train_loss, r.eval_loss, r.learning_rate) for r in out.history] == [(r.step, r.train_loss, r.eval_loss, r.learning_rate) for r in full.history]
    assert out.checkpoints[-1].sha256 == full.checkpoints[-1].sha256
    assert resumed.seen == straight.seen[10:], "the resumed run must replay exactly the remaining batches"


def test_resume_errors_and_explicit_path(tmp_path: Path) -> None:
    problem = Problem()
    problem.run(config(num_epochs=2), tmp_path)
    assert resolve_resume(tmp_path, None) is None and resolve_resume(tmp_path / "empty", "latest") is None
    with pytest.raises(FineTuningError, match="not a checkpoint directory"):
        resolve_resume(tmp_path, str(tmp_path / "nope"))
    with pytest.raises(FineTuningError, match="different schedule"):
        Problem().run(config(num_epochs=3, resume_from_checkpoint=str(tmp_path / "checkpoint-5")), tmp_path)
    done = Problem().run(config(num_epochs=2, resume_from_checkpoint=str(tmp_path / "checkpoint-8")), tmp_path)
    assert done.final_step == 8 and done.resumed_at_step == 8 and len(done.history) == 8, "resuming a finished run is a no-op"
    # a half-written checkpoint (no checkpoint.json) is never picked up by 'latest'
    (tmp_path / "checkpoint-99").mkdir()
    (tmp_path / "checkpoint-99" / STATE_FILE).write_bytes(b"garbage")
    assert resolve_resume(tmp_path, "latest") == tmp_path / "checkpoint-8"


def test_cancellation_before_the_first_step(tmp_path: Path) -> None:
    token = CancellationToken()
    token.cancel()
    outcome = Problem().run(config(), tmp_path, cancel=token)
    assert outcome.cancelled and outcome.final_step == 0 and outcome.history == [] and outcome.checkpoints == []


def test_failure_modes(tmp_path: Path) -> None:
    frozen = Problem()
    for p in frozen.model.parameters():
        p.requires_grad_(False)
    with pytest.raises(FineTuningError, match="no trainable parameters"):
        frozen.run(config(), tmp_path)
    diverging = Problem()
    with pytest.raises(FineTuningError, match="non-finite at step 1"):
        train_loop(
            diverging.model, n_examples=32, loss_fn=lambda idx: diverging.loss(idx) * float("nan"), eval_fn=None, cfg=config(),
            checkpoint_root=tmp_path, save_weights=diverging.save, load_weights=diverging.load,
        )  # fmt: skip


def test_logging_interval_and_extras(tmp_path: Path) -> None:
    problem = Problem()
    outcome = train_loop(
        problem.model, n_examples=32, loss_fn=lambda idx: (problem.loss(idx), {"reward_accuracy": 0.5}), eval_fn=None,
        cfg=config(logging_steps=4, num_epochs=2.5, save_steps=None), checkpoint_root=tmp_path, save_weights=problem.save, load_weights=problem.load,
    )  # fmt: skip
    assert [r.step for r in outcome.history] == [4, 8, 10]
    assert outcome.history[0].extra == {"reward_accuracy": 0.5} and outcome.best_step is None
    assert [c.step for c in outcome.checkpoints] == [10], "save_steps=None still writes the final checkpoint"
