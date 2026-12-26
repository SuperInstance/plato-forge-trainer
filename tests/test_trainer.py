"""Tests for plato-forge-trainer — warmup, epochs, early stopping, checkpoints."""
import json

import pytest

from plato_forge_trainer import Checkpoint, EpochResult, ForgeTrainer, TrainingConfig


@pytest.fixture
def trainer():
    return ForgeTrainer(TrainingConfig(learning_rate=0.01, epochs=5, warmup_steps=4))


def const_loss(value):
    return lambda epoch: value


def test_train_step_returns_loss(trainer):
    assert trainer.train_step(lambda batch: 0.5, [1, 2, 3]) == 0.5


def test_train_step_counts_steps_and_samples(trainer):
    trainer.train_step(lambda b: 0.1, [1, 2])
    trainer.train_step(lambda b: 0.1, [1, 2, 3])
    assert trainer.summary()["total_steps"] == 2
    assert trainer.summary()["total_samples"] == 5


def test_learning_rate_warms_up(trainer):
    trainer.train_step(lambda b: 0.1, [])
    lr1 = trainer.summary()["current_lr"]
    trainer.train_step(lambda b: 0.1, [])
    lr2 = trainer.summary()["current_lr"]
    trainer.train_step(lambda b: 0.1, [])
    lr3 = trainer.summary()["current_lr"]
    assert lr1 < lr2 < lr3
    assert lr3 == pytest.approx(0.01 * 3 / 4)


def test_learning_rate_resets_after_warmup(trainer):
    for _ in range(6):
        trainer.train_step(lambda b: 0.1, [])
    assert trainer.summary()["current_lr"] == pytest.approx(0.01)


def test_zero_warmup_steps_does_not_divide_by_zero():
    trainer = ForgeTrainer(TrainingConfig(warmup_steps=0))
    trainer.train_step(lambda b: 0.1, [])
    assert trainer.summary()["current_lr"] == pytest.approx(trainer.config.learning_rate)


def test_epoch_records_result(trainer):
    result = trainer.epoch(const_loss(1.0), const_loss(0.5), data=[1, 2, 3])
    assert isinstance(result, EpochResult)
    assert result.epoch == 0
    assert result.train_loss == 1.0
    assert result.val_loss == 0.5
    assert result.samples == 3
    assert result.duration_s >= 0


def test_epoch_without_val_fn(trainer):
    result = trainer.epoch(const_loss(1.0))
    assert result.val_loss == 0.0
    assert result.samples == 0


def test_evaluator_is_used(trainer):
    trainer.set_evaluator(lambda data: 0.75)
    result = trainer.epoch(const_loss(1.0), const_loss(0.5), data=[1, 2])
    assert result.accuracy == 0.75


def test_learning_curve_reports_history(trainer):
    trainer.epoch(const_loss(1.0), const_loss(0.9), epoch_num=0)
    trainer.epoch(const_loss(0.8), const_loss(0.7), epoch_num=1)
    curve = trainer.learning_curve()
    assert curve["train_loss"] == [1.0, 0.8]
    assert curve["val_loss"] == [0.9, 0.7]
    assert curve["epochs"] == [0, 1]


def test_best_epoch_picks_lowest_val_loss(trainer):
    trainer.epoch(const_loss(1.0), const_loss(0.9), epoch_num=0)
    trainer.epoch(const_loss(1.0), const_loss(0.4), epoch_num=1)
    trainer.epoch(const_loss(1.0), const_loss(0.7), epoch_num=2)
    assert trainer.best_epoch().val_loss == 0.4


def test_best_epoch_none_without_history(trainer):
    assert trainer.best_epoch() is None


def test_should_stop_on_epoch_budget():
    trainer = ForgeTrainer(TrainingConfig(epochs=2, warmup_steps=0))
    assert trainer.should_stop() is False
    trainer.epoch(const_loss(1.0), epoch_num=0)
    assert trainer.should_stop() is False
    trainer.epoch(const_loss(1.0), epoch_num=1)
    assert trainer.should_stop() is True


def test_early_stopping_on_plateau():
    trainer = ForgeTrainer(TrainingConfig(epochs=100, early_stop_patience=2, min_delta=0.001, warmup_steps=0))
    trainer.epoch(const_loss(1.0), const_loss(0.5), epoch_num=0)
    trainer.epoch(const_loss(1.0), const_loss(0.6), epoch_num=1)
    assert trainer.should_stop() is False
    trainer.epoch(const_loss(1.0), const_loss(0.7), epoch_num=2)
    assert trainer.should_stop() is True


def test_early_stopping_resets_on_improvement():
    trainer = ForgeTrainer(TrainingConfig(epochs=100, early_stop_patience=2, min_delta=0.001, warmup_steps=0))
    trainer.epoch(const_loss(1.0), const_loss(0.5), epoch_num=0)
    trainer.epoch(const_loss(1.0), const_loss(0.6), epoch_num=1)
    trainer.epoch(const_loss(1.0), const_loss(0.1), epoch_num=2)
    assert trainer.should_stop() is False


def test_auto_checkpoint_on_interval():
    trainer = ForgeTrainer(TrainingConfig(epochs=100, checkpoint_interval=2, warmup_steps=0))
    trainer.epoch(const_loss(1.0), epoch_num=0)
    assert trainer.summary()["checkpoints"] == 0
    trainer.epoch(const_loss(1.0), epoch_num=1)
    assert trainer.summary()["checkpoints"] == 1
    trainer.epoch(const_loss(1.0), epoch_num=2)
    trainer.epoch(const_loss(1.0), epoch_num=3)
    assert trainer.summary()["checkpoints"] == 2


def test_auto_checkpoint_disabled_when_interval_is_zero():
    trainer = ForgeTrainer(TrainingConfig(epochs=100, checkpoint_interval=0, warmup_steps=0))
    trainer.epoch(const_loss(1.0), epoch_num=0)
    assert trainer.summary()["checkpoints"] == 0


def test_save_and_load_checkpoint(trainer, tmp_path):
    trainer.train_step(lambda b: 0.1, [1, 2])
    path = str(tmp_path / "ckpt.json")
    trainer.save_checkpoint(path, epoch=3, metadata={"tag": "x"})
    data = json.loads((tmp_path / "ckpt.json").read_text())
    assert data["epoch"] == 3
    assert data["metadata"] == {"tag": "x"}
    loaded = trainer.load_checkpoint(path)
    assert loaded["epoch"] == 3
    assert trainer.summary()["total_steps"] == 1


def test_save_checkpoint_creates_directory(trainer, tmp_path):
    path = str(tmp_path / "nested" / "dir" / "ckpt.json")
    trainer.save_checkpoint(path, epoch=1)
    assert (tmp_path / "nested" / "dir" / "ckpt.json").exists()


def test_load_checkpoint_missing_file_returns_empty(trainer, tmp_path):
    assert trainer.load_checkpoint(str(tmp_path / "nope.json")) == {}


def test_summary_reports_epochs(trainer):
    trainer.epoch(const_loss(1.0), epoch_num=0)
    trainer.epoch(const_loss(0.5), epoch_num=1)
    summary = trainer.summary()
    assert summary["epochs_completed"] == 2
    assert summary["best_train_loss"] == 0.5
    assert summary["early_stopped"] is False


def test_summary_empty_trainer(trainer):
    summary = trainer.summary()
    assert summary["epochs_completed"] == 0
    assert summary["best_train_loss"] == 0
    assert summary["total_time_s"] == 0


def test_stats_exposes_config(trainer):
    stats = trainer.stats
    assert stats["config"]["epochs"] == 5
    assert stats["config"]["lr"] == 0.01
