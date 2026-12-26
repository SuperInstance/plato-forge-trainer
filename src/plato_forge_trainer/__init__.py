"""Forge trainer — GPU training job manager, LoRA/embedding/genome modes.
Part of the PLATO framework."""
from .trainer import Checkpoint, EpochResult, ForgeTrainer, TrainingConfig

__version__ = "0.1.0"
__all__ = ["Checkpoint", "EpochResult", "ForgeTrainer", "TrainingConfig"]
