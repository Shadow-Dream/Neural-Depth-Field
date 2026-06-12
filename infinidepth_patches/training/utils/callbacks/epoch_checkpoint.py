from __future__ import annotations

from pathlib import Path

import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback


class SelectedEpochCheckpoint(Callback):
    def __init__(self, dirpath: str, epochs: list[int], prefix: str = "epoch", weights_only: bool = True):
        super().__init__()
        self.dirpath = Path(dirpath)
        self.epochs = {int(epoch) for epoch in epochs}
        self.prefix = str(prefix)
        self.weights_only = bool(weights_only)
        self._saved: set[int] = set()

    def _save(self, trainer: pl.Trainer, epoch: int) -> None:
        if epoch not in self.epochs or epoch in self._saved:
            return
        self.dirpath.mkdir(parents=True, exist_ok=True)
        trainer.save_checkpoint(
            self.dirpath / f"{self.prefix}{epoch:03d}.ckpt",
            weights_only=self.weights_only,
        )
        self._saved.add(epoch)

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._save(trainer, 0)

    def on_train_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self._save(trainer, int(trainer.current_epoch) + 1)
