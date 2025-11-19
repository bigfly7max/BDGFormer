from __future__ import annotations

import logging

import torch
from omegaconf import DictConfig, ListConfig
from pytorch_lightning.callbacks import Callback, EarlyStopping
from pytorch_lightning.utilities.types import EPOCH_OUTPUT, STEP_OUTPUT
from torch import Tensor, optim

from anomalib.models.components import AnomalyModule
from .torch_model import BdgformerModel
from .loss import BdgformerLoss

logger = logging.getLogger(__name__)


class Bdgformer(AnomalyModule):

    def __init__(
        self,
        lr: float = 0.0002,
        beta1: float = 0.5,
        beta2: float = 0.999,
        enc_in: int = 1,
        c_out: int = 1,
        d_model: int = 512,
        n_heads: int = 8,
        e_layers: int = 3,
        d_ff: int = 512,
        dropout: float = 0.0,
        flw_len: int = 4,
        pkt_len: int = 40,
        temperature=1,
        loss_info=None,
        sub_dim=1,
    ) -> None:
        super().__init__()

        self.model = BdgformerModel(sub_dim=sub_dim, flw_len=flw_len, pkt_len=pkt_len, enc_in=enc_in, c_out=c_out, d_model=d_model, n_heads=n_heads, e_layers=e_layers, d_ff=d_ff, dropout=dropout, temperature=temperature)
        self.learning_rate = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.loss = BdgformerLoss(temperature=temperature, loss_info=loss_info, sub_dim=sub_dim)
        self.loss_info = loss_info

    def _reset_min_max(self) -> None:
        """Resets min_max scores."""
        self.min_scores = torch.tensor(float("inf"), dtype=torch.float32)
        self.max_scores = torch.tensor(float("-inf"), dtype=torch.float32)

    def _normalize(self, scores: Tensor) -> Tensor:
        """Normalize the scores based on min/max of entire dataset.

        Args:
            scores (Tensor): Un-normalized scores.

        Returns:
            Tensor: Normalized scores.
        """
        scores = (scores - self.min_scores.to(scores.device)) / (
            self.max_scores.to(scores.device) - self.min_scores.to(scores.device)
        )
        return scores

    def configure_optimizers(self) -> list[optim.Optimizer]:
        """Configures optimizers for each decoder.

        Note:
            This method is used for the existing CLI.
            When PL CLI is introduced, configure optimizers method will be
                deprecated, and optimizers will be configured from either
                config.yaml file or from CLI.

        Returns:
            Optimizer: Adam optimizer for each decoder
        """
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            betas=(self.beta1, self.beta2),
        )
        return optimizer #[optimizer, optimizer]

    def training_step(
        self, batch: dict[str, str | Tensor], batch_idx: int
    ) -> STEP_OUTPUT:  # multi optim can use optimizer_idx: int
        """Training step.

        Args:
            batch (dict[str, str | Tensor]): Input batch containing images.
            batch_idx (int): Batch index.
            optimizer_idx (int): Optimizer which is being called for current training step.

        Returns:
            STEP_OUTPUT: Loss
        """
        del batch_idx
        # forward pass
        output, info_loss = self.model(batch["data"])
        loss = self.loss(batch["data"], output, self.current_epoch)
        loss += info_loss * self.loss_info
        self.log("train_loss", loss.item(), on_epoch=True, prog_bar=True, logger=True)
        
        return {"loss": loss}

    def on_validation_start(self) -> None:
        """Reset min and max values for current validation epoch."""
        self._reset_min_max()
        return super().on_validation_start()

    def validation_step(self, batch: dict[str, str | Tensor], *args, **kwargs) -> STEP_OUTPUT:
        """Update min and max scores from the current step.

        Args:
            batch (dict[str, str | Tensor]): Predicted difference between z and z_hat.

        Returns:
            (STEP_OUTPUT): Output predictions.
        """
        batch["data"] = batch["data"]
        batch["pred_scores"] = self.model(batch["data"])
        return batch

    def validation_epoch_end(self, outputs: EPOCH_OUTPUT) -> EPOCH_OUTPUT:
        """Normalize outputs based on min/max values."""
        logger.info("Normalizing validation outputs based on min/max values.")
        for prediction in outputs:
            prediction["pred_scores"] = self._normalize(prediction["pred_scores"])
        super().validation_epoch_end(outputs)
        return outputs

    def on_test_start(self) -> None:
        """Reset min max values before test batch starts."""
        self._reset_min_max()
        return super().on_test_start()

    def test_step(self, batch: dict[str, str | Tensor], batch_idx: int, *args, **kwargs) -> STEP_OUTPUT:
        """Update min and max scores from the current step."""
        super().test_step(batch, batch_idx)
        return batch

    def test_epoch_end(self, outputs: EPOCH_OUTPUT) -> EPOCH_OUTPUT:
        """Normalize outputs based on min/max values."""
        anomaly_scores = []
        logger.info("Normalizing test outputs based on min/max values.")
        for prediction in outputs:
            anomaly_scores.append(prediction["pred_scores"])
        super().test_epoch_end(outputs)

        return outputs


class BdgformerLightning(Bdgformer):
    def __init__(self, hparams: DictConfig | ListConfig) -> None:
        super().__init__(
            lr=hparams.model.lr,
            beta1=hparams.model.beta1,
            beta2=hparams.model.beta2,
            enc_in=hparams.dataset.sub_dim,
            c_out=hparams.dataset.sub_dim,
            d_model = hparams.model.d_model,
            n_heads = hparams.model.n_heads,
            e_layers = hparams.model.e_layers,
            d_ff = hparams.model.d_model,
            dropout = hparams.model.dropout,
            flw_len = hparams.dataset.flw_len,
            pkt_len = hparams.dataset.pkt_len,
            temperature= hparams.model.temperature,
            loss_info= hparams.model.loss_info,
            sub_dim=hparams.dataset.sub_dim,
        )
        self.hparams: DictConfig | ListConfig  # type: ignore
        self.save_hyperparameters(hparams)

    def configure_callbacks(self) -> list[Callback]:
        """Configure model-specific callbacks.
        """
        early_stopping = EarlyStopping(
            monitor=self.hparams.model.early_stopping.metric,
            patience=self.hparams.model.early_stopping.patience,
            mode=self.hparams.model.early_stopping.mode,
        )
        return [early_stopping]