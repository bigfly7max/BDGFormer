"""Anomalib Datasets."""

# Copyright (C) 2022 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from enum import Enum

from omegaconf import DictConfig, ListConfig

from .avenue import Avenue
from .base import AnomalibDataModule, AnomalibDataset

from .traffic_1d_bdgformer import Traffic1DBdgformer

logger = logging.getLogger(__name__)


class DataFormat(str, Enum):
    """Supported Dataset Types"""
    Traffic1DBdgformer = 'traffic_1d_Bdgformer'


def get_datamodule(config: DictConfig | ListConfig) -> AnomalibDataModule:
    """Get Anomaly Datamodule.

    Args:
        config (DictConfig | ListConfig): Configuration of the anomaly model.

    Returns:
        PyTorch Lightning DataModule
    """
    logger.info("Loading the datamodule")

    datamodule: AnomalibDataModule

    # convert center crop to tuple
    center_crop = config.dataset.get("center_crop")
    if center_crop is not None:
        center_crop = (center_crop[0], center_crop[1])

    if config.dataset.format.lower() == DataFormat.Traffic1DBdgformer:
        datamodule = Traffic1DBdgformer(
        dataset_root=config.dataset.dataset_root,
        train_data_dir=config.dataset.train_data_dir,
        valid_data_dir=config.dataset.valid_data_dir,
        test_data_dir=config.dataset.test_data_dir,
        train_label_dir=config.dataset.train_label_dir,
        valid_label_dir=config.dataset.valid_label_dir,
        test_label_dir=config.dataset.test_label_dir,
        create_validation_set=config.dataset.create_validation_set,
        train_batch_size=config.dataset.train_batch_size,
        test_batch_size=config.dataset.test_batch_size,
        flw_len=config.dataset.flw_len,
        pkt_len=config.dataset.pkt_len,
        num_workers=config.dataset.num_workers,
        global_tokens=config.dataset.global_tokens,
        )
    else:
        raise ValueError(
            "Unknown dataset! \n"
            "If you use a custom dataset make sure you initialize it in"
            "`get_datamodule` in `anomalib.data.__init__.py"
        )

    return datamodule


__all__ = [
    "Traffic1DBdgformer",
]
