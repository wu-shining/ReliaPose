#!/usr/bin/python
# -*- coding:utf8 -*-

__all__ = ["get_dataset_name"]


def get_dataset_name(cfg):
    dataset_name = cfg.DATASET.NAME
    if dataset_name == "PoseTrack":
        dataset_version = "18" if cfg.DATASET.IS_POSETRACK18 else "17"
        dataset_name = dataset_name + dataset_version

    return dataset_name
