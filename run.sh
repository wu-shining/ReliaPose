#!/bin/bash
# -*- coding:utf8 -*- 
set -e

torchrun --nproc_per_node=8 train.py --cfg configs/posetrack2017_VitB.yaml
# torchrun --nproc_per_node=8 train.py --cfg configs/posetrack2018_VitB.yaml
# torchrun --nproc_per_node=8 train.py --cfg configs/posetrack2021_VitB.yaml


# python val.py \
#     --cfg configs/posetrack2017_VitB.yaml \
#     --weights /path/to/best_model.pt \
#     --output ./OUTPUTS/eval_posetrack2017_VitB

