import argparse
import os
import random

os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

import numpy as np
import torch
from torch.utils.data import DataLoader
from yacs.config import CfgNode

from core.function import validate
from core.loss import JointsMSELoss, ReliaPoseLoss
from datasets.zoo.posetrack.PoseTrack import PoseTrack
from models import MyVitPose, ReliaPose
from utils.common import VAL_PHASE
from utils.utils_save_results import save_results


def parse_args():
    parser = argparse.ArgumentParser(description='Pose model validation')
    parser.add_argument('--cfg', type=str, required=True, help='path to config file')
    parser.add_argument('--weights', type=str, required=True, help='path to checkpoint')
    parser.add_argument('--output', type=str, default=None,
                        help='override OUTPUT_DIR from the config')
    return parser.parse_args()


def load_config(path, output_dir=None):
    with open(path, 'r') as config_file:
        cfg = CfgNode.load_cfg(config_file)
    if output_dir:
        cfg.OUTPUT_DIR = output_dir
    cfg.freeze()
    return cfg


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


def build_model_and_loss(cfg, device):
    if cfg.MODEL.METHOD == 'MyVitPose':
        model = MyVitPose(cfg, phase=VAL_PHASE, device=device).to(device)
        loss = JointsMSELoss(use_target_weight=cfg.LOSS.USE_TARGET_WEIGHT).to(device)
    elif cfg.MODEL.METHOD == 'ReliaPose':
        model = ReliaPose(cfg, phase=VAL_PHASE, device=device).to(device)
        loss = ReliaPoseLoss(lambda_aux=cfg.LOSS.LAMBDA_AUX).to(device)
    else:
        raise ValueError(
            f"Unknown MODEL.METHOD {cfg.MODEL.METHOD!r}; "
            "expected 'MyVitPose' or 'ReliaPose'."
        )
    return model, loss


def build_val_loader(cfg):
    val_dataset = PoseTrack(cfg, phase=VAL_PHASE)
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.VAL.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.WORKERS,
        pin_memory=True,
    )
    return val_dataset, val_loader


def load_weights(model, weights_path, device):
    checkpoint = torch.load(weights_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.to(device).eval()


def main():
    args = parse_args()
    cfg = load_config(args.cfg, args.output)
    set_seed(cfg.SEED)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model, loss = build_model_and_loss(cfg, device)
    model = load_weights(model, args.weights, device)

    val_dataset, val_loader = build_val_loader(cfg)
    print(f'Validation set size: {len(val_dataset)}')

    performance_values, perf_indicator, val_loss, val_acc = validate(
        cfg,
        val_loader,
        val_dataset,
        model,
        loss,
        cfg.OUTPUT_DIR,
        999,
        device=device,
    )

    if cfg.SAVE_RESULTS:
        save_results(
            cfg,
            {
                'performance_values': performance_values,
                'perf_indicator': perf_indicator,
                'loss': val_loss,
            },
            cfg.OUTPUT_DIR,
        )

    print(f'Performance Indicator (mAP): {perf_indicator}')
    print(f'Validation Loss: {val_loss}')
    print(f'Validation Accuracy: {val_acc}')


if __name__ == '__main__':
    main()
