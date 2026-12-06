import os
import sys
import torch
import torch.nn as nn
import numpy as np
from mmpose.evaluation.functional import keypoint_pck_accuracy
from utils.common import TRAIN_PHASE, VAL_PHASE
import torch.nn.functional as F
from mmpose.apis import init_model
import logging

logger = logging.getLogger(__name__)


class MyVitPose(nn.Module):
    def __init__(self, cfg, device='cpu', phase='train'):
        super().__init__()

        self.device = device

        self.model = init_model(cfg.MODEL.CONFIG_FILE, cfg.MODEL.CHECKPOINT_FILE, device=device)
        self.backbone = self.model.backbone
        self.deconv_layer = self.model.head.deconv_layers
        self.final_layer = self.model.head.final_layer

        self.embed_dim = cfg.MODEL.EMBED_DIM
        self.num_joints = cfg.MODEL.NUM_JOINTS
        self.num_frames = cfg.WINDOWS_SIZE

        self.is_train = True if phase == 'train' else False

        logger.info(f"MyVitPose learnable parameters: {round(self.count_trainable_parameters() / 1e6, 1)} M")
        logger.info(f"MyVitPose backbone parameters: {round(self.count_backbone_parameters() / 1e6, 1)} M")
        logger.info(f"MyVitPose total parameters: {round(self.count_parameters() / 1e6, 1)} M")

    def count_trainable_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_backbone_parameters(self):
        return sum(p.numel() for p in self.backbone.parameters())

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, meta=None):
        batch_size, num_frames, C, H, W = x.shape

        # Only use center frame
        center_frame = x[:, num_frames // 2]  # [B, C, H, W]

        # Backbone
        features = self.backbone(center_frame)[0]

        # Deconvolution layers
        x = self.deconv_layer(features)

        # Final layer
        x = self.final_layer(x)

        return x

    def set_phase(self, phase):
        self.phase = phase
        self.is_train = True if phase == TRAIN_PHASE else False

    def get_accuracy(self, output, target, target_weight):
        N = output.shape[0]
        _, avg_acc, cnt = keypoint_pck_accuracy(
            output.detach().cpu().numpy(),
            target.detach().cpu().numpy(),
            target_weight[:, :, 0].detach().cpu().numpy() > 0,
            thr=0.05,
            norm_factor=np.ones((N, 2), dtype=np.float32))
        return avg_acc
