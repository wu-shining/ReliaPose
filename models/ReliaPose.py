"""ReliaPose: closed-loop reliability-aware temporal fusion.

Pipeline:
    1. A shared ViT backbone extracts per-frame features of shape
       [B, T, C, h, w].
    2. An independent deconvolution head predicts initial heatmaps for
       auxiliary supervision. Their channel-wise maximum is downsampled to
       obtain spatial-confidence maps.
    3. A temporal conformity estimator compares every frame with the target
       frame. Spatial confidence and temporal conformity are multiplied to
       obtain per-position reliability.
    4. Reliability-modulated temporal attention and spatial compensation
       refine the target-frame representation over multiple closed-loop
       rounds. After each non-final round, target confidence is recomputed
       from the fused representation with gradients detached.
    5. The main deconvolution head predicts the final target-frame heatmaps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from torchvision.ops import DeformConv2d
from mmpose.evaluation.functional import keypoint_pck_accuracy
from mmpose.apis import init_model
from utils.common import TRAIN_PHASE

import logging

logger = logging.getLogger(__name__)


# Spatial Confidence Estimation (paper Section 3.1)
# ---------------------------------------------------------------------------


class SpatialConfidenceEstimation(nn.Module):
    """Predict initial heatmaps and derive spatial-confidence maps."""

    def __init__(self, deconv_layers, final_layer, num_joints, feature_size):
        super().__init__()

        self.num_joints = num_joints
        self.feature_size = feature_size
        self.initial_deconv_layers = copy.deepcopy(deconv_layers)
        self.initial_final_layer = copy.deepcopy(final_layer)

    def forward(self, features):
        """
        Args:
            features: Per-frame backbone features of shape [B, T, C, h, w].

        Returns:
            spatial_confidence: Confidence maps of shape [B, T, 1, h, w].
            initial_heatmaps: Initial heatmaps of shape [B, T, K, H', W'].
        """
        B, T, C, h, w = features.shape
        feat_h, feat_w = self.feature_size

        flattened_features = features.reshape(B * T, C, h, w)
        deconvolved_features = self.initial_deconv_layers(flattened_features)
        initial_heatmaps = self.initial_final_layer(deconvolved_features)

        high_resolution_confidence = initial_heatmaps.max(dim=1, keepdim=True).values
        high_resolution_confidence = high_resolution_confidence.clamp(
            min=0.0, max=1.0
        )
        spatial_confidence = F.interpolate(
            high_resolution_confidence,
            size=(feat_h, feat_w),
            mode="bilinear",
            align_corners=False,
        )

        spatial_confidence = spatial_confidence.reshape(B, T, 1, h, w)
        initial_heatmaps = initial_heatmaps.reshape(
            B,
            T,
            self.num_joints,
            initial_heatmaps.shape[-2],
            initial_heatmaps.shape[-1],
        )

        return spatial_confidence, initial_heatmaps

    def extract_spatial_confidence(self, features):
        """
        Args:
            features: Target-frame features of shape [B, C, h, w].

        Returns:
            Spatial-confidence maps of shape [B, 1, h, w].
        """
        feat_h, feat_w = self.feature_size
        deconvolved_features = self.initial_deconv_layers(features)
        heatmaps = self.initial_final_layer(deconvolved_features)
        high_resolution_confidence = heatmaps.max(dim=1, keepdim=True).values
        high_resolution_confidence = high_resolution_confidence.clamp(
            min=0.0, max=1.0
        )
        return F.interpolate(
            high_resolution_confidence,
            size=(feat_h, feat_w),
            mode="bilinear",
            align_corners=False,
        )


# Temporal Conformity Estimator (paper Section 3.2)
# ---------------------------------------------------------------------------


class TemporalConformityEstimator(nn.Module):
    def __init__(self, embed_dim, reduction=4):
        super().__init__()
        mid_dim = embed_dim // reduction
        self.refine_net = nn.Sequential(
            nn.Conv2d(embed_dim, mid_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_dim, 1, kernel_size=1),
        )

    def forward(self, features):
        _, num_frames, _, _, _ = features.shape
        target_idx = num_frames // 2
        target_features = features[:, target_idx]

        conformity_maps = []
        for frame_idx in range(num_frames):
            frame_features = features[:, frame_idx]
            cosine_similarity = F.cosine_similarity(
                frame_features, target_features, dim=1
            ).unsqueeze(1)
            rescaled_similarity = (cosine_similarity + 1.0) / 2.0
            gated_features = frame_features * rescaled_similarity
            conformity_map = torch.sigmoid(self.refine_net(gated_features))
            conformity_maps.append(conformity_map)

        return torch.stack(conformity_maps, dim=1)


# Reliability-Modulated Temporal Attention (paper Section 3.3)
# ---------------------------------------------------------------------------


class ReliabilityModulatedTemporalAttention(nn.Module):
    def __init__(self, embed_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.scale = (embed_dim // num_heads) ** -0.5

    def forward(
        self,
        features,
        reliability_maps,
        target_idx,
        query_features=None,
        return_attention=False,
    ):
        B, T, C, h, w = features.shape
        num_positions = h * w
        feature_sequence = (
            features.reshape(B, T, C, num_positions)
            .permute(0, 3, 1, 2)
            .reshape(B * num_positions, T, C)
        )
        reliability_sequence = (
            reliability_maps.reshape(B, T, 1, num_positions)
            .permute(0, 3, 1, 2)
            .reshape(B * num_positions, T, 1)
        )

        if query_features is not None:
            target_features = (
                query_features.reshape(B, C, num_positions)
                .permute(0, 2, 1)
                .reshape(B * num_positions, 1, C)
            )
        else:
            target_features = feature_sequence[:, target_idx : target_idx + 1, :]

        target_reliability = reliability_sequence[:, target_idx : target_idx + 1, :]
        demand = 1.0 / torch.clamp(target_reliability, min=0.1)
        query = self.q_proj(target_features) * demand
        key = self.k_proj(feature_sequence) * reliability_sequence
        value = self.v_proj(feature_sequence) * reliability_sequence

        head_dim = C // self.num_heads
        query = query.reshape(B * num_positions, 1, self.num_heads, head_dim).permute(
            0, 2, 1, 3
        )
        key = key.reshape(B * num_positions, T, self.num_heads, head_dim).permute(
            0, 2, 1, 3
        )
        value = value.reshape(B * num_positions, T, self.num_heads, head_dim).permute(
            0, 2, 1, 3
        )

        attention = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        attention = F.softmax(attention, dim=-1)
        if return_attention:
            attention_weights = attention.mean(dim=1).squeeze(1).reshape(B, h, w, T)

        attention = self.attn_dropout(attention)
        fused_features = torch.matmul(attention, value)
        fused_features = fused_features.permute(0, 2, 1, 3).reshape(
            B * num_positions, 1, C
        )
        fused_features = self.out_proj(fused_features)
        fused_features = self.norm(fused_features + target_features)
        fused_features = (
            fused_features.squeeze(1)
            .reshape(B, num_positions, C)
            .permute(0, 2, 1)
            .reshape(B, C, h, w)
        )

        if return_attention:
            return fused_features, attention_weights
        return fused_features


# Spatial Compensation (paper Section 3.3)
# ---------------------------------------------------------------------------


class SpatialCompensationBlock(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.offset_head = nn.Conv2d(embed_dim, 2 * 3 * 3, kernel_size=3, padding=1)
        self.mask_head = nn.Conv2d(embed_dim, 1 * 3 * 3, kernel_size=3, padding=1)
        self.deform_conv = DeformConv2d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm2d(embed_dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        offset = self.offset_head(x)
        mask = torch.sigmoid(self.mask_head(x))
        out = self.deform_conv(x, offset, mask)
        out = self.act(self.norm(out))
        return out + x


class SpatialCompensation(nn.Module):
    def __init__(self, embed_dim, num_blocks=2):
        super().__init__()
        self.blocks = nn.ModuleList(
            [SpatialCompensationBlock(embed_dim) for _ in range(num_blocks)]
        )

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


# ReliaPose
# ---------------------------------------------------------------------------


class ReliaPose(nn.Module):
    """Closed-loop reliability-aware video pose estimator."""

    def __init__(self, cfg, device="cpu", phase="train", num_heads=4, num_rounds=4):
        super().__init__()

        self.device = device
        self.embed_dim = cfg.MODEL.EMBED_DIM
        self.num_joints = cfg.MODEL.NUM_JOINTS
        self.num_frames = cfg.WINDOWS_SIZE
        self.num_heads = num_heads
        self.num_rounds = num_rounds
        self.is_train = phase == TRAIN_PHASE

        # Shared ViTPose backbone and main prediction head.
        self.pose_model = init_model(
            cfg.MODEL.CONFIG_FILE, cfg.MODEL.CHECKPOINT_FILE, device=device
        )
        self.backbone = self.pose_model.backbone
        self.main_deconv_layers = self.pose_model.head.deconv_layers
        self.main_final_layer = self.pose_model.head.final_layer

        self.feature_h = cfg.MODEL.IMAGE_SIZE[1] // 16
        self.feature_w = cfg.MODEL.IMAGE_SIZE[0] // 16

        self.confidence_extractor = SpatialConfidenceEstimation(
            deconv_layers=self.main_deconv_layers,
            final_layer=self.main_final_layer,
            num_joints=self.num_joints,
            feature_size=(self.feature_h, self.feature_w),
        )

        self.conformity_estimator = TemporalConformityEstimator(
            embed_dim=self.embed_dim, reduction=4
        )

        self.reliability_attention = ReliabilityModulatedTemporalAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            dropout=0.1,
        )

        self.spatial_compensation = SpatialCompensation(
            embed_dim=self.embed_dim, num_blocks=2
        )

        self._log_model_info()

    def _log_model_info(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        backbone_p = sum(p.numel() for p in self.backbone.parameters())
        reliapose_modules = [
            self.confidence_extractor,
            self.conformity_estimator,
            self.reliability_attention,
            self.spatial_compensation,
        ]
        reliapose_p = sum(
            p.numel() for module in reliapose_modules for p in module.parameters()
        )
        logger.info(f"  total params:      {total / 1e6:.1f}M")
        logger.info(f"  trainable params:  {trainable / 1e6:.1f}M")
        logger.info(f"  backbone params:   {backbone_p / 1e6:.1f}M")
        logger.info(f"  ReliaPose params:  {reliapose_p / 1e6:.1f}M")
        logger.info(f"  num_rounds:        {self.num_rounds}")
        logger.info(f"  feature_size:      ({self.feature_h}, {self.feature_w})")

    def _extract_backbone_features(self, x):
        batch_size, num_frames, input_channels, image_h, image_w = x.shape
        flattened_input = x.reshape(
            batch_size * num_frames, input_channels, image_h, image_w
        )
        flattened_features = self.backbone(flattened_input)[0]
        _, feature_channels, feat_h, feat_w = flattened_features.shape
        return flattened_features.reshape(
            batch_size, num_frames, feature_channels, feat_h, feat_w
        )

    def _closed_loop_refinement(
        self,
        backbone_features,
        spatial_confidence,
        target_idx,
        return_all=False,
    ):
        """Refine target features through shared-parameter closed-loop rounds."""
        reference_features = backbone_features
        fused_target_features = None
        all_conformity = [] if return_all else None
        all_confidence = [] if return_all else None

        for round_idx in range(self.num_rounds):
            temporal_conformity = self.conformity_estimator(reference_features)
            if return_all:
                all_conformity.append(temporal_conformity)
                all_confidence.append(spatial_confidence.clone())

            reliability_maps = temporal_conformity * spatial_confidence

            is_last_round = round_idx == self.num_rounds - 1
            if return_all and is_last_round:
                fused_target_features, attention_weights = self.reliability_attention(
                    backbone_features,
                    reliability_maps,
                    target_idx,
                    query_features=fused_target_features,
                    return_attention=True,
                )
            else:
                fused_target_features = self.reliability_attention(
                    backbone_features,
                    reliability_maps,
                    target_idx,
                    query_features=fused_target_features,
                )

            fused_target_features = self.spatial_compensation(fused_target_features)

            if round_idx < self.num_rounds - 1:
                reference_features = backbone_features.clone()
                reference_features[:, target_idx] = fused_target_features

                # Neighbor confidence stays fixed; target confidence is refreshed.
                with torch.no_grad():
                    updated_target_confidence = (
                        self.confidence_extractor.extract_spatial_confidence(
                            fused_target_features.detach()
                        )
                    )
                spatial_confidence = spatial_confidence.clone()
                spatial_confidence[:, target_idx] = updated_target_confidence

        if return_all:
            return (
                fused_target_features,
                all_conformity,
                all_confidence,
                attention_weights,
            )
        return fused_target_features

    def forward(self, x, meta=None):
        """
        Returns:
            dict {
                'heatmaps': [B, K, H', W'] for the primary loss,
                'init_heatmaps': [B, T, K, H', W'] for auxiliary supervision,
            }
        """
        target_idx = x.shape[1] // 2

        backbone_features = self._extract_backbone_features(x)
        spatial_confidence, init_heatmaps = self.confidence_extractor(backbone_features)
        fused_target_features = self._closed_loop_refinement(
            backbone_features, spatial_confidence, target_idx
        )

        deconvolved_features = self.main_deconv_layers(fused_target_features)
        heatmaps = self.main_final_layer(deconvolved_features)

        return {
            "heatmaps": heatmaps,
            "init_heatmaps": init_heatmaps,
        }

    def get_visualization_data(self, x):
        target_idx = x.shape[1] // 2
        with torch.no_grad():
            backbone_features = self._extract_backbone_features(x)
            spatial_confidence, init_heatmaps = self.confidence_extractor(
                backbone_features
            )
            (
                fused_target_features,
                all_conformity,
                all_confidence,
                attention_weights,
            ) = self._closed_loop_refinement(
                backbone_features,
                spatial_confidence,
                target_idx,
                return_all=True,
            )
            deconvolved_features = self.main_deconv_layers(fused_target_features)
            heatmaps = self.main_final_layer(deconvolved_features)
        return {
            "conformity": all_conformity[-1],
            "all_conformity": all_conformity,
            "confidence": all_confidence[-1],
            "all_confidence": all_confidence,
            "attn_weights": attention_weights,
            "heatmaps": heatmaps,
            "init_heatmaps": init_heatmaps,
        }

    def set_phase(self, phase):
        self.phase = phase
        self.is_train = phase == TRAIN_PHASE

    def get_accuracy(self, output, target, target_weight):
        heatmaps = output["heatmaps"] if isinstance(output, dict) else output
        batch_size = heatmaps.shape[0]
        _, average_accuracy, _ = keypoint_pck_accuracy(
            heatmaps.detach().cpu().numpy(),
            target.detach().cpu().numpy(),
            target_weight[:, :, 0].detach().cpu().numpy() > 0,
            thr=0.05,
            norm_factor=np.ones((batch_size, 2), dtype=np.float32),
        )
        return average_accuracy
