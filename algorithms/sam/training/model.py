#!/usr/bin/env python3

import torch
import torch.nn as nn
import torch.nn.functional as F
from sam2.build_sam import build_sam2


def resolve_model_cfg(cfg_name: str) -> str:
    mapping = {
        "sam2_hiera_small": "configs/sam2/sam2_hiera_s.yaml",
        "sam2_hiera_tiny": "configs/sam2/sam2_hiera_t.yaml",
        "sam2_hiera_base_plus": "configs/sam2/sam2_hiera_b+.yaml",
        "sam2_hiera_large": "configs/sam2/sam2_hiera_l.yaml",
    }
    return mapping.get(cfg_name, cfg_name)


class SAM2SegmentationModel(nn.Module):
    def __init__(self, model_cfg: str, checkpoint_path: str, device: torch.device):
        super().__init__()
        resolved_cfg = resolve_model_cfg(model_cfg)
        sam_model = build_sam2(
            resolved_cfg,
            ckpt_path=checkpoint_path,
            device=str(device),
            mode="train",
        )

        self.image_encoder = sam_model.image_encoder
        self.image_size = int(sam_model.image_size)
        self.encoder_channels = int(sam_model.hidden_dim)

        # Unfreeze only the last stage of the encoder so features can
        # adapt to our domain while keeping earlier layers stable.
        for param in self.image_encoder.parameters():
            param.requires_grad = False
        for name, param in self.image_encoder.named_parameters():
            if "stages.3" in name:
                param.requires_grad = True

        # Per-level 1x1 projection to a shared channel dim, then fuse and decode
        # with spatial (3x3) convolutions for boundary-aware predictions.
        ch = self.encoder_channels
        mid = 256

        self.level_projections = nn.ModuleList([
            nn.Conv2d(ch, mid, kernel_size=1),
            nn.Conv2d(ch, mid, kernel_size=1),
            nn.Conv2d(ch, mid, kernel_size=1),
        ])

        self.segmentation_head = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        input_h, input_w = images.shape[-2], images.shape[-1]

        backbone_out = self.image_encoder(images)
        feature_maps = backbone_out["backbone_fpn"]

        # Upsample all FPN levels to the resolution of the finest (first) level
        # and fuse them by summation.
        target_h, target_w = feature_maps[0].shape[-2], feature_maps[0].shape[-1]

        fused = None
        for i, feat in enumerate(feature_maps):
            proj = self.level_projections[min(i, len(self.level_projections) - 1)]
            # Force channels-first contiguous layout; the Hiera encoder outputs
            # permuted views that are still channels-last in memory, which
            # triggers an MPS backward bug in Conv2d (pytorch/pytorch#142344).
            x = proj(feat.contiguous())
            if x.shape[-2] != target_h or x.shape[-1] != target_w:
                x = F.interpolate(x, size=(target_h, target_w), mode="bilinear", align_corners=False)
            fused = x if fused is None else fused + x

        logits = self.segmentation_head(fused)
        logits = F.interpolate(logits, size=(input_h, input_w), mode="bilinear", align_corners=False)
        return logits
