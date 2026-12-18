"""WCFNet detector adapted from FRBNet for MMDetection."""
from typing import List, Tuple, Union
from torch import Tensor
from mmdet.registry import MODELS
from mmdet.structures import OptSampleList, SampleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from .base import BaseDetector

from .wcfnet_utils import WCFIM

import torch
import torch.nn as nn
import torch.nn.functional as F


class HINBlock(nn.Module):
    def __init__(self, in_channels, out_channels, negative_slope=0.1):
        super().__init__()
        assert out_channels % 2 == 0, 'HINBlock requires even out_channels.'

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.norm = nn.InstanceNorm2d(out_channels // 2, affine=True)
        self.act1 = nn.LeakyReLU(negative_slope, inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.act2 = nn.LeakyReLU(negative_slope, inplace=True)

        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):
        feat = self.conv1(x)  # [B, C_out, H, W]

        c = feat.shape[1]
        c_half = c // 2
        feat_1, feat_2 = torch.split(feat, [c_half, c - c_half], dim=1)

        feat_1 = self.norm(feat_1)
        feat = torch.cat([feat_1, feat_2], dim=1)

        feat = self.act1(feat)
        feat = self.conv2(feat)
        feat = self.act2(feat)

        return feat + self.shortcut(x)


class DCAM(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super().__init__()
        hidden_dim = max(1, in_channels // reduction)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.shared_mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_dim, bias=False),
            nn.LeakyReLU(inplace=True),
            nn.Linear(hidden_dim, in_channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, return_gate=False):
        b, c, _, _ = x.size()

        avg_out = self.shared_mlp(self.avg_pool(x).view(b, c))
        max_out = self.shared_mlp(self.max_pool(x).view(b, c))

        gate = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)

        out = x * gate
        if return_gate:
            return out, gate
        return out


class PCCM(nn.Module):
    """Prior-Aware Channel Conditioning Module (Eq. 20)."""
    def __init__(self, in_channels=3, feat_channels=16, reduction=4,
                 use_residual_gate=True, gate_scale=0.5):
        super().__init__()
        self.hin = HINBlock(in_channels, feat_channels)
        self.dcam = DCAM(feat_channels, reduction=reduction)

        self.use_residual_gate = use_residual_gate
        self.gate_scale = gate_scale

    def forward(self, x):
        feat = self.hin(x)  # [B, feat_channels, H, W]

        if self.use_residual_gate:
            _, gate = self.dcam(feat, return_gate=True)
            feat = feat * (1.0 + self.gate_scale * gate)
        else:
            feat = self.dcam(feat)

        return feat


class FeaturePatchPriorModuleNoProj(nn.Module):
    """Legacy backbone-feature prior, unused by WCFNet."""
    def __init__(self,
                 in_channels,
                 reduction=4,
                 gate_scale=0.5,
                 stem_channels=32,
                 patch_size=32,
                 feat_stride=8):
        super().__init__()
        assert in_channels % 2 == 0, 'HIN 直接吃 F0 时，in_channels 最好是偶数'

        self.patch_size = patch_size
        self.feat_stride = feat_stride

        self.hin = HINBlock(in_channels, in_channels)
        self.dcam = DCAM(in_channels, reduction=reduction)
        self.gate_scale = gate_scale

        self.stem = nn.Sequential(
            ConvBNAct(in_channels, stem_channels, kernel_size=3, stride=1, padding=1),
            DWConvBNAct(stem_channels, kernel_size=3, stride=1, padding=1),
        )
        self.pool_kernel = patch_size // feat_stride
        assert self.pool_kernel >= 1, 'patch_size 必须 >= feat_stride'

        self.patch_avg_pool = nn.AvgPool2d(
            kernel_size=self.pool_kernel,
            stride=self.pool_kernel
        )
        self.patch_max_pool = nn.MaxPool2d(
            kernel_size=self.pool_kernel,
            stride=self.pool_kernel
        )

        self.cls_head = nn.Conv2d(stem_channels, 1, kernel_size=1)

    def forward(self, feat0):
        # HIN
        x = self.hin(feat0)

        # DCAM residual gate
        _, gate = self.dcam(x, return_gate=True)
        x = x * (1.0 + self.gate_scale * gate)

        # prior stem
        x = self.stem(x)

        patch_feat_avg = self.patch_avg_pool(x)
        patch_feat_max = self.patch_max_pool(x)
        patch_feat = patch_feat_avg + patch_feat_max

        patch_logits = self.cls_head(patch_feat)
        coarse_map = torch.sigmoid(patch_logits)

        # 注意：上采样到 feat0 尺度，不是原图尺度
        up_mask = F.interpolate(
            coarse_map,
            size=feat0.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        return patch_logits, coarse_map, up_mask


class ConvBNAct(nn.Module):
    """
    一个最基础的卷积块：
    Conv + BN + SiLU

    用来提浅层特征。
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class DWConvBNAct(nn.Module):
    """Depthwise and pointwise convolutions with BN and SiLU (ESOD-inspired)."""
    def __init__(self, channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            # 深度卷积
            nn.Conv2d(channels, channels, kernel_size, stride, padding,
                      groups=channels, bias=False),
            # 逐点卷积
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class CGPM(nn.Module):
    """Coarse-Grid Prior Modulation Module (Eqs. 21–23).

    The prior branch calls PCCM via adapter to preserve checkpoint paths.
    The spatial mask modulates the original WCFIM output. Grid supervision
    follows the patch classification idea of MPCount.
    """
    def __init__(self,
                 in_channels=3,
                 adapter_feat_channels=16,
                 adapter_reduction=4,
                 adapter_gate_scale=0.5,
                 stem_channels=32,
                 patch_size=32,
                 beta=0.5):
        super().__init__()


        self.patch_size = patch_size
        self.beta = beta


        # 先做 HIN + DCAM，输出更稳定的 prior 特征
        self.adapter = PCCM(
            in_channels=in_channels,
            feat_channels=adapter_feat_channels,
            reduction=adapter_reduction,
            use_residual_gate=True,
            gate_scale=adapter_gate_scale
        )


        # Downsample the PCCM features by a factor of eight.

        self.stem = nn.Sequential(
            ConvBNAct(adapter_feat_channels, stem_channels, kernel_size=3, stride=2, padding=1),
            DWConvBNAct(stem_channels, kernel_size=3, stride=2, padding=1),
            DWConvBNAct(stem_channels, kernel_size=3, stride=2, padding=1),
        )


        # A 608 x 608 input with patch_size=32 yields a 19 x 19 grid.
        self.pool_kernel = patch_size // 8
        assert self.pool_kernel >= 1, 'patch_size 不能太小，至少要 >= 8'

        self.patch_avg_pool = nn.AvgPool2d(
            kernel_size=self.pool_kernel,
            stride=self.pool_kernel
        )
        self.patch_max_pool = nn.MaxPool2d(
            kernel_size=self.pool_kernel,
            stride=self.pool_kernel
        )

        # patch-wise binary classification head
        self.cls_head = nn.Conv2d(stem_channels, 1, kernel_size=1)


    def forward(self, x):
        """Return modulated features, grid logits, probabilities and the resized mask."""


        prior_feat = self.adapter(x)             # [B, 16, H, W]

        # 2) 提 shallow prior feature
        shallow_feat = self.stem(prior_feat)     # [B, stem_channels, H/8, W/8]

        # 2) 固定 patch (avg+max) 划分
        patch_feat_avg = self.patch_avg_pool(shallow_feat)
        patch_feat_max = self.patch_max_pool(shallow_feat)
        patch_feat = patch_feat_avg + patch_feat_max

        # 3) patch-wise binary classification
        patch_logits = self.cls_head(patch_feat)    # [B, 1, Hp, Wp]

        # 4) 得到 coarse map
        coarse_map = torch.sigmoid(patch_logits)    # [B, 1, Hp, Wp]

        # 5) 上采样成空间权重图 M
        up_mask = F.interpolate(
            coarse_map,
            size=x.shape[-2:],
            mode='bilinear',
            align_corners=False
        )

        # 6) 单边重权
        reweight = 1.0 + self.beta * up_mask
        x_reweighted = x * reweight

        return x_reweighted, patch_logits, coarse_map, up_mask


class WCFNetBaseDetector(BaseDetector):
    def __init__(self,
                backbone: ConfigType,
                neck: OptConfigType = None,
                bbox_head: OptConfigType = None,
                train_cfg: OptConfigType = None,
                test_cfg: OptConfigType = None,
                data_preprocessor: OptConfigType = None,
                init_cfg: OptMultiConfig = None,
                number_K = 10,
                lamda = 0.1,
                use_patch_prior = False,
                patch_prior_cfg = None,
                wfiinet_cfg=None
                )-> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        self.backbone = MODELS.build(backbone)
        if neck is not None:
            self.neck = MODELS.build(neck)

        bbox_head.update(train_cfg=train_cfg)
        bbox_head.update(test_cfg=test_cfg)
        self.bbox_head = MODELS.build(bbox_head)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        # Keep frb_net and wfiinet_cfg for checkpoint and config compatibility.
        if wfiinet_cfg is None:
            wfiinet_cfg = {}

        self.frb_net = WCFIM(**wfiinet_cfg)
        # Enable both PCCM and CGPM with use_patch_prior=True.
        self.use_patch_prior = use_patch_prior

        if patch_prior_cfg is None:
            patch_prior_cfg = {}

        if self.use_patch_prior:
            # CGPM calls PCCM internally on the prior branch.
            self.patch_prior = CGPM(
                in_channels=patch_prior_cfg.get('in_channels', 3),
                adapter_feat_channels=patch_prior_cfg.get('adapter_feat_channels', 16),
                adapter_reduction=patch_prior_cfg.get('adapter_reduction', 4),
                adapter_gate_scale=patch_prior_cfg.get('adapter_gate_scale', 0.5),
                stem_channels=patch_prior_cfg.get('stem_channels', 32),
                patch_size=patch_prior_cfg.get('patch_size', 32),
                beta=patch_prior_cfg.get('beta', 0.1),
            )

            self.patch_prior_loss_weight = patch_prior_cfg.get('loss_weight', 0.2)


    def _build_patch_targets(self, batch_data_samples, patch_logits, img_h, img_w):
        """
        根据 GT bbox 生成 patch-wise 二分类标签

        规则：
        - 只要某个 patch 与任意 GT box 有重叠，就标 1
        - 否则标 0
        """
        B, _, Hp, Wp = patch_logits.shape
        device = patch_logits.device

        patch_targets = torch.zeros((B, 1, Hp, Wp), device=device)

        patch_h = img_h / Hp
        patch_w = img_w / Wp

        for b, data_sample in enumerate(batch_data_samples):
            gt_boxes = data_sample.gt_instances.bboxes

            for box in gt_boxes:
                x1, y1, x2, y2 = box.tolist()

                left = max(0, min(Wp - 1, int(x1 // patch_w)))
                right = max(0, min(Wp - 1, int(max(x2 - 1, x1) // patch_w)))
                top = max(0, min(Hp - 1, int(y1 // patch_h)))
                bottom = max(0, min(Hp - 1, int(max(y2 - 1, y1) // patch_h)))

                patch_targets[b, 0, top:bottom + 1, left:right + 1] = 1.0

        return patch_targets

    def _load_from_state_dict(self, state_dict: dict, prefix: str, local_metadata: dict, strict: bool, missing_keys: Union[List[str], str],
                              unexpected_keys: Union[List[str], str], error_msgs: Union[List[str], str]) -> None:
        bbox_head_prefix = prefix + '.bbox_head' if prefix else 'bbox_head'
        bbox_head_keys = [
            k for k in state_dict.keys() if k.startswith(bbox_head_prefix)
        ]
        rpn_head_prefix = prefix + '.rpn_head' if prefix else 'rpn_head'
        rpn_head_keys = [
            k for k in state_dict.keys() if k.startswith(rpn_head_prefix)
        ]
        if len(bbox_head_keys) == 0 and len(rpn_head_keys) != 0:
            for rpn_head_key in rpn_head_keys:
                bbox_head_key = bbox_head_prefix + rpn_head_key[len(rpn_head_prefix):]
                state_dict[bbox_head_key] = state_dict.pop(rpn_head_key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def loss(self, batch_inputs, batch_data_samples):
        # WCFIM produces the shared representation.
        batch_enhanced_inputs = self.frb_net(batch_inputs)

        loss_patch_prior = None

        if self.use_patch_prior:
            # Modulate the shared representation using the predicted grid prior.


            batch_prior_inputs, patch_logits, coarse_map, up_mask = self.patch_prior(
                batch_enhanced_inputs
            )

            # 3. 重权后的图像再送入完整 backbone
            feat = self.backbone(batch_prior_inputs)

            # 4. 生成 patch-level GT 标签
            patch_targets = self._build_patch_targets(
                batch_data_samples=batch_data_samples,
                patch_logits=patch_logits,
                img_h=batch_inputs.shape[-2],
                img_w=batch_inputs.shape[-1]
            )

            # 5. patch prior 的 BCE loss
            loss_patch_prior = F.binary_cross_entropy_with_logits(
                patch_logits,
                patch_targets
            )
        else:
            # WCFIM-only ablation.
            feat = self.backbone(batch_enhanced_inputs)

        # 6. 正常 neck + head
        x = self.neck(feat)
        losses = self.bbox_head.loss(x, batch_data_samples)

        # 7. 加入 patch prior loss
        if loss_patch_prior is not None:
            losses['loss_patch_prior'] = self.patch_prior_loss_weight * loss_patch_prior

        return losses

    def predict(self, batch_inputs, batch_data_samples, rescale=True):
        # 1. 前端增强
        batch_enhanced_inputs = self.frb_net(batch_inputs)

        if self.use_patch_prior:
            # CGPM includes the PCCM prior branch.
            batch_prior_inputs, _, _, _ = self.patch_prior(batch_enhanced_inputs)

            # 3. 再送入完整 backbone
            feat = self.backbone(batch_prior_inputs)
        else:
            feat = self.backbone(batch_enhanced_inputs)

        # 4. neck + head
        x = self.neck(feat)

        results_list = self.bbox_head.predict(
            x, batch_data_samples, rescale=rescale
        )
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list
        )
        return batch_data_samples


    def _forward(self, batch_inputs: Tensor, batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        x = self.extract_feat(batch_inputs)
        results = self.bbox_head.forward(x)
        return results


    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        # 1. 前端增强
        out = self.frb_net(batch_inputs)

        if self.use_patch_prior:
            # CGPM includes the PCCM prior branch.
            out, _, _, _ = self.patch_prior(out)

        # 3. 完整 backbone
        feat = self.backbone(out)

        # 4. neck
        fpn_out = self.neck(feat)
        return fpn_out


@MODELS.register_module()
class WCFNet(WCFNetBaseDetector):
    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None,
                 number_K=10,
                 lamda=0.1,
                 use_patch_prior=False,
                 patch_prior_cfg=None,
                 wfiinet_cfg=None) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg,
            number_K=number_K,
            lamda=lamda,
            use_patch_prior=use_patch_prior,
            patch_prior_cfg=patch_prior_cfg,
            wfiinet_cfg=wfiinet_cfg
        )
