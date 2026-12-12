"""
src/models/unet2d.py
7-stage 2D U-Net architecture inspired by nnU-Net v2 with configurable normalization
(BatchNorm2d / InstanceNorm2d / GroupNorm / LayerNorm2d) and multi-scale deep supervision.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from src.models.loss import DeepSupervisionLossWrapper, DiceAndCELoss


def build_norm_layer(
    norm_op: str,
    num_channels: int,
    eps: float = 1e-5,
    affine: bool = True,
    num_groups: int = 8,
) -> nn.Module:
    op = norm_op.lower().replace("_", "").replace("-", "")
    if op in ("batchnorm2d", "batchnorm", "bn"):
        return nn.BatchNorm2d(num_channels, eps=eps, affine=affine)
    if op in ("instancenorm2d", "instancenorm", "in"):
        return nn.InstanceNorm2d(num_channels, eps=eps, affine=affine)
    if op in ("groupnorm", "gn"):
        g = min(num_groups, num_channels)
        while g > 1 and (num_channels % g != 0):
            g -= 1
        return nn.GroupNorm(num_groups=g, num_channels=num_channels, eps=eps, affine=affine)
    if op in ("layernorm2d", "layernorm", "ln"):
        return nn.GroupNorm(num_groups=1, num_channels=num_channels, eps=eps, affine=affine)
    raise ValueError(f"Unsupported norm_op '{norm_op}'.")


def build_act_layer(nonlin: str = "LeakyReLU", negative_slope: float = 0.01) -> nn.Module:
    op = nonlin.lower().replace("_", "").replace("-", "")
    if op in ("leakyrelu", "lrelu"):
        return nn.LeakyReLU(negative_slope=negative_slope, inplace=True)
    if op == "relu":
        return nn.ReLU(inplace=True)
    if op == "gelu":
        return nn.GELU()
    if op in ("silu", "swish"):
        return nn.SiLU(inplace=True)
    raise ValueError(f"Unsupported nonlin '{nonlin}'.")


class ConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: Union[int, Tuple[int, int]] = (1, 1),
        kernel_size: Union[int, Tuple[int, int]] = (3, 3),
        conv_bias: bool = True,
        norm_op: str = "BatchNorm2d",
        norm_eps: float = 1e-5,
        norm_affine: bool = True,
        num_groups: int = 8,
        nonlin: str = "LeakyReLU",
        negative_slope: float = 0.01,
    ):
        super().__init__()
        ks = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        st = (stride, stride) if isinstance(stride, int) else tuple(stride)
        pad = ((ks[0] - 1) // 2, (ks[1] - 1) // 2)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=ks, stride=st, padding=pad, bias=conv_bias)
        self.norm = build_norm_layer(norm_op, out_channels, eps=norm_eps, affine=norm_affine, num_groups=num_groups)
        self.act = build_act_layer(nonlin, negative_slope=negative_slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class UNet2D(nn.Module):
    """7-stage 2D U-Net inspired by nnU-Net v2 topology with multi-scale deep supervision."""

    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 2,
        n_stages: int = 7,
        features_per_stage: Optional[List[int]] = None,
        strides: Optional[List[Union[int, Tuple[int, int], List[int]]]] = None,
        kernel_sizes: Optional[List[Union[int, Tuple[int, int], List[int]]]] = None,
        n_conv_per_stage: Optional[List[int]] = None,
        n_conv_per_stage_decoder: Optional[List[int]] = None,
        conv_bias: bool = True,
        norm_op: str = "BatchNorm2d",
        norm_eps: float = 1e-5,
        norm_affine: bool = True,
        num_groups: int = 8,
        nonlin: str = "LeakyReLU",
        deep_supervision: bool = True,
        negative_slope: float = 0.01,
    ):
        super().__init__()
        self.deep_supervision = deep_supervision
        features_per_stage = features_per_stage or [32, 64, 128, 256, 512, 512, 512][:n_stages]
        strides = strides or ([(1, 1)] + [(2, 2)] * (n_stages - 1))
        kernel_sizes = kernel_sizes or [(3, 3)] * n_stages
        n_conv_per_stage = n_conv_per_stage or [2] * n_stages
        n_conv_per_stage_decoder = n_conv_per_stage_decoder or [2] * (n_stages - 1)

        self.encoder_stages = nn.ModuleList()
        in_ch = input_channels
        for s in range(n_stages):
            out_ch = features_per_stage[s]
            blocks = [
                ConvBlock(
                    in_channels=in_ch if i == 0 else out_ch,
                    out_channels=out_ch,
                    stride=strides[s] if i == 0 else (1, 1),
                    kernel_size=kernel_sizes[s],
                    conv_bias=conv_bias,
                    norm_op=norm_op,
                    norm_eps=norm_eps,
                    norm_affine=norm_affine,
                    num_groups=num_groups,
                    nonlin=nonlin,
                    negative_slope=negative_slope,
                )
                for i in range(n_conv_per_stage[s])
            ]
            self.encoder_stages.append(nn.Sequential(*blocks))
            in_ch = out_ch

        self.transpconvs = nn.ModuleList()
        self.decoder_stages = nn.ModuleList()
        self.seg_outputs = nn.ModuleList()

        for d in range(n_stages - 1, 0, -1):
            idx_dec = n_stages - 1 - d
            in_ch_dec = features_per_stage[d]
            skip_ch = features_per_stage[d - 1]
            st = tuple(strides[d]) if not isinstance(strides[d], int) else (strides[d], strides[d])

            self.transpconvs.append(
                nn.ConvTranspose2d(in_ch_dec, skip_ch, kernel_size=st, stride=st, bias=conv_bias)
            )
            dec_blocks = [
                ConvBlock(
                    in_channels=(2 * skip_ch) if i == 0 else skip_ch,
                    out_channels=skip_ch,
                    stride=(1, 1),
                    kernel_size=kernel_sizes[d - 1],
                    conv_bias=conv_bias,
                    norm_op=norm_op,
                    norm_eps=norm_eps,
                    norm_affine=norm_affine,
                    num_groups=num_groups,
                    nonlin=nonlin,
                    negative_slope=negative_slope,
                )
                for i in range(n_conv_per_stage_decoder[idx_dec])
            ]
            self.decoder_stages.append(nn.Sequential(*dec_blocks))
            self.seg_outputs.append(nn.Conv2d(skip_ch, num_classes, kernel_size=1, stride=1, bias=True))

        self._init_weights(negative_slope=negative_slope)

    def _init_weights(self, negative_slope: float = 0.01) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, a=negative_slope, mode="fan_in", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm)):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1.0)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, List[torch.Tensor]]:
        skips = []
        out = x
        for stage in self.encoder_stages:
            out = stage(out)
            skips.append(out)

        dec_out = skips[-1]
        seg_preds = []
        for i in range(len(self.decoder_stages)):
            skip = skips[-(i + 2)]
            up = self.transpconvs[i](dec_out)
            dec_out = self.decoder_stages[i](torch.cat([up, skip], dim=1))
            seg_preds.append(self.seg_outputs[i](dec_out))

        seg_preds = seg_preds[::-1]
        if self.deep_supervision and self.training:
            return seg_preds
        return seg_preds[0]


def build_unet2d(config: Dict[str, Any], deep_supervision: Optional[bool] = None) -> UNet2D:
    """Instantiates `UNet2D` from configuration."""
    net_cfg = config.get("network", {})
    ds = bool(net_cfg.get("deep_supervision", True)) if deep_supervision is None else deep_supervision
    return UNet2D(
        input_channels=int(net_cfg.get("input_channels", 1)),
        num_classes=int(net_cfg.get("num_classes", 2)),
        n_stages=int(net_cfg.get("n_stages", 7)),
        features_per_stage=net_cfg.get("features_per_stage"),
        strides=net_cfg.get("strides"),
        kernel_sizes=net_cfg.get("kernel_sizes"),
        n_conv_per_stage=net_cfg.get("n_conv_per_stage"),
        n_conv_per_stage_decoder=net_cfg.get("n_conv_per_stage_decoder"),
        conv_bias=bool(net_cfg.get("conv_bias", True)),
        norm_op=str(net_cfg.get("norm_op", "BatchNorm2d")),
        norm_eps=float(net_cfg.get("norm_eps", 1e-5)),
        norm_affine=bool(net_cfg.get("norm_affine", True)),
        num_groups=int(net_cfg.get("num_groups", 8)),
        nonlin=str(net_cfg.get("nonlin", "LeakyReLU")),
        deep_supervision=ds,
        negative_slope=float(net_cfg.get("nonlin_negative_slope", 0.01)),
    )


def build_criterion(config: Dict[str, Any]) -> nn.Module:
    """Builds compound Soft Dice + CE loss with optional multi-scale Deep Supervision."""
    tr_cfg = config.get("training", {})
    net_cfg = config.get("network", {})
    base_loss = DiceAndCELoss(
        weight_ce=float(tr_cfg.get("loss_weight_ce", 1.0)),
        weight_dice=float(tr_cfg.get("loss_weight_dice", 1.0)),
        batch_dice=bool(tr_cfg.get("batch_dice", True)),
        smooth=float(tr_cfg.get("dice_smooth", 1e-5)),
        do_bg=False,
        ignore_index=int(tr_cfg.get("ignore_index", 255)),
    )
    if bool(net_cfg.get("deep_supervision", True)):
        weights = net_cfg.get("deep_supervision_weights")
        if not weights:
            scales = net_cfg.get("deep_supervision_scales", [1.0, 0.5, 0.25, 0.125, 0.0625])
            raw = [1.0 / (2.0 ** i) for i in range(len(scales))]
            raw[-1] = 0.0
            s = sum(raw)
            weights = [w / s for w in raw]
        return DeepSupervisionLossWrapper(loss=base_loss, weights=weights)
    return base_loss
