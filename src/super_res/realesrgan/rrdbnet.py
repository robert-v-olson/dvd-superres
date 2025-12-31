"""Network architectures for Real-ESRGAN.

Supports:
- RRDBNet: Used by RealESRGAN_x4plus models
- SRVGGNetCompact: Used by realesr-animevideov3 (compact video model)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_layer(block, n_layers, **kwargs):
    """Make layers by stacking the same blocks."""
    layers = []
    for _ in range(n_layers):
        layers.append(block(**kwargs))
    return nn.Sequential(*layers)


class ResidualDenseBlock(nn.Module):
    """Residual Dense Block for RRDB."""

    def __init__(self, num_feat=64, num_grow_ch=32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block."""

    def __init__(self, num_feat, num_grow_ch=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """RRDB Network for RealESRGAN_x4plus models."""

    def __init__(self, num_in_ch, num_out_ch, scale=4, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = make_layer(RRDB, num_block, num_feat=num_feat, num_grow_ch=num_grow_ch)
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        if scale == 8:
            self.conv_up3 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        if self.scale == 8:
            feat = self.lrelu(self.conv_up3(F.interpolate(feat, scale_factor=2, mode='nearest')))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


class SRVGGNetCompact(nn.Module):
    """VGG-style compact SR network for realesr-animevideov3.

    Architecture: alternating Conv2d + PReLU layers, ending with PixelShuffle.
    The checkpoint has body.0, body.1, body.2, ... where:
    - Even indices (0, 2, 4, ...): Conv2d layers
    - Odd indices (1, 3, 5, ...): PReLU activation weights

    Total 35 entries in body:
    - body.0: Conv2d(3, 64)
    - body.1: PReLU(64)
    - body.2-31: 15 more Conv2d+PReLU pairs
    - body.32: Conv2d(64, 64)
    - body.33: PReLU(64)
    - body.34: Conv2d(64, 48) - output for PixelShuffle 4x with 3 channels
    """

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4):
        super().__init__()
        self.upscale = upscale

        # Build body as ModuleList matching checkpoint structure
        self.body = nn.ModuleList()

        # First conv + prelu
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))  # body.0
        self.body.append(nn.PReLU(num_parameters=num_feat))  # body.1

        # Middle convs (num_conv pairs)
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))  # body.2, 4, 6, ...
            self.body.append(nn.PReLU(num_parameters=num_feat))  # body.3, 5, 7, ...

        # Last conv (no activation, outputs to pixel shuffle)
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))  # body.34

        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x

        # Apply all layers in body
        for layer in self.body:
            out = layer(out)

        # Pixel shuffle upsampling
        out = self.upsampler(out)

        # Add upsampled input (global residual)
        base = F.interpolate(x, scale_factor=self.upscale, mode='bilinear', align_corners=False)
        out = out + base

        return out
