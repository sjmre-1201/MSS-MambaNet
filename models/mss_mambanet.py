import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from typing import Optional, Sequence

from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import timm
from .MambaBlock import VSSBlock
import numpy as np
import math

class DCT_Filter(nn.Module):
    """DCT，CPU"""
    def __init__(self, freq_size=8):
        super().__init__()
        self.freq_size = freq_size
        self.freq_num = freq_size * freq_size
        self.register_buffer('dct_filter', self._create_dct_filter())

    def _create_dct_filter(self):
        """DCT"""
        filter_weight = torch.zeros(self.freq_num, self.freq_size, self.freq_size)

        # DCT
        for u in range(self.freq_size):
            for v in range(self.freq_size):
                idx = u * self.freq_size + v
                for i in range(self.freq_size):
                    for j in range(self.freq_size):
                        alpha_u = 1.0 / np.sqrt(self.freq_size) if u == 0 else np.sqrt(2.0 / self.freq_size)
                        alpha_v = 1.0 / np.sqrt(self.freq_size) if v == 0 else np.sqrt(2.0 / self.freq_size)
                        filter_weight[idx, i, j] = alpha_u * alpha_v * \
                                                    np.cos((2 * i + 1) * u * math.pi / (2 * self.freq_size)) * \
                                                    np.cos((2 * j + 1) * v * math.pi / (2 * self.freq_size))

        return filter_weight

    def get_filter(self, indices):
        """DCT"""
        if isinstance(indices, int):
            indices = [indices]
        return self.dct_filter[indices]

def autopad(kernel_size: int, padding: Optional[int] = None, dilation: int = 1) -> int:
    """。"""
    if padding is None:
        padding = (kernel_size - 1) * dilation // 2  # ，
    return padding

def make_divisible(value: int, divisor: int = 8) -> int:
    """。"""
    return int((value + divisor // 2) // divisor * divisor)

class ConvModule(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int,
            stride: int = 1,
            padding: int = 0,
            dilation: int = 1,
            groups: int = 1,
            norm_cfg: Optional[dict] = None,
            act_cfg: Optional[dict] = None):
        super().__init__()
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation=dilation, groups=groups, bias=(norm_cfg is None)))
        # ，
        if norm_cfg:
            norm_layer = self._get_norm_layer(out_channels, norm_cfg)
            layers.append(norm_layer)
        if act_cfg:
            act_layer = self._get_act_layer(act_cfg)
            layers.append(act_layer)
        self.block = nn.Sequential(*layers) # Sequential

    def forward(self, x):
        return self.block(x)

    def _get_norm_layer(self, num_features, norm_cfg):
        if norm_cfg['type'] == 'BN':
            return nn.BatchNorm2d(num_features, momentum=norm_cfg.get('momentum', 0.1), eps=norm_cfg.get('eps', 1e-5))

        raise NotImplementedError(f"Normalization layer '{norm_cfg['type']}' is not implemented.")

    def _get_act_layer(self, act_cfg):
        if act_cfg['type'] == 'ReLU':
            return nn.ReLU(inplace=True)
        if act_cfg['type'] == 'SiLU':
            return nn.SiLU(inplace=True)

        raise NotImplementedError(f"Activation layer '{act_cfg['type']}' is not implemented.")

class FreConv(nn.Module):
    def __init__(self, c, reduction=1, k=1, p=0):
        super().__init__()
        if reduction == 1:
            self.freq_attention = nn.Sequential(
                nn.Conv2d(c, 1, kernel_size=k, padding=p, bias=False),
            )
        else:
            self.freq_attention = nn.Sequential(
                nn.Conv2d(c, c // reduction, kernel_size=k, bias=False, padding=p),
                nn.ReLU(),
                nn.Conv2d(c // reduction, 1, kernel_size=k, padding=p, bias=False)
            )

    def forward(self, x):
        return self.freq_attention(x)

class DCT_Spatial(nn.Module):
    """DCT"""
    def __init__(self, freq_num, channel, reduction=1, select_method='all'):
        super().__init__()
        self.freq_num = freq_num
        self.channel = channel
        self.reduction = reduction
        self.select_method = select_method

        # DCT
        self.dct_filter = DCT_Filter(int(np.sqrt(freq_num)))
        self.p = int((self.dct_filter.freq_size - 1) // 2)

        if select_method == 'all':
            self.dct_c = self.dct_filter.freq_num
        elif 's' in select_method:
            self.dct_c = 1
        elif 'top' in select_method:
            self.dct_c = int(select_method.replace('top', ''))

        self.freq_attention = FreConv(self.dct_c, reduction=reduction, k=7, p=3)
        self.sigmoid = nn.Sigmoid()


        self.avg_pool_c = nn.AdaptiveAvgPool2d(1)
        self.max_pool_c = nn.AdaptiveMaxPool2d(1)
        self.register_parameter('alpha', nn.Parameter(torch.FloatTensor([0.5])))
        self.register_parameter('beta', nn.Parameter(torch.FloatTensor([0.5])))

    def forward(self, x):

        avg_map = self.avg_pool_c(x)
        max_map = self.max_pool_c(x)
        channel_fusion = self.alpha * avg_map + self.beta * max_map

        # DCT
        if self.select_method == 'all':
            dct_weight = self.dct_filter.get_filter(list(range(self.dct_c)))
            dct_weight = dct_weight.unsqueeze(1)  # (dct_c, 1, k, k)
            dct_weight = dct_weight.repeat(1, self.channel, 1, 1)  # (dct_c, channel, k, k)
        else:
            # ，
            dct_weight = self.dct_filter.get_filter(list(range(min(self.dct_c, 9))))
            dct_weight = dct_weight.unsqueeze(1)
            dct_weight = dct_weight.repeat(1, self.channel, 1, 1)


        dct_weight = dct_weight.to(x.device)
        dct_bias = torch.zeros(self.dct_c).to(x.device)
        dct_feature = F.conv2d(x, dct_weight, dct_bias, stride=1, padding=self.p)
        dct_feature = self.freq_attention(dct_feature)


        freq_attn = self.sigmoid(dct_feature)
        output = x * freq_attn + x

        return output

class CAA(nn.Module):
    """Context Anchor Attention"""
    def __init__(
            self,
            channels: int,
            h_kernel_size: int = 11,
            v_kernel_size: int = 11,
            norm_cfg: Optional[dict] = dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg: Optional[dict] = dict(type='SiLU')):
        super().__init__()
        self.avg_pool = nn.AvgPool2d(7, 1, 3)
        self.conv1 = ConvModule(channels, channels, 1, 1, 0,
                                norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.h_conv = ConvModule(channels, channels, (1, h_kernel_size), 1,
                                 (0, h_kernel_size // 2), groups=channels,
                                 norm_cfg=None, act_cfg=None)
        self.v_conv = ConvModule(channels, channels, (v_kernel_size, 1), 1,
                                 (v_kernel_size // 2, 0), groups=channels,
                                 norm_cfg=None, act_cfg=None)
        self.conv2 = ConvModule(channels, channels, 1, 1, 0,
                                norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.act = nn.Sigmoid()

    def forward(self, x):
        x_pool = self.avg_pool(x)
        x1 = self.conv1(x_pool)
        x2 = self.h_conv(x1)
        x3 = self.v_conv(x2)
        x4 = self.conv2(x3)
        attn_factor = self.act(x4)
        return attn_factor

class PKI(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: Optional[int] = None,
            kernel_sizes: Sequence[int] = (3, 5, 7, 9, 11),
            dilations: Sequence[int] = (1, 1, 1, 1, 1),
            expansion: float = 1.0,
            with_caa: bool = True,
            caa_kernel_size: int = 11,
            add_identity: bool = True,
            norm_cfg: Optional[dict] = dict(type='BN', momentum=0.03, eps=0.001),
            act_cfg: Optional[dict] = dict(type='SiLU')):
        super().__init__()
        out_channels = out_channels or in_channels # ，
        hidden_channels = make_divisible(int(out_channels * expansion), 8)

        self.pre_conv = ConvModule(in_channels, hidden_channels, 1, 1, 0, norm_cfg=norm_cfg, act_cfg=act_cfg)

        # 1
        self.dw_conv = ConvModule(hidden_channels, hidden_channels, kernel_sizes[0], 1,
                                  autopad(kernel_sizes[0], None, dilations[0]),
                                  dilation=dilations[0], groups=hidden_channels,
                                  norm_cfg=None, act_cfg=None)
        # 2
        self.dw_conv1 = ConvModule(hidden_channels, hidden_channels, kernel_sizes[1], 1,
                                   autopad(kernel_sizes[1], None, dilations[1]),
                                   dilation=dilations[1], groups=hidden_channels,
                                   norm_cfg=None, act_cfg=None)
        # 3
        self.dw_conv2 = ConvModule(hidden_channels, hidden_channels, kernel_sizes[2], 1,
                                   autopad(kernel_sizes[2], None, dilations[2]),
                                   dilation=dilations[2], groups=hidden_channels,
                                   norm_cfg=None, act_cfg=None)
        # 4
        self.dw_conv3 = ConvModule(hidden_channels, hidden_channels, kernel_sizes[3], 1,
                                   autopad(kernel_sizes[3], None, dilations[3]),
                                   dilation=dilations[3], groups=hidden_channels,
                                   norm_cfg=None, act_cfg=None)
        # 5
        self.dw_conv4 = ConvModule(hidden_channels, hidden_channels, kernel_sizes[4], 1,
                                   autopad(kernel_sizes[4], None, dilations[4]),
                                   dilation=dilations[4], groups=hidden_channels,
                                   norm_cfg=None, act_cfg=None)

        self.pw_conv = ConvModule(hidden_channels, hidden_channels, 1, 1, 0,norm_cfg=norm_cfg, act_cfg=act_cfg)

        # CAA
        if with_caa:
            self.caa_factor = CAA(hidden_channels, caa_kernel_size, caa_kernel_size, norm_cfg=norm_cfg, act_cfg=act_cfg)
        else:
            self.caa_factor = None


        self.post_conv = ConvModule(hidden_channels, out_channels, 1, 1, 0,norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.add_identity = add_identity and in_channels == out_channels

    def forward(self, x):
        x = self.pre_conv(x)
        identity = x if self.add_identity else None

        y = x  # ，y = x.clone()y = x
        x = self.dw_conv(x) # 3X3

        x = x + self.dw_conv1(x) + self.dw_conv2(x) + self.dw_conv3(x) + self.dw_conv4(x)
        x = self.pw_conv(x)

        # CAA
        if self.caa_factor is not None:
            y = self.caa_factor(y)
            if self.add_identity:
                y = identity * y
                x = x + y
            else:
                x = x * y

        x = self.post_conv(x)
        return x

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d,
                 bias=False):
        super(ConvBNReLU, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels),
            nn.ReLU6(inplace=False)
        )

class ConvBN(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, norm_layer=nn.BatchNorm2d,
                 bias=False):
        super(ConvBN, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2),
            norm_layer(out_channels)
        )

class CBRBlock(nn.Module):
    """CBR - Conv2d + BatchNorm2d + ReLU，MSA-2Net"""
    def __init__(self, c1, c2, kernel_size=1, stride=1, padding=0, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, kernel_size, stride, padding, bias=bias)
        self.bn = nn.BatchNorm2d(c2)
        self.activate = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activate(self.bn(self.conv(x)))

class Conv(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1, stride=1, bias=False):
        super(Conv, self).__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, bias=bias,
                      dilation=dilation, stride=stride, padding=((stride - 1) + dilation * (kernel_size - 1)) // 2)
        )

def get_norm_layer(norm_type, channels):
    if norm_type == 'GN':
        # ，
        num_groups = min(32, channels)
        while channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        return nn.GroupNorm(num_groups, channels)
    elif norm_type == 'IN':
        return nn.InstanceNorm2d(channels)
    else:
        return nn.BatchNorm2d(channels)

class BottConv(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, norm_type='GN'):
        super(BottConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                              stride=stride, padding=padding, dilation=dilation, bias=False)
        self.norm = get_norm_layer(norm_type, out_channels)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))

class GBC(nn.Module):
    """Gated Bottleneck Convolution"""

    def __init__(self, in_channels, out_channels, norm_type='GN'):
        super(GBC, self).__init__()

        # ，
        if in_channels != out_channels:
            self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        else:
            self.proj = None

        # -
        mid_channels1 = max(1, out_channels // 4)
        self.block1 = nn.Sequential(
            BottConv(out_channels, mid_channels1, norm_type=norm_type),
            BottConv(mid_channels1, mid_channels1, norm_type=norm_type),
            BottConv(mid_channels1, out_channels, norm_type=norm_type)
        )

        # -
        mid_channels2 = max(1, out_channels // 4)
        self.block2 = nn.Sequential(
            BottConv(out_channels, mid_channels2, norm_type=norm_type),
            BottConv(mid_channels2, mid_channels2, norm_type=norm_type),
            BottConv(mid_channels2, out_channels, norm_type=norm_type)
        )

        self.gate_weight = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):

        if self.proj is not None:
            x = self.proj(x)


        out1 = self.block1(x)
        out2 = self.block2(x)


        weight = torch.sigmoid(self.gate_weight)
        out = weight * out1 + (1 - weight) * out2

        return out

class MSACBRBlock(nn.Module):
    """MSA-2NetCBR"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class GlobalExtraction(nn.Module):
    def __init__(self, dim=None):
        super().__init__()
        self.avgpool = self.globalavgchannelpool
        self.maxpool = self.globalmaxchannelpool
        self.proj = nn.Sequential(
            nn.Conv2d(2, 1, 1, 1),
            nn.BatchNorm2d(1)
        )

    def globalavgchannelpool(self, x):
        x = x.mean(1, keepdim=True)
        return x

    def globalmaxchannelpool(self, x):
        x = x.max(dim=1, keepdim=True)[0]
        return x

    def forward(self, x):
        x_ = x.clone()
        x = self.avgpool(x)
        x2 = self.maxpool(x_)
        cat = torch.cat((x, x2), dim=1)
        proj = self.proj(cat)
        return proj

class ContextExtraction(nn.Module):
    def __init__(self, dim, reduction=None):
        super().__init__()
        self.reduction = 1 if reduction == None else 2
        self.dconv = self.DepthWiseConv2dx2(dim)
        self.proj = self.Proj(dim)

    def DepthWiseConv2dx2(self, dim):
        dconv = nn.Sequential(
            nn.Conv2d(in_channels=dim,
                      out_channels=dim,
                      kernel_size=3,
                      padding=1,
                      groups=dim),
            nn.BatchNorm2d(num_features=dim),
            nn.ReLU(inplace=False),
            nn.Conv2d(in_channels=dim,
                      out_channels=dim,
                      kernel_size=3,
                      padding=2,
                      dilation=2),
            nn.BatchNorm2d(num_features=dim),
            nn.ReLU(inplace=False)
        )
        return dconv

    def Proj(self, dim):
        proj = nn.Sequential(
            nn.Conv2d(in_channels=dim,
                      out_channels=dim // self.reduction,
                      kernel_size=1),
            nn.BatchNorm2d(num_features=dim // self.reduction)
        )
        return proj

    def forward(self, x):
        x = self.dconv(x)
        x = self.proj(x)
        return x

class MultiscaleFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.local = ContextExtraction(dim)
        self.global_ = GlobalExtraction()
        self.bn = nn.BatchNorm2d(num_features=dim)

    def forward(self, x, g):
        x = self.local(x)
        g = self.global_(g)
        fuse = self.bn(x + g)
        return fuse

def add_conv(in_ch, out_ch, ksize, stride, leaky=False):
    """
    Add a conv2d / batchnorm / leaky ReLU block.
    Args:
        in_ch (int): number of input channels of the convolution layer.
        out_ch (int): number of output channels of the convolution layer.
        ksize (int): kernel size of the convolution layer.
        stride (int): stride of the convolution layer.
    Returns:
        stage (Sequential) : Sequential layers composing a convolution block.
    """
    stage = nn.Sequential()
    pad = (ksize - 1) // 2
    stage.add_module('conv', nn.Conv2d(in_channels=in_ch,
                                       out_channels=out_ch, kernel_size=ksize, stride=stride,
                                       padding=pad, bias=False))
    stage.add_module('batch_norm', nn.BatchNorm2d(out_ch))
    if leaky:
        stage.add_module('leaky', nn.LeakyReLU(0.1))
    else:
        stage.add_module('relu6', nn.ReLU6(inplace=False))
    return stage

class FourConnectionFusion(nn.Module):
    def __init__(self, dim, level):
        super().__init__()
        self.level = level
        self.dim = dim

        # ASFF
        if level == 0:  # 1/32
            self.stride_level_1 = add_conv(dim, dim, 3, 2)
            self.stride_level_2 = add_conv(dim, dim, 3, 2)
            self.stride_level_2_2 = add_conv(dim, dim, 3, 2)
            self.stride_level_3_1 = add_conv(dim, dim, 3, 2)
            self.stride_level_3_2 = add_conv(dim, dim, 3, 2)
        elif level == 1:  # 1/16
            self.stride_level_2 = add_conv(dim, dim, 3, 2)
            self.stride_level_3 = add_conv(dim, dim, 3, 2)
        elif level == 2:  # 1/8
            self.stride_level_3 = add_conv(dim, dim, 3, 2)

    def align_four_features(self, x0, x1, x2, x3):
        """ASFF"""
        # - level
        if self.level == 0:  # 1/32 -  (x4)
            target_size = x0.shape[-2:]
            level_0 = x0

            level_1 = self.stride_level_1(x1)
            level_1 = F.interpolate(level_1, size=target_size, mode='bilinear', align_corners=False)
            level_2 = self.stride_level_2(F.max_pool2d(x2, 3, 2, 1))
            level_2 = self.stride_level_2_2(level_2)
            level_2 = F.interpolate(level_2, size=target_size, mode='bilinear', align_corners=False)
            level_3 = self.stride_level_3_1(F.max_pool2d(x3, 3, 2, 1))
            level_3 = self.stride_level_3_2(level_3)
            level_3 = F.interpolate(level_3, size=target_size, mode='bilinear', align_corners=False)
        elif self.level == 1:  # 1/16 -  (x3)
            target_size = x1.shape[-2:]
            level_0 = F.interpolate(x0, size=target_size, mode='bilinear', align_corners=False)
            level_1 = x1
            level_2 = self.stride_level_2(x2)
            level_2 = F.interpolate(level_2, size=target_size, mode='bilinear', align_corners=False)
            level_3 = self.stride_level_3(F.max_pool2d(x3, 3, 2, 1))
            level_3 = F.interpolate(level_3, size=target_size, mode='bilinear', align_corners=False)
        elif self.level == 2:  # 1/8 -  (x2)
            target_size = x2.shape[-2:]
            level_0 = F.interpolate(x0, size=target_size, mode='bilinear', align_corners=False)
            level_1 = F.interpolate(x1, size=target_size, mode='bilinear', align_corners=False)
            level_2 = x2
            level_3 = self.stride_level_3(x3)
            level_3 = F.interpolate(level_3, size=target_size, mode='bilinear', align_corners=False)
        else:  # level == 3 -  (x1)
            target_size = x3.shape[-2:]
            level_0 = F.interpolate(x0, size=target_size, mode='bilinear', align_corners=False)
            level_1 = F.interpolate(x1, size=target_size, mode='bilinear', align_corners=False)
            level_2 = F.interpolate(x2, size=target_size, mode='bilinear', align_corners=False)
            level_3 = x3

        return level_0, level_1, level_2, level_3

    def forward(self, x0, x1, x2, x3):
        level_0, level_1, level_2, level_3 = self.align_four_features(x0, x1, x2, x3)

        fused = level_0 + level_1 + level_2 + level_3
        return fused

class _MASAG(nn.Module):
    """MASAG"""
    def __init__(self, dim):
        super().__init__()
        self.multi = MultiscaleFusion(dim)
        self.selection = nn.Conv2d(dim, 2, 1)
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels=dim, out_channels=dim,
                      kernel_size=1, stride=1),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=False)
        )

    def forward(self, x, prev_decoder_output=None):
        """MASAG"""
        if prev_decoder_output is not None:

            if prev_decoder_output.shape[-2:] != x.shape[-2:]:
                prev_decoder_output = F.interpolate(prev_decoder_output,
                                             size=x.shape[-2:],
                                             mode='bilinear', align_corners=False)

            # MASAG： +
            multi = self.multi(x, prev_decoder_output)
            multi = self.selection(multi)
            attention_weights = F.softmax(multi, dim=1)
            A, B = attention_weights.split(1, dim=1)
            weighted = A * x + B * prev_decoder_output
            y = self.conv_block(weighted)
            return y
        else:
            # ，
            y = self.conv_block(x)
            return y

class EfficientLocalizationAttention(nn.Module):
    def __init__(self, channel, kernel_size=7):
        super(EfficientLocalizationAttention, self).__init__()
        self.pad = kernel_size // 2
        self.conv = nn.Conv1d(channel, channel, kernel_size=kernel_size, padding=self.pad, groups=channel, bias=False)
        self.gn = nn.GroupNorm(16, channel)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()


        x_h = torch.mean(x, dim=3, keepdim=True).view(b, c, h)
        x_h = self.sigmoid(self.gn(self.conv(x_h))).view(b, c, h, 1)


        x_w = torch.mean(x, dim=2, keepdim=True).view(b, c, w)
        x_w = self.sigmoid(self.gn(self.conv(x_w))).view(b, c, 1, w)

        return x * x_h * x_w

class DDCGF(nn.Module):
    """-MASAG（）"""
    def __init__(self, dim, freq_num=49, reduction=1, select_method='all'):
        super().__init__()

        # 1：x ->  (DCT_Spatial)
        self.freq_branch = DCT_Spatial(freq_num=freq_num, channel=dim,
                                      reduction=reduction, select_method=select_method)

        # 2：g ->  (ContextExtraction)
        self.spatial_branch = ContextExtraction(dim, reduction)

        # -
        # ContextExtractionreduction：reduction = 1 if reduction==None else 2
        spatial_reduction = 1 if reduction == None else 2
        spatial_output_channels = dim // spatial_reduction


        self.freq_proj = nn.Conv2d(dim, spatial_output_channels, 1)
        self.fusion_bn = nn.BatchNorm2d(num_features=spatial_output_channels)

        # ELA
        self.ela = EfficientLocalizationAttention(spatial_output_channels)

        # selection (2 + softmax)
        self.selection = nn.Conv2d(spatial_output_channels, 2, 1)

        # MASAG (interaction，dim)
        self.proj = nn.Conv2d(dim, dim, 1)
        self.bn = nn.BatchNorm2d(dim)
        self.bn_2 = nn.BatchNorm2d(dim)
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels=dim, out_channels=dim,
                      kernel_size=1, stride=1))

    def forward(self, x, prev_decoder_output=None):
        """-MASAG"""
        if prev_decoder_output is not None:

            if prev_decoder_output.shape[-2:] != x.shape[-2:]:
                prev_decoder_output = F.interpolate(prev_decoder_output,
                                             size=x.shape[-2:],
                                             mode='bilinear', align_corners=False)

            # 1：x ->
            freq_processed = self.freq_branch(x)

            # 2：g ->
            spatial_processed = self.spatial_branch(prev_decoder_output)


            freq_processed_matched = self.freq_proj(freq_processed)

            # ()
            fused = self.fusion_bn(freq_processed_matched + spatial_processed)

            # ELA
            ela_enhanced = self.ela(fused)

            # ELAselection
            multi = self.selection(ela_enhanced)  # B, 2, H, W
            attention_weights = F.softmax(multi, dim=1)  # Shape: [B, 2, H, W]
            A, B = attention_weights.split(1, dim=1)  # Each will have shape [B, 1, H, W]

            x_att = A.expand_as(x) * x  # ：x
            g_att = B.expand_as(prev_decoder_output) * prev_decoder_output  # ：g

            x_att = x_att + x
            g_att = g_att + prev_decoder_output


            x_sig = torch.sigmoid(x_att)
            g_att_2 = x_sig * g_att

            g_sig = torch.sigmoid(g_att)
            x_att_2 = g_sig * x_att

            interaction = x_att_2 * g_att_2

            projected = torch.sigmoid(self.bn(self.proj(interaction)))

            weighted = projected * x

            y = self.conv_block(weighted)
            y = self.bn_2(y)
            return y
        else:
            # prev_decoder_output，x
            freq_processed = self.freq_branch(x)
            y = self.conv_block(freq_processed)
            y = self.bn_2(y)
            return y

class Cnn_stem(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(Cnn_stem, self).__init__()
        self.stem = nn.Sequential(
            MSACBRBlock(in_channel, out_channel, kernel_size=3, padding=1),
            MSACBRBlock(out_channel, out_channel, kernel_size=3, padding=1),
            MSACBRBlock(out_channel, out_channel, kernel_size=3, padding=1),
            nn.Conv2d(out_channel, out_channel, kernel_size=1, stride=1)
        )
        self.downsample = nn.Conv2d(out_channel, out_channel, kernel_size=3, stride=2, padding=1, bias=False)

    def forward(self, x):
        x = self.stem(x)
        x = self.downsample(x)
        return x

class AuxHead(nn.Module):
    def __init__(self, in_channels=64, num_classes=6):
        super().__init__()
        self.conv = MSACBRBlock(in_channels, in_channels, kernel_size=3, padding=1)
        self.drop = nn.Dropout(0.1)
        self.conv_out = Conv(in_channels, num_classes, kernel_size=1)

    def forward(self, x, h, w):
        feat = self.conv(x)
        feat = self.drop(feat)
        feat = self.conv_out(x)
        feat = F.interpolate(feat, size=(h, w), mode='bilinear', align_corners=False)
        return feat

class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)
        self.init_weight()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

    def init_weight(self):
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

class WF_SUM(nn.Module):
    def __init__(self, in_channels=64, decode_channels=64, eps=1e-8):
        super(WF_SUM, self).__init__()
        self.pre_conv = Conv(in_channels, decode_channels, kernel_size=1)
        self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=True)
        self.eps = eps
        self.post_conv = ConvBNReLU(decode_channels, decode_channels, kernel_size=3)

    def forward(self, x, res):
        weights = nn.ReLU()(self.weights)
        fuse_weights = weights / (torch.sum(weights, dim=0) + self.eps)
        x = fuse_weights[0] * self.pre_conv(res) + fuse_weights[1] * x
        x = self.post_conv(x)
        return x

class Decoder(nn.Module):
    def __init__(self,
                 encoder_channels=(64, 128, 256, 512),
                 decode_channels=64,
                 dropout=0.1,
                 num_classes=6):
        super(Decoder, self).__init__()

        self.cnn_stem = Cnn_stem(3, decode_channels)

        # GBC
        self.reduce_sal1 = GBC(encoder_channels[-4], decode_channels)
        self.reduce_sal2 = GBC(encoder_channels[-3], decode_channels)
        self.reduce_sal3 = GBC(encoder_channels[-2], decode_channels)
        self.reduce_sal4 = GBC(encoder_channels[-1], decode_channels)

        # VSSBlock
        self.GS_1 = VSSBlock(hidden_dim=64, drop_path=0.1, attn_drop_rate=0.1, d_state=16, expand=2.0,
                             is_light_sr=False)
        self.GS_2 = VSSBlock(hidden_dim=64, drop_path=0.1, attn_drop_rate=0.1, d_state=16, expand=2.0,
                             is_light_sr=False)
        self.GS_3 = VSSBlock(hidden_dim=64, drop_path=0.1, attn_drop_rate=0.1, d_state=16, expand=2.0,
                             is_light_sr=False)
        self.GS_4 = VSSBlock(hidden_dim=64, drop_path=0.1, attn_drop_rate=0.1, d_state=16, expand=2.0,
                             is_light_sr=False)

        self.four_connect_0 = FourConnectionFusion(decode_channels, level=0)
        self.four_connect_1 = FourConnectionFusion(decode_channels, level=1)
        self.four_connect_2 = FourConnectionFusion(decode_channels, level=2)
        self.four_connect_3 = FourConnectionFusion(decode_channels, level=3)

        # -MASAGMASAG（2）
        self.MASAG_1 = DDCGF(decode_channels, freq_num=49, reduction=1, select_method='all')
        self.MASAG_2 = DDCGF(decode_channels, freq_num=49, reduction=1, select_method='all')
        self.MASAG_3 = DDCGF(decode_channels, freq_num=49, reduction=1, select_method='all')

        # Poly_Kernel_Inception_Block (CAA)
        self.PolyKernel_0 = Poly_Kernel_Inception_Block(decode_channels, decode_channels,
                                                       with_caa=True,
                                                       caa_kernel_size=11,
                                                       add_identity=True)

        self.S1 = nn.Sequential(
            MSACBRBlock(decode_channels, decode_channels, kernel_size=3, padding=1),
            nn.Conv2d(decode_channels, decode_channels, 1)
        )
        self.S2 = nn.Sequential(
            MSACBRBlock(decode_channels, decode_channels, kernel_size=3, padding=1),
            nn.Conv2d(decode_channels, decode_channels, 1)
        )
        self.S3 = nn.Sequential(
            MSACBRBlock(decode_channels, decode_channels, kernel_size=3, padding=1),
            nn.Conv2d(decode_channels, decode_channels, 1)
        )
        self.S4 = nn.Sequential(
            MSACBRBlock(decode_channels, decode_channels, kernel_size=3, padding=1),
            nn.Conv2d(decode_channels, decode_channels, 1)
        )
        self.wf5 = WF_SUM(decode_channels, decode_channels)

        if self.training:
            self.aux_head1 = AuxHead(decode_channels, num_classes)
            self.aux_head2 = AuxHead(decode_channels, num_classes)
            self.aux_head3 = AuxHead(decode_channels, num_classes)
            self.aux_head4 = AuxHead(decode_channels, num_classes)

        self.segmentation_head = nn.Sequential(MSACBRBlock(decode_channels, decode_channels, kernel_size=3, padding=1),
                                               nn.Dropout2d(p=dropout, inplace=False),
                                               Conv(decode_channels, num_classes, kernel_size=1))
        self.init_weight()

    def forward(self, x, res1, res2, res3, res4, h, w):

        # cnn stem 1/2
        cnn_stem = self.cnn_stem(x)

        # Step 1: GBC
        x_sal1 = self.reduce_sal1(res1)
        x_sal2 = self.reduce_sal2(res2)
        x_sal3 = self.reduce_sal3(res3)
        x_sal4 = self.reduce_sal4(res4)

        # Step 2:
        # fc_0:  - Poly_Kernel_Inception_BlockMASAG
        fc_0 = self.four_connect_0(x_sal4, x_sal3, x_sal2, x_sal1)
        poly_0 = self.PolyKernel_0(fc_0)  # PolyKernel
        x_out4 = self.GS_1(poly_0)

        # fc_1:  - MASAG
        fc_1 = self.four_connect_1(x_sal4, x_sal3, x_sal2, x_sal1)
        sal4_3 = F.interpolate(x_out4, size=fc_1.size()[2:], mode='bilinear')
        masag_1 = self.MASAG_1(fc_1, prev_decoder_output=sal4_3)
        x_out3 = self.GS_2(masag_1)

        # fc_2:  - MASAG
        fc_2 = self.four_connect_2(x_sal4, x_sal3, x_sal2, x_sal1)
        sal3_2 = F.interpolate(x_out3, size=fc_2.size()[2:], mode='bilinear')
        masag_2 = self.MASAG_2(fc_2, prev_decoder_output=sal3_2)
        x_out2 = self.GS_3(masag_2)

        # fc_3:  - MASAG
        fc_3 = self.four_connect_3(x_sal4, x_sal3, x_sal2, x_sal1)
        sal2_1 = F.interpolate(x_out2, size=fc_3.size()[2:], mode='bilinear')
        masag_3 = self.MASAG_3(fc_3, prev_decoder_output=sal2_1)
        x_out1 = self.GS_4(masag_3)

        # Step 3:
        # 1/2
        x_out = F.interpolate(x_out1, size=cnn_stem.size()[2:], mode='bilinear')
        x_out = self.wf5(x_out, cnn_stem)

        x = self.segmentation_head(x_out)
        x = F.interpolate(x, size=(h, w), mode='bilinear', align_corners=True)
        if self.training:
            sal1 = self.S1(x_out1)
            sal2 = self.S2(x_out2)
            sal3 = self.S3(x_out3)
            sal4 = self.S4(x_out4)
            sal1 = self.aux_head1(sal1, h, w)
            sal2 = self.aux_head2(sal2, h, w)
            sal3 = self.aux_head3(sal3, h, w)
            sal4 = self.aux_head4(sal4, h, w)

            return x, sal1, sal2, sal3, sal4
        else:
            return x

    def init_weight(self):
        for m in self.children():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

from timm.models.efficientnet import _cfg

class MSSMambaNet(nn.Module):
    def __init__(self,
                 decode_channels=64,
                 dropout=0.1,
                 backbone_name='swsl_resnet18',
                 pretrained=False,
                 num_classes=6
                 ):
        super().__init__()

        config = _cfg(url='', file='pretrained/resnet18_a1_0-d63eafa0.pth')

        self.backbone = timm.create_model(backbone_name, features_only=True, output_stride=32,
                                          out_indices=(1, 2, 3, 4), pretrained=pretrained, pretrained_cfg=config)

        encoder_channels = self.backbone.feature_info.channels()

        self.decoder = Decoder(encoder_channels, decode_channels, dropout, num_classes)

    def forward(self, x):
        h, w = x.size()[-2:]

        res1, res2, res3, res4 = self.backbone(x)
        if self.training:
            x, s1, s2, s3, s4 = self.decoder(x, res1, res2, res3, res4, h, w)
            return x, s1, s2, s3, s4
        else:
            x = self.decoder(x, res1, res2, res3, res4, h, w)
            return x

