import torch

# further imports
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import torch.nn as nn
import torch.nn.functional as F



class MmpNetBBR(torch.nn.Module):
    def __init__(self, num_widths: int, num_aspect_ratios: int):
        super().__init__()

        self.num_widths = num_widths
        self.num_aspect_ratios = num_aspect_ratios

        self.num_anchors = num_widths * num_aspect_ratios

        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).features
        self.backbone_p16 = backbone[0:14]
        self.backbone_p32 = backbone[14:19]

        fpn_channels = 256
        self.lat_p16 = nn.Conv2d(96, fpn_channels, kernel_size=1)
        self.lat_p32 = nn.Conv2d(1280, fpn_channels, kernel_size=1)
        self.smooth_p16 = nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1)
        self.smooth_p32 = nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1)

        self.head = nn.Sequential(
            nn.Conv2d(fpn_channels, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, self.num_anchors * 2, kernel_size=1),
        )

        self.bbr_head = nn.Sequential(
            nn.Conv2d(fpn_channels, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, self.num_anchors * 4, kernel_size=1),
        )


    def _apply_heads(self, feature: torch.Tensor):
        B, _, H, W = feature.shape

        cls = self.head(feature)
        cls = cls.view(B, 2, self.num_aspect_ratios, self.num_widths, H, W)
        cls = cls.permute(0, 4, 5, 2, 3, 1)

        bbr = self.bbr_head(feature)
        bbr = bbr.view(B, 4, self.num_aspect_ratios, self.num_widths, H, W)
        bbr = bbr.permute(0, 4, 5, 2, 3, 1)

        return cls, bbr


    def forward(self, x: torch.Tensor):
        c16 = self.backbone_p16(x)
        c32 = self.backbone_p32(c16)

        p32 = self.lat_p32(c32)
        p16 = self.lat_p16(c16) + F.interpolate(p32, scale_factor=2, mode="nearest")

        p16 = self.smooth_p16(p16)
        p32 = self.smooth_p32(p32)

        cls16, bbr16 = self._apply_heads(p16)
        cls32, bbr32 = self._apply_heads(p32)

        return [(cls16, bbr16), (cls32, bbr32)]
