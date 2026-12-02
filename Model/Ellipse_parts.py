from .Unet_parts import *


class Ellipse_Extraction(nn.Module):
    def __init__(self, in_channels=32):
        super().__init__()

        self.Heatmap_head = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels // 2, 3, padding=1),
            nn.BatchNorm2d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 2, in_channels // 4, 3, padding=1),
            nn.BatchNorm2d(in_channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, in_channels // 8, 3, padding=1),
            nn.BatchNorm2d(in_channels // 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 8, 1, 1)
        )

        self.Parameter_Head = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 4, 1)
        )

        self.Offset_Head = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, 1)
        )

    def forward(self, features):
        heatmap = self.Heatmap_head(features)
        params = self.Parameter_Head(features)
        a_pred = torch.clamp(F.softplus(params[:, 0:1]), min=1e-6, max=200.0)
        axis_delta = F.softplus(params[:, 1:2])
        b_pred = torch.clamp(a_pred + axis_delta, min=1e-6, max=200.0)

        sin2_pred = torch.tanh(params[:, 2:3])
        cos2_pred = torch.tanh(params[:, 3:4])

        params = torch.cat([a_pred, b_pred, sin2_pred, cos2_pred], dim=1)
        offset_pred = self.Offset_Head(features)
        offset_pred = torch.clamp(offset_pred, min=-200.0, max=200.0)
        return heatmap, params, offset_pred
