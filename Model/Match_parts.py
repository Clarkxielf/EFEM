import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GeometricEncoder(nn.Module):

    def __init__(self, input_dim=6, d_model=128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model)
        )

    def forward(self, geo_params):
        return self.mlp(geo_params)


class LoFTRLayer(nn.Module):

    def __init__(self, d_model, nhead, dropout=0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout)
        )
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, feat, source_feat, feat_mask=None, source_mask=None):

        msg, _ = self.self_attn(feat, feat, feat, key_padding_mask=feat_mask)
        feat = self.norm1(feat + msg)

        msg, _ = self.cross_attn(feat, source_feat, source_feat, key_padding_mask=source_mask)
        feat = self.norm2(feat + msg)

        msg = self.ffn(feat)
        feat = self.norm3(feat + msg)

        return feat


class LoFTRMatcher(nn.Module):
    def __init__(self, input_vis_dim, d_model=128, nhead=4, num_layers=4):
        super().__init__()
        self.vis_proj = nn.Linear(input_vis_dim, d_model)
        self.geo_proj = GeometricEncoder(input_dim=6, d_model=d_model)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model)
        )
        self.layers = nn.ModuleList([
            LoFTRLayer(d_model, nhead) for _ in range(num_layers)
        ])
        self.norm_final = nn.LayerNorm(d_model)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.dustbin = nn.Parameter(torch.randn(1, 1, d_model))

    def forward(self, featA, geoA, featB, geoB, maskA=None, maskB=None):
        B = featA.shape[0]
        vis_embA = self.vis_proj(featA)
        vis_embB = self.vis_proj(featB)
        posA = self.geo_proj(geoA)
        posB = self.geo_proj(geoB)
        tokensA = self.fusion_mlp(torch.cat([vis_embA, posA], dim=-1))
        tokensB = self.fusion_mlp(torch.cat([vis_embB, posB], dim=-1))

        dustA = self.dustbin.expand(B, 1, -1)
        dustB = self.dustbin.expand(B, 1, -1)
        tokensA = torch.cat([tokensA, dustA], dim=1)
        tokensB = torch.cat([tokensB, dustB], dim=1)

        if maskA is not None:
            dust_maskA = torch.zeros(B, 1, dtype=torch.bool, device=maskA.device)
            maskA = torch.cat([maskA, dust_maskA], dim=1)
        if maskB is not None:
            dust_maskB = torch.zeros(B, 1, dtype=torch.bool, device=maskB.device)
            maskB = torch.cat([maskB, dust_maskB], dim=1)

        for layer in self.layers:
            oldA, oldB = tokensA, tokensB
            tokensA = layer(oldA, oldB, feat_mask=maskA, source_mask=maskB)
            tokensB = layer(oldB, oldA, feat_mask=maskB, source_mask=maskA)

        tokensA = self.norm_final(tokensA)
        tokensB = self.norm_final(tokensB)
        featA_norm = F.normalize(tokensA, p=2, dim=-1)
        featB_norm = F.normalize(tokensB, p=2, dim=-1)
        scores = torch.matmul(featA_norm, featB_norm.transpose(1, 2))
        scale = torch.clamp(torch.exp(self.logit_scale), max=20.0)
        scores = scores * scale
        if maskA is not None:
            scores.masked_fill_(maskA.unsqueeze(2), -1e4)
        if maskB is not None:
            scores.masked_fill_(maskB.unsqueeze(1), -1e4)
        return scores
