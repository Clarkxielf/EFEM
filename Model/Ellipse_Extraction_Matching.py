import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align
from .Ellipse_parts import UNetBackbone, Ellipse_Extraction
from .Match_parts import LoFTRMatcher


class Ellipse_Extract_Match(nn.Module):
    def __init__(self, in_channels=3, base_ch=32, K=14, roi_size=20, hidden_dim=128, nhead=4, num_layers=4, extra_dim=5,
                 bilinear=False):
        super().__init__()
        self.base_ch = base_ch
        self.K = K
        self.roi_size = roi_size
        self.extra_dim = extra_dim

        self.backbone = UNetBackbone(in_channels=in_channels, base_ch=base_ch, bilinear=bilinear)
        self.predictor = Ellipse_Extraction(in_channels=base_ch)

        total_ch = base_ch + self.extra_dim
        self.roi_dim = total_ch * roi_size * roi_size

        self.matcher = LoFTRMatcher(
            input_vis_dim=self.roi_dim,
            d_model=hidden_dim,
            nhead=nhead,
            num_layers=num_layers,

        )

    def forward_backbone(self, x):

        x, cls_pred = self.backbone(x)

        mask = torch.sigmoid(cls_pred)
        masked_feat = x * mask

        hm, params, off = self.predictor(masked_feat)

        return cls_pred, hm, params, off, x

    def extract_topk_centers(self, heatmap, offset, mask=None, K_max=None):
        if K_max is None:
            K_max = self.K
        nms_kernel = 11
        mask_thresh = 0.95
        B, _, H, W = heatmap.shape
        device = heatmap.device
        heatmap = torch.sigmoid(heatmap)
        if mask is not None:
            heatmap = heatmap * (torch.sigmoid(mask) > mask_thresh)
        pad = nms_kernel // 2
        hmax = F.max_pool2d(heatmap, nms_kernel, stride=1, padding=pad)
        keep = (hmax == heatmap)
        batch_centers = []
        batch_masks = []
        for b in range(B):
            hm_b = heatmap[b, 0]
            keep_b = keep[b, 0]
            off_b = offset[b]
            peak_map = hm_b * keep_b.float()
            peak_scores = peak_map.view(-1)
            scores, flat_inds = torch.topk(peak_scores, K_max)
            ys = flat_inds // W
            xs = flat_inds % W
            off_x = off_b[0, ys, xs]
            off_y = off_b[1, ys, xs]
            refined = torch.stack([
                xs.float() + off_x,
                ys.float() + off_y
            ], dim=1)
            centers = refined
            valid_mask = scores <= 0.05
            batch_centers.append(centers)
            batch_masks.append(valid_mask)
        return torch.stack(batch_centers, dim=0), torch.stack(batch_masks, dim=0)

    def get_dynamic_rois(self, feat_map, centers, params_sampled):

        B, K, _ = centers.shape
        pred_a = params_sampled[:, :, 0]
        pred_b = params_sampled[:, :, 1]

        max_axis = torch.max(pred_a, pred_b)
        half_size = 4.0 * max_axis

        cx, cy = centers[:, :, 0], centers[:, :, 1]
        x1, y1 = cx - half_size, cy - half_size
        x2, y2 = cx + half_size, cy + half_size

        rois_list = [torch.stack([x1[b], y1[b], x2[b], y2[b]], dim=1) for b in range(B)]

        roi_features = roi_align(feat_map, rois_list, (self.roi_size, self.roi_size), 1.0, aligned=True)
        return roi_features.view(B, K, -1)

    def normalize_geometry(self, centers, params, img_shape):

        H, W = img_shape
        cx_norm = (centers[..., 0] / W) * 2 - 1
        cy_norm = (centers[..., 1] / H) * 2 - 1

        log_bias = 4.0
        a = params[..., 0].clamp(min=1.0)
        b = params[..., 1].clamp(min=1.0)

        a_norm = torch.log(a) - log_bias
        b_norm = torch.log(b) - log_bias

        raw_sin2, raw_cos2 = params[..., 2], params[..., 3]
        norm = torch.sqrt(raw_sin2 ** 2 + raw_cos2 ** 2 + 1e-6)
        geo_norm = torch.stack([cx_norm, cy_norm, a_norm, b_norm, raw_sin2 / norm, raw_cos2 / norm], dim=-1)
        return geo_norm

    def sample_values(self, map_tensor, centers):
        B, C, H, W = map_tensor.shape
        K = centers.shape[1]
        cx = (centers[..., 0] / (W - 1)) * 2 - 1
        cy = (centers[..., 1] / (H - 1)) * 2 - 1
        grid = torch.stack([cx, cy], dim=-1).view(B, K, 1, 2)
        return F.grid_sample(map_tensor, grid, align_corners=True).view(B, C, K).permute(0, 2, 1)

    def forward(self, imgA, imgB, gt_dataA=None, gt_dataB=None, train_match=True):
        clsA, hmA, paramsA_map, offA, featA = self.forward_backbone(imgA)
        clsB, hmB, paramsB_map, offB, featB = self.forward_backbone(imgB)

        if not train_match:
            return clsA, hmA, paramsA_map, offA

        if gt_dataA is not None and gt_dataB is not None:

            centersA, paramsA_vec = gt_dataA['centers'], gt_dataA['params']
            centersB, paramsB_vec = gt_dataB['centers'], gt_dataB['params']

            if 'mask' in gt_dataA:
                maskA = gt_dataA['mask']
            else:

                maskA = torch.zeros((centersA.shape[0], centersA.shape[1]), dtype=torch.bool, device=centersA.device)

            if 'mask' in gt_dataB:
                maskB = gt_dataB['mask']
            else:
                maskB = torch.zeros((centersB.shape[0], centersB.shape[1]), dtype=torch.bool, device=centersB.device)
        else:

            centersA, maskA = self.extract_topk_centers(hmA, offA, mask=clsA)
            centersB, maskB = self.extract_topk_centers(hmB, offB, mask=clsB)
            paramsA_vec = self.sample_values(paramsA_map, centersA)
            paramsB_vec = self.sample_values(paramsB_map, centersB)

        combined_A = torch.cat([featA, hmA, paramsA_map], dim=1)
        combined_B = torch.cat([featB, hmB, paramsB_map], dim=1)

        vis_featA = self.get_dynamic_rois(combined_A, centersA, paramsA_vec)
        vis_featB = self.get_dynamic_rois(combined_B, centersB, paramsB_vec)

        H, W = imgA.shape[2:]
        geo_featA = self.normalize_geometry(centersA, paramsA_vec, (H, W))
        geo_featB = self.normalize_geometry(centersB, paramsB_vec, (H, W))

        sim = self.matcher(vis_featA, geo_featA, vis_featB, geo_featB, maskA, maskB)

        hmA_center = self.sample_values(hmA, centersA)
        hmB_center = self.sample_values(hmB, centersB)
        extraA = torch.cat([hmA_center, paramsA_vec], dim=-1)
        extraB = torch.cat([hmB_center, paramsB_vec], dim=-1)

        return {
            'clsA': clsA, 'hmA': hmA, 'paramsA': paramsA_map, 'offA': offA,
            'clsB': clsB, 'hmB': hmB, 'paramsB': paramsB_map, 'offB': offB,
            'centersA': centersA, 'centersB': centersB,
            'extraA': extraA, 'extraB': extraB,
            'sim': sim,
            'maskA': maskA, 'maskB': maskB
        }

    def inference_extract(self, img):

        cls_pred, hm, params_map, off, feat = self.forward_backbone(img)

        centers, mask = self.extract_topk_centers(hm, off, mask=cls_pred)

        params_vec = self.sample_values(params_map, centers)

        combined_feat = torch.cat([feat, hm, params_map], dim=1)
        vis_feat = self.get_dynamic_rois(combined_feat, centers, params_vec)

        H, W = img.shape[2:]
        geo_feat = self.normalize_geometry(centers, params_vec, (H, W))

        return {
            'centers': centers,
            'params_vec': params_vec,
            'vis_feat': vis_feat,
            'geo_feat': geo_feat,
            'mask': mask,
            'hm': hm,
            'off': off
        }

    def inference_match(self, data_prev, data_curr):

        sim = self.matcher(
            data_prev['vis_feat'], data_prev['geo_feat'],
            data_curr['vis_feat'], data_curr['geo_feat'],
            data_prev['mask'], data_curr['mask']
        )
        return sim
