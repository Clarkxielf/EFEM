import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(pred, target, smooth=1e-6):
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    return 1 - (2 * intersection + smooth) / (union + smooth)


def masked_smooth_l1(pred, target, mask):
    loss = F.smooth_l1_loss(pred * mask, target * mask, reduction='sum')
    denom = mask.sum().clamp(min=1.0)
    return loss / denom


def draw_gaussian_max(h, w, cx, cy, sigma=2.0, device=None):
    device = device or torch.device('cpu')
    Y, X = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing='ij'
    )
    heatmap = torch.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma ** 2))
    return heatmap


def generate_ellipse_mask(image_shape, cx, cy, a, b, theta, device=None):
    device = device or torch.device('cpu')
    H, W = image_shape
    Y, X = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32),
        indexing='ij'
    )
    Xr = (X - cx) * torch.cos(theta) + (Y - cy) * torch.sin(theta)
    Yr = -(X - cx) * torch.sin(theta) + (Y - cy) * torch.cos(theta)
    return ((Xr ** 2 / (a ** 2) + Yr ** 2 / (b ** 2)) <= 1).float()


def compute_match_loss(scores, gt_matches, validA=None, validB=None, dustbin_weight=0.1, gamma=2.0):
    B, Ka, Kb = gt_matches.shape
    device = scores.device

    if scores.shape != (B, Ka + 1, Kb + 1):
        raise ValueError("Matching scores must include the dustbin row and column.")

    gt_aug = torch.zeros((B, Ka + 1, Kb + 1), device=device)
    gt_aug[:, :Ka, :Kb] = gt_matches

    unmatchedA = (gt_matches.sum(dim=2) == 0).float()
    unmatchedB = (gt_matches.sum(dim=1) == 0).float()
    gt_aug[:, :Ka, Kb] = unmatchedA
    gt_aug[:, Ka, :Kb] = unmatchedB

    if validA is None:
        validA = torch.ones((B, Ka), device=device, dtype=torch.float32)
    if validB is None:
        validB = torch.ones((B, Kb), device=device, dtype=torch.float32)

    validA_bool = validA > 0.5
    validB_bool = validB > 0.5

    vA_aug = torch.cat([validA, torch.ones((B, 1), device=device)], dim=1)
    vB_aug = torch.cat([validB, torch.ones((B, 1), device=device)], dim=1)

    gt_aug = gt_aug * vA_aug.unsqueeze(2)
    gt_aug = gt_aug * vB_aug.unsqueeze(1)

    scores_masked = scores.clone()

    invalidA = ~validA_bool
    scores_masked[:, :Ka, :] = scores_masked[:, :Ka, :].masked_fill(invalidA.unsqueeze(2), -1e4)

    invalidB = ~validB_bool
    scores_masked[:, :, :Kb] = scores_masked[:, :, :Kb].masked_fill(invalidB.unsqueeze(1), -1e4)

    real_match_mask = torch.zeros_like(gt_aug)
    real_match_mask[:, :Ka, :Kb] = gt_matches
    dustbin_mask = gt_aug - real_match_mask

    weight_matrix = real_match_mask * 1.0 + dustbin_mask * dustbin_weight

    weight_A = weight_matrix.clone()
    weight_A[:, Ka, :] = 0.0

    weight_B = weight_matrix.clone()
    weight_B[:, :, Kb] = 0.0

    log_p_A = F.log_softmax(scores_masked, dim=-1)
    log_p_B = F.log_softmax(scores_masked, dim=1)

    log_p_A = torch.where(weight_A > 0, log_p_A, torch.zeros_like(log_p_A))
    log_p_B = torch.where(weight_B > 0, log_p_B, torch.zeros_like(log_p_B))

    if gamma > 0:
        p_A = torch.exp(log_p_A).detach()
        p_B = torch.exp(log_p_B).detach()

        focal_weight_A = (1 - p_A) ** gamma
        focal_weight_B = (1 - p_B) ** gamma

        loss_A = -(weight_A * focal_weight_A * log_p_A).sum()
        loss_B = -(weight_B * focal_weight_B * log_p_B).sum()
    else:
        loss_A = -(weight_A * log_p_A).sum()
        loss_B = -(weight_B * log_p_B).sum()

    denom_A = weight_A.sum().clamp(min=1.0)
    denom_B = weight_B.sum().clamp(min=1.0)

    return (loss_A / denom_A + loss_B / denom_B) / 2.0


def compute_total_loss(
        cls_pred, heatmap_pred, params_pred, offset_pred,
        sim_pred=None,
        gt_matches=None,
        validA=None, validB=None,
        target_ellipses=None,
        dustbin_weight=0.5, gamma=2.0,
        w_cls=5.0, w_center=3.0, w_param=2.0, w_offset=1.0, w_orth=1.0,
        w_match=3.0,
        sigma=3.0
):

    B, _, H, W = cls_pred.shape
    device = cls_pred.device

    total_cls_loss = 0
    total_center_loss = 0
    total_param_loss = 0
    total_offset_loss = 0
    total_orth_loss = 0

    bce_loss_fn = nn.BCEWithLogitsLoss()

    for b in range(B):

        gt_mask = torch.zeros((H, W), device=device)
        center_gt = torch.zeros((H, W), device=device)
        param_gt = torch.zeros((4, H, W), device=device)
        offset_gt = torch.zeros((2, H, W), device=device)

        if target_ellipses is not None:
            valid_mask = target_ellipses[b, :, 2] > 0
            curr_targets = target_ellipses[b][valid_mask]

            for (cx, cy, a, b_, theta_rad) in curr_targets:
                ellipse_mask = generate_ellipse_mask((H, W), cx, cy, a, b_, theta_rad, device)
                gt_mask = torch.clamp(gt_mask + ellipse_mask, 0, 1)

                center_gaussian = draw_gaussian_max(H, W, cx, cy, sigma, device)
                center_gt = torch.max(center_gt, center_gaussian)

                param_gt[0] = torch.where(ellipse_mask > 0, a, param_gt[0])
                param_gt[1] = torch.where(ellipse_mask > 0, b_, param_gt[1])
                param_gt[2] = torch.where(ellipse_mask > 0, torch.sin(2.0 * theta_rad), param_gt[2])
                param_gt[3] = torch.where(ellipse_mask > 0, torch.cos(2.0 * theta_rad), param_gt[3])

                Y, X = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
                offset_gt[0] = torch.where(ellipse_mask > 0, cx - X, offset_gt[0])
                offset_gt[1] = torch.where(ellipse_mask > 0, cy - Y, offset_gt[1])

        cls_loss = bce_loss_fn(cls_pred[b], gt_mask.unsqueeze(0)) + dice_loss(cls_pred[b], gt_mask.unsqueeze(0))
        center_loss = masked_smooth_l1(torch.sigmoid(heatmap_pred[b, 0]), center_gt, gt_mask)
        mask_region = gt_mask

        a_p, b_p, sin2_p, cos2_p = params_pred[b]
        a_g, b_g, sin2_g, cos2_g = param_gt

        l_a = masked_smooth_l1(a_p, a_g, mask_region)
        l_b = masked_smooth_l1(b_p, b_g, mask_region)
        l_sin2 = masked_smooth_l1(sin2_p, sin2_g, mask_region)
        l_cos2 = masked_smooth_l1(cos2_p, cos2_g, mask_region)

        param_loss = (l_a + l_b + l_sin2 + l_cos2) / 4.0

        orth_error = torch.abs(sin2_p ** 2 + cos2_p ** 2 - 1)
        orth_loss = torch.sum(orth_error * mask_region) / mask_region.sum().clamp(min=1.0)

        off_loss = masked_smooth_l1(offset_pred[b, 0], offset_gt[0], gt_mask) + \
                   masked_smooth_l1(offset_pred[b, 1], offset_gt[1], gt_mask)

        total_cls_loss += cls_loss
        total_center_loss += center_loss
        total_param_loss += param_loss
        total_offset_loss += off_loss
        total_orth_loss += orth_loss

    match_loss_val = torch.tensor(0.0, device=cls_pred.device)
    if sim_pred is not None and gt_matches is not None:
        match_loss_val = compute_match_loss(
            sim_pred, gt_matches,
            validA=validA, validB=validB,
            dustbin_weight=dustbin_weight, gamma=gamma
        )

    total_loss = (
            w_cls * total_cls_loss / B +
            w_center * total_center_loss / B +
            w_param * total_param_loss / B +
            w_offset * total_offset_loss / B +
            w_orth * total_orth_loss / B +
            w_match * match_loss_val
    )

    return (
        total_loss,
        total_cls_loss / B,
        total_center_loss / B,
        total_param_loss / B,
        total_offset_loss / B,
        total_orth_loss / B,
        match_loss_val
    )
