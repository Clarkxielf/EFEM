import os
import logging
import random
from pathlib import Path
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment

from Utils.Data_Loading import EllipseDataset
from Utils.Losses import compute_total_loss
from Model.Ellipse_Extraction_Matching import Ellipse_Extract_Match

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def seed_everything(seed=66):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def add_geometry_noise(ellipses, pixel_limit=2.0):
    centers = ellipses[..., :2]
    axes = ellipses[..., 2:4]
    thetas = ellipses[..., 4]

    pos_noise = (torch.rand_like(centers) * 2 - 1) * pixel_limit
    noisy_centers = centers + pos_noise

    axis_noise = (torch.rand_like(axes) * 2 - 1) * pixel_limit
    noisy_axes = torch.clamp(axes + axis_noise, min=1.0)

    noisy_axis_0 = noisy_axes[..., 0]
    noisy_axis_1 = noisy_axes[..., 1]
    swap = noisy_axis_0 > noisy_axis_1

    noisy_a = torch.minimum(noisy_axis_0, noisy_axis_1)
    noisy_b = torch.maximum(noisy_axis_0, noisy_axis_1)

    deg_limit = 1.5 * pixel_limit
    rad_limit = np.deg2rad(deg_limit)
    ang_noise = (torch.rand_like(thetas) * 2 - 1) * rad_limit
    noisy_thetas = thetas + ang_noise

    noisy_thetas = torch.where(swap, noisy_thetas + torch.pi / 2, noisy_thetas)
    noisy_thetas = torch.remainder(noisy_thetas, torch.pi)

    noisy_params = torch.stack(
        [noisy_a, noisy_b, torch.sin(2 * noisy_thetas), torch.cos(2 * noisy_thetas)],
        dim=-1
    )

    return noisy_centers, noisy_params


def generate_target_sim_with_bridge(pred_cA, pred_cB, gt_A, gt_B, maskA=None, maskB=None, radius_thresh=5.0):

    B, K_pred, _ = pred_cA.shape
    device = pred_cA.device
    target_sim = torch.zeros((B, K_pred, K_pred), device=device)

    pA = pred_cA.detach().cpu().numpy()
    pB = pred_cB.detach().cpu().numpy()
    gA = gt_A.detach().cpu().numpy()
    gB = gt_B.detach().cpu().numpy()

    for b in range(B):

        valid_idx_A = np.where(gA[b, :, 2] > 0.1)[0]
        gt_to_pred_A = {}
        if len(valid_idx_A) > 0:
            curr_gA = gA[b, valid_idx_A, :2]
            dist_A = np.sqrt(((pA[b][:, None, :] - curr_gA[None, :, :]) ** 2).sum(axis=2))
            dist_A = np.nan_to_num(dist_A, nan=1e6, posinf=1e6, neginf=1e6)

            if maskA is not None:
                invalid_A = maskA[b].detach().cpu().numpy()
                dist_A[invalid_A, :] = 1e6

            row_A, col_A = linear_sum_assignment(dist_A)
            for r, c in zip(row_A, col_A):
                if dist_A[r, c] < radius_thresh:
                    gt_to_pred_A[valid_idx_A[c]] = r

        valid_idx_B = np.where(gB[b, :, 2] > 0.1)[0]
        gt_to_pred_B = {}
        if len(valid_idx_B) > 0:
            curr_gB = gB[b, valid_idx_B, :2]
            dist_B = np.sqrt(((pB[b][:, None, :] - curr_gB[None, :, :]) ** 2).sum(axis=2))
            dist_B = np.nan_to_num(dist_B, nan=1e6, posinf=1e6, neginf=1e6)

            if maskB is not None:
                invalid_B = maskB[b].detach().cpu().numpy()
                dist_B[invalid_B, :] = 1e6

            row_B, col_B = linear_sum_assignment(dist_B)
            for r, c in zip(row_B, col_B):
                if dist_B[r, c] < radius_thresh:
                    gt_to_pred_B[valid_idx_B[c]] = r

        for gt_id in range(gA.shape[1]):
            if gt_id in gt_to_pred_A and gt_id in gt_to_pred_B:
                pred_idx_A = gt_to_pred_A[gt_id]
                pred_idx_B = gt_to_pred_B[gt_id]
                target_sim[b, pred_idx_A, pred_idx_B] = 1.0

    return target_sim


def validate(model, val_loader, device, K, amp, is_stage1):
    torch.manual_seed(42)
    model.eval()

    val_loss_total = 0.0
    val_loss_match = 0.0
    steps = 0

    cur_d_weight = 1.0 if is_stage1 else 0.1
    cur_gamma = 0.0 if is_stage1 else 0.6

    with torch.no_grad():
        for batch in val_loader:
            imgA = batch["img0"].to(device)
            imgB = batch["img1"].to(device)
            gt_ellA = batch["ellipses0"].to(device)
            gt_ellB = batch["ellipses1"].to(device)

            gt_dataA, gt_dataB, gt_match_matrix = None, None, None

            if is_stage1:
                nA, pA = add_geometry_noise(gt_ellA)
                nB, pB = add_geometry_noise(gt_ellB)

                valid_A = (gt_ellA[..., 2] > 0.1).float()
                valid_B = (gt_ellB[..., 2] > 0.1).float()

                gt_dataA = {'centers': nA, 'params': pA, 'mask': ~(valid_A.bool())}
                gt_dataB = {'centers': nB, 'params': pB, 'mask': ~(valid_B.bool())}

                valid_pair = valid_A * valid_B
                gt_match_matrix = torch.eye(K, device=device).unsqueeze(0) * (
                        valid_pair.unsqueeze(2) * valid_pair.unsqueeze(1)
                )

            with torch.autocast(device_type="cuda", enabled=amp):
                outputs = model(imgA, imgB, gt_dataA=gt_dataA, gt_dataB=gt_dataB, train_match=True)

                vA = (~outputs['maskA']).float()
                vB = (~outputs['maskB']).float()

                if not is_stage1:
                    gt_match_matrix = generate_target_sim_with_bridge(
                        outputs['centersA'], outputs['centersB'], gt_ellA, gt_ellB,
                        maskA=outputs['maskA'], maskB=outputs['maskB'],
                        radius_thresh=5.0
                    )

                resA = compute_total_loss(
                    outputs["clsA"], outputs["hmA"], outputs["paramsA"], outputs["offA"],
                    sim_pred=outputs["sim"], gt_matches=gt_match_matrix,
                    validA=vA, validB=vB,
                    dustbin_weight=cur_d_weight, gamma=cur_gamma,
                    target_ellipses=gt_ellA
                )

                resB = compute_total_loss(
                    outputs["clsB"], outputs["hmB"], outputs["paramsB"], outputs["offB"],
                    sim_pred=None, gt_matches=None,
                    target_ellipses=gt_ellB
                )

                match_loss = resA[6]
                total_loss = 0.5 * ((resA[0] - 3 * match_loss) + resB[0]) + 3 * match_loss

                val_loss_total += total_loss.item()
                val_loss_match += match_loss.item()
                steps += 1

    model.train()

    if steps == 0:
        return 0.0, 0.0
    return val_loss_total / steps, val_loss_match / steps


def train(
        img_dir,
        ellipse_dir,
        save_dir="checkpoints",
        img_scale=0.25,
        batch_size=4,
        epochs=100,
        lr=1e-4,
        device="cuda",
        K=14,
        amp=True,
        stage1_epochs=25,
        resume=None,
        early_stop_patience=10,
        early_stop_min_delta=1e-4,
):

    train_dataset = EllipseDataset(
        img_dir, ellipse_dir,
        img_scale=img_scale,
        random_pair=True,
        fixed_pairs=False
    )

    val_dataset = EllipseDataset(
        img_dir, ellipse_dir,
        img_scale=img_scale,
        random_pair=True,
        fixed_pairs=True,
        pair_seed=42
    )

    total_len = len(train_dataset)
    n_val = int(total_len * 0.1)

    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(total_len, generator=g).tolist()

    val_indices = perm[:n_val]
    train_indices = perm[n_val:]

    train_set = Subset(train_dataset, train_indices)
    val_set = Subset(val_dataset, val_indices)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    model = Ellipse_Extract_Match(
        K=K,
        hidden_dim=128,
        nhead=4,
        num_layers=4
    ).to(device)

    optimizer = Adam([
        {"params": [p for n, p in model.named_parameters() if "matcher" not in n], "lr": lr},
        {"params": model.matcher.parameters(), "lr": lr * 0.8},
    ], weight_decay=1e-4)

    scaler = torch.amp.GradScaler(enabled=amp)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5
    )

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter("./log/")

    start_epoch = 1
    best_val_loss = float('inf')
    best_epoch = 0

    epochs_no_best = 0

    val_loss_history = []

    if resume and os.path.isfile(resume):
        ckpt = torch.load(resume, map_location=device, weights_only=False)

        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])

            if 'optimizer_state_dict' in ckpt:
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            if 'scaler_state_dict' in ckpt and ckpt['scaler_state_dict'] is not None:
                scaler.load_state_dict(ckpt['scaler_state_dict'])

            start_epoch = ckpt.get('epoch', 0) + 1
            best_val_loss = ckpt.get('best_val_loss', best_val_loss)
            best_epoch = ckpt.get('best_epoch', best_epoch)
            epochs_no_best = ckpt.get('epochs_no_best', epochs_no_best)
            val_loss_history = ckpt.get('val_loss_history', val_loss_history)

            logging.info(f"Resumed from checkpoint: {resume} (Epoch {start_epoch})")
        else:
            model.load_state_dict(ckpt)
            logging.info(f"Loaded weights directly from: {resume}")

    global_step = (start_epoch - 1) * len(train_loader)

    for epoch in range(start_epoch, epochs + 1):

        if epoch > start_epoch and (epoch - start_epoch) % 10 == 0:
            val_dataset.refresh_fixed_pairs(pair_seed=42 + epoch)
            logging.info(f"Validation pairs refreshed at epoch {epoch}")

        model.train()
        is_stage1 = (epoch <= stage1_epochs)

        if epoch == stage1_epochs + 1:
            best_val_loss = float('inf')
            best_epoch = 0
            epochs_no_best = 0
            logging.info("====== Enter Stage 2: reset best-val statistics and early-stop history ======")

        cur_d_weight = 1.0 if is_stage1 else 0.1
        cur_gamma = 0.0 if is_stage1 else 0.6

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs} [{'S1' if is_stage1 else 'S2'}]")

        for batch in pbar:
            imgA = batch["img0"].to(device)
            imgB = batch["img1"].to(device)
            gt_ellA = batch["ellipses0"].to(device)
            gt_ellB = batch["ellipses1"].to(device)

            optimizer.zero_grad()
            gt_dataA, gt_dataB, gt_match_matrix = None, None, None

            if is_stage1:
                nA, pA = add_geometry_noise(gt_ellA)
                nB, pB = add_geometry_noise(gt_ellB)

                valid_A = (gt_ellA[..., 2] > 0.1).float()
                valid_B = (gt_ellB[..., 2] > 0.1).float()

                gt_dataA = {'centers': nA, 'params': pA, 'mask': ~(valid_A.bool())}
                gt_dataB = {'centers': nB, 'params': pB, 'mask': ~(valid_B.bool())}

                valid_pair = valid_A * valid_B
                gt_match_matrix = torch.eye(K, device=device).unsqueeze(0).repeat(imgA.shape[0], 1, 1)
                gt_match_matrix = gt_match_matrix * (valid_pair.unsqueeze(2) * valid_pair.unsqueeze(1))

            with torch.autocast(device_type="cuda", enabled=amp):
                outputs = model(imgA, imgB, gt_dataA=gt_dataA, gt_dataB=gt_dataB, train_match=True)

                vA = (~outputs['maskA']).float()
                vB = (~outputs['maskB']).float()

                if not is_stage1:
                    gt_match_matrix = generate_target_sim_with_bridge(
                        outputs['centersA'], outputs['centersB'], gt_ellA, gt_ellB,
                        maskA=outputs['maskA'], maskB=outputs['maskB'],
                        radius_thresh=5.0
                    )

                resA = compute_total_loss(
                    outputs["clsA"], outputs["hmA"], outputs["paramsA"], outputs["offA"],
                    sim_pred=outputs["sim"], gt_matches=gt_match_matrix,
                    validA=vA, validB=vB,
                    dustbin_weight=cur_d_weight, gamma=cur_gamma,
                    target_ellipses=gt_ellA
                )

                resB = compute_total_loss(
                    outputs["clsB"], outputs["hmB"], outputs["paramsB"], outputs["offB"],
                    sim_pred=None, gt_matches=None,
                    target_ellipses=gt_ellB
                )

                match_loss = resA[6]
                total_loss = 0.5 * ((resA[0] - 3 * match_loss) + resB[0]) + 3 * match_loss

                avg_cls = (resA[1] + resB[1]) / 2
                avg_hm = (resA[2] + resB[2]) / 2
                avg_par = (resA[3] + resB[3]) / 2
                avg_off = (resA[4] + resB[4]) / 2

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1

            if global_step % 5 == 0:
                pbar.set_postfix(OrderedDict([
                    ('Tot', f"{total_loss.item():.3f}"),
                    ('Mch', f"{match_loss.item():.3f}"),
                    ('Cls', f"{avg_cls.item():.3f}"),
                    ('Hm', f"{avg_hm.item():.3f}"),
                    ('Par', f"{avg_par.item():.3f}"),
                    ('Off', f"{avg_off.item():.3f}")
                ]))

                writer.add_scalar('Train/Total', total_loss.item(), global_step)
                writer.add_scalar('Train/Match', match_loss.item(), global_step)
                writer.add_scalar('Train/Cls', avg_cls.item(), global_step)
                writer.add_scalar('Train/Hm', avg_hm.item(), global_step)
                writer.add_scalar('Train/Par', avg_par.item(), global_step)
                writer.add_scalar('Train/Off', avg_off.item(), global_step)

        val_loss, val_mch = validate(model, val_loader, device, K, amp, is_stage1)
        scheduler.step(val_loss)

        current_lr_main = optimizer.param_groups[0]["lr"]
        current_lr_matcher = optimizer.param_groups[1]["lr"]

        writer.add_scalar('Val/Total', val_loss, epoch)
        writer.add_scalar('Val/Match', val_mch, epoch)
        writer.add_scalar('LR/Main', current_lr_main, epoch)
        writer.add_scalar('LR/Matcher', current_lr_matcher, epoch)

        val_loss_history.append(float(val_loss))

        improved_best = val_loss < (best_val_loss - early_stop_min_delta)

        if improved_best:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_best = 0
            save_name = "best_model_stage1.pth" if is_stage1 else "best_model_stage2.pth"
            torch.save(model.state_dict(), save_dir / save_name)
            logging.info(
                f"****** Best model saved: {save_name} at epoch {epoch}, "
                f"val_loss = {val_loss:.6f} ******"
            )
        else:
            if epoch > stage1_epochs:
                epochs_no_best += 1

        logging.info(
            f"Epoch {epoch}: "
            f"Val Loss={val_loss:.6f} (Match={val_mch:.6f}) | "
            f"LR_main={current_lr_main:.2e}, LR_matcher={current_lr_matcher:.2e} | "
            f"NoBest={epochs_no_best}"
        )

        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "epochs_no_best": epochs_no_best,
        }, save_dir / "last.pth")

        if epoch > stage1_epochs:
            if epochs_no_best >= early_stop_patience:
                logging.info(
                    f"Early stopping triggered at epoch {epoch}. "
                    f"Best epoch = {best_epoch}, best val loss = {best_val_loss:.6f}"
                )
                break

    writer.close()


if __name__ == "__main__":
    seed_everything(42)
    train(
        img_dir='./data/Noisy_New_datasets_robust_e/train/images/',
        ellipse_dir='./data/Noisy_New_datasets_robust_e/train/txt/',
        save_dir="./Weight",
        img_scale=0.25,
        batch_size=2,
        epochs=300,
        lr=1e-4,
        device="cuda",
        K=14,
        amp=True,
        stage1_epochs=30,
        resume=None,
        early_stop_patience=20,
        early_stop_min_delta=1e-4,
    )
