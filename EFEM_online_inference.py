import os
import time
import math
import itertools
import platform
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mvsdk
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation as R

from Model.Ellipse_Extraction_Matching import Ellipse_Extract_Match

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"


MODEL_PATH = str(Path(__file__).resolve().parent / "Weight" / "best_model.pth")


NET_W = 1024
NET_H = 768
K_DETECT = 14


MASK_THRESH = 0.95
HEAT_THRESH = 0.65
NMS_KERNEL = 11
MATCH_THRESH = 0.60


INIT_MIN_POINTS = 14
TRACK_MIN_POINTS = 4
MAX_REPROJ_ERR = 5.0
UPDATE_TEMPLATE = True
SHOW_SCALE = 0.25
EXPOSURE_US = 9 * 1000


K_RAW = np.array([
    [5904.17780382752, 0, 1996.43913818912],
    [0, 5912.40995955098, 1418.56555644547],
    [0, 0, 1]
], dtype=np.float64)

DIST_RAW = np.array([-0.130659247400996, 0.269736946190617, 0, 0], dtype=np.float64)


OBJ_3D = np.array([
    [-89.998, -60.057, -52.302],
    [-90.007, -20.021, -52.384],
    [-89.956, 19.496, -87.402],
    [-89.969, 60.058, -87.366],
    [90.031, -59.966, -52.358],
    [89.914, -19.972, -52.396],
    [89.955, 20.198, -87.342],
    [90.205, 60.189, -87.372],
    [-30.010, 0.075, -84.360],
    [-30.101, 60.024, -69.338],
    [0.004, -35.094, -84.297],
    [0.016, 34.999, -84.362],
    [30.019, -60.000, -69.372],
    [30.040, -0.063, -84.378],
], dtype=np.float64)


@dataclass
class EFEMFrame:
    image: np.ndarray
    centers_raw: np.ndarray
    params_raw: np.ndarray
    mask: torch.Tensor
    vis_feat: torch.Tensor
    geo_feat: torch.Tensor


@dataclass
class TrackerState:
    ref_frame: EFEMFrame
    ref_slot_to_3d: Dict[int, int]
    rvec: np.ndarray
    tvec: np.ndarray
    frame_id: int
    reproj_err: Optional[float] = None


def load_model(model_path: str, device: torch.device, k: int = 14) -> Ellipse_Extract_Match:
    print(f"[Model] Loading EFEM weights: {model_path}")
    model = Ellipse_Extract_Match(
        in_channels=3,
        base_ch=32,
        K=k,
        roi_size=20,
        hidden_dim=128,
        nhead=4,
        num_layers=4,
        extra_dim=5,
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    print("[Model] EFEM weights loaded.")
    return model


def ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    return img


def preprocess_image(img_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    img_bgr = ensure_bgr(img_bgr)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    return tensor.to(device, non_blocking=True)


def detect_and_extract(
    model: Ellipse_Extract_Match,
    img_tensor: torch.Tensor,
    mask_thresh: float = 0.95,
    heat_thresh: float = 0.65,
    nms_kernel: int = 11,
    max_dets: int = 14,
):
    device = img_tensor.device
    with torch.no_grad():
        cls_pred, hm, params_map, off, feat = model.forward_backbone(img_tensor)
        heatmap = torch.sigmoid(hm)
        mask_prob = torch.sigmoid(cls_pred)

        if mask_thresh > 0:
            heatmap = heatmap * (mask_prob > mask_thresh).float()

        pad = nms_kernel // 2
        hmax = F.max_pool2d(heatmap, nms_kernel, stride=1, padding=pad)
        keep = (hmax == heatmap) & (heatmap > heat_thresh)

        b, _, h, w = heatmap.shape
        peak_map = heatmap * keep.float()
        scores, flat_inds = torch.topk(peak_map.view(b, -1), max_dets)

        ys = (flat_inds // w).float()
        xs = (flat_inds % w).float()

        batch_idx = torch.arange(b, device=device).view(b, 1).expand(-1, max_dets)
        off_x = off[batch_idx, 0, ys.long(), xs.long()]
        off_y = off[batch_idx, 1, ys.long(), xs.long()]

        centers = torch.stack([xs + off_x, ys + off_y], dim=-1)
        mask_out = scores <= heat_thresh

        params_vec = model.sample_values(params_map, centers)
        raw_sin, raw_cos = params_vec[..., 2], params_vec[..., 3]
        norm = torch.sqrt(raw_sin ** 2 + raw_cos ** 2 + 1e-6)
        params_vec[..., 2] = raw_sin / norm
        params_vec[..., 3] = raw_cos / norm

    return centers, params_vec, mask_out, feat, hm, params_map


def rescale_params(
    centers: torch.Tensor,
    params: torch.Tensor,
    scale_x: float,
    scale_y: float,
) -> Tuple[np.ndarray, np.ndarray]:
    centers_raw = centers.detach().cpu().numpy().copy()
    params_raw = params.detach().cpu().numpy().copy()
    centers_raw[..., 0] *= scale_x
    centers_raw[..., 1] *= scale_y
    params_raw[..., 0] *= scale_x
    params_raw[..., 1] *= scale_y
    return centers_raw, params_raw


def encode_frame(
    model: Ellipse_Extract_Match,
    img_bgr_undist: np.ndarray,
    device: torch.device,
) -> EFEMFrame:
    h_raw, w_raw = img_bgr_undist.shape[:2]
    scale_x = w_raw / NET_W
    scale_y = h_raw / NET_H

    img_net = cv2.resize(img_bgr_undist, (NET_W, NET_H), interpolation=cv2.INTER_AREA)
    tensor = preprocess_image(img_net, device)

    with torch.no_grad():
        centers, params, mask, feat, hm, params_map = detect_and_extract(
            model,
            tensor,
            mask_thresh=MASK_THRESH,
            heat_thresh=HEAT_THRESH,
            nms_kernel=NMS_KERNEL,
            max_dets=K_DETECT,
        )
        combined = torch.cat([feat, hm, params_map], dim=1)
        vis_feat = model.get_dynamic_rois(combined, centers, params)
        geo_feat = model.normalize_geometry(centers, params, (NET_H, NET_W))

    centers_raw, params_raw = rescale_params(centers, params, scale_x, scale_y)
    return EFEMFrame(
        image=img_bgr_undist,
        centers_raw=centers_raw,
        params_raw=params_raw,
        mask=mask,
        vis_feat=vis_feat,
        geo_feat=geo_feat,
    )


def log_sinkhorn_iterations(Z: torch.Tensor, log_mu: torch.Tensor, log_nu: torch.Tensor, iters: int = 20) -> torch.Tensor:
    u = torch.zeros_like(log_mu)
    v = torch.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - torch.logsumexp(Z + v.unsqueeze(1), dim=2)
        v = log_nu - torch.logsumexp(Z + u.unsqueeze(2), dim=1)
    return Z + u.unsqueeze(2) + v.unsqueeze(1)


def process_matches(
    sim_matrix: torch.Tensor,
    mask_a: Optional[torch.Tensor],
    mask_b: Optional[torch.Tensor],
    match_thresh: float = 0.6,
    sinkhorn_iters: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    if sim_matrix.numel() == 0:
        return np.array([]), np.array([]), np.array([])

    b, hs, ws = sim_matrix.shape
    device = sim_matrix.device

    ka = mask_a.shape[1] if mask_a is not None else hs
    kb = mask_b.shape[1] if mask_b is not None else ws

    if mask_a is None:
        mask_a = torch.zeros(b, ka, dtype=torch.bool, device=device)
    if mask_b is None:
        mask_b = torch.zeros(b, kb, dtype=torch.bool, device=device)

    has_dustbin = (hs == ka + 1 and ws == kb + 1)

    if has_dustbin:
        sim_proc = sim_matrix.clone()
        sim_real = sim_proc[:, :ka, :kb]
        sim_real = sim_real.masked_fill(mask_a.unsqueeze(2), -1e4)
        sim_real = sim_real.masked_fill(mask_b.unsqueeze(1), -1e4)
        sim_proc[:, :ka, :kb] = sim_real

        log_mu = torch.zeros(b, ka + 1, device=device)
        log_nu = torch.zeros(b, kb + 1, device=device)
        valid_count_a = (~mask_a).sum(dim=1).float()
        valid_count_b = (~mask_b).sum(dim=1).float()
        log_mu[:, :ka][mask_a] = -1e4
        log_nu[:, :kb][mask_b] = -1e4
        log_mu[:, ka] = torch.log(valid_count_b + 1e-6)
        log_nu[:, kb] = torch.log(valid_count_a + 1e-6)

        log_p = log_sinkhorn_iterations(sim_proc, log_mu, log_nu, iters=sinkhorn_iters)
        p = torch.exp(log_p[:, :ka, :kb])
    else:
        sim_proc = sim_matrix.clone()
        sim_proc = sim_proc.masked_fill(mask_a.unsqueeze(2), -1e4)
        sim_proc = sim_proc.masked_fill(mask_b.unsqueeze(1), -1e4)
        log_mu = torch.zeros(b, ka, device=device)
        log_nu = torch.zeros(b, kb, device=device)
        log_mu[mask_a] = -1e4
        log_nu[mask_b] = -1e4
        log_p = log_sinkhorn_iterations(sim_proc, log_mu, log_nu, iters=sinkhorn_iters)
        p = torch.exp(log_p)

    max_val_a, _ = p.max(dim=2)
    max_val_b, _ = p.max(dim=1)
    mnn_mask = (p == max_val_a.unsqueeze(2)) & (p == max_val_b.unsqueeze(1))
    valid_grid = (~mask_a).unsqueeze(2) & (~mask_b).unsqueeze(1)
    match_bool = (p > match_thresh) & valid_grid & mnn_mask

    rows, cols = torch.nonzero(match_bool[0], as_tuple=True)
    scores = p[0, rows, cols]
    return rows.cpu().numpy(), cols.cpu().numpy(), scores.detach().cpu().numpy()


def xform(P: np.ndarray, r_mat: np.ndarray, t: np.ndarray) -> np.ndarray:
    return r_mat.dot(P) + t[:, np.newaxis]


def estimate_t(r_mat: np.ndarray, G: np.ndarray, Fm: np.ndarray, P: np.ndarray, n: int) -> np.ndarray:
    s = np.zeros(3)
    for i in range(n):
        s += Fm[i].dot(r_mat).dot(P[:, i])
    return G.dot(s)


def abskernel(P: np.ndarray, Q: np.ndarray, Fm: np.ndarray, G: np.ndarray):
    n = P.shape[1]
    for i in range(n):
        Q[:, i] = Fm[i].dot(Q[:, i])

    pbar = np.sum(P, axis=1) / n
    qbar = np.sum(Q, axis=1) / n
    Pc = P - pbar[:, np.newaxis]
    Qc = Q - qbar[:, np.newaxis]

    M = np.zeros((3, 3))
    for i in range(n):
        M += np.outer(Pc[:, i], Qc[:, i])

    U, _, Vt = np.linalg.svd(M)
    r_mat = Vt.T.dot(U.T)
    if np.linalg.det(r_mat) < 0:
        r_mat[:, 2] = -r_mat[:, 2]

    t = estimate_t(r_mat, G, Fm, P, n)
    if t[2] < 0:
        r_mat[:, 2] = -r_mat[:, 2]
        t = estimate_t(r_mat, G, Fm, P, n)

    Qout = xform(P, r_mat, t)
    err2 = 0.0
    for i in range(n):
        vec = (np.eye(3) - Fm[i]).dot(Qout[:, i])
        err2 += np.dot(vec, vec)
    return r_mat, t, Qout, err2


def objpose(P: np.ndarray, Q: np.ndarray, init_r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    tol = 1e-10
    eps = 1e-12
    n = P.shape[1]
    pbar = np.sum(P, axis=1) / n
    P_centered = P - pbar[:, np.newaxis]

    Fm = np.zeros((n, 3, 3))
    for i in range(n):
        V = Q[:, i] / Q[2, i]
        Fm[i] = np.outer(V, V) / np.dot(V, V)

    t_factor = np.linalg.inv(np.eye(3) - np.sum(Fm, axis=0) / n) / n
    ri = init_r

    s = np.zeros(3)
    for i in range(n):
        s += (Fm[i] - np.eye(3)).dot(ri).dot(P_centered[:, i])
    ti = t_factor.dot(s)
    Qi = xform(P_centered, ri, ti)

    old_err = 0.0
    for i in range(n):
        vec = (np.eye(3) - Fm[i]).dot(Qi[:, i])
        old_err += np.dot(vec, vec)

    ri, ti, Qi, new_err = abskernel(P_centered, Qi, Fm, t_factor)
    it = 1
    while old_err > 0 and abs((old_err - new_err) / old_err) > tol and new_err > eps and it <= 80:
        old_err = new_err
        ri, ti, Qi, new_err = abskernel(P_centered, Qi, Fm, t_factor)
        it += 1

    return ri, ti - ri.dot(pbar)


def solve_pose_by_ids(
    pts_2d: List[np.ndarray],
    ids_3d: List[int],
    obj_3d: np.ndarray,
    K: np.ndarray,
    rvec_guess: Optional[np.ndarray] = None,
    tvec_guess: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
    if len(pts_2d) < TRACK_MIN_POINTS:
        return None, None, None, None

    pts_2d_np = np.array(pts_2d, dtype=np.float64)
    pts_3d_np = np.array([obj_3d[i] for i in ids_3d], dtype=np.float64)

    if rvec_guess is not None and tvec_guess is not None and len(pts_2d_np) >= 6:
        ok, rvec, tvec = cv2.solvePnP(
            pts_3d_np,
            pts_2d_np,
            K,
            distCoeffs=None,
            rvec=rvec_guess.copy(),
            tvec=tvec_guess.copy(),
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
    else:
        ok, rvec, tvec = cv2.solvePnP(
            pts_3d_np,
            pts_2d_np,
            K,
            distCoeffs=None,
            flags=cv2.SOLVEPNP_EPNP,
        )

    if not ok:
        return None, None, None, None

    init_R = cv2.Rodrigues(rvec)[0]
    center_homo = np.vstack((pts_2d_np.T, np.ones((1, len(pts_2d_np)), dtype=np.float64)))
    Q_mat = np.linalg.inv(K).dot(center_homo)
    Ri, t_opt = objpose(pts_3d_np.T, Q_mat, init_R)
    rvec_opt, _ = cv2.Rodrigues(Ri)

    proj, _ = cv2.projectPoints(pts_3d_np, rvec_opt, t_opt, K, distCoeffs=None)
    proj = proj.reshape(-1, 2)
    reproj_err = float(np.mean(np.linalg.norm(pts_2d_np - proj, axis=1)))
    return rvec_opt, t_opt, Ri, reproj_err


def solve_blind_match_indices(
    points_2d: np.ndarray,
    points_3d: np.ndarray,
    K: np.ndarray,
    dist_coeffs=None,
    max_assign_dist: float = 50.0,
):

    pts_2d = np.array(points_2d, dtype=np.float64)
    pts_3d = np.array(points_3d, dtype=np.float64)
    num_points = len(pts_2d)

    if num_points < 6:
        return [], None, None

    anchor_groups = [[0, 1, 2], [3, 4, 5]]
    best_inliers = -1
    best_rvec = None
    best_tvec = None
    found = False

    for anchors in anchor_groups:
        subset_3d = pts_3d[anchors]
        for perm_2d_indices in itertools.permutations(range(num_points), 3):
            subset_2d = pts_2d[list(perm_2d_indices)]
            success, rs, ts = cv2.solveP3P(subset_3d, subset_2d, K, dist_coeffs, flags=cv2.SOLVEPNP_AP3P)
            if not success:
                continue

            for rvec, tvec in zip(rs, ts):
                proj, _ = cv2.projectPoints(pts_3d, rvec, tvec, K, dist_coeffs)
                proj = proj.reshape(-1, 2)
                dists = [np.min(np.linalg.norm(pts_2d - p, axis=1)) for p in proj]
                inliers = int(np.sum(np.array(dists) < 5.0))

                if inliers > best_inliers:
                    best_inliers = inliers
                    best_rvec = rvec
                    best_tvec = tvec
                    if inliers >= 12:
                        found = True
                        break
            if found:
                break
        if found:
            break

    if best_rvec is None:
        return [], None, None

    proj_pts, _ = cv2.projectPoints(pts_3d, best_rvec, best_tvec, K, dist_coeffs)
    proj_pts = proj_pts.reshape(-1, 2)
    cost = np.linalg.norm(proj_pts[:, np.newaxis, :] - pts_2d[np.newaxis, :, :], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)

    pairs = []
    for obj_id, local_2d_idx in zip(row_ind, col_ind):
        if cost[obj_id, local_2d_idx] < max_assign_dist:
            pairs.append((int(local_2d_idx), int(obj_id)))

    return pairs, best_rvec, best_tvec


def initialize_from_frame(
    frame: EFEMFrame,
    obj_3d: np.ndarray,
    K: np.ndarray,
) -> Optional[TrackerState]:
    valid_slots = np.where(~frame.mask[0].detach().cpu().numpy())[0]
    if len(valid_slots) < INIT_MIN_POINTS:
        print(f"[Init] valid detections = {len(valid_slots)}, waiting for >= {INIT_MIN_POINTS}.")
        return None

    image_points = frame.centers_raw[0, valid_slots]
    pairs, rvec0, tvec0 = solve_blind_match_indices(image_points, obj_3d, K, dist_coeffs=None)
    if len(pairs) < INIT_MIN_POINTS:
        print(f"[Init] blind pairs = {len(pairs)}, waiting for >= {INIT_MIN_POINTS}.")
        return None

    slot_to_3d = {int(valid_slots[local_idx]): obj_id for local_idx, obj_id in pairs}
    pts_2d = [frame.centers_raw[0, slot] for slot in slot_to_3d.keys()]
    ids_3d = list(slot_to_3d.values())

    rvec, tvec, _, err = solve_pose_by_ids(pts_2d, ids_3d, obj_3d, K, rvec0, tvec0)
    if rvec is None or err is None or err > MAX_REPROJ_ERR:
        print(f"[Init] pose failed or reprojection error too large: {err}")
        return None

    print(f"[Init] success: {len(slot_to_3d)}/14 points, reprojection error = {err:.3f} px")
    return TrackerState(
        ref_frame=frame,
        ref_slot_to_3d=slot_to_3d,
        rvec=rvec,
        tvec=tvec,
        frame_id=0,
        reproj_err=err,
    )


def track_from_previous(
    model: Ellipse_Extract_Match,
    state: TrackerState,
    curr_frame: EFEMFrame,
    obj_3d: np.ndarray,
    K: np.ndarray,
) -> Tuple[Optional[TrackerState], Dict]:
    t0 = time.perf_counter()
    with torch.no_grad():
        sim = model.matcher(
            state.ref_frame.vis_feat,
            state.ref_frame.geo_feat,
            curr_frame.vis_feat,
            curr_frame.geo_feat,
            state.ref_frame.mask,
            curr_frame.mask,
        )
    rows, cols, scores = process_matches(sim, state.ref_frame.mask, curr_frame.mask, match_thresh=MATCH_THRESH)
    t1 = time.perf_counter()

    curr_slot_to_3d: Dict[int, int] = {}
    used_3d = set()
    for r, c, s in zip(rows, cols, scores):
        r = int(r)
        c = int(c)
        if r not in state.ref_slot_to_3d:
            continue
        obj_id = int(state.ref_slot_to_3d[r])
        if obj_id in used_3d:
            continue
        curr_slot_to_3d[c] = obj_id
        used_3d.add(obj_id)

    info = {
        "match_ms": (t1 - t0) * 1000.0,
        "raw_match_count": len(rows),
        "valid_match_count": len(curr_slot_to_3d),
        "rows": rows,
        "cols": cols,
        "scores": scores,
        "curr_slot_to_3d": curr_slot_to_3d,
    }

    if len(curr_slot_to_3d) < TRACK_MIN_POINTS:
        info["status"] = "lost_not_enough_matches"
        return None, info

    pts_2d = [curr_frame.centers_raw[0, slot] for slot in curr_slot_to_3d.keys()]
    ids_3d = list(curr_slot_to_3d.values())
    rvec, tvec, Ri, err = solve_pose_by_ids(pts_2d, ids_3d, obj_3d, K, state.rvec, state.tvec)

    if rvec is None or err is None:
        info["status"] = "lost_pnp_failed"
        return None, info

    if err > MAX_REPROJ_ERR:
        info["status"] = "lost_large_reprojection_error"
        info["reproj_err"] = err
        return None, info

    if UPDATE_TEMPLATE:
        next_ref_frame = curr_frame
        next_ref_slot_to_3d = curr_slot_to_3d
    else:
        next_ref_frame = state.ref_frame
        next_ref_slot_to_3d = state.ref_slot_to_3d

    new_state = TrackerState(
        ref_frame=next_ref_frame,
        ref_slot_to_3d=next_ref_slot_to_3d,
        rvec=rvec,
        tvec=tvec,
        frame_id=state.frame_id + 1,
        reproj_err=err,
    )

    info["status"] = "tracked"
    info["rvec"] = rvec
    info["tvec"] = tvec
    info["Ri"] = Ri
    info["reproj_err"] = err
    return new_state, info


class MVSDKCamera:
    def __init__(self, exposure_us: int = EXPOSURE_US):
        self.exposure_us = exposure_us
        self.h_camera = None
        self.cap = None
        self.mono_camera = False
        self.p_frame_buffer = None

    def open(self):
        dev_list = mvsdk.CameraEnumerateDevice()
        n_dev = len(dev_list)
        if n_dev < 1:
            raise RuntimeError("No camera was found!")

        cam_idx = 0 if n_dev == 1 else int(input("Select camera: "))
        dev_info = dev_list[cam_idx]

        self.h_camera = mvsdk.CameraInit(dev_info, -1, -1)
        self.cap = mvsdk.CameraGetCapability(self.h_camera)
        self.mono_camera = self.cap.sIspCapacity.bMonoSensor != 0

        out_fmt = mvsdk.CAMERA_MEDIA_TYPE_MONO8 if self.mono_camera else mvsdk.CAMERA_MEDIA_TYPE_BGR8
        mvsdk.CameraSetIspOutFormat(self.h_camera, out_fmt)
        mvsdk.CameraSetTriggerMode(self.h_camera, 0)
        mvsdk.CameraSetAeState(self.h_camera, 0)
        mvsdk.CameraSetExposureTime(self.h_camera, self.exposure_us)
        mvsdk.CameraPlay(self.h_camera)

        channels = 1 if self.mono_camera else 3
        frame_buffer_size = self.cap.sResolutionRange.iWidthMax * self.cap.sResolutionRange.iHeightMax * channels
        self.p_frame_buffer = mvsdk.CameraAlignMalloc(frame_buffer_size, 16)
        print("[Camera] opened.")
        return self

    def read(self, timeout_ms: int = 200) -> np.ndarray:
        p_raw_data, frame_head = mvsdk.CameraGetImageBuffer(self.h_camera, timeout_ms)
        mvsdk.CameraImageProcess(self.h_camera, p_raw_data, self.p_frame_buffer, frame_head)
        mvsdk.CameraReleaseImageBuffer(self.h_camera, p_raw_data)

        if platform.system() == "Windows":
            mvsdk.CameraFlipFrameBuffer(self.p_frame_buffer, frame_head, 1)

        frame_data = (mvsdk.c_ubyte * frame_head.uBytes).from_address(self.p_frame_buffer)
        frame = np.frombuffer(frame_data, dtype=np.uint8)
        channels = 1 if self.mono_camera else 3
        frame = frame.reshape((frame_head.iHeight, frame_head.iWidth, channels))
        return frame.copy()

    def close(self):
        if self.h_camera is not None:
            try:
                mvsdk.CameraUnInit(self.h_camera)
            except Exception:
                pass
            self.h_camera = None
        if self.p_frame_buffer is not None:
            try:
                mvsdk.CameraAlignFree(self.p_frame_buffer)
            except Exception:
                pass
            self.p_frame_buffer = None
        print("[Camera] closed.")


def try_load_offline_rotations():
    try:
        R_c2b = np.load("R_cam2base.npy")
        R_t2e = np.load("R_target2sphere.npy")
        print("[Calib] loaded R_cam2base.npy and R_target2sphere.npy")
        return R_c2b, R_t2e
    except Exception as e:
        print(f"[Calib] optional rotation matrices not loaded: {e}")
        return None, None


def draw_ellipses_and_matches(
    frame: EFEMFrame,
    slot_to_3d: Optional[Dict[int, int]],
    rvec: Optional[np.ndarray],
    tvec: Optional[np.ndarray],
    K: np.ndarray,
    status_text: str,
    title_text: str = "Current Frame",
    reproj_err: Optional[float] = None,
) -> np.ndarray:
    vis = ensure_bgr(frame.image).copy()
    valid_slots = np.where(~frame.mask[0].detach().cpu().numpy())[0]
    matched_slots = set(slot_to_3d.keys()) if slot_to_3d is not None else set()

    for slot in valid_slots:
        cx, cy = frame.centers_raw[0, slot]
        a, b, s, c = frame.params_raw[0, slot]
        angle = math.degrees(math.atan2(float(s), float(c)))

        color = (0, 255, 0) if int(slot) in matched_slots else (0, 200, 255)
        cv2.ellipse(
            vis,
            (int(round(cx)), int(round(cy))),
            (max(1, int(round(a))), max(1, int(round(b)))),
            angle,
            0,
            360,
            color,
            2,
            cv2.LINE_AA,
        )
        cv2.circle(vis, (int(round(cx)), int(round(cy))), 4, color, -1, cv2.LINE_AA)

        if int(slot) in matched_slots:
            obj_id = int(slot_to_3d[int(slot)])
            cv2.putText(
                vis,
                str(obj_id),
                (int(round(cx)) + 6, int(round(cy)) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 0, 0),
                2,
                cv2.LINE_AA,
            )

    if rvec is not None and tvec is not None:
        cv2.drawFrameAxes(vis, K, np.zeros(5), rvec, tvec, 80.0, 4)

    cv2.putText(vis, title_text, (30, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, status_text, (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 255), 2, cv2.LINE_AA)

    pose_lines = format_pose_overlay(rvec, reproj_err)
    if pose_lines:
        x_right = vis.shape[1] - 30
        y0 = 40
        for i, line in enumerate(pose_lines):
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
            x = max(10, x_right - tw)
            y = y0 + i * 34
            cv2.putText(vis, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2, cv2.LINE_AA)
    return vis


def draw_match_pair(
    ref_frame: EFEMFrame,
    curr_frame: EFEMFrame,
    ref_slot_to_3d: Dict[int, int],
    curr_slot_to_3d: Dict[int, int],
    rvec_curr: Optional[np.ndarray],
    tvec_curr: Optional[np.ndarray],
    K: np.ndarray,
    status_text: str,
    reproj_err: Optional[float] = None,
) -> np.ndarray:
    left = draw_ellipses_and_matches(
        ref_frame,
        ref_slot_to_3d,
        None,
        None,
        K,
        status_text="Reference / Template",
        title_text="Reference Frame",
    )
    right = draw_ellipses_and_matches(
        curr_frame,
        curr_slot_to_3d,
        rvec_curr,
        tvec_curr,
        K,
        status_text=status_text,
        title_text="Current Frame",
        reproj_err=reproj_err,
    )

    h1, w1 = left.shape[:2]
    h2, w2 = right.shape[:2]
    canvas_h = max(h1, h2)
    mid_margin = 140
    canvas_w = w1 + mid_margin + w2
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255
    canvas[:h1, :w1] = left
    canvas[:h2, w1 + mid_margin:w1 + mid_margin + w2] = right

    obj_to_ref_slot = {obj_id: slot for slot, obj_id in ref_slot_to_3d.items()}
    right_offset = w1 + mid_margin

    for curr_slot, obj_id in curr_slot_to_3d.items():
        if obj_id not in obj_to_ref_slot:
            continue
        ref_slot = obj_to_ref_slot[obj_id]

        x1, y1 = ref_frame.centers_raw[0, ref_slot]
        x2, y2 = curr_frame.centers_raw[0, curr_slot]
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)) + right_offset, int(round(y2)))

        cv2.line(canvas, p1, p2, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(canvas, p1, 5, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 5, (0, 255, 0), -1, cv2.LINE_AA)

        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2
        cv2.putText(
            canvas,
            str(obj_id),
            (mid_x + 5, mid_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 128, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.putText(canvas, f"Matched pairs: {len(curr_slot_to_3d)}", (w1 + 20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    return canvas


def format_pose_overlay(rvec: Optional[np.ndarray], reproj_err: Optional[float]) -> List[str]:
    lines: List[str] = []
    if rvec is None:
        return lines
    try:
        Ri = cv2.Rodrigues(rvec)[0]
        euler_cam = R.from_matrix(Ri).as_euler("zxy", degrees=True)
        lines.append(f"Pose zxy: [{euler_cam[0]:.2f}, {euler_cam[1]:.2f}, {euler_cam[2]:.2f}] deg")
    except Exception:
        return lines

    if reproj_err is not None:
        lines.append(f"Reproj err: {reproj_err:.3f} px")
    return lines


def print_pose(info: Dict, R_c2b: Optional[np.ndarray], R_t2e: Optional[np.ndarray]):
    Ri = info.get("Ri", None)
    if Ri is None:
        return

    euler_cam = R.from_matrix(Ri).as_euler("zxy", degrees=True)
    reproj = info.get("reproj_err", float("nan"))
    n_match = info.get("valid_match_count", 0)
    match_ms = info.get("match_ms", float("nan"))

    msg = f"[Track] N={n_match:02d} | reproj={reproj:.3f}px | match={match_ms:.1f}ms | cam_zxy={euler_cam}"

    if R_c2b is not None and R_t2e is not None:

        R_sphere2base = R_t2e @ Ri.T @ R_c2b.T
        tracker_euler = R.from_matrix(R_sphere2base).as_euler("xyz", degrees=True)
        msg += f" | tracker_xyz={tracker_euler}"

    print(msg)


def main():
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[System] device = {device}")

    model = load_model(MODEL_PATH, device, k=K_DETECT)
    R_c2b, R_t2e = try_load_offline_rotations()

    cam = MVSDKCamera(EXPOSURE_US)
    state: Optional[TrackerState] = None
    new_camera_matrix = None
    last_time = time.perf_counter()

    try:
        cam.open()
        while (cv2.waitKey(1) & 0xFF) != ord("q"):
            try:
                frame_raw = cam.read(timeout_ms=200)
                frame_bgr = ensure_bgr(frame_raw)

                h, w = frame_bgr.shape[:2]
                if new_camera_matrix is None:
                    new_camera_matrix, _ = cv2.getOptimalNewCameraMatrix(K_RAW, DIST_RAW, (w, h), 1, (w, h))
                    print("[Camera] new_camera_matrix =")
                    print(new_camera_matrix)

                img_undist = cv2.undistort(frame_bgr, K_RAW, DIST_RAW, None, new_camera_matrix)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_extract0 = time.perf_counter()
                curr_frame = encode_frame(model, img_undist, device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                extract_ms = (time.perf_counter() - t_extract0) * 1000.0

                show_init = None
                show_pair = None
                reproj_err_draw = None

                if state is None:
                    state = initialize_from_frame(curr_frame, OBJ_3D, new_camera_matrix)
                    status = f"INIT | extract={extract_ms:.1f}ms"
                    slot_to_draw = state.ref_slot_to_3d if state is not None else None
                    rvec_draw = state.rvec if state is not None else None
                    tvec_draw = state.tvec if state is not None else None
                    reproj_err_draw = state.reproj_err if state is not None else None
                else:
                    prev_state_for_vis = state
                    new_state, info = track_from_previous(model, state, curr_frame, OBJ_3D, new_camera_matrix)
                    info["extract_ms"] = extract_ms

                    if new_state is None:
                        print(f"[Track] lost: {info.get('status')}, try re-initialize on current frame.")
                        state = initialize_from_frame(curr_frame, OBJ_3D, new_camera_matrix)
                        status = f"LOST/REINIT | extract={extract_ms:.1f}ms"
                        slot_to_draw = state.ref_slot_to_3d if state is not None else None
                        rvec_draw = state.rvec if state is not None else None
                        tvec_draw = state.tvec if state is not None else None
                        reproj_err_draw = state.reproj_err if state is not None else None
                    else:
                        state = new_state
                        print_pose(info, R_c2b, R_t2e)
                        status = (
                            f"TRACK | N={info['valid_match_count']} | "
                            f"err={info['reproj_err']:.2f}px | "
                            f"ext={extract_ms:.1f}ms | mat={info['match_ms']:.1f}ms"
                        )
                        slot_to_draw = info["curr_slot_to_3d"]
                        rvec_draw = info["rvec"]
                        tvec_draw = info["tvec"]
                        reproj_err_draw = info.get("reproj_err")
                        show_pair = draw_match_pair(
                            prev_state_for_vis.ref_frame,
                            curr_frame,
                            prev_state_for_vis.ref_slot_to_3d,
                            info["curr_slot_to_3d"],
                            rvec_draw,
                            tvec_draw,
                            new_camera_matrix,
                            status_text=status,
                            reproj_err=info.get("reproj_err"),
                        )

                now = time.perf_counter()
                fps = 1.0 / max(now - last_time, 1e-6)
                last_time = now
                status += f" | FPS={fps:.1f}"

                show_init = draw_ellipses_and_matches(
                    curr_frame,
                    slot_to_draw,
                    rvec_draw,
                    tvec_draw,
                    new_camera_matrix,
                    status,
                    title_text="3D-ID Numbered View",
                    reproj_err=reproj_err_draw,
                )
                show_init = cv2.resize(show_init, None, fx=SHOW_SCALE, fy=SHOW_SCALE)
                cv2.imshow("EFEM Numbered View", show_init)

                if show_pair is not None:
                    show_pair = draw_match_pair(
                        prev_state_for_vis.ref_frame,
                        curr_frame,
                        prev_state_for_vis.ref_slot_to_3d,
                        slot_to_draw,
                        rvec_draw,
                        tvec_draw,
                        new_camera_matrix,
                        status_text=status,
                        reproj_err=reproj_err_draw,
                    )
                    show_pair = cv2.resize(show_pair, None, fx=SHOW_SCALE, fy=SHOW_SCALE)
                    cv2.imshow("EFEM Matching Pair", show_pair)
                else:
                    try:
                        cv2.destroyWindow("EFEM Matching Pair")
                    except Exception:
                        pass

            except mvsdk.CameraException as e:
                print(f"[Camera] error({e.error_code}): {e.message}")
            except Exception as e:
                print(f"[Error] processing frame: {e}")
                traceback.print_exc()
                state = None

    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
