import argparse
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R
from Model.Ellipse_Extraction_Matching import Ellipse_Extract_Match


ROOT = Path(__file__).resolve().parent


def load_model(model_path, device, K=14):
    model = Ellipse_Extract_Match(
        in_channels=3, base_ch=32, K=K, roi_size=20,
        hidden_dim=128, nhead=4, num_layers=4, extra_dim=5
    )
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    state_dict = {key.removeprefix('module.'): value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    print(f"Loaded model: {model_path}")
    return model


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def write_image(path, image):
    success, encoded = cv2.imencode(Path(path).suffix, image)
    if not success:
        raise ValueError(f"Cannot encode image: {path}")
    encoded.tofile(str(path))


def image_files(directory):
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    return sorted(path for path in Path(directory).iterdir() if path.suffix.lower() in extensions)


def preprocess_image(image, device):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)


def process_matches(sim_matrix, maskA, maskB, match_thresh=0.3):
    probability = (F.softmax(sim_matrix, dim=2) * F.softmax(sim_matrix, dim=1))[0]
    row_best = probability.argmax(dim=1)
    col_best = probability.argmax(dim=0)
    countA, countB = maskA.shape[1], maskB.shape[1]
    rows = torch.arange(countA, device=probability.device)
    cols = row_best[:countA]
    valid = cols < countB
    valid &= col_best[cols] == rows
    valid &= ~maskA[0].bool()
    # Keep dustbin probabilities in normalization and mutual-nearest checks.
    safe_cols = cols.clamp(max=countB - 1)
    valid &= ~maskB[0, safe_cols].bool()
    scores = probability[rows, cols]
    valid &= scores > match_thresh
    return tuple(value[valid].detach().cpu().numpy() for value in (rows, cols, scores))


def rescale_params(centers, params, scale_x, scale_y):
    centers_orig = centers.detach().cpu().numpy().copy()
    params_orig = params.detach().cpu().numpy().copy()
    centers_orig[..., 0] *= scale_x
    centers_orig[..., 1] *= scale_y
    # Transform the ellipse under nonuniform image resizing.
    theta = 0.5 * np.arctan2(params_orig[..., 2], params_orig[..., 3])
    cosine, sine = np.cos(theta), np.sin(theta)
    a2, b2 = params_orig[..., 0] ** 2, params_orig[..., 1] ** 2
    xx = (a2 * cosine ** 2 + b2 * sine ** 2) * scale_x ** 2
    yy = (a2 * sine ** 2 + b2 * cosine ** 2) * scale_y ** 2
    xy = (a2 - b2) * sine * cosine * scale_x * scale_y
    shape = np.stack([np.stack([xx, xy], axis=-1), np.stack([xy, yy], axis=-1)], axis=-2)
    values, vectors = np.linalg.eigh(shape)
    params_orig[..., :2] = np.sqrt(np.maximum(values, 0))
    theta_orig = np.arctan2(vectors[..., 1, 0], vectors[..., 0, 0])
    params_orig[..., 2] = np.sin(2 * theta_orig)
    params_orig[..., 3] = np.cos(2 * theta_orig)
    return centers_orig, params_orig


def detect_and_extract(model, img_tensor, mask_thresh=0.98, heat_thresh=0.7, nms_kernel=11, max_dets=14):

    device = img_tensor.device

    cls_pred, heatmap_pred, obb_pred, offset_pred, feat = model.forward_backbone(img_tensor)

    heatmap = torch.sigmoid(heatmap_pred[0, 0])
    mask = torch.sigmoid(cls_pred[0, 0])

    heatmap = heatmap * (mask > mask_thresh)

    pooled = F.max_pool2d(heatmap.unsqueeze(0).unsqueeze(0),
                          kernel_size=nms_kernel,
                          stride=1, padding=nms_kernel // 2)
    nms_map = (heatmap == pooled[0, 0]) & (heatmap > heat_thresh)

    ys, xs = torch.nonzero(nms_map, as_tuple=True)
    scores = heatmap[ys, xs]

    centers = torch.zeros((1, max_dets, 2), device=device)
    params = torch.zeros((1, max_dets, 4), device=device)
    mask_out = torch.ones((1, max_dets), dtype=torch.bool, device=device)

    if len(scores) > 0:
        order = torch.argsort(scores, descending=True)
        xs, ys = xs[order], ys[order]

        num_valid = min(max_dets, len(xs))

        for i in range(num_valid):
            cx_int, cy_int = xs[i].item(), ys[i].item()

            a = obb_pred[0, 0, cy_int, cx_int].item()
            b = obb_pred[0, 1, cy_int, cx_int].item()
            sin2_t = obb_pred[0, 2, cy_int, cx_int].item()
            cos2_t = obb_pred[0, 3, cy_int, cx_int].item()

            norm = np.sqrt(sin2_t ** 2 + cos2_t ** 2) + 1e-6
            sin2_t /= norm
            cos2_t /= norm

            x_off = offset_pred[0, 0, cy_int, cx_int].item()
            y_off = offset_pred[0, 1, cy_int, cx_int].item()
            final_cx = cx_int + x_off
            final_cy = cy_int + y_off

            centers[0, i, 0] = final_cx
            centers[0, i, 1] = final_cy

            params[0, i, 0] = abs(a)
            params[0, i, 1] = abs(b)
            params[0, i, 2] = sin2_t
            params[0, i, 3] = cos2_t

            mask_out[0, i] = False

    return centers, params, mask_out, feat, heatmap_pred, obb_pred


def draw_matches_on_original(imgA_orig, imgB_orig,
                             centersA, paramsA,
                             centersB, paramsB,
                             rows, cols, scores,
                             maskA, maskB):

    hA, wA = imgA_orig.shape[:2]
    hB, wB = imgB_orig.shape[:2]

    vis = np.zeros((max(hA, hB), wA + wB, 3), dtype=np.uint8)
    vis[:hA, :wA] = imgA_orig
    vis[:hB, wA:] = imgB_orig

    COLOR_DET = (0, 255, 255)

    valid_idx_A = np.where(~maskA[0].cpu().numpy())[0]
    valid_idx_B = np.where(~maskB[0].cpu().numpy())[0]

    for idx in valid_idx_A:
        cx, cy = centersA[0, idx]
        a, b, sin2_t, cos2_t = paramsA[0, idx]
        theta_rad = 0.5 * np.arctan2(sin2_t, cos2_t)

        draw_ellipse_cv2(vis, (cx, cy), a, b, theta_rad, COLOR_DET, 1)
        cv2.circle(vis, (int(cx), int(cy)), 1, COLOR_DET, -1)

    for idx in valid_idx_B:
        cx, cy = centersB[0, idx]
        a, b, sin2_t, cos2_t = paramsB[0, idx]
        theta_rad = 0.5 * np.arctan2(sin2_t, cos2_t)

        draw_ellipse_cv2(vis, (cx + wA, cy), a, b, theta_rad, COLOR_DET, 1)
        cv2.circle(vis, (int(cx + wA), int(cy)), 1, COLOR_DET, -1)

    for r, c, score in zip(rows, cols, scores):
        ptA = (int(centersA[0, r, 0]), int(centersA[0, r, 1]))
        ptB = (int(centersB[0, c, 0]) + wA, int(centersB[0, c, 1]))

        alpha = (score - 0.3) / 0.7
        alpha = np.clip(alpha, 0, 1)
        color = (0, int(255 * alpha), int(100 * (1 - alpha)))

        cv2.line(vis, ptA, ptB, color, 1, cv2.LINE_AA)

    return vis


class InteractiveSelector:
    def __init__(self, img, centers, max_dist=20):
        self.img_orig = img.copy()
        self.img_display = img.copy()
        self.centers = centers
        self.max_dist = max_dist
        self.selected_indices = []
        self.window_name = "Select Ellipses (L-Click: Select, R-Click: Undo, Q: Done)"

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            min_d = float('inf')
            min_idx = -1
            for i, (cx, cy) in enumerate(self.centers):
                if i in self.selected_indices: continue
                dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
                if dist < min_d and dist < self.max_dist:
                    min_d = dist
                    min_idx = i
            if min_idx != -1:
                self.selected_indices.append(min_idx)
                print(f"Selected Point #{len(self.selected_indices) - 1} -> ID {min_idx}")
                self.update_display()

        elif event == cv2.EVENT_RBUTTONDOWN:
            if len(self.selected_indices) > 0:
                removed = self.selected_indices.pop()
                print(f"Undid selection of ID {removed}")
                self.update_display()

    def update_display(self):
        self.img_display = self.img_orig.copy()
        for i, (cx, cy) in enumerate(self.centers):
            if i not in self.selected_indices:
                cv2.circle(self.img_display, (int(cx), int(cy)), 3, (0, 255, 255), -1)

        for order_id, detect_idx in enumerate(self.selected_indices):
            cx, cy = self.centers[detect_idx]
            cv2.circle(self.img_display, (int(cx), int(cy)), 5, (0, 255, 0), -1)
            cv2.putText(self.img_display, f"ID:{order_id}", (int(cx) + 8, int(cy) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if order_id > 0:
                prev_idx = self.selected_indices[order_id - 1]
                px, py = self.centers[prev_idx]
                cv2.line(self.img_display, (int(px), int(py)), (int(cx), int(cy)), (0, 255, 0), 1)
        cv2.imshow(self.window_name, self.img_display)

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        self.update_display()
        print('Select markers in the order defined by get_object_points(); press Q to finish.')
        print('Select markers in the order defined by get_object_points(); press Q to finish.')
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key == ord('q'): break
        cv2.destroyWindow(self.window_name)
        return self.selected_indices


def objpose(P, Q, initR):

    TOL = 1E-10
    EPSILON = 1E-12
    n = P.shape[1]
    pbar = np.sum(P, axis=1) / n
    P = P - pbar[:, np.newaxis]
    F = np.zeros((n, 3, 3))
    for i in range(n):
        V = (Q[:, i] / Q[2, i])
        F[i] = np.outer(V, V) / np.dot(V, V)
    tFactor = np.linalg.inv(np.eye(3) - np.sum(F, axis=0) / n) / n
    it = 0
    Ri = initR
    sum_ = np.zeros(3)
    for i in range(n): sum_ += (F[i] - np.eye(3)).dot(Ri).dot(P[:, i])
    ti = tFactor.dot(sum_)
    Qi = xform(P, Ri, ti)
    old_err = 0
    for i in range(n):
        vec = (np.eye(3) - F[i]).dot(Qi[:, i])
        old_err += np.dot(vec, vec)
    Ri, ti, Qi, new_err = abskernel(P, Qi, F, tFactor)
    it += 1
    while abs(old_err - new_err) / max(abs(old_err), EPSILON) > TOL and new_err > EPSILON:
        old_err = new_err
        Ri, ti, Qi, new_err = abskernel(P, Qi, F, tFactor)
        it += 1
        if it > 80: break
    R = Ri
    t = ti
    t = t - Ri.dot(pbar)
    return R, t


def xform(P, R, t): return R.dot(P) + t[:, np.newaxis]


def abskernel(P, Q, F, G):
    n = P.shape[1]
    for i in range(n): Q[:, i] = F[i].dot(Q[:, i])
    pbar = np.sum(P, axis=1) / n
    qbar = np.sum(Q, axis=1) / n
    P = P - pbar[:, np.newaxis]
    Q = Q - qbar[:, np.newaxis]
    M = np.zeros((3, 3))
    for i in range(n): M += np.outer(P[:, i], Q[:, i])
    U, _, Vt = np.linalg.svd(M)
    R = Vt.T.dot(U.T)
    if np.linalg.det(R) < 0: R[:, 2] = -R[:, 2]
    t = estimate_t(R, G, F, P, n)
    if t[2] < 0:
        R[:, 2] = -R[:, 2]
        t = estimate_t(R, G, F, P, n)
    Qout = xform(P, R, t)
    err2 = 0
    for i in range(n):
        vec = (np.eye(3) - F[i]).dot(Qout[:, i])
        err2 += np.dot(vec, vec)
    return R, t, Qout, err2


def estimate_t(R, G, F, P, n):
    sum_ = np.zeros(3)
    for i in range(n): sum_ += F[i].dot(R).dot(P[:, i])
    return G.dot(sum_)


def draw_ellipse_cv2(img, center, a, b, theta_rad, color, thickness=1):
    cx, cy = int(round(center[0])), int(round(center[1]))
    angle_deg = np.degrees(theta_rad)
    if a < 0.5 or b < 0.5: return
    cv2.ellipse(img, (cx, cy), (int(round(a)), int(round(b))), angle_deg, 0, 360, color, thickness, cv2.LINE_AA)


def draw_pose_axis(img, rvec, tvec, K, dist, axis_len=50, offset=(0, 0)):
    if rvec is None or tvec is None: return img
    axis_pts = np.float32([[axis_len, 0, 0], [0, axis_len, 0], [0, 0, axis_len], [0, 0, 0]]).reshape(-1, 3)
    imgpts, _ = cv2.projectPoints(axis_pts, rvec, tvec, K, dist)
    imgpts = imgpts.astype(int)
    off_x, off_y = offset
    origin = tuple(imgpts[3].ravel() + [off_x, off_y])
    cv2.line(img, origin, tuple(imgpts[0].ravel() + [off_x, off_y]), (0, 0, 255), 3)
    cv2.line(img, origin, tuple(imgpts[1].ravel() + [off_x, off_y]), (0, 255, 0), 3)
    cv2.line(img, origin, tuple(imgpts[2].ravel() + [off_x, off_y]), (255, 0, 0), 3)
    return img


def visualize_matches_and_pose(imgA, imgB, ptsA, parA, ptsB, parB, rows, cols, scores, maskA, maskB, K, dist, rvecA,
                               tvecA, rvecB, tvecB):
    hA, wA = imgA.shape[:2]
    hB, wB = imgB.shape[:2]
    vis = np.zeros((max(hA, hB), wA + wB, 3), dtype=np.uint8)
    vis[:hA, :wA] = imgA
    vis[:hB, wA:] = imgB

    COLOR_DET = (0, 255, 255)

    valid_idx_A = np.where(~maskA[0].cpu().numpy())[0]
    for idx in valid_idx_A:
        cx, cy = ptsA[0, idx]
        a, b, sin2_t, cos2_t = parA[0, idx]
        theta = 0.5 * np.arctan2(sin2_t, cos2_t)
        draw_ellipse_cv2(vis, (cx, cy), a, b, theta, COLOR_DET, 1)

    valid_idx_B = np.where(~maskB[0].cpu().numpy())[0]
    for idx in valid_idx_B:
        cx, cy = ptsB[0, idx]
        a, b, sin2_t, cos2_t = parB[0, idx]
        theta = 0.5 * np.arctan2(sin2_t, cos2_t)
        draw_ellipse_cv2(vis, (cx + wA, cy), a, b, theta, COLOR_DET, 1)

    for r, c, score in zip(rows, cols, scores):
        ptA = (int(ptsA[0, r, 0]), int(ptsA[0, r, 1]))
        ptB = (int(ptsB[0, c, 0]) + wA, int(ptsB[0, c, 1]))
        alpha = np.clip((score - 0.4) / 0.6, 0.3, 1.0)
        color = (0, int(255 * alpha), int(150 * (1 - alpha)))
        cv2.line(vis, ptA, ptB, color, 1, cv2.LINE_AA)
        cv2.circle(vis, ptA, 3, (0, 255, 0), -1)
        cv2.circle(vis, ptB, 3, (0, 255, 0), -1)

    if rvecA is not None:
        draw_pose_axis(vis, rvecA, tvecA, K, dist, axis_len=60, offset=(0, 0))
        cv2.putText(vis, "Prev Pose", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    if rvecB is not None:
        draw_pose_axis(vis, rvecB, tvecB, K, dist, axis_len=60, offset=(wA, 0))
        cv2.putText(vis, "Curr Pose", (wA + 20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    return vis


def get_camera_intrinsics():
    K = np.array([[15413.3504298143, 0, 1952.99469619428],
                  [0, 15407.1734400492, 1532.83184328938],
                  [0, 0, 1]])
    dist = np.array([0.766625350943218, -0.0234358655253486, 0, 0])
    return K, dist


def get_object_points():

    pts = np.array([
        [-89.863, -60.270, -52.302], [-89.967, -20.234, -52.384], [-90.010, 19.283, -87.402], [-90.119, 59.845, -87.366],
        [90.165, -59.752, -52.358], [89.953, -19.759, -52.396], [89.899, 20.411, -87.342], [90.054, 60.403, -87.372],
        [-30.018, 0.004, -84.360], [-30.251, 59.953, -69.338], [0.079, -35.094, -84.297],
        [-0.074, 34.999, -84.362], [30.153, -59.928, -69.372], [30.032, 0.008, -84.378]
    ], dtype=np.float64)
    return pts


def run_pose_measurement_dynamic(config):

    model_path = config.model
    img_dir = config.images
    output_dir = config.output
    net_w, net_h = 1024, 768
    K_detect = 14

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(model_path, device, K=K_detect)
    model.eval()

    camera_matrix, dist_coeffs = get_camera_intrinsics()
    object_points_3d = get_object_points()

    files = [path.name for path in image_files(img_dir)]
    if not files:
        print("No images found.")
        return

    f0 = files[0]
    print(f"--- [Init] Reference Image: {f0} ---")
    img0_orig = read_image(img_dir / f0)
    h_orig, w_orig = img0_orig.shape[:2]

    scale_x = w_orig / net_w
    scale_y = h_orig / net_h

    tensor0 = preprocess_image(cv2.resize(img0_orig, (net_w, net_h)), device)
    with torch.no_grad():
        prev_data = model.inference_extract(tensor0)

    cnt0_orig, par0_orig = rescale_params(prev_data['centers'], prev_data['params_vec'], scale_x, scale_y)
    valid_mask_0 = ~prev_data['mask'][0].cpu().numpy()
    valid_idx_0_orig = np.where(valid_mask_0)[0]
    valid_centers_0 = cnt0_orig[0, valid_idx_0_orig]

    selector = InteractiveSelector(img0_orig, valid_centers_0)
    selected_indices_local = selector.run()

    if len(selected_indices_local) != len(object_points_3d):
        print("Select all 14 markers in the defined 3D point order.")
        return

    map_idx_prev_to_3d = {}
    pnp_obj_0 = []
    pnp_img_0 = []

    for p3d_idx, local_idx in enumerate(selected_indices_local):
        if p3d_idx >= len(object_points_3d): break
        original_det_idx = valid_idx_0_orig[local_idx]
        map_idx_prev_to_3d[original_det_idx] = p3d_idx
        pnp_obj_0.append(object_points_3d[p3d_idx])
        pnp_img_0.append(valid_centers_0[local_idx])

    rvec_prev, tvec_prev = None, None
    pts_3d_0 = np.array(pnp_obj_0, dtype=np.float64)
    pts_2d_0 = np.array(pnp_img_0, dtype=np.float64)
    ret0, r0, t0 = cv2.solvePnP(pts_3d_0, pts_2d_0, camera_matrix, distCoeffs=None, flags=cv2.SOLVEPNP_EPNP)

    if ret0:
        initR0 = cv2.Rodrigues(r0)[0]
        A_mat0 = np.ones((1, len(pts_2d_0)), dtype=np.float64)
        center_homo0 = np.vstack((pts_2d_0.T, A_mat0))
        Q_mat0 = np.linalg.inv(camera_matrix).dot(center_homo0)
        [Ri0, t_opt0] = objpose(pts_3d_0.T, Q_mat0, initR0)

        rvec_prev, _ = cv2.Rodrigues(Ri0)
        tvec_prev = t_opt0
        print("Initial Pose Solved.")
    else:
        print("Initial PnP Failed.")
        return

    prev_img_orig = img0_orig
    prev_cnt_orig = cnt0_orig
    prev_par_orig = par0_orig

    print("\n=== Starting Optimized Dynamic Tracking ===")

    for i in range(1, len(files)):
        f_curr = files[i]
        path_curr = img_dir / f_curr
        img_curr_orig = read_image(path_curr)
        start = time.time()
        img_curr_in = cv2.resize(img_curr_orig, (net_w, net_h))
        tensor_curr = preprocess_image(img_curr_in, device)

        with torch.no_grad():
            curr_data = model.inference_extract(tensor_curr)

            sim = model.inference_match(prev_data, curr_data)

        rows, cols, scores = process_matches(sim, prev_data['mask'], curr_data['mask'], match_thresh=0.5)

        curr_h, curr_w = img_curr_orig.shape[:2]
        cnt_curr_orig, par_curr_orig = rescale_params(
            curr_data['centers'], curr_data['params_vec'], curr_w / net_w, curr_h / net_h
        )

        map_idx_curr_to_3d = {}
        pnp_obj = []
        pnp_img = []

        for r, c in zip(rows, cols):
            if r in map_idx_prev_to_3d:
                id_3d = map_idx_prev_to_3d[r]
                map_idx_curr_to_3d[c] = id_3d
                if id_3d < len(object_points_3d):
                    pnp_obj.append(object_points_3d[id_3d])
                    pnp_img.append(cnt_curr_orig[0, c])

        rvec_curr, tvec_curr = None, None
        matches_count = len(pnp_img)

        if matches_count >= 8:
            WorldPts = np.array(pnp_obj, dtype=np.float64)
            center = np.array(pnp_img, dtype=np.float64)

            retval, rvec, tvec = cv2.solvePnP(WorldPts, center, camera_matrix, distCoeffs=None, flags=cv2.SOLVEPNP_EPNP)

            if retval:

                initR = cv2.Rodrigues(rvec)[0]
                A_mat = np.ones((1, len(center)), dtype=np.float64)
                center_homo = np.vstack((center.T, A_mat))
                Q_mat = np.linalg.inv(camera_matrix).dot(center_homo)
                P_input = WorldPts.T

                [Ri, t_opt] = objpose(P_input, Q_mat, initR)
                rvec_curr, _ = cv2.Rodrigues(Ri)
                tvec_curr = t_opt

                proj, _ = cv2.projectPoints(WorldPts, rvec_curr, tvec_curr, camera_matrix, distCoeffs=None)
                errors = np.linalg.norm(center - proj.reshape(-1, 2), axis=1)
                mean_error = np.mean(errors)

                Rad = R.from_matrix(Ri).as_euler('zxy')
                print(
                    f"[{f_curr}] Err: {mean_error:.4f} px | Pose(deg): {np.degrees(Rad)} | Matches: {matches_count}")
            else:
                print(f"[{f_curr}] PnP Failed")
        else:
            print(f"[{f_curr}] Lost tracking! Matches: {matches_count}")

        vis_result = visualize_matches_and_pose(
            prev_img_orig, img_curr_orig,
            prev_cnt_orig, prev_par_orig,
            cnt_curr_orig, par_curr_orig,
            rows, cols, scores,
            prev_data['mask'], curr_data['mask'],
            camera_matrix, dist_coeffs,
            rvecA=rvec_prev, tvecA=tvec_prev,
            rvecB=rvec_curr, tvecB=tvec_curr
        )
        if not config.no_display:
            vis_show = cv2.resize(vis_result, (0, 0), fx=0.3, fy=0.3)
            cv2.imshow("Dynamic Tracking (Left: Prev | Right: Curr)", vis_show)
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break
        output_path = output_dir / f"Dyn_{f_curr}"
        write_image(output_path, vis_result)

        if matches_count >= 14 and rvec_curr is not None:
            prev_data = curr_data
            map_idx_prev_to_3d = map_idx_curr_to_3d
            rvec_prev, tvec_prev = rvec_curr, tvec_curr

            prev_img_orig = img_curr_orig
            prev_cnt_orig = cnt_curr_orig
            prev_par_orig = par_curr_orig

        end = time.time()
        print(f"Time: {end - start:.4f}s")

    cv2.destroyAllWindows()
    print("Done.")


def run_inference(config):
    net_w, net_h = 1024, 750
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config.output.mkdir(parents=True, exist_ok=True)
    files = image_files(config.images)
    if not files:
        print("No images found.")
        return
    model = load_model(config.model, device)
    imageA = read_image(files[0])
    tensorA = preprocess_image(cv2.resize(imageA, (net_w, net_h)), device)

    def extract(tensor):
        centers, params, mask, feat, heatmap, param_map = detect_and_extract(
            model, tensor, max_dets=14, mask_thresh=0.9, heat_thresh=0.5
        )
        visual = model.get_dynamic_rois(torch.cat([feat, heatmap, param_map], dim=1), centers, params)
        geometry = model.normalize_geometry(centers, params, (net_h, net_w))
        return centers, params, mask, visual, geometry

    with torch.no_grad():
        cA, pA, mA, visualA, geometryA = extract(tensorA)
        hA, wA = imageA.shape[:2]
        pointsA, paramsA = rescale_params(cA, pA, wA / net_w, hA / net_h)
        for index, pathB in enumerate(files):
            imageB = read_image(pathB)
            tensorB = preprocess_image(cv2.resize(imageB, (net_w, net_h)), device)
            cB, pB, mB, visualB, geometryB = extract(tensorB)
            sim = model.matcher(visualA, geometryA, visualB, geometryB, mA, mB)
            rows, cols, scores = process_matches(sim, mA, mB, match_thresh=0.1)
            hB, wB = imageB.shape[:2]
            pointsB, paramsB = rescale_params(cB, pB, wB / net_w, hB / net_h)
            countA, countB = int((~mA[0]).sum()), int((~mB[0]).sum())
            print(f"[{index}] {files[0].name}-{pathB.name} | Det: {countA}, {countB} | Matches: {len(rows)}")
            visualization = draw_matches_on_original(
                imageA, imageB, pointsA, paramsA, pointsB, paramsB,
                rows, cols, scores, mA, mB
            )
            name = f"{files[0].stem}_vs_{pathB.stem}_NumA{countA}_NumB{countB}_M{len(rows)}.jpg"
            write_image(config.output / name, visualization)
    print(f"Done. Check {config.output}")


def main():
    parser = argparse.ArgumentParser(description="EFEM image matching and pose measurement")
    parser.add_argument('--mode', choices=('pose', 'match'), default='pose')
    parser.add_argument('--model', type=Path, default=ROOT / 'Weight' / 'best_model.pth')
    parser.add_argument('--images', type=Path, default=ROOT / 'pictures')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs')
    parser.add_argument('--no-display', action='store_true', help='Disable tracking preview; pose initialization still requires point selection.')
    config = parser.parse_args()
    if config.mode == 'match':
        run_inference(config)
    else:
        run_pose_measurement_dynamic(config)


if __name__ == '__main__':
    main()
