import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
import numpy as np
import random
from torchvision import transforms


class EllipseDataset(Dataset):
    def __init__(self, img_dir, ellipse_dir, img_scale=1.0,
                 random_pair=True, fixed_pairs=False, pair_seed=42):

        self.img_dir = Path(img_dir)
        self.ellipse_dir = Path(ellipse_dir)
        self.img_scale = img_scale
        self.random_pair = random_pair
        self.fixed_pairs = fixed_pairs
        self.pair_seed = pair_seed

        valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif"}
        self.data_pairs = []

        all_imgs = sorted([p for p in self.img_dir.iterdir() if p.suffix.lower() in valid_extensions])

        for img_path in all_imgs:
            txt_path = self.ellipse_dir / f"{img_path.stem}.txt"
            if txt_path.exists():
                self.data_pairs.append((img_path, txt_path))

        self.fixed_pair_map = None
        if self.random_pair and self.fixed_pairs:
            self.refresh_fixed_pairs(self.pair_seed)

        print(
            f"Loaded {len(self.data_pairs)} images. "
            f"Random Pairing: {self.random_pair}, Fixed Pairs: {self.fixed_pairs}"
        )

    def refresh_fixed_pairs(self, pair_seed=None):

        if not self.random_pair:
            self.fixed_pair_map = None
            return

        if pair_seed is not None:
            self.pair_seed = pair_seed

        rng = random.Random(self.pair_seed)
        total_len = len(self.data_pairs)
        self.fixed_pair_map = []

        for idx in range(total_len):
            idx_B = rng.randint(0, total_len - 1)
            if idx_B == idx and total_len > 1:
                idx_B = (idx + 1) % total_len
            self.fixed_pair_map.append(idx_B)

        print(f"[Dataset] Refreshed fixed pairs with seed={self.pair_seed}")

    def __len__(self):
        return len(self.data_pairs)

    def load_image(self, path):
        img = Image.open(path).convert('RGB')
        if self.img_scale != 1.0:
            w, h = img.size
            img = img.resize((int(w * self.img_scale), int(h * self.img_scale)), Image.Resampling.LANCZOS)
        return transforms.ToTensor()(img)

    def load_ellipses(self, path):
        data = []
        with open(path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    vals = list(map(float, parts[:5]))
                    cx, cy, a, b, theta_deg = vals

                    cx *= self.img_scale
                    cy *= self.img_scale
                    a *= self.img_scale
                    b *= self.img_scale
                    theta = np.deg2rad(theta_deg)
                    data.append([cx, cy, a, b, theta])

        target_len = 14
        if len(data) == 0:
            return torch.zeros((target_len, 5), dtype=torch.float32)

        tensor_data = torch.tensor(data, dtype=torch.float32)

        if tensor_data.shape[0] > target_len:
            tensor_data = tensor_data[:target_len]
        elif tensor_data.shape[0] < target_len:
            padding = torch.zeros((target_len - tensor_data.shape[0], 5), dtype=torch.float32)
            tensor_data = torch.cat([tensor_data, padding], dim=0)

        return tensor_data

    def __getitem__(self, idx):
        imgA_path, txtA_path = self.data_pairs[idx]
        imgA = self.load_image(imgA_path)
        ellipsesA = self.load_ellipses(txtA_path)

        if self.random_pair:
            if self.fixed_pairs:
                idx_B = self.fixed_pair_map[idx]
            else:
                idx_B = random.randint(0, len(self.data_pairs) - 1)
                if idx_B == idx and len(self.data_pairs) > 1:
                    idx_B = (idx + 1) % len(self.data_pairs)
        else:
            idx_B = (idx + 1) % len(self.data_pairs)

        imgB_path, txtB_path = self.data_pairs[idx_B]
        imgB = self.load_image(imgB_path)
        ellipsesB = self.load_ellipses(txtB_path)

        return {
            'img0': imgA, 'ellipses0': ellipsesA,
            'img1': imgB, 'ellipses1': ellipsesB
        }
