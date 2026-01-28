"""
Illuminated Drone Show Simulator (Single-File, PDF-Ready)
=========================================================
Meets the typical PDF requirements:
1) Outputs TRAJECTORIES (not only MP4)
   - Writes one CSV with columns:
     frame, drone_id, x, y, z, stage
   - Optionally can write NPY too (disabled by default).

2) Supports initial positions as input (Sub-problem 1)
   CLI:
     --init-mode {random,line,grid,file}
     --init-file path/to/init.npy|init.csv|trajectories.csv

Accepted init formats:
- .npy: array shape (N,2) or (N,3) (x,y[,z]) -> z forced to 0
- .csv (coords): header optional, either:
    x,y
    x,y,z
  If header present, columns named x,y,z are used.
- trajectories.csv: header containing frame,drone_id,x,y,(z),stage
  -> uses the earliest frame and sorts by drone_id

Example runs:
  python main.py --n 1200 --name-img assets/name2.png --greet-img assets/nw.jpg --video assets/dragon.mp4 --out output

Initial positions from file:
  python main.py --n 1200 --init-mode file --init-file init.npy --out output

Best for bright yellow on black dragon video:
  python main.py --video assets/dragon.mp4 --seg color --bright-thresh 10 --sat-thresh 25 --min-area 150 --edge-ratio 1.0 --alpha 0.95
"""

import argparse
import csv
import os
import time
from typing import Optional, Tuple, List

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

# ============================================================
# DEFAULTS
# ============================================================
DEFAULTS = {
    "n": 1200,
    "seed": 42,
    "mass": 1.0,
    "kp": 18.0,
    "kd": 6.0,
    "k_rep": 0.08,
    "r_safe": 0.15,
    "v_max": 8.0,
    "dt": 1.0 / 30.0,
    "world_size": 15.0,
    "video_res": (1280, 720),
    "fps": 30,
    "drone_color": (0, 215, 255),  # gold
    "drone_radius": 2,
    "stage1_frames": 150,
    "stage2_frames": 150,
    "stage3_frames": 300,
}

EPS = 1e-9


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# ============================================================
# INIT FILE LOADER (Sub-problem 1 requirement)
# ============================================================
def load_init_positions(path: str, n: int) -> Optional[np.ndarray]:
    """
    Supports:
      - .npy (N,2) or (N,3)
      - .csv with x,y,(z) (header optional)
      - trajectories.csv with frame,drone_id,x,y,(z),stage -> uses earliest frame

    Returns Nx3 float32 positions or None if failed.
    """
    if not path or not os.path.exists(path):
        return None

    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".npy":
            arr = np.asarray(np.load(path), dtype=np.float32)
            if arr.ndim != 2 or arr.shape[1] not in (2, 3):
                raise ValueError(f"Bad npy shape {arr.shape}")
            if arr.shape[1] == 2:
                arr = np.column_stack([arr, np.zeros((arr.shape[0], 1), dtype=np.float32)])
            arr = arr[:n]
            if arr.shape[0] < n:
                pad = np.random.uniform(-5, 5, (n - arr.shape[0], 3)).astype(np.float32)
                arr = np.vstack([arr, pad])
            arr[:, 2] = 0.0
            return arr.astype(np.float32)

        if ext == ".csv":
            with open(path, "r", newline="") as f:
                first = f.readline()
                f.seek(0)
                has_header = any(c.isalpha() for c in first)

                reader = csv.reader(f)
                rows = list(reader)

            if not rows:
                raise ValueError("Empty CSV")

            if has_header:
                header = [h.strip().lower() for h in rows[0]]
                body = rows[1:]
                col = {name: i for i, name in enumerate(header)}

                # trajectories format
                if all(k in col for k in ("frame", "drone_id", "x", "y")):
                    fi, di = col["frame"], col["drone_id"]
                    xi, yi = col["x"], col["y"]
                    zi = col.get("z", None)

                    parsed = []
                    for r in body:
                        if not r:
                            continue
                        try:
                            fr = int(float(r[fi]))
                            did = int(float(r[di]))
                            x = float(r[xi])
                            y = float(r[yi])
                            z = float(r[zi]) if zi is not None else 0.0
                            parsed.append((fr, did, x, y, z))
                        except Exception:
                            continue

                    if not parsed:
                        raise ValueError("Could not parse trajectories.csv")

                    min_frame = min(p[0] for p in parsed)
                    init = [p for p in parsed if p[0] == min_frame]
                    init.sort(key=lambda t: t[1])  # by drone_id
                    arr = np.array([[t[2], t[3], t[4]] for t in init], dtype=np.float32)

                # coordinate CSV with named columns x,y,(z)
                elif "x" in col and "y" in col:
                    xi, yi = col["x"], col["y"]
                    zi = col.get("z", None)
                    pts = []
                    for r in body:
                        if not r:
                            continue
                        try:
                            x = float(r[xi]); y = float(r[yi])
                            z = float(r[zi]) if zi is not None else 0.0
                            pts.append([x, y, z])
                        except Exception:
                            continue
                    arr = np.array(pts, dtype=np.float32)
                else:
                    # fallback numeric parse
                    pts = []
                    for r in body:
                        nums = []
                        for x in r:
                            x = x.strip()
                            if x == "":
                                continue
                            try:
                                nums.append(float(x))
                            except Exception:
                                pass
                        if len(nums) >= 2:
                            pts.append(nums[:3])
                    arr = np.array(pts, dtype=np.float32)

            else:
                # no header
                pts = []
                for r in rows:
                    nums = [float(x) for x in r if x.strip() != ""]
                    if len(nums) >= 2:
                        pts.append(nums[:3])
                arr = np.array(pts, dtype=np.float32)

            if arr.ndim != 2 or arr.shape[1] < 2:
                raise ValueError("CSV has no coords")

            if arr.shape[1] == 2:
                arr = np.column_stack([arr[:, :2], np.zeros((arr.shape[0], 1), dtype=np.float32)])
            else:
                arr = arr[:, :3].astype(np.float32)

            if arr.shape[0] < n:
                pad = np.random.uniform(-5, 5, (n - arr.shape[0], 3)).astype(np.float32)
                arr = np.vstack([arr, pad])

            arr = arr[:n]
            arr[:, 2] = 0.0
            return arr.astype(np.float32)

        raise ValueError(f"Unsupported init file extension: {ext}")

    except Exception as e:
        print(f"[Init] Failed to load '{path}': {e}")
        return None


# ============================================================
# GEOMETRY / SAMPLING
# ============================================================
def normalize_to_world(points_px: np.ndarray, w: int, h: int, world_size: float) -> np.ndarray:
    pts = np.zeros((len(points_px), 3), dtype=np.float32)
    scale = (world_size * 2.0) / max(w, h)
    pts[:, 0] = (points_px[:, 0] - w / 2.0) * scale
    pts[:, 1] = -(points_px[:, 1] - h / 2.0) * scale
    pts[:, 2] = 0.0
    return pts


def arc_length_sample(poly: np.ndarray, k: int) -> np.ndarray:
    if k <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    if poly.shape[0] < 2:
        return np.repeat(poly[:1], k, axis=0).astype(np.float32)

    p = poly.astype(np.float32)
    seg = p[1:] - p[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cum[-1])
    if total <= 1e-6:
        return np.repeat(p[:1], k, axis=0).astype(np.float32)

    d = np.linspace(0.0, total, k, endpoint=False, dtype=np.float32)
    idx = np.searchsorted(cum, d, side="right") - 1
    idx = np.clip(idx, 0, len(seg_len) - 1)
    t = (d - cum[idx]) / (seg_len[idx] + EPS)
    out = p[idx] * (1 - t[:, None]) + p[idx + 1] * t[:, None]
    return out.astype(np.float32)


def stratified_mask_sample(mask: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float32)

    h, w = mask.shape[:2]
    g = int(np.ceil(np.sqrt(n)))
    gx, gy = g, g

    perm = rng.permutation(len(xs))
    xs, ys = xs[perm], ys[perm]

    cell_x = (xs * gx) // max(w, 1)
    cell_y = (ys * gy) // max(h, 1)
    cell_id = cell_y * gx + cell_x

    _, first_idx = np.unique(cell_id, return_index=True)
    pick = first_idx[:n]
    pts = np.column_stack([xs[pick], ys[pick]]).astype(np.float32)

    if pts.shape[0] < n:
        need = n - pts.shape[0]
        extra = rng.choice(len(xs), size=need, replace=True)
        pts = np.vstack([pts, np.column_stack([xs[extra], ys[extra]]).astype(np.float32)])

    return pts[:n]


def greedy_align(prev: np.ndarray, new: np.ndarray, k: int = 4) -> np.ndarray:
    n = prev.shape[0]
    tree = cKDTree(new[:, :2])
    dists, idxs = tree.query(prev[:, :2], k=min(k, n))
    if idxs.ndim == 1:
        idxs = idxs[:, None]
        dists = dists[:, None]

    candidates: List[Tuple[float, int, int]] = []
    for i in range(n):
        for j in range(idxs.shape[1]):
            candidates.append((float(dists[i, j]), i, int(idxs[i, j])))
    candidates.sort(key=lambda t: t[0])

    used = np.zeros(n, dtype=bool)
    assigned = -np.ones(n, dtype=np.int32)

    for _, i, j in candidates:
        if assigned[i] != -1:
            continue
        if not used[j]:
            assigned[i] = j
            used[j] = True

    unused = np.where(~used)[0].tolist()
    for i in range(n):
        if assigned[i] == -1:
            assigned[i] = unused.pop() if unused else int(idxs[i, 0])

    return new[assigned]


# ============================================================
# PHYSICS ENGINE
# ============================================================
class DroneSwarm:
    def __init__(self, n, rng, mass, kp, kd, k_rep, r_safe, v_max, dt,
                 init_mode="random", init_file: Optional[str] = None):
        self.n = n
        self.rng = rng
        self.mass = float(mass)
        self.kp = float(kp)
        self.kd = float(kd)
        self.k_rep = float(k_rep)
        self.r_safe = float(r_safe)
        self.v_max = float(v_max)
        self.dt = float(dt)

        self.pos = np.zeros((n, 3), dtype=np.float32)
        self.vel = np.zeros((n, 3), dtype=np.float32)
        self.targets = np.zeros((n, 3), dtype=np.float32)

        loaded = load_init_positions(init_file, n) if (init_mode == "file" and init_file) else None
        if loaded is not None:
            self.pos[:] = loaded
            print(f"[Init] Loaded initial positions from {init_file}")
        else:
            if init_mode == "grid":
                self._init_grid()
            elif init_mode == "line":
                self._init_line()
            else:
                self._init_random()

    def _init_random(self):
        self.pos = self.rng.uniform(-5, 5, (self.n, 3)).astype(np.float32)
        self.pos[:, 2] = 0.0

    def _init_line(self):
        x = np.linspace(-5, 5, self.n, dtype=np.float32)
        y = np.zeros(self.n, dtype=np.float32)
        self.pos = np.column_stack([x, y, np.zeros_like(x)]).astype(np.float32)

    def _init_grid(self):
        side = int(np.ceil(np.sqrt(self.n)))
        xs = np.linspace(-5, 5, side, dtype=np.float32)
        ys = np.linspace(-5, 5, side, dtype=np.float32)
        xv, yv = np.meshgrid(xs, ys)
        coords = np.column_stack([xv.ravel(), yv.ravel(), np.zeros_like(xv.ravel())]).astype(np.float32)
        self.pos = coords[: self.n] if coords.shape[0] >= self.n else self.rng.uniform(-5, 5, (self.n, 3)).astype(np.float32)
        self.pos[:, 2] = 0.0

    def compute_forces(self):
        f_att = self.kp * (self.targets - self.pos)
        f_damp = -self.kd * self.vel

        f_rep = np.zeros_like(self.pos)
        tree = cKDTree(self.pos[:, :2])
        pairs = tree.query_pairs(self.r_safe)

        if pairs:
            pairs = np.array(list(pairs), dtype=np.int32)
            i, j = pairs[:, 0], pairs[:, 1]
            diff = self.pos[i] - self.pos[j]
            dist = np.linalg.norm(diff[:, :2], axis=1)
            dist = np.maximum(dist, 1e-6)
            mag = self.k_rep / (dist ** 3)
            force = diff * mag[:, None]
            np.add.at(f_rep, i, force)
            np.add.at(f_rep, j, -force)

        return f_att + f_damp + f_rep

    def step(self):
        acc = self.compute_forces() / self.mass
        self.vel += acc * self.dt

        speed = np.linalg.norm(self.vel, axis=1, keepdims=True)
        scale = np.minimum(1.0, self.v_max / (speed + EPS))
        self.vel *= scale

        self.pos += self.vel * self.dt
        self.pos[:, 2] = 0.0


# ============================================================
# IMAGE TARGETS (Stage 1/2)
# ============================================================
def process_image_targets(path, n_points, world_size, rng):
    if not os.path.exists(path):
        print(f"[Image] Missing: {path} -> fallback circle")
        theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        pts = np.zeros((n_points, 3), dtype=np.float32)
        pts[:, 0] = 3.5 * np.cos(theta)
        pts[:, 1] = 3.5 * np.sin(theta)
        return pts

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"[Image] Failed read: {path} -> fallback circle")
        theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        pts = np.zeros((n_points, 3), dtype=np.float32)
        pts[:, 0] = 3.5 * np.cos(theta)
        pts[:, 1] = 3.5 * np.sin(theta)
        return pts

    blur = cv2.GaussianBlur(img, (5, 5), 0)
    _, bin_img = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    border = np.concatenate([bin_img[0, :], bin_img[-1, :], bin_img[:, 0], bin_img[:, -1]])
    if np.mean(border) > 127:
        bin_img = cv2.bitwise_not(bin_img)

    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, k)
    bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv2.contourArea(c) > 50]

    h, w = img.shape[:2]
    if not contours:
        pts_px = stratified_mask_sample(bin_img, n_points, rng)
        return normalize_to_world(pts_px, w, h, world_size) if pts_px.shape[0] else np.zeros((n_points, 3), dtype=np.float32)

    lengths = np.array([cv2.arcLength(c, True) for c in contours], dtype=np.float32)
    total = float(np.sum(lengths) + EPS)

    n_edge = int(n_points * 0.75)
    n_fill = n_points - n_edge

    edge_pts = []
    for c, L in zip(contours, lengths):
        count = max(10, int(round(n_edge * (float(L) / total))))
        poly = c[:, 0, :].astype(np.float32)
        poly = np.vstack([poly, poly[:1]])
        edge_pts.append(arc_length_sample(poly, count))
    edge_pts = np.vstack(edge_pts) if edge_pts else np.zeros((0, 2), dtype=np.float32)

    fill_mask = np.zeros_like(bin_img)
    cv2.drawContours(fill_mask, contours, -1, 255, -1)
    fill_pts = stratified_mask_sample(fill_mask, max(n_fill, 1), rng) if n_fill > 0 else np.zeros((0, 2), dtype=np.float32)

    pts_px = np.vstack([edge_pts, fill_pts]).astype(np.float32)
    if pts_px.shape[0] < n_points:
        need = n_points - pts_px.shape[0]
        extra = stratified_mask_sample(fill_mask, need, rng)
        pts_px = np.vstack([pts_px, extra])

    return normalize_to_world(pts_px[:n_points], w, h, world_size)


# ============================================================
# VIDEO ENGINE (Stage 3) — stable outline sampling + alignment
# ============================================================
class VideoEngine:
    def __init__(self, path, n_drones, world_size, rng,
                 seg_mode="color", bright_thresh=10, sat_thresh=25,
                 min_area=150, alpha=0.95, edge_ratio=1.0, kernel_size=3):
        self.n = n_drones
        self.world_size = world_size
        self.rng = rng

        self.seg_mode = seg_mode
        self.bright_thresh = int(bright_thresh)
        self.sat_thresh = int(sat_thresh)
        self.min_area = int(min_area)
        self.alpha = float(alpha)
        self.edge_ratio = float(edge_ratio)
        self.kernel_size = int(kernel_size)

        self.valid = False
        self.prev_targets = None
        self.empty_streak = 0

        if os.path.exists(path):
            self.cap = cv2.VideoCapture(path)
            if self.cap.isOpened():
                self.valid = True
                self.bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=50, detectShadows=False)

    def _clean(self, mask):
        ks = self.kernel_size
        if ks % 2 == 0:
            ks += 1
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        return mask

    def _seg_color(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        s = hsv[:, :, 1]
        v = hsv[:, :, 2]
        mask = ((v > self.bright_thresh) & (s > self.sat_thresh)).astype(np.uint8) * 255
        return mask

    def _seg_bright(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, self.bright_thresh, 255, cv2.THRESH_BINARY)
        return mask

    def _seg_mog2(self, frame):
        fg = self.bg.apply(frame)
        _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        return mask

    def _largest_contours_with_holes(self, mask):
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None or not contours:
            return None

        areas = [cv2.contourArea(c) for c in contours]
        outer_idxs = [i for i, h in enumerate(hierarchy[0]) if h[3] == -1]
        if not outer_idxs:
            return None

        outer_best = max(outer_idxs, key=lambda i: areas[i])
        if areas[outer_best] < self.min_area:
            return None

        keep = [outer_best]
        child = hierarchy[0][outer_best][2]
        while child != -1:
            keep.append(child)
            child = hierarchy[0][child][0]  # next sibling

        return [contours[i] for i in keep]

    def get_frame_targets(self):
        """
        Returns:
          - None if object not found (caller should KEEP previous swarm.targets)
          - Nx3 targets if found
        """
        if not self.valid:
            return None

        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if not ret:
                return None

        h, w = frame.shape[:2]

        masks = []
        if self.seg_mode in ("color", "auto"):
            m = self._clean(self._seg_color(frame))
            cs = self._largest_contours_with_holes(m)
            if cs is not None:
                masks.append((np.count_nonzero(m), m, cs))

        if self.seg_mode in ("bright", "auto"):
            m = self._clean(self._seg_bright(frame))
            cs = self._largest_contours_with_holes(m)
            if cs is not None:
                masks.append((np.count_nonzero(m), m, cs))

        if self.seg_mode in ("mog2", "auto"):
            m = self._clean(self._seg_mog2(frame))
            cs = self._largest_contours_with_holes(m)
            if cs is not None:
                masks.append((np.count_nonzero(m), m, cs))

        if not masks:
            self.empty_streak += 1
            return None

        self.empty_streak = 0
        _, mask, contours_list = max(masks, key=lambda t: t[0])

        # ---- Edge-only sampling for detail (face) ----
        n_edge = self.n  # all points on contours for maximum feature visibility

        lengths = [cv2.arcLength(c, True) for c in contours_list]
        total = float(sum(lengths) + EPS)

        edge_pts_all = []
        for c, L in zip(contours_list, lengths):
            count = max(10, int(round(n_edge * (float(L) / total))))
            poly = c[:, 0, :].astype(np.float32)
            poly = np.vstack([poly, poly[:1]])
            edge_pts_all.append(arc_length_sample(poly, count))

        pts_px = np.vstack(edge_pts_all).astype(np.float32)

        if pts_px.shape[0] >= self.n:
            idx = np.linspace(0, pts_px.shape[0] - 1, self.n).astype(int)
            pts_px = pts_px[idx]
        else:
            reps = (self.n // pts_px.shape[0]) + 1
            pts_px = np.tile(pts_px, (reps, 1))[: self.n]

        new_targets = normalize_to_world(pts_px, w, h, self.world_size)

        # ---- Stable index alignment ----
        if self.prev_targets is None:
            self.prev_targets = new_targets
        else:
            aligned = greedy_align(self.prev_targets, new_targets, k=4)
            self.prev_targets = self.alpha * aligned + (1.0 - self.alpha) * self.prev_targets

        return self.prev_targets


# ============================================================
# RENDER
# ============================================================
def render_frame(positions: np.ndarray, label: str, res: Tuple[int, int], world_size: float,
                 drone_color: Tuple[int, int, int], drone_radius: int) -> np.ndarray:
    w, h = res
    img = np.zeros((h, w, 3), dtype=np.uint8)
    scale = h / world_size
    cx, cy = w // 2, h // 2

    sx = (positions[:, 0] * scale + cx).astype(np.int32)
    sy = (positions[:, 1] * -scale + cy).astype(np.int32)

    valid = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    for x, y in zip(sx[valid], sy[valid]):
        cv2.circle(img, (int(x), int(y)), drone_radius, drone_color, -1)

    glow = cv2.GaussianBlur(img, (21, 21), 0)
    img = cv2.addWeighted(img, 1.0, glow, 1.2, 0)

    cv2.putText(img, label, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return img


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Drone Show Simulator (PDF-Ready)")
    parser.add_argument("--n", type=int, default=DEFAULTS["n"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--name-img", type=str, default="assets/name2.png")
    parser.add_argument("--greet-img", type=str, default="assets/nw.jpg")
    parser.add_argument("--video", type=str, default="assets/dragon.mp4")
    parser.add_argument("--out", type=str, default="output")

    # Sub-problem 1 initial positions (REQUIRED)
    parser.add_argument("--init-mode", type=str, default="random", choices=["random", "line", "grid", "file"])
    parser.add_argument("--init-file", type=str, default=None, help="Path to init positions (.npy/.csv)")

    # Stage3 controls
    parser.add_argument("--seg", type=str, default="color", choices=["color", "bright", "mog2", "auto"])
    parser.add_argument("--bright-thresh", type=int, default=10)
    parser.add_argument("--sat-thresh", type=int, default=25)
    parser.add_argument("--min-area", type=int, default=150)
    parser.add_argument("--alpha", type=float, default=0.95)
    parser.add_argument("--kernel-size", type=int, default=3)

    parser.add_argument("--stage1-frames", type=int, default=DEFAULTS["stage1_frames"])
    parser.add_argument("--stage2-frames", type=int, default=DEFAULTS["stage2_frames"])
    parser.add_argument("--stage3-frames", type=int, default=DEFAULTS["stage3_frames"])

    # Trajectory export (REQUIRED)
    parser.add_argument("--traj-step", type=int, default=1, help="Write trajectories every N frames (1=all)")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    ensure_dir(args.out)

    # Swarm with init support
    swarm = DroneSwarm(
        n=args.n,
        rng=rng,
        mass=DEFAULTS["mass"],
        kp=DEFAULTS["kp"],
        kd=DEFAULTS["kd"],
        k_rep=DEFAULTS["k_rep"],
        r_safe=DEFAULTS["r_safe"],
        v_max=DEFAULTS["v_max"],
        dt=DEFAULTS["dt"],
        init_mode=args.init_mode,
        init_file=args.init_file,
    )

    world_size = DEFAULTS["world_size"]
    res = DEFAULTS["video_res"]
    fps = DEFAULTS["fps"]

    # Targets stage1/stage2
    print("[Stage1] Processing targets...")
    targets_stage1 = process_image_targets(args.name_img, args.n, world_size, rng)
    print("[Stage2] Processing targets...")
    targets_stage2 = process_image_targets(args.greet_img, args.n, world_size, rng)

    # Video engine
    print("[Stage3] Initializing video engine...")
    video_engine = VideoEngine(
        path=args.video,
        n_drones=args.n,
        world_size=world_size,
        rng=rng,
        seg_mode=args.seg,
        bright_thresh=args.bright_thresh,
        sat_thresh=args.sat_thresh,
        min_area=args.min_area,
        alpha=args.alpha,
        kernel_size=args.kernel_size,
    )

    # Outputs
    traj_path = os.path.join(args.out, "trajectories.csv")
    vid_path = os.path.join(args.out, "drone_show.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vid_out = cv2.VideoWriter(vid_path, fourcc, fps, res)

    traj_file = open(traj_path, "w", newline="")
    writer = csv.writer(traj_file)
    writer.writerow(["frame", "drone_id", "x", "y", "z", "stage"])

    frame_idx = 0

    def write_traj(stage: str):
        nonlocal frame_idx
        if args.traj_step <= 0:
            return
        if frame_idx % args.traj_step != 0:
            return
        # required format: frame, drone_id, x, y, z, stage
        writer.writerows([[frame_idx, i,
                           float(swarm.pos[i, 0]), float(swarm.pos[i, 1]), float(swarm.pos[i, 2]),
                           stage] for i in range(args.n)])

    try:
        # ---------------- Stage 1 ----------------
        print("[Stage1] Hungarian assignment...")
        cost = cdist(swarm.pos[:, :2], targets_stage1[:, :2])
        row, col = linear_sum_assignment(cost)
        swarm.targets = targets_stage1[col]

        for _ in range(args.stage1_frames):
            swarm.step()
            vid_out.write(render_frame(swarm.pos, "Stage 1: Name", res, world_size, DEFAULTS["drone_color"], DEFAULTS["drone_radius"]))
            write_traj("stage1")
            frame_idx += 1

        # ---------------- Stage 2 ----------------
        print("[Stage2] Hungarian assignment...")
        cost = cdist(swarm.pos[:, :2], targets_stage2[:, :2])
        row, col = linear_sum_assignment(cost)
        swarm.targets = targets_stage2[col]

        for _ in range(args.stage2_frames):
            swarm.step()
            vid_out.write(render_frame(swarm.pos, "Stage 2: Greeting", res, world_size, DEFAULTS["drone_color"], DEFAULTS["drone_radius"]))
            write_traj("stage2")
            frame_idx += 1

        # ---------------- Stage 3 ----------------
        print("[Stage3] Dragon tracking (wait for object, then lock)...")
        started = False

        for i in range(args.stage3_frames):
            t = video_engine.get_frame_targets()

            if t is None:
                # critical: NO fallback targets -> prevents ring
                swarm.step()
                vid_out.write(render_frame(swarm.pos, "Stage 3: Dragon (waiting)", res, world_size, DEFAULTS["drone_color"], DEFAULTS["drone_radius"]))
                write_traj("stage3_wait")
                frame_idx += 1
                continue

            if not started:
                print("  [Stage3] First dragon frame found -> locking assignment (Hungarian once)")
                cost = cdist(swarm.pos[:, :2], t[:, :2])
                row, col = linear_sum_assignment(cost)
                swarm.targets = t[col]
                video_engine.prev_targets = swarm.targets.copy()
                started = True
            else:
                swarm.targets = t

            swarm.step()
            vid_out.write(render_frame(swarm.pos, "Stage 3: Dragon", res, world_size, DEFAULTS["drone_color"], DEFAULTS["drone_radius"]))
            write_traj("stage3")

            if i % 50 == 0:
                print(f"  frame {i}/{args.stage3_frames} | empty_streak={video_engine.empty_streak}")

            frame_idx += 1

    finally:
        traj_file.close()
        vid_out.release()
        print(f"Done.\n  Video: {vid_path}\n  Traj : {traj_path}")
        print("Init formats documented in the header of this file.")


if __name__ == "__main__":
    main()
