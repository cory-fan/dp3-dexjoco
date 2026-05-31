import numpy as np

try:
    import torch
    from pytorch3d.ops import sample_farthest_points
except Exception:  # pragma: no cover - CUDA FPS is optional
    torch = None
    sample_farthest_points = None

try:
    from numba import njit
except Exception:  # pragma: no cover - numba is optional at runtime
    njit = None


def _fps_numpy(xyz, num_points, start_idx):
    n = xyz.shape[0]
    count = min(num_points, n)
    selected = np.empty(count, dtype=np.int64)
    distances = np.full(n, np.inf, dtype=np.float64)
    farthest = int(start_idx)
    xyz64 = xyz.astype(np.float64, copy=False)
    for i in range(count):
        selected[i] = farthest
        centroid = xyz64[farthest]
        diff = xyz64 - centroid
        dist = np.einsum("ij,ij->i", diff, diff)
        distances = np.minimum(distances, dist)
        farthest = int(np.argmax(distances))
    return selected


if njit is not None:
    @njit(cache=True)
    def _fps_numba(xyz, num_points, start_idx):
        n = xyz.shape[0]
        count = num_points if num_points < n else n
        selected = np.empty(count, dtype=np.int64)
        distances = np.empty(n, dtype=np.float64)
        for i in range(n):
            distances[i] = np.inf
        farthest = start_idx
        for i in range(count):
            selected[i] = farthest
            cx = xyz[farthest, 0]
            cy = xyz[farthest, 1]
            cz = xyz[farthest, 2]
            best_idx = 0
            best_dist = -1.0
            for j in range(n):
                dx = xyz[j, 0] - cx
                dy = xyz[j, 1] - cy
                dz = xyz[j, 2] - cz
                dist = dx * dx + dy * dy + dz * dz
                if dist < distances[j]:
                    distances[j] = dist
                if distances[j] > best_dist:
                    best_dist = distances[j]
                    best_idx = j
            farthest = best_idx
        return selected
else:
    _fps_numba = None


def _fps_pytorch3d_cuda(points, num_points, start_idx):
    if torch is None or sample_farthest_points is None or not torch.cuda.is_available():
        return None
    n = int(points.shape[0])
    count = min(int(num_points), n)
    if count <= 0:
        return np.empty((0,), dtype=np.int64)

    # PyTorch3D's deterministic FPS starts at index 0. Move our existing
    # centroid-farthest start point to index 0, then map indices back.
    order = np.arange(n, dtype=np.int64)
    if start_idx != 0:
        order[0], order[start_idx] = order[start_idx], order[0]
    xyz = np.asarray(points[order, :3], dtype=np.float32)
    with torch.no_grad():
        xyz_t = torch.from_numpy(xyz).to(device="cuda", non_blocking=False).unsqueeze(0)
        _, idx_t = sample_farthest_points(xyz_t, K=count, random_start_point=False)
        idx = idx_t.squeeze(0).to(device="cpu").numpy().astype(np.int64, copy=False)
    return order[idx]


def farthest_point_sample_indices(points, num_points, rng=None, prefer_cuda=False):
    """Return deterministic farthest-point sample indices based on XYZ columns.

    The first point is the valid point farthest from the candidate-set centroid.
    If fewer candidates than requested are available, all candidates are selected
    first and the tail is filled by deterministic random samples with replacement,
    matching the old conversion-script cardinality behavior.
    """
    if num_points == "all":
        return np.arange(points.shape[0], dtype=np.int64)
    num_points = int(num_points)
    if num_points < 1:
        raise ValueError("num_points must be positive or 'all'.")
    if points.shape[0] == 0:
        raise ValueError("Cannot sample an empty point cloud.")

    xyz = np.asarray(points[:, :3], dtype=np.float32)
    centroid = xyz.mean(axis=0)
    start_idx = int(np.argmax(np.sum((xyz - centroid) ** 2, axis=1)))
    selected = None
    if prefer_cuda:
        selected = _fps_pytorch3d_cuda(points, num_points, start_idx)
    if selected is None:
        if _fps_numba is not None:
            selected = _fps_numba(xyz, num_points, start_idx)
        else:
            selected = _fps_numpy(xyz, num_points, start_idx)

    if selected.shape[0] < num_points:
        if rng is None:
            rng = np.random.default_rng(0)
        pad = rng.choice(points.shape[0], size=num_points - selected.shape[0], replace=True)
        selected = np.concatenate([selected, pad.astype(np.int64, copy=False)])
    return selected


def sample_point_cloud(points, num_points, method="uniform", rng=None):
    if num_points == "all":
        return points
    if method in ("fps", "furthest", "farthest", "farthest_point"):
        return points[farthest_point_sample_indices(points, num_points, rng=rng)]
    if method in ("fps_cuda", "cuda_fps", "gpu_fps"):
        return points[farthest_point_sample_indices(points, num_points, rng=rng, prefer_cuda=True)]
    if method != "uniform":
        raise NotImplementedError(f"Unsupported point sampling method: {method}")
    if points.shape[0] == 0:
        raise ValueError("Cannot sample an empty point cloud.")
    if rng is None:
        rng = np.random.default_rng(0)
    indices = rng.choice(points.shape[0], size=int(num_points), replace=points.shape[0] < int(num_points))
    return points[indices]
