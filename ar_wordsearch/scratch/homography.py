"""Homography: normalised DLT and RANSAC (NumPy only).

A homography H (3x3, 8 degrees of freedom) maps a point (x, y) to (u, v):
    u = (h1*x + h2*y + h3) / (h7*x + h8*y + h9)
    v = (h4*x + h5*y + h6) / (h7*x + h8*y + h9)
"""
import numpy as np


def apply_homography(H, points):
    """Map N x 2 points: go to homogeneous coordinates, multiply, divide by w."""
    points = np.asarray(points, np.float64)
    p = np.column_stack([points, np.ones(len(points))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def normalization_matrix(points):
    """Hartley normalisation: centroid at the origin, mean distance sqrt(2)."""
    center = points.mean(axis=0)
    distance = np.linalg.norm(points - center, axis=1).mean()
    s = np.sqrt(2.0) / max(distance, 1e-12)
    return np.array([[s, 0, -s * center[0]],
                     [0, s, -s * center[1]],
                     [0, 0, 1.0]])


def dlt(source, target, normalize=True):
    """Direct Linear Transform from at least 4 correspondences.

    Every pair gives two linear equations A h = 0. The solution with |h| = 1
    is the right singular vector of the smallest singular value of A.
    """
    source = np.asarray(source, np.float64)
    target = np.asarray(target, np.float64)
    if len(source) < 4 or source.shape != target.shape:
        raise ValueError("DLT needs at least 4 matching points.")
    T1 = normalization_matrix(source) if normalize else np.eye(3)
    T2 = normalization_matrix(target) if normalize else np.eye(3)
    x, y = apply_homography(T1, source).T
    u, v = apply_homography(T2, target).T

    A = np.zeros((2 * len(x), 9))
    A[0::2] = np.column_stack(
        [-x, -y, -np.ones_like(x), 0 * x, 0 * x, 0 * x, u * x, u * y, u])
    A[1::2] = np.column_stack(
        [0 * x, 0 * x, 0 * x, -x, -y, -np.ones_like(x), v * x, v * y, v])

    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(T2) @ H @ T1          # back to pixel coordinates
    return H / H[2, 2]


def _degenerate(points):
    """True when 3 of the 4 sample points are (almost) on one line."""
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b = points[j] - points[i], points[k] - points[i]
        if abs(a[0] * b[1] - a[1] * b[0]) < 1e-6:
            return True
    return False


def ransac_homography(source, target, threshold=3.0, confidence=0.995,
                      max_iterations=2000, seed=0):
    """DLT that survives outliers. Returns (H, inlier mask).

    1) fit H to 4 random pairs; 2) count points with reprojection error
    below the threshold; 3) keep the best; 4) refit on all its inliers.
    The number of trials adapts: N = log(1-p) / log(1 - w^4).
    """
    source = np.asarray(source, np.float64)
    target = np.asarray(target, np.float64)
    n = len(source)
    if n < 4:
        raise ValueError("RANSAC needs at least 4 matching points.")
    rng = np.random.default_rng(seed)
    best = np.zeros(n, bool)
    needed, trial = max_iterations, 0
    while trial < needed:
        trial += 1
        sample = rng.choice(n, 4, replace=False)
        if _degenerate(source[sample]) or _degenerate(target[sample]):
            continue
        with np.errstate(all="ignore"):
            H = dlt(source[sample], target[sample])
            error = np.linalg.norm(
                apply_homography(H, source) - target, axis=1)
        inliers = error < threshold
        if inliers.sum() > best.sum():
            best = inliers
            w4 = (inliers.sum() / n) ** 4
            if w4 >= 1:
                break
            needed = min(max_iterations, int(np.ceil(
                np.log(1 - confidence) / np.log(1 - w4))))
    if best.sum() < 4:
        raise ValueError("RANSAC found no consistent homography.")
    for _ in range(3):                      # refit, then re-select inliers
        H = dlt(source[best], target[best])
        again = np.linalg.norm(
            apply_homography(H, source) - target, axis=1) < threshold
        if again.sum() < 4 or np.array_equal(again, best):
            break
        best = again
    return H, best
