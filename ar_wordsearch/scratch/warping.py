"""Inverse perspective warping with bilinear interpolation (NumPy only)."""
import numpy as np


def warp_perspective(image, H, size, border_value=0):
    """Like cv2.warpPerspective(image, H, size). H maps source -> output.

    We walk over OUTPUT pixels and ask where each one comes from (H inverse),
    so there are no holes. No Python loop over pixels.
    """
    width, height = size
    source = image.astype(np.float64)
    if source.ndim == 2:
        source = source[:, :, None]
    h, w, channels = source.shape

    # 1. coordinates of all output pixels, mapped back to the source
    xs, ys = np.meshgrid(np.arange(width), np.arange(height))
    Hinv = np.linalg.inv(H)
    z = Hinv[2, 0] * xs + Hinv[2, 1] * ys + Hinv[2, 2]
    z = np.where(np.abs(z) < 1e-12, 1e-12, z)
    x = (Hinv[0, 0] * xs + Hinv[0, 1] * ys + Hinv[0, 2]) / z
    y = (Hinv[1, 0] * xs + Hinv[1, 1] * ys + Hinv[1, 2]) / z

    # 2. the four neighbours and the fractional weights
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    dx, dy = (x - x0)[..., None], (y - y0)[..., None]

    # 3. a one-pixel frame of border_value handles everything outside
    padded = np.full((h + 2, w + 2, channels), float(border_value))
    padded[1:-1, 1:-1] = source

    def pick(xi, yi):
        return padded[np.clip(yi + 1, 0, h + 1), np.clip(xi + 1, 0, w + 1)]

    # 4. bilinear interpolation: first along x, then along y
    top = (1 - dx) * pick(x0, y0) + dx * pick(x0 + 1, y0)
    bottom = (1 - dx) * pick(x0, y0 + 1) + dx * pick(x0 + 1, y0 + 1)
    out = (1 - dy) * top + dy * bottom

    if image.ndim == 2:
        out = out[:, :, 0]
    if np.issubdtype(image.dtype, np.integer):
        out = np.clip(np.rint(out), 0, 255)
    return out.astype(image.dtype)
