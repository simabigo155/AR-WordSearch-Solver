"""Template matching with Normalised Cross-Correlation (NumPy only)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def match_template_ncc(image, template):
    """Zero-mean NCC map, like cv2.matchTemplate(..., TM_CCOEFF_NORMED).

    R(x,y) = sum(T' * I') / sqrt(sum(T'^2) * sum(I'^2))
    where T' and I' are the template and the window minus their own means.
    R is in [-1, 1]. Map size: (H - h + 1, W - w + 1).
    """
    image = image.astype(np.float64)
    t = template.astype(np.float64)
    t = t - t.mean()
    h, w = t.shape
    if h > image.shape[0] or w > image.shape[1]:
        raise ValueError("Template is larger than the image.")
    t_energy = np.sum(t * t)
    windows = sliding_window_view(image, (h, w))      # no copy, only a view
    result = np.zeros(windows.shape[:2])
    for start in range(0, result.shape[0], 16):       # bands save memory
        band = windows[start:start + 16]
        band = band - band.mean(axis=(2, 3), keepdims=True)
        numerator = np.einsum("ijkl,kl->ij", band, t)
        energy = np.einsum("ijkl,ijkl->ij", band, band) * t_energy
        valid = energy > 1e-6                         # flat window -> 0
        result[start:start + 16][valid] = (
            numerator[valid] / np.sqrt(energy[valid]))
    return np.clip(result, -1.0, 1.0)
