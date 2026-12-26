
"""
Image preprocessing helpers for the AR word-search project.

Binary mask convention in make_ink_masks:
    255 = foreground ink (letters and dark marks)
      0 = background
"""

import cv2
import numpy as np


def to_grayscale(image):
    """
    Convert a BGR, BGRA, or grayscale image to grayscale.

    Args:
        image: Original image as a NumPy array.

    Returns:
        Grayscale image.
    """

    if image is None or not isinstance(image, np.ndarray):
        raise ValueError("Expected a valid image array.")

    if image.size == 0:
        raise ValueError("Cannot process an empty image.")

    if image.ndim == 2:
        gray = image.copy()

    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGRA2GRAY
        )

    else:
        raise ValueError(
            "Unsupported image shape. "
            "Expected grayscale, BGR, or BGRA."
        )

    if gray.dtype != np.uint8:
        raise ValueError(
            "Expected an 8-bit image (uint8)."
        )

    return gray


def _odd_block_size(block_size, min_dimension):
    """
    Ensure that adaptive threshold receives a valid odd block size.
    """

    maximum = (
        min_dimension
        if min_dimension % 2 == 1
        else min_dimension - 1
    )

    if maximum < 3:
        raise ValueError(
            "Image is too small for adaptive thresholding."
        )

    block_size = max(
        3,
        int(block_size)
    )

    if block_size % 2 == 0:
        block_size += 1

    return min(
        block_size,
        maximum
    )


def apply_adaptive_threshold(
    gray,
    block_size=31,
    c_value=10,
    invert=False
):
    """
    Convert a grayscale image to a binary image
    using adaptive Gaussian thresholding.

    Args:
        gray: Grayscale image.
        block_size: Size of the local neighborhood.
        c_value: Constant subtracted from the local mean.
        invert: If True, dark foreground becomes white.

    Returns:
        Binary image.

    Default behavior is preserved:
        White background, black letters.

    With invert=True:
        Black background, white letters.
    """

    gray = to_grayscale(gray)

    min_dimension = min(gray.shape)

    block_size = _odd_block_size(
        block_size,
        min_dimension
    )

    threshold_type = (
        cv2.THRESH_BINARY_INV
        if invert
        else cv2.THRESH_BINARY
    )

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        threshold_type,
        block_size,
        float(c_value)
    )

    return binary


def apply_otsu_threshold(
    gray,
    invert=True
):
    """
    Apply Otsu global thresholding.

    Args:
        gray: Grayscale image.
        invert: If True, dark foreground becomes white.

    Returns:
        Binary image.
    """

    gray = to_grayscale(gray)

    threshold_type = (
        cv2.THRESH_BINARY_INV
        if invert
        else cv2.THRESH_BINARY
    )

    binary = cv2.threshold(
        gray,
        0,
        255,
        threshold_type + cv2.THRESH_OTSU
    )[1]

    return binary


def make_ink_masks(
    image,
    block_size=None,
    c_value=10
):
    """
    Generate two alternative binary masks.

    Both masks follow the same convention:

        255 = foreground ink
          0 = background

    Adaptive:
        Uses local neighborhood information.

    Otsu:
        Uses a global automatically selected threshold.

    No connected-component filtering or morphological removal
    is applied here, so small letter details are preserved.

    Returns:
        Dictionary containing:
            "Adaptive": adaptive binary mask
            "Otsu": Otsu binary mask
    """

    gray = to_grayscale(image)

    if block_size is None:

        min_dimension = min(gray.shape)

        block_size = max(
            15,
            min(
                51,
                (min_dimension // 16) | 1
            )
        )

    adaptive_mask = apply_adaptive_threshold(
        gray,
        block_size=block_size,
        c_value=c_value,
        invert=True
    )

    otsu_mask = apply_otsu_threshold(
        gray,
        invert=True
    )

    return {
        "Adaptive": adaptive_mask,
        "Otsu": otsu_mask
    }


def build_ink_masks(
    image,
    block_size=None,
    c_value=10
):
    """
    Alternative name for make_ink_masks.

    Kept as a compatibility wrapper for other project modules.
    """

    return make_ink_masks(
        image,
        block_size=block_size,
        c_value=c_value
    )
