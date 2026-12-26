
from pathlib import Path

import cv2


SUPPORTED_IMAGE_FORMATS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def load_image(image_path):
    """
    Load an image from disk using OpenCV.

    Returns:
        A BGR image as a NumPy array.
    """

    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Image file not found: {path}"
        )

    if path.suffix.lower() not in SUPPORTED_IMAGE_FORMATS:
        raise ValueError(
            f"Unsupported image format: {path.suffix}"
        )

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError(
            f"OpenCV could not decode the image: {path}"
        )

    return image
