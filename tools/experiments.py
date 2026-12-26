
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.source import load_image
from ar_wordsearch.preprocess import (
    to_grayscale,
    apply_adaptive_threshold
)


IMAGE_FOLDER = Path("data/input/images")

# Maximum dimensions of the complete window
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 750

# Display settings
PANEL_HEIGHT = 350
GAP = 12
LABEL_HEIGHT = 55


def add_label(image, label):
    """
    Add a clear title above an image.
    """

    labeled = np.full(
        (
            image.shape[0] + LABEL_HEIGHT,
            image.shape[1],
            3
        ),
        255,
        dtype=np.uint8
    )

    # Dark title background
    labeled[:LABEL_HEIGHT, :] = (40, 40, 40)

    # Draw title
    cv2.putText(
        labeled,
        label,
        (10, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    labeled[LABEL_HEIGHT:, :] = image

    return labeled


def main():
    print("Starting preprocessing test...")

    image_paths = sorted(
        path
        for path in IMAGE_FOLDER.iterdir()
        if path.is_file()
        and path.suffix.lower() in {
            ".png", ".jpg", ".jpeg",
            ".bmp", ".tif", ".tiff", ".webp"
        }
    )

    if not image_paths:
        print("No images found.")
        return

    panels = []

    for image_path in image_paths:

        try:
            # Load original image
            original = load_image(image_path)

            # Convert to grayscale
            gray = to_grayscale(original)

            # Apply adaptive threshold
            binary = apply_adaptive_threshold(
                gray,
                block_size=31,
                c_value=10
            )

            # Convert grayscale images to BGR for display
            gray_display = cv2.cvtColor(
                gray,
                cv2.COLOR_GRAY2BGR
            )

            binary_display = cv2.cvtColor(
                binary,
                cv2.COLOR_GRAY2BGR
            )

            # Add clear titles
            panels.extend([
                add_label(original, "Original Image"),
                add_label(gray_display, "Grayscale"),
                add_label(binary_display, "Binary")
            ])

            print(f"Processed: {image_path.name}")

        except (FileNotFoundError, ValueError) as error:
            print(f"Error: {error}")

    if not panels:
        print("No images were processed.")
        return

    # Resize panels to a common height
    resized_panels = []

    for panel in panels:

        height, width = panel.shape[:2]

        scale = PANEL_HEIGHT / height

        new_width = int(width * scale)

        resized = cv2.resize(
            panel,
            (new_width, PANEL_HEIGHT),
            interpolation=cv2.INTER_AREA
        )

        resized_panels.append(resized)

    # Align panel widths
    max_width = max(
        panel.shape[1] for panel in resized_panels
    )

    aligned_panels = []

    for panel in resized_panels:

        if panel.shape[1] < max_width:

            extra = np.full(
                (
                    PANEL_HEIGHT,
                    max_width - panel.shape[1],
                    3
                ),
                255,
                dtype=np.uint8
            )

            panel = np.hstack((panel, extra))

        aligned_panels.append(panel)

    # Create separator
    separator = np.full(
        (PANEL_HEIGHT, GAP, 3),
        220,
        dtype=np.uint8
    )

    # Build rows: three panels per row
    rows = []

    for i in range(0, len(aligned_panels), 3):

        row_panels = aligned_panels[i:i + 3]

        row = row_panels[0]

        for panel in row_panels[1:]:

            row = np.hstack(
                (row, separator, panel)
            )

        rows.append(row)

    # Combine rows vertically
    comparison = rows[0]

    for row in rows[1:]:

        vertical_separator = np.full(
            (GAP, comparison.shape[1], 3),
            220,
            dtype=np.uint8
        )

        comparison = np.vstack(
            (comparison, vertical_separator, row)
        )

    # Fit the complete image inside the screen
    height, width = comparison.shape[:2]

    scale = min(
        WINDOW_WIDTH / width,
        WINDOW_HEIGHT / height,
        1.0
    )

    if scale < 1:

        comparison = cv2.resize(
            comparison,
            (
                int(width * scale),
                int(height * scale)
            ),
            interpolation=cv2.INTER_AREA
        )

    # Display result
    cv2.namedWindow(
        "Preprocessing Comparison",
        cv2.WINDOW_NORMAL
    )

    cv2.imshow(
        "Preprocessing Comparison",
        comparison
    )

    cv2.resizeWindow(
        "Preprocessing Comparison",
        comparison.shape[1],
        comparison.shape[0]
    )

    print("\nPress any key on the image window to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
