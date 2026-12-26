"""Grid-region detection, perspective rectification, and dynamic cell-layout inference.

The detector does not assume a fixed number of rows or columns. It uses
letter-like component centers, regular lattice fitting, cell occupancy, and
multiple illumination-aware threshold masks to estimate the grid geometry.
"""

from dataclasses import dataclass

import cv2
import numpy as np


MIN_GRID_SIZE = 4
MAX_GRID_SIZE = 32


@dataclass(frozen=True)
class GridLayout:
    """Inferred grid geometry in pixels of the rectified image."""

    rows: int
    cols: int
    x_edges: tuple
    y_edges: tuple
    score: float
    x_spacing: float
    y_spacing: float
    component_count: int = 0
    occupancy: float = 1.0
    x_coverage: float = 1.0
    y_coverage: float = 1.0


def _as_gray(image):
    """Convert a supported image array to grayscale."""

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Expected a non-empty image array.")

    if image.ndim == 2:
        gray = image.copy()

    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

    else:
        raise ValueError(
            "Unsupported image shape. Expected grayscale, BGR, or BGRA."
        )

    if gray.dtype != np.uint8:
        gray = cv2.normalize(
            gray,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        ).astype(np.uint8)

    return gray


def order_points(points):
    """Order four convex corners clockwise, starting at top-left."""

    points = np.asarray(points, dtype=np.float32)

    if points.shape != (4, 2):
        raise ValueError("order_points expects exactly four 2D points.")

    unique_points = np.unique(points, axis=0)

    if len(unique_points) != 4:
        raise ValueError("The quadrilateral contains duplicate corner points.")

    center = np.mean(unique_points, axis=0)

    angles = np.arctan2(
        unique_points[:, 1] - center[1],
        unique_points[:, 0] - center[0],
    )

    ordered = unique_points[np.argsort(angles)]

    start_index = int(np.argmin(ordered.sum(axis=1)))

    ordered = np.roll(
        ordered,
        -start_index,
        axis=0,
    )

    signed_area = 0.0

    for index in range(4):
        x1, y1 = ordered[index]
        x2, y2 = ordered[(index + 1) % 4]
        signed_area += x1 * y2 - x2 * y1

    if signed_area < 0:
        ordered = ordered[::-1]

        start_index = int(np.argmin(ordered.sum(axis=1)))

        ordered = np.roll(
            ordered,
            -start_index,
            axis=0,
        )

    contour = ordered.reshape(
        -1, 1, 2
    ).astype(np.int32)

    if not cv2.isContourConvex(contour):
        raise ValueError(
            "Detected corner points do not form a convex quadrilateral."
        )

    area = abs(
        float(cv2.contourArea(contour))
    )

    if area < 100:
        raise ValueError("Detected quadrilateral is too small.")

    return ordered.astype(np.float32)


def rectify_grid(
    image,
    corners,
    return_transform=False,
    assume_ordered=False,
):
    """Correct perspective using four ordered corners."""

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Expected a non-empty image array.")

    if assume_ordered:
        corners = np.asarray(corners, dtype=np.float32)
    else:
        corners = order_points(corners)

    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("corners must contain four finite 2D points.")

    contour = np.round(
        corners
    ).astype(
        np.int32
    ).reshape(-1, 1, 2)

    if not cv2.isContourConvex(contour):
        raise ValueError("corners must form a convex quadrilateral.")

    top_left, top_right, bottom_right, bottom_left = corners

    width_top = np.linalg.norm(
        top_right - top_left
    )

    width_bottom = np.linalg.norm(
        bottom_right - bottom_left
    )

    height_left = np.linalg.norm(
        bottom_left - top_left
    )

    height_right = np.linalg.norm(
        bottom_right - top_right
    )

    output_width = int(
        round(max(width_top, width_bottom))
    )

    output_height = int(
        round(max(height_left, height_right))
    )

    if output_width < 2 or output_height < 2:
        raise ValueError("Invalid rectified grid dimensions.")

    destination_points = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(
        corners.astype(np.float32),
        destination_points,
    )

    if (
        not np.isfinite(matrix).all()
        or abs(float(np.linalg.det(matrix))) < 1e-12
    ):
        raise ValueError("Could not compute a valid perspective transform.")

    warped = cv2.warpPerspective(
        image,
        matrix,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if not return_transform:
        return warped

    inverse_matrix = np.linalg.inv(matrix)

    return warped, matrix, inverse_matrix


def _rectify_small(image, corners, max_side=480):
    """Cheap rectification used only to score candidate quadrilaterals."""

    corners = order_points(corners)

    top_left, top_right, bottom_right, bottom_left = corners

    width = max(
        np.linalg.norm(top_right - top_left),
        np.linalg.norm(bottom_right - bottom_left),
    )

    height = max(
        np.linalg.norm(bottom_left - top_left),
        np.linalg.norm(bottom_right - top_right),
    )

    if width < 2 or height < 2:
        raise ValueError("Invalid grid dimensions.")

    scale = min(
        1.0,
        max_side / max(width, height),
    )

    output_width = max(
        2,
        int(round(width * scale)),
    )

    output_height = max(
        2,
        int(round(height * scale)),
    )

    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )

    matrix = cv2.getPerspectiveTransform(
        corners.astype(np.float32),
        destination,
    )

    return cv2.warpPerspective(
        image,
        matrix,
        (output_width, output_height),
        flags=(
            cv2.INTER_AREA
            if scale < 1.0
            else cv2.INTER_LINEAR
        ),
        borderMode=cv2.BORDER_REPLICATE,
    )


# ============================================================
# THRESHOLDING AND GRID-LINE DETECTION
# ============================================================

def _threshold_variants(image):
    """Produce dark-ink masks robust to uneven illumination and mild shadows."""

    gray = _as_gray(image)

    min_dimension = min(gray.shape)

    blurred = cv2.GaussianBlur(
        gray,
        (5, 5),
        0,
    )

    block_size = max(
        15,
        min(51, (min_dimension // 16) | 1),
    )

    if block_size % 2 == 0:
        block_size += 1

    largest_odd = (
        min_dimension
        if min_dimension % 2
        else min_dimension - 1
    )

    block_size = min(
        block_size,
        largest_odd,
    )

    masks = {}

    if block_size >= 3:

        masks["adaptive"] = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            9,
        )

    masks["otsu"] = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )[1]

    # Normalize slow illumination changes before thresholding.
    sigma = max(
        5.0,
        min_dimension * 0.045,
    )

    background = cv2.GaussianBlur(
        gray,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
    )

    corrected = cv2.divide(
        gray,
        np.maximum(background, 1),
        scale=255,
    )

    corrected = cv2.normalize(
        corrected,
        None,
        0,
        255,
        cv2.NORM_MINMAX,
    ).astype(np.uint8)

    corrected = cv2.GaussianBlur(
        corrected,
        (3, 3),
        0,
    )

    if block_size >= 3:

        masks["illumination_adaptive"] = cv2.adaptiveThreshold(
            corrected,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            7,
        )

    else:

        masks["illumination_otsu"] = cv2.threshold(
            corrected,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

    return masks


def _line_mask(gray, length):
    """Detect long horizontal/vertical grid borders without deleting letters."""

    gray = _as_gray(gray)

    length = max(
        9,
        int(round(length)),
    )

    inverted = 255 - cv2.GaussianBlur(
        gray,
        (3, 3),
        0,
    )

    horizontal = cv2.morphologyEx(
        inverted,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (length, 1),
        ),
    )

    vertical = cv2.morphologyEx(
        inverted,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1, length),
        ),
    )

    response = np.maximum(
        horizontal,
        vertical,
    )

    threshold_value, _ = cv2.threshold(
        inverted,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    threshold_value = max(
        8.0,
        float(threshold_value) * 0.45,
    )

    mask = (
        response >= threshold_value
    ).astype(np.uint8) * 255

    return cv2.dilate(
        mask,
        np.ones((3, 3), np.uint8),
    )


# ============================================================
# LETTER COMPONENT CENTERS
# ============================================================

def _letter_center_sets(warped):
    """Return normalized center arrays of letter-sized connected components."""

    gray = _as_gray(warped)

    height, width = gray.shape[:2]
    image_area = height * width

    if min(height, width) < 24:
        return []

    lines = _line_mask(
        gray,
        0.25 * min(height, width),
    )

    if np.count_nonzero(lines) > 0.30 * lines.size:
        lines = np.zeros_like(lines)

    center_sets = []

    for binary in _threshold_variants(gray).values():

        binary = cv2.bitwise_and(
            binary,
            cv2.bitwise_not(lines),
        )

        count, _, stats, centers = cv2.connectedComponentsWithStats(
            binary,
            connectivity=8,
        )

        min_area = max(
            3,
            int(image_area * 0.000003),
        )

        max_area = image_area * 0.015

        kept = []

        for index in range(1, count):

            x = int(stats[index, cv2.CC_STAT_LEFT])
            y = int(stats[index, cv2.CC_STAT_TOP])
            comp_width = int(stats[index, cv2.CC_STAT_WIDTH])
            comp_height = int(stats[index, cv2.CC_STAT_HEIGHT])
            area = int(stats[index, cv2.CC_STAT_AREA])

            if area < min_area or area > max_area:
                continue

            if (
                comp_width > width * 0.22
                or comp_height > height * 0.22
            ):
                continue

            touches_border = (
                x <= 0
                or y <= 0
                or x + comp_width >= width
                or y + comp_height >= height
            )

            if touches_border and (
                comp_width > width * 0.10
                or comp_height > height * 0.10
            ):
                continue

            kept.append((
                centers[index][0],
                centers[index][1],
                comp_height,
            ))

        if len(kept) < 8:
            continue

        data = np.asarray(
            kept,
            dtype=np.float64,
        )

        heights = data[:, 2]

        tall = heights[
            heights >= 0.015 * height
        ]

        if len(tall) >= 8:

            bins = np.arange(
                0,
                tall.max() + 3,
                2.0,
            )

            hist, edges = np.histogram(
                tall,
                bins=bins,
            )

            peak = int(np.argmax(hist))

            mode_height = 0.5 * (
                edges[peak] + edges[peak + 1]
            )

            keep = (
                (heights >= 0.55 * mode_height)
                & (heights <= 1.6 * mode_height)
            )

            data = data[keep]

        if len(data) < 8:
            continue

        normalized = np.column_stack((
            data[:, 0] / max(width - 1, 1),
            data[:, 1] / max(height - 1, 1),
        )).astype(np.float32)

        center_sets.append(normalized)

    return center_sets


def _analyze_letter_centers(warped):
    """Return the largest center set for backwards compatibility."""

    sets = _letter_center_sets(warped)

    if not sets:
        return np.empty(
            (0, 2),
            dtype=np.float32,
        )

    return max(
        sets,
        key=len,
    )


# ============================================================
# REGULAR GRID FITTING
# ============================================================

def _fit_axis(positions, cell_count):
    """Fit a regular sequence of cell centers to normalized positions."""

    positions = np.asarray(
        positions,
        dtype=np.float64,
    )

    positions = positions[
        np.isfinite(positions)
    ]

    n = int(cell_count)

    if len(positions) < max(10, n):
        return None

    nominal = 1.0 / n

    spacings = np.linspace(
        nominal * 0.72,
        nominal * 1.08,
        25,
    )

    first_min = spacings * 0.5

    first_max = (
        1.0 - (n - 0.5) * spacings
    )

    usable = first_max >= first_min

    if not np.any(usable):
        return None

    spacings = spacings[usable]
    first_min = first_min[usable]
    first_max = first_max[usable]

    ramp = np.linspace(
        0.0,
        1.0,
        31,
    )

    firsts = (
        first_min[:, None]
        + (first_max - first_min)[:, None] * ramp[None, :]
    )

    spacing_grid = np.repeat(
        spacings,
        len(ramp),
    )

    first_grid = firsts.reshape(-1)

    hypothesis_count = len(spacing_grid)

    indices = np.rint(
        (positions[None, :] - first_grid[:, None])
        / spacing_grid[:, None]
    ).astype(np.int64)

    valid = (
        (indices >= 0)
        & (indices < n)
    )

    predicted = (
        first_grid[:, None]
        + indices * spacing_grid[:, None]
    )

    residuals = (
        np.abs(positions[None, :] - predicted)
        / spacing_grid[:, None]
    )

    inliers = (
        valid
        & (residuals <= 0.38)
    )

    inlier_count = inliers.sum(axis=1)

    enough = (
        inlier_count >= max(8, n // 2)
    )

    inlier_ratio = (
        inliers.sum(axis=1)
        / max(1, len(positions))
    )

    flat_indices = (
        np.arange(hypothesis_count)[:, None] * n
        + np.where(inliers, indices, 0)
    )

    counts = np.bincount(
        flat_indices[inliers],
        minlength=hypothesis_count * n,
    ).reshape(
        hypothesis_count,
        n,
    ).astype(np.float64)

    coverage = (
        (counts > 0).sum(axis=1) / n
    )

    totals = np.maximum(
        counts.sum(axis=1, keepdims=True),
        1.0,
    )

    probabilities = counts / totals

    with np.errstate(divide="ignore", invalid="ignore"):

        entropy_terms = np.where(
            probabilities > 0,
            probabilities * np.log(
                np.maximum(probabilities, 1e-12)
            ),
            0.0,
        )

    entropy = (
        -entropy_terms.sum(axis=1)
        / max(np.log(n), 1e-8)
    )

    alignment = np.where(
        inliers,
        np.exp(
            -4.0 * (residuals / 0.38) ** 2
        ),
        0.0,
    ).sum(axis=1) / np.maximum(
        inlier_count,
        1,
    )

    span_ratio = n * spacing_grid

    span_quality = np.clip(
        (span_ratio - 0.60) / 0.35,
        0.0,
        1.0,
    )

    span_quality = np.where(
        span_ratio > 1.02,
        span_quality * np.exp(
            -(span_ratio - 1.02) * 8.0
        ),
        span_quality,
    )

    left_margin = (
        first_grid - spacing_grid * 0.5
    )

    right_margin = (
        1.0
        - (
            first_grid
            + (n - 0.5) * spacing_grid
        )
    )

    margin_balance = np.exp(
        -np.abs(left_margin - right_margin) / 0.25
    )

    score = (
        0.38 * inlier_ratio
        + 0.22 * coverage
        + 0.12 * entropy
        + 0.13 * alignment
        + 0.10 * span_quality
        + 0.05 * margin_balance
    )

    score = np.where(
        enough,
        score,
        -np.inf,
    )

    best_index = int(
        np.argmax(score)
    )

    if not np.isfinite(score[best_index]):
        return None

    first_center = float(
        first_grid[best_index]
    )

    spacing = float(
        spacing_grid[best_index]
    )

    # Refine the lattice using robust inliers.
    for _ in range(3):

        indices = np.rint(
            (positions - first_center) / spacing
        ).astype(np.int64)

        residual = np.abs(
            positions - (first_center + indices * spacing)
        ) / spacing

        keep = (
            (indices >= 0)
            & (indices < n)
            & (residual <= 0.30)
        )

        if (
            np.count_nonzero(keep) < max(8, n // 2)
            or len(np.unique(indices[keep])) < 3
        ):
            break

        slope, intercept = np.polyfit(
            indices[keep],
            positions[keep],
            1,
        )

        if not (
            0.6 * nominal
            <= slope
            <= 1.2 * nominal
        ):
            break

        spacing = float(slope)
        first_center = float(intercept)

    return {
        "first_center": first_center,
        "spacing": spacing,
        "score": float(score[best_index]),
        "inlier_ratio": float(inlier_ratio[best_index]),
        "coverage": float(coverage[best_index]),
    }


def _find_best_grid_fit(
    centers,
    warped_shape,
    min_grid_size=MIN_GRID_SIZE,
    max_grid_size=MAX_GRID_SIZE,
):
    """Find dynamic rows/columns and measure the 2D cell occupancy."""

    centers = np.asarray(
        centers,
        dtype=np.float32,
    )

    if (
        centers.ndim != 2
        or centers.shape[1] != 2
        or len(centers) < 20
    ):
        return None

    height, width = warped_shape[:2]

    if height < 2 or width < 2:
        return None

    x_fits = {}
    y_fits = {}

    for count in range(
        min_grid_size,
        max_grid_size + 1,
    ):

        x_fit = _fit_axis(
            centers[:, 0],
            count,
        )

        y_fit = _fit_axis(
            centers[:, 1],
            count,
        )

        if x_fit is not None:
            x_fits[count] = x_fit

        if y_fit is not None:
            y_fits[count] = y_fit

    best = None

    for cols, x_fit in x_fits.items():

        for rows, y_fit in y_fits.items():

            physical_x = (
                x_fit["spacing"] * width
            )

            physical_y = (
                y_fit["spacing"] * height
            )

            if min(physical_x, physical_y) <= 0:
                continue

            cell_ratio = physical_x / physical_y

            # This checks approximate cell shape, not a fixed grid size.
            if not 0.68 <= cell_ratio <= 1.47:
                continue

            shape_score = float(
                np.exp(-abs(np.log(cell_ratio)))
            )

            x_indices = np.rint(
                (centers[:, 0] - x_fit["first_center"])
                / x_fit["spacing"]
            ).astype(np.int64)

            y_indices = np.rint(
                (centers[:, 1] - y_fit["first_center"])
                / y_fit["spacing"]
            ).astype(np.int64)

            inside = (
                (x_indices >= 0)
                & (x_indices < cols)
                & (y_indices >= 0)
                & (y_indices < rows)
            )

            if np.count_nonzero(inside) < 12:
                continue

            cell_ids = (
                y_indices[inside] * cols
                + x_indices[inside]
            )

            occupied_cells = len(
                np.unique(cell_ids)
            )

            occupancy = (
                occupied_cells / float(rows * cols)
            )

            # Reject hypotheses supported by too few cells.
            if occupancy < 0.30:
                continue

            score = (
                0.34 * x_fit["score"]
                + 0.34 * y_fit["score"]
                + 0.12 * shape_score
                + 0.20 * occupancy
            )

            if rows == cols:
                score += 0.005

            candidate = {
                "rows": rows,
                "cols": cols,
                "x_fit": x_fit,
                "y_fit": y_fit,
                "score": float(score),
                "component_count": int(len(centers)),
                "occupancy": float(occupancy),
            }

            if best is None or candidate["score"] > best["score"]:
                best = candidate

    return best


def _score_centers(centers, warped_shape):
    """Return the best square-cell lattice score for normalized centers."""

    fit = _find_best_grid_fit(
        centers,
        warped_shape,
    )

    if fit is None:
        return -1.0

    return float(fit["score"])


def _analyze_grid(warped):
    """Return the best geometric analysis among threshold variants."""

    best = None

    for centers in _letter_center_sets(warped):

        fit = _find_best_grid_fit(
            centers,
            warped.shape,
        )

        if fit is not None and (
            best is None
            or fit["score"] > best["score"]
        ):
            best = fit

    return best


def _score_grid(warped):
    """Rank a candidate by lattice regularity and 2D occupancy."""

    fit = _analyze_grid(warped)

    if fit is None:
        return -1.0

    return float(fit["score"])


# ============================================================
# QUADRILATERAL CANDIDATE EXTRACTION
# ============================================================

def _extract_candidates(image):
    """Find plausible convex quadrilaterals from multiple threshold masks."""

    gray = _as_gray(image)

    image_height, image_width = gray.shape
    image_area = image_height * image_width

    if min(image_height, image_width) < 20:
        return []

    candidates = []

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (3, 3),
    )

    for binary in _threshold_variants(gray).values():

        closed = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
        )

        contours, _ = cv2.findContours(
            closed,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < image_area * 0.008:
                continue

            perimeter = cv2.arcLength(
                contour,
                True,
            )

            if perimeter <= 0:
                continue

            for epsilon_ratio in (0.015, 0.02, 0.03):

                approximation = cv2.approxPolyDP(
                    contour,
                    epsilon_ratio * perimeter,
                    True,
                )

                if len(approximation) != 4:
                    continue

                if not cv2.isContourConvex(approximation):
                    continue

                try:
                    corners = order_points(
                        approximation.reshape(4, 2)
                    )
                except ValueError:
                    continue

                side_lengths = [
                    np.linalg.norm(
                        corners[(index + 1) % 4] - corners[index]
                    )
                    for index in range(4)
                ]

                if min(side_lengths) < 20:
                    continue

                _, _, box_width, box_height = cv2.boundingRect(
                    corners.astype(np.int32)
                )

                if box_width <= 0 or box_height <= 0:
                    continue

                aspect = box_width / float(box_height)

                # Rectangular grids are allowed. Cell squareness is checked
                # later using the inferred lattice.
                if not 0.22 <= aspect <= 4.5:
                    continue

                candidates.append(
                    (float(area), corners)
                )

                break

    candidates.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    unique = []

    diagonal = float(
        np.hypot(image_width, image_height)
    )

    duplicate_tolerance = max(
        3.0,
        diagonal * 0.008,
    )

    for area, corners in candidates:

        is_duplicate = False

        for _, existing in unique:

            mean_distance = float(
                np.mean(
                    np.linalg.norm(
                        corners - existing,
                        axis=1,
                    )
                )
            )

            if mean_distance < duplicate_tolerance:
                is_duplicate = True
                break

        if not is_duplicate:
            unique.append(
                (area, corners)
            )

    return unique[:80]


# ============================================================
# FALLBACK QUADRILATERAL FROM LETTERS
# ============================================================

def _largest_quad(points):
    """Four hull vertices spanning the largest area."""

    hull = cv2.convexHull(
        points.astype(np.float32)
    ).reshape(-1, 2)

    if len(hull) < 4:
        return None

    if len(hull) > 28:
        step = int(np.ceil(len(hull) / 28))
        hull = hull[::step]

    best_area = -1.0
    best = None

    count = len(hull)

    for a in range(count - 3):

        for b in range(a + 1, count - 2):

            for c in range(b + 1, count - 1):

                for d in range(c + 1, count):

                    quad = hull[[a, b, c, d]]

                    area = cv2.contourArea(
                        quad.astype(np.float32)
                    )

                    if area > best_area:
                        best_area = area
                        best = quad

    return best


def _corners_from_letters(image, max_side=800):
    """Fallback region detection from a dense cluster of letter-like blobs."""

    gray = _as_gray(image)

    height, width = gray.shape[:2]

    scale = min(
        1.0,
        max_side / max(height, width),
    )

    small = (
        cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else gray
    )

    sh, sw = small.shape[:2]

    best = None

    for binary in _threshold_variants(small).values():

        count, _, stats, centers = cv2.connectedComponentsWithStats(
            binary,
            connectivity=8,
        )

        components = []

        for index in range(1, count):

            x, y, comp_width, comp_height, area = (
                int(value)
                for value in stats[index]
            )

            if area < 12 or area > 0.01 * sh * sw:
                continue

            if (
                x <= 0
                or y <= 0
                or x + comp_width >= sw
                or y + comp_height >= sh
            ):
                continue

            if not 0.25 <= comp_height / max(comp_width, 1) <= 6.0:
                continue

            components.append((
                centers[index][0],
                centers[index][1],
                comp_height,
            ))

        if len(components) < 16:
            continue

        data = np.asarray(
            components,
            dtype=np.float64,
        )

        hist, edges = np.histogram(
            data[:, 2],
            bins=np.arange(
                0,
                data[:, 2].max() + 3,
                2.0,
            ),
        )

        if len(hist) == 0:
            continue

        peak = int(np.argmax(hist))

        mode_height = 0.5 * (
            edges[peak] + edges[peak + 1]
        )

        keep = (
            (data[:, 2] >= 0.6 * mode_height)
            & (data[:, 2] <= 1.5 * mode_height)
        )

        data = data[keep]

        if len(data) < 16:
            continue

        points = data[:, :2]

        link_distance = 2.4 * mode_height

        point_count = len(points)

        parent = list(range(point_count))

        def find(index):

            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]

            return index

        distances = np.linalg.norm(
            points[:, None, :] - points[None, :, :],
            axis=2,
        )

        for i in range(point_count):

            neighbors = np.nonzero(
                distances[i] < link_distance
            )[0]

            for j in neighbors:

                if j > i:
                    parent[find(i)] = find(j)

        roots = np.array([
            find(i)
            for i in range(point_count)
        ])

        labels, sizes = np.unique(
            roots,
            return_counts=True,
        )

        main_label = labels[
            int(np.argmax(sizes))
        ]

        cluster = points[
            roots == main_label
        ]

        if len(cluster) < 16:
            continue

        cluster_mask = roots == main_label

        sub_distances = distances[
            np.ix_(cluster_mask, cluster_mask)
        ]

        np.fill_diagonal(
            sub_distances,
            np.inf,
        )

        spacing = float(
            np.median(
                sub_distances.min(axis=1)
            )
        )

        if best is None or len(cluster) > len(best[0]):
            best = (
                cluster,
                spacing,
            )

    if best is None:
        raise ValueError(
            "Could not detect any possible grid region."
        )

    cluster, spacing = best

    quad = _largest_quad(cluster)

    if quad is None:
        raise ValueError(
            "Could not detect any possible grid region."
        )

    center = quad.mean(axis=0)
    direction = quad - center

    norms = np.maximum(
        np.linalg.norm(
            direction,
            axis=1,
            keepdims=True,
        ),
        1e-6,
    )

    expanded = (
        quad
        + direction / norms * (0.72 * spacing)
    )

    expanded = expanded / scale

    expanded[:, 0] = np.clip(
        expanded[:, 0],
        0,
        width - 1,
    )

    expanded[:, 1] = np.clip(
        expanded[:, 1],
        0,
        height - 1,
    )

    return order_points(expanded)


# ============================================================
# GRID DETECTION
# ============================================================

def _detect_by_frame(image):
    """Quadrilateral-based detection ranked by regular grid evidence."""

    candidates = _extract_candidates(image)

    if not candidates:
        raise ValueError(
            "Could not detect any possible grid region."
        )

    evaluated = []

    for area, corners in candidates:

        try:
            warped = _rectify_small(
                image,
                corners,
            )

            if min(warped.shape[:2]) < 40:
                continue

            fit = _analyze_grid(warped)

            if fit is None:
                continue

            if (
                fit["score"] < 0.42
                or fit["occupancy"] < 0.38
            ):
                continue

            height, width = warped.shape[:2]

            cell_width = width / max(1, fit["cols"])
            cell_height = height / max(1, fit["rows"])

            cell_ratio = cell_width / max(cell_height, 1e-6)

            shape_score = float(
                np.exp(-abs(np.log(cell_ratio)))
            )

            final_score = (
                0.88 * fit["score"]
                + 0.12 * shape_score
            )

            evaluated.append({
                "score": float(final_score),
                "area": float(area),
                "corners": corners,
                "fit": fit,
            })

        except (
            cv2.error,
            ValueError,
            np.linalg.LinAlgError,
        ):
            continue

    if not evaluated:
        raise ValueError(
            "No candidate contains enough regular letter-like structure."
        )

    evaluated.sort(
        key=lambda item: (
            item["score"],
            item["fit"]["occupancy"],
            item["fit"]["component_count"],
        ),
        reverse=True,
    )

    best = evaluated[0]

    # Nested quadrilaterals with nearly equal scores: prefer the tighter
    # region only when the lattice evidence is effectively equivalent.
    near_ties = [
        item
        for item in evaluated
        if best["score"] - item["score"] <= 0.012
    ]

    if len(near_ties) > 1:
        best = min(
            near_ties,
            key=lambda item: item["area"],
        )

    if best["score"] < 0.42:
        raise ValueError(
            "Grid detection confidence is too low."
        )

    return best["corners"].astype(np.float32)


def detect_grid_corners(image):
    """Detect the most plausible outer word-search region."""

    _as_gray(image)

    frame_error = None

    try:
        return _detect_by_frame(image)

    except ValueError as error:
        frame_error = error

    try:
        corners = _corners_from_letters(image)

        warped = _rectify_small(
            image,
            corners,
        )

        fit = _analyze_grid(warped)

        if (
            fit is None
            or fit["score"] < 0.45
            or fit["occupancy"] < 0.40
        ):
            raise ValueError(
                "Letter-cluster region does not contain a reliable grid."
            )

        return corners.astype(np.float32)

    except (
        ValueError,
        cv2.error,
        np.linalg.LinAlgError,
    ) as fallback_error:

        raise ValueError(
            "Could not detect a reliable grid. "
            f"Frame detector: {frame_error}; "
            f"letter fallback: {fallback_error}"
        ) from fallback_error


# ============================================================
# GRID LAYOUT INFERENCE
# ============================================================

def infer_grid_layout(
    warped,
    min_grid_size=MIN_GRID_SIZE,
    max_grid_size=MAX_GRID_SIZE,
):
    """Infer dynamic rows, columns, and cell boundaries.

    Rows and columns are estimated independently. No fixed grid dimension
    is assumed. The score and occupancy are geometric quality measures,
    not probabilities.
    """

    _as_gray(warped)

    if not (
        isinstance(min_grid_size, int)
        and isinstance(max_grid_size, int)
    ):
        raise ValueError(
            "Grid-size limits must be integers."
        )

    if min_grid_size < 2 or max_grid_size < min_grid_size:
        raise ValueError(
            "Invalid grid-size range."
        )

    best = None

    for centers in _letter_center_sets(warped):

        fit = _find_best_grid_fit(
            centers,
            warped.shape,
            min_grid_size,
            max_grid_size,
        )

        if fit is not None and (
            best is None
            or fit["score"] > best["score"]
        ):
            best = fit

    if best is None:
        raise ValueError(
            "Could not infer a grid layout: "
            "not enough reliable foreground components."
        )

    if best["score"] < 0.42:
        raise ValueError(
            f"Grid-layout score is too low ({best['score']:.3f})."
        )

    if best["occupancy"] < 0.40:
        raise ValueError(
            "Grid cell occupancy is too low "
            f"({best['occupancy']:.3f})."
        )

    height, width = warped.shape[:2]

    rows = int(best["rows"])
    cols = int(best["cols"])

    x_fit = best["x_fit"]
    y_fit = best["y_fit"]

    x_start = (
        x_fit["first_center"]
        - 0.5 * x_fit["spacing"]
    ) * (width - 1)

    x_end = (
        x_fit["first_center"]
        + (cols - 0.5) * x_fit["spacing"]
    ) * (width - 1)

    y_start = (
        y_fit["first_center"]
        - 0.5 * y_fit["spacing"]
    ) * (height - 1)

    y_end = (
        y_fit["first_center"]
        + (rows - 0.5) * y_fit["spacing"]
    ) * (height - 1)

    x_edges = np.linspace(
        x_start,
        x_end,
        cols + 1,
    )

    y_edges = np.linspace(
        y_start,
        y_end,
        rows + 1,
    )

    x_edges = np.clip(
        x_edges,
        0,
        width - 1,
    )

    y_edges = np.clip(
        y_edges,
        0,
        height - 1,
    )

    if (
        np.any(np.diff(x_edges) < 2)
        or np.any(np.diff(y_edges) < 2)
    ):
        raise ValueError(
            "Inferred cells are too small for this image resolution."
        )

    return GridLayout(
        rows=rows,
        cols=cols,
        x_edges=tuple(
            float(value)
            for value in x_edges
        ),
        y_edges=tuple(
            float(value)
            for value in y_edges
        ),
        score=float(best["score"]),
        x_spacing=float(
            x_fit["spacing"] * width
        ),
        y_spacing=float(
            y_fit["spacing"] * height
        ),
        component_count=int(best["component_count"]),
        occupancy=float(best["occupancy"]),
        x_coverage=float(x_fit["coverage"]),
        y_coverage=float(y_fit["coverage"]),
    )


# ============================================================
# GRID-LINE REMOVAL
# ============================================================

def strip_grid_lines(warped, layout):
    """Remove long printed cell borders while preserving letter strokes."""

    gray = _as_gray(warped)

    length = 0.75 * min(
        layout.x_spacing,
        layout.y_spacing,
    )

    lines = _line_mask(
        gray,
        length,
    )

    if np.count_nonzero(lines) == 0:
        return warped

    # Avoid inpainting when the mask would erase a large share of the image.
    if np.count_nonzero(lines) > 0.25 * lines.size:
        return warped

    if warped.ndim == 3 and warped.shape[2] == 4:
        source = cv2.cvtColor(
            warped,
            cv2.COLOR_BGRA2BGR,
        )
    else:
        source = warped

    return cv2.inpaint(
        source,
        lines,
        3,
        cv2.INPAINT_TELEA,
    )


# ============================================================
# VISUALIZATION
# ============================================================

def draw_grid_layout(
    image,
    layout,
    color=(0, 190, 0),
    thickness=2,
):
    """Return a BGR copy of image with inferred cell boundaries drawn."""

    if not isinstance(layout, GridLayout):
        raise TypeError(
            "layout must be a GridLayout returned by infer_grid_layout()."
        )

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError(
            "Expected a non-empty image array."
        )

    if image.ndim == 2:

        output = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2BGR,
        )

    elif image.ndim == 3 and image.shape[2] == 4:

        output = cv2.cvtColor(
            image,
            cv2.COLOR_BGRA2BGR,
        )

    elif image.ndim == 3 and image.shape[2] == 3:

        output = image.copy()

    else:
        raise ValueError(
            "Unsupported image shape for drawing."
        )

    height, width = output.shape[:2]

    for x in layout.x_edges:

        px = int(
            np.clip(round(x), 0, width - 1)
        )

        cv2.line(
            output,
            (px, 0),
            (px, height - 1),
            color,
            thickness,
        )

    for y in layout.y_edges:

        py = int(
            np.clip(round(y), 0, height - 1)
        )

        cv2.line(
            output,
            (0, py),
            (width - 1, py),
            color,
            thickness,
        )

    label = (
        f"{layout.rows}x{layout.cols} | fit={layout.score:.3f}"
    )

    cv2.rectangle(
        output,
        (5, 5),
        (220, 32),
        (255, 255, 255),
        -1,
    )

    cv2.putText(
        output,
        label,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )

    return output


# ============================================================
# CELL EXTRACTION
# ============================================================

def extract_cells(image, layout, margin=0.04):
    """Extract cells row-by-row; returns a nested list [row][column]."""

    if not isinstance(layout, GridLayout):
        raise TypeError(
            "layout must be a GridLayout returned by infer_grid_layout()."
        )

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError(
            "Expected a non-empty image array."
        )

    if not isinstance(margin, (int, float)) or not 0 <= margin < 0.25:
        raise ValueError(
            "margin must be a number in the range [0, 0.25)."
        )

    height, width = image.shape[:2]

    if (
        len(layout.x_edges) != layout.cols + 1
        or len(layout.y_edges) != layout.rows + 1
    ):
        raise ValueError(
            "GridLayout edge counts do not match its dimensions."
        )

    cells = []

    for row in range(layout.rows):

        row_cells = []

        for col in range(layout.cols):

            left = layout.x_edges[col]
            right = layout.x_edges[col + 1]

            top = layout.y_edges[row]
            bottom = layout.y_edges[row + 1]

            cell_width = right - left
            cell_height = bottom - top

            x0 = int(
                round(left + cell_width * margin)
            )

            x1 = int(
                round(right - cell_width * margin)
            )

            y0 = int(
                round(top + cell_height * margin)
            )

            y1 = int(
                round(bottom - cell_height * margin)
            )

            x0 = max(
                0,
                min(x0, width - 1),
            )

            y0 = max(
                0,
                min(y0, height - 1),
            )

            x1 = max(
                x0 + 1,
                min(x1, width),
            )

            y1 = max(
                y0 + 1,
                min(y1, height),
            )

            cell = image[y0:y1, x0:x1].copy()

            if cell.size == 0:
                raise ValueError(
                    f"Empty crop at row {row}, column {col}."
                )

            row_cells.append(cell)

        cells.append(row_cells)

    return cells