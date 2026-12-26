from pathlib import Path

import cv2
import numpy as np


CANVAS_SIZE = 64
GLYPH_SIZE = 48

TEMPLATES_PATH = Path("templates") / "templates.npz"


def _remove_long_runs(binary, fraction=0.85):
    """Delete ink runs spanning almost the whole crop (leftover cell borders)."""

    h, w = binary.shape

    kh = max(3, int(round(h * fraction)))
    kw = max(3, int(round(w * fraction)))

    vertical = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, kh)),
    )
    horizontal = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kw, 1)),
    )

    runs = cv2.dilate(
        cv2.bitwise_or(vertical, horizontal),
        np.ones((3, 3), np.uint8),
    )

    return cv2.bitwise_and(binary, cv2.bitwise_not(runs))


def _select_glyph_components(binary):
    """Keep only the components that belong to the letter in the middle.

    - components touching the crop border are neighbours' ink or cell borders
    - tiny specks (noise) are dropped
    If nothing survives, fall back to the largest component.
    """

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    if count <= 1:
        return None

    h, w = binary.shape

    inner = []
    every = []

    for i in range(1, count):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        cw = stats[i, cv2.CC_STAT_WIDTH]
        ch = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        every.append((i, area))

        touches = x <= 0 or y <= 0 or x + cw >= w or y + ch >= h

        if not touches:
            inner.append((i, area))

    pool = inner if inner else [max(every, key=lambda item: item[1])]

    biggest = max(area for _, area in pool)

    keep = [i for i, area in pool if area >= 0.12 * biggest]

    return np.isin(labels, keep).astype(np.uint8) * 255


def normalize_glyph(image, canvas_size=CANVAS_SIZE, glyph_size=GLYPH_SIZE):
    """
    Convert a cell image into a normalized 64x64 binary glyph.

    The glyph:
    - is represented as white foreground on black background
    - ignores cell borders and ink that belongs to neighbouring cells
    - preserves its original aspect ratio
    - is centered on the output canvas
    """

    if image is None or image.size == 0:
        raise ValueError("Input image is empty.")

    if image.ndim == 3:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY,
        )
    elif image.ndim == 2:
        gray = image.copy()
    else:
        raise ValueError("Unsupported image dimensions.")

    # Dark ink -> 255.
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Light ink on a dark sheet: ink is the minority class either way.
    if np.count_nonzero(binary) > 0.5 * binary.size:
        binary = cv2.bitwise_not(binary)

    binary = _remove_long_runs(binary)

    selected = _select_glyph_components(binary)

    if selected is None:
        raise ValueError("No foreground glyph was found.")

    points = cv2.findNonZero(selected)

    x, y, width, height = cv2.boundingRect(points)

    glyph = selected[y:y + height, x:x + width]

    scale = min(glyph_size / width, glyph_size / height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    resized = cv2.resize(
        glyph, (new_width, new_height), interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)

    x_offset = (canvas_size - new_width) // 2
    y_offset = (canvas_size - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    _, canvas = cv2.threshold(canvas, 127, 255, cv2.THRESH_BINARY)

    return canvas


def normalize_glyph_soft(image, canvas_size=CANVAS_SIZE, glyph_size=GLYPH_SIZE):
    """Gray-level twin of normalize_glyph (float32 in [0, 1]).

    Geometry (which component is the letter, its bounding box, scale and
    position) is decided on the binary mask exactly as in normalize_glyph.
    The pixels themselves are kept as contrast-stretched ink darkness, so
    blur and anti-aliasing are not thrown away by hard thresholding.
    """

    if image.ndim == 3:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY,
        )
    else:
        gray = image.copy()

    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    light_ink = np.count_nonzero(binary) > 0.5 * binary.size

    if light_ink:
        binary = cv2.bitwise_not(binary)

    binary = _remove_long_runs(binary)

    selected = _select_glyph_components(binary)

    if selected is None:
        raise ValueError("No foreground glyph was found.")

    x, y, width, height = cv2.boundingRect(cv2.findNonZero(selected))

    ink = gray.astype(np.float32)

    if not light_ink:
        ink = 255.0 - ink

    # Contrast stretch on the letter's neighbourhood only.
    allowed = cv2.dilate(selected, np.ones((7, 7), np.uint8)) > 0

    values = ink[allowed]

    low, high = np.percentile(values, 5), np.percentile(values, 99)

    if high - low < 1e-3:
        raise ValueError("Flat glyph.")

    ink = np.clip((ink - low) / (high - low), 0.0, 1.0)
    ink[~allowed] = 0.0

    # Pad the box a little so blurred edges are not cut off.
    pad = 2
    y0, y1 = max(0, y - pad), min(ink.shape[0], y + height + pad)
    x0, x1 = max(0, x - pad), min(ink.shape[1], x + width + pad)

    glyph = ink[y0:y1, x0:x1]

    scale = min(glyph_size / width, glyph_size / height)

    new_width = max(1, round(glyph.shape[1] * scale))
    new_height = max(1, round(glyph.shape[0] * scale))

    resized = cv2.resize(
        glyph, (new_width, new_height), interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.float32)

    # Place so that the *letter box* (not the padding) is centered.
    cx = (canvas_size - round(width * scale)) // 2 - round((x - x0) * scale)
    cy = (canvas_size - round(height * scale)) // 2 - round((y - y0) * scale)

    for src_y in range(new_height):
        dy = cy + src_y
        if not 0 <= dy < canvas_size:
            continue
        x_lo = max(0, -cx)
        x_hi = min(new_width, canvas_size - cx)
        if x_hi > x_lo:
            canvas[dy, cx + x_lo:cx + x_hi] = resized[src_y, x_lo:x_hi]

    return canvas


def load_templates(path=TEMPLATES_PATH):
    """
    Load the generated templates from templates.npz.

    Expected arrays:
        labels: one character per template
        images: normalized 64x64 template images
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Templates file not found: {path}. "
            "Run tools.make_templates first."
        )

    data = np.load(path, allow_pickle=False)

    if "labels" not in data or "images" not in data:
        raise ValueError(
            "Invalid templates file: expected 'labels' and 'images'."
        )

    labels = data["labels"]
    images = data["images"]

    if len(labels) != len(images):
        raise ValueError("Template labels and images have different lengths.")

    if images.ndim != 3 or images.shape[1:] != (
        CANVAS_SIZE,
        CANVAS_SIZE
    ):
        raise ValueError("Templates must have dimensions 64x64.")

    templates = {}

    for label, template in zip(labels, images):
        letter = str(label)

        templates.setdefault(letter, []).append(
            template.astype(np.uint8)
        )

    return templates


BLUR_SIGMA = 1.6

# Gray-level glyph matching (robust to blur) vs hard-thresholded glyphs.
USE_SOFT_GLYPH = True


def _hog_descriptor(binary, cells=8, bins=9):
    """Return a spatial histogram of unsigned gradient orientations."""
    image = binary.astype(np.float32) / 255.0
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=False)
    angle = np.mod(angle, np.pi)

    bin_width = np.pi / bins
    fractional_bins = angle.reshape(-1) / bin_width
    lower_bins = np.floor(fractional_bins).astype(np.int32) % bins
    fractions = fractional_bins - np.floor(fractional_bins)

    height, width = image.shape
    yy, xx = np.indices((height, width))
    cell_h = max(1, height // cells)
    cell_w = max(1, width // cells)
    cell_ids = (yy // cell_h) * cells + (xx // cell_w)
    cell_ids = np.clip(cell_ids, 0, cells * cells - 1).reshape(-1)
    weights = magnitude.reshape(-1)

    lower_indices = cell_ids * bins + lower_bins
    upper_indices = cell_ids * bins + ((lower_bins + 1) % bins)

    histogram = np.bincount(
        lower_indices,
        weights=weights * (1.0 - fractions),
        minlength=cells * cells * bins,
    ).astype(np.float32)
    histogram += np.bincount(
        upper_indices,
        weights=weights * fractions,
        minlength=cells * cells * bins,
    ).astype(np.float32)

    norm = float(np.linalg.norm(histogram))
    if norm > 1e-8:
        histogram /= norm
    return histogram


def _hu_descriptor(binary):
    """Log-scaled Hu invariant moments for global shape comparison."""
    moments = cv2.moments((binary > 0).astype(np.uint8), binaryImage=True)
    hu = cv2.HuMoments(moments).reshape(-1)
    return (-np.sign(hu) * np.log10(np.abs(hu) + 1e-30)).astype(np.float32)


def _shape_features(glyph, profile_size=16):
    """Extract topology and geometric descriptors from a normalized glyph.

    The features are generic: no character-specific rules or pair lookups.
    They include enclosed holes, aspect ratio, spatial projections, HOG,
    8x8 zoning and Hu moments. Spatial descriptors use the complete normalized
    canvas so a small tail/stroke keeps its location.
    """
    if glyph is None or not isinstance(glyph, np.ndarray) or glyph.size == 0:
        raise ValueError("Cannot extract shape features from an empty glyph.")

    if glyph.ndim == 3:
        gray = cv2.cvtColor(
            glyph,
            cv2.COLOR_BGRA2GRAY if glyph.shape[2] == 4 else cv2.COLOR_BGR2GRAY,
        )
    elif glyph.ndim == 2:
        gray = glyph
    else:
        raise ValueError("Unsupported glyph dimensions.")

    binary = (gray > 0).astype(np.uint8) * 255
    points = cv2.findNonZero(binary)
    if points is None:
        raise ValueError("Glyph contains no foreground pixels.")

    x, y, width, height = cv2.boundingRect(points)
    crop = binary[y:y + height, x:x + width]

    # Count enclosed background components; padded exterior is one component.
    padded = cv2.copyMakeBorder(
        crop, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
    )
    background = cv2.bitwise_not(padded)
    component_count, _ = cv2.connectedComponents(
        background, connectivity=4
    )
    holes = max(0, int(component_count) - 2)

    aspect_ratio = float(width) / float(max(1, height))

    # Projection profiles retain more detail than a single aspect ratio.
    small = cv2.resize(
        binary, (profile_size, profile_size), interpolation=cv2.INTER_AREA
    ).astype(np.float32) / 255.0
    horizontal = small.mean(axis=1)
    vertical = small.mean(axis=0)

    horizontal_sum = float(horizontal.sum())
    vertical_sum = float(vertical.sum())
    if horizontal_sum > 1e-8:
        horizontal /= horizontal_sum
    if vertical_sum > 1e-8:
        vertical /= vertical_sum

    # 8x8 zoning keeps the spatial location of distinguishing strokes.
    zones = cv2.resize(
        binary, (8, 8), interpolation=cv2.INTER_AREA
    ).astype(np.float32).reshape(-1) / 255.0
    zone_norm = float(np.linalg.norm(zones))
    if zone_norm > 1e-8:
        zones /= zone_norm

    return {
        "holes": holes,
        "aspect_ratio": aspect_ratio,
        "horizontal": horizontal,
        "vertical": vertical,
        "hog": _hog_descriptor(binary),
        "hu": _hu_descriptor(binary),
        "zones": zones,
    }


def _cell_vector_and_shape(cell):
    """Build visual descriptors and estimate the reliability of binary shape features."""
    hard_glyph = normalize_glyph(cell)
    shape = _shape_features(hard_glyph)
    hard_vector = _descriptor(hard_glyph)

    if not USE_SOFT_GLYPH:
        shape["reliability"] = 1.0
        return hard_vector, shape

    soft_glyph = normalize_glyph_soft(cell)
    soft_vector = _descriptor(soft_glyph)

    # Agreement between hard and soft preprocessing estimates whether the
    # current glyph has stable boundaries. It controls feature fusion per cell.
    agreement = float(np.clip(
        0.5 + 0.5 * float(np.dot(hard_vector, soft_vector)),
        0.0,
        1.0,
    ))
    shape["reliability"] = agreement

    combined = 0.5 * (hard_vector + soft_vector)
    norm = float(np.linalg.norm(combined))
    if norm > 1e-6:
        combined /= norm

    return combined, shape


_MATRIX_CACHE = {}
_TEMPLATE_FEATURE_CACHE = {}


def _descriptor(glyph):
    """Blurred, zero-mean, unit-norm vector used for NCC matching."""

    plane = (
        glyph.astype(np.float32)
        if glyph.dtype == np.float32
        else (glyph > 0).astype(np.float32)
    )

    g = cv2.GaussianBlur(plane, (0, 0), BLUR_SIGMA).reshape(-1)

    g = g - g.mean()

    norm = float(np.linalg.norm(g))

    return g / norm if norm > 1e-6 else g


def _template_matrix(templates):
    """Prepare visual and geometric template descriptors once per template set."""
    key = id(templates)
    template_count = sum(len(v) for v in templates.values())
    entry = _MATRIX_CACHE.get(key)

    if (
        entry is not None
        and entry[0] is templates
        and entry[1] == template_count
    ):
        return entry[2], entry[3], entry[4]

    labels = []
    visual_rows = []
    features_list = []

    for letter, variants in templates.items():
        for template in variants:
            labels.append(str(letter))
            template_key = hash((template.shape, template.dtype.str, template.tobytes()))
            cached = _TEMPLATE_FEATURE_CACHE.get(template_key)
            if cached is None:
                cached = (_descriptor(template), _shape_features(template))
                _TEMPLATE_FEATURE_CACHE[template_key] = cached
            visual_rows.append(cached[0])
            features_list.append(cached[1])

    if not visual_rows:
        raise ValueError("No usable letter templates were found.")

    feature_matrix = {
        "holes": np.asarray(
            [item["holes"] for item in features_list], dtype=np.float32
        ),
        "aspect_ratio": np.asarray(
            [item["aspect_ratio"] for item in features_list], dtype=np.float32
        ),
        "horizontal": np.stack(
            [item["horizontal"] for item in features_list]
        ).astype(np.float32),
        "vertical": np.stack(
            [item["vertical"] for item in features_list]
        ).astype(np.float32),
        "hog": np.stack(
            [item["hog"] for item in features_list]
        ).astype(np.float32),
        "hu": np.stack(
            [item["hu"] for item in features_list]
        ).astype(np.float32),
        "zones": np.stack(
            [item["zones"] for item in features_list]
        ).astype(np.float32),
    }

    labels_array = np.asarray(labels, dtype="<U1")
    visual_matrix = np.vstack(visual_rows).astype(np.float32)

    _MATRIX_CACHE[key] = (
        templates,
        template_count,
        labels_array,
        visual_matrix,
        feature_matrix,
    )

    return labels_array, visual_matrix, feature_matrix


def compare_glyphs(glyph, template):
    """Normalized cross-correlation between two normalized glyphs (0..1)."""

    value = float(np.dot(_descriptor(glyph), _descriptor(template)))

    return max(0.0, min(1.0, value))


def _weighted_ncc(a, b, weights):
    """NCC of two vectors, looking mostly at the pixels given by weights."""
    total = float(weights.sum())
    if total <= 1e-9:
        return 0.0
    a = a - float(weights @ a) / total
    b = b - float(weights @ b) / total
    norm = float(np.sqrt((weights @ (a * a)) * (weights @ (b * b))))
    return float(weights @ (a * b)) / norm if norm > 1e-9 else 0.0


def _resolve_similar(ranked, vector, labels, matrix, window=0.08):
    """Second look at close candidates (R/P, O/Q, I/J ...).

    Two similar letters share most of their ink, so a whole-glyph score
    barely separates them. Compare them again where their templates differ
    (the leg of R, the tail of Q); no letter pair is hard-coded.
    """
    best = ranked[0]
    for other in ranked[1:4]:
        if best["score"] - other["score"] > window:
            break
        difference = np.zeros_like(vector)
        sides = []
        for letter in (best["letter"], other["letter"]):
            rows = matrix[labels == letter]
            sides.append(rows[int(np.argmax(rows @ vector))])
        difference = np.abs(sides[0] - sides[1])
        peak = float(difference.max())
        if peak <= 1e-9:
            continue
        weights = np.clip(difference / peak - 0.25, 0.0, None) ** 2
        gain = (_weighted_ncc(vector, sides[1], weights)
                - _weighted_ncc(vector, sides[0], weights))
        if gain > 0.10:
            other["score"], best["score"] = best["score"], other["score"]
            best = other
    return sorted(ranked, key=lambda item: item["score"], reverse=True)


def _rank_letters(vector, cell_features, labels, matrix, template_features):
    """Vectorized multi-feature classification with per-cell dynamic fusion."""
    visual_scores = np.clip(matrix @ vector, 0.0, 1.0)

    holes_difference = np.abs(
        template_features["holes"] - float(cell_features["holes"])
    )
    holes_scores = np.exp(-1.6 * holes_difference)

    cell_aspect = max(float(cell_features["aspect_ratio"]), 1e-6)
    template_aspects = np.maximum(template_features["aspect_ratio"], 1e-6)
    aspect_distance = np.abs(np.log(cell_aspect / template_aspects))
    aspect_scores = np.exp(-aspect_distance / 0.25)

    horizontal_distance = np.abs(
        template_features["horizontal"] - cell_features["horizontal"][None, :]
    ).sum(axis=1)
    vertical_distance = np.abs(
        template_features["vertical"] - cell_features["vertical"][None, :]
    ).sum(axis=1)
    projection_distance = 0.5 * (horizontal_distance + vertical_distance)
    projection_scores = np.clip(1.0 - 0.5 * projection_distance, 0.0, 1.0)

    hog_scores = np.clip(
        template_features["hog"] @ cell_features["hog"], 0.0, 1.0
    )
    zone_scores = np.clip(
        template_features["zones"] @ cell_features["zones"], 0.0, 1.0
    )

    hu_distance = np.abs(
        template_features["hu"] - cell_features["hu"][None, :]
    ).mean(axis=1)
    hu_scores = np.exp(-hu_distance / 6.0)

    shape_scores = (
        0.26 * hog_scores
        + 0.16 * zone_scores
        + 0.14 * projection_scores
        + 0.24 * hu_scores
        + 0.10 * holes_scores
        + 0.10 * aspect_scores
    )

    reliability = float(np.clip(cell_features.get("reliability", 1.0), 0.0, 1.0))

    # Keep grayscale-template similarity as the primary signal.
    # Hard-mask shape descriptors are useful, but they can over-penalize
    # visually plausible letters when two characters have similar topology.
    # Reliability adjusts the shape contribution modestly (30% to 40%).
    shape_weight = 0.10 + 0.05 * reliability
    visual_weight = 1.0 - shape_weight

    combined_scores = np.clip(
        visual_weight * visual_scores + shape_weight * shape_scores,
        0.0,
        1.0,
    )

    # Reduce multiple font/style templates to the best score per character.
    best_by_letter = {}
    for letter in dict.fromkeys(labels.tolist()):
        indices = np.flatnonzero(labels == letter)
        best_index = int(indices[np.argmax(combined_scores[indices])])
        best_by_letter[letter] = {
            "letter": str(letter),
            "score": float(combined_scores[best_index]),
            "visual_score": float(visual_scores[best_index]),
            "shape_score": float(shape_scores[best_index]),
            "holes_score": float(holes_scores[best_index]),
            "aspect_score": float(aspect_scores[best_index]),
            "projection_score": float(projection_scores[best_index]),
            "hog_score": float(hog_scores[best_index]),
            "zone_score": float(zone_scores[best_index]),
            "hu_score": float(hu_scores[best_index]),
            "visual_weight": float(visual_weight),
            "shape_weight": float(shape_weight),
            "shape_reliability": reliability,
        }

    ordered = sorted(
        best_by_letter.values(),
        key=lambda item: item["score"],
        reverse=True,
    )
    return _resolve_similar(ordered, vector, labels, matrix)


def _result_from_ranking(ranked, cell_features=None):
    """Build a recognition result with an adaptive set of plausible alternatives."""
    if not ranked:
        raise ValueError("No letter candidates could be ranked.")

    best_candidate = ranked[0]
    best_score = float(best_candidate["score"])
    second_score = float(ranked[1]["score"]) if len(ranked) > 1 else 0.0
    margin = max(0.0, best_score - second_score)
    reliability = float(best_candidate.get("shape_reliability", 1.0))

    # Candidate allowance widens when the winner is close or the cell features
    # are less reliable. The solver receives the same per-cell allowance.
    ambiguity = float(np.clip(1.0 - margin / 0.15, 0.0, 1.0))
    absolute_uncertainty = float(
        np.clip((0.88 - best_score) / 0.30, 0.0, 1.0)
    )
    candidate_gap = (
        0.080
        + 0.200 * ambiguity
        + 0.600 * absolute_uncertainty
        + 0.080 * (1.0 - reliability)
    )
    max_candidates = 8

    retained = [
        candidate for candidate in ranked
        if best_score - float(candidate["score"]) <= candidate_gap
    ][:max_candidates]

    if len(retained) < min(2, len(ranked)):
        retained = ranked[:min(2, len(ranked))]

    ambiguity_threshold = 0.035 + 0.04 * (1.0 - reliability)

    result = {
        "letter": best_candidate["letter"],
        "score": best_score,
        "second_score": second_score,
        "margin": float(margin),
        "ambiguous": bool(margin < ambiguity_threshold),
        "candidate_gap": float(candidate_gap),
        # Solver-facing candidates are restricted to a data-driven score band.
        "candidates": [
            {
                "letter": candidate["letter"],
                "score": float(candidate["score"]),
                "allowed_gap": float(candidate_gap),
            }
            for candidate in retained
        ],
        # Full ranking is retained for isolated-character evaluation/diagnostics.
        "ranking": [
            {
                "letter": candidate["letter"],
                "score": float(candidate["score"]),
            }
            for candidate in ranked
        ],
        "candidate_details": [
            {
                "letter": candidate["letter"],
                "score": float(candidate["score"]),
                "visual_score": float(candidate["visual_score"]),
                "shape_score": float(candidate["shape_score"]),
                "holes_score": float(candidate["holes_score"]),
                "aspect_score": float(candidate["aspect_score"]),
                "projection_score": float(candidate["projection_score"]),
                "hog_score": float(candidate["hog_score"]),
                "zone_score": float(candidate["zone_score"]),
                "hu_score": float(candidate["hu_score"]),
                "visual_weight": float(candidate["visual_weight"]),
                "shape_weight": float(candidate["shape_weight"]),
            }
            for candidate in retained
        ],
    }

    if cell_features is not None:
        result["shape_features"] = {
            "holes": int(cell_features["holes"]),
            "aspect_ratio": float(cell_features["aspect_ratio"]),
            "reliability": float(cell_features.get("reliability", 1.0)),
        }

    return result


def recognize_cell(cell, templates):
    """Recognize one cell using NCC plus structural shape features."""
    if not templates:
        raise ValueError("No templates were loaded.")

    labels, matrix, template_features = _template_matrix(templates)
    vector, cell_features = _cell_vector_and_shape(cell)
    ranked = _rank_letters(
        vector, cell_features, labels, matrix, template_features
    )
    return _result_from_ranking(ranked, cell_features)


def recognize_grid(cells, templates):
    """
    Recognize a nested grid of cells.

    Input:
        cells[row][col]

    Output:
        A nested list of recognition results,
        preserving the original row and column positions.
    """

    if not templates:
        raise ValueError("No templates were loaded.")

    labels, matrix, template_features = _template_matrix(templates)

    results = []

    for row in cells:
        recognized_row = []

        for cell in row:
            try:
                vector, cell_features = _cell_vector_and_shape(cell)
                ranked = _rank_letters(
                    vector, cell_features, labels, matrix, template_features
                )
                recognized_row.append(
                    _result_from_ranking(ranked, cell_features)
                )
            except ValueError:
                # Empty / unreadable cell (e.g. fully occluded).
                recognized_row.append({
                    "letter": "?",
                    "score": 0.0,
                    "second_score": 0.0,
                    "margin": 0.0,
                    "ambiguous": True,
                    "candidates": [],
                    "candidate_details": [],
                    "ranking": [],
                    "shape_features": None,
                    "candidate_gap": 0.0,
                })

        results.append(recognized_row)

    return results