"""T6 comparison: NumPy implementations vs OpenCV.

Run from the project root:
    python .\tools\compare_t6.py

OpenCV is used only as a reference implementation and for loading images.
The custom algorithms are imported from ar_wordsearch.scratch.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ar_wordsearch.lattice import (  # noqa: E402
    detect_lattice,
    lattice_cells,
    rectify_lattice,
)
from ar_wordsearch.scratch.homography import (  # noqa: E402
    apply_homography,
    dlt,
    ransac_homography,
)
from ar_wordsearch.scratch.morphology import (  # noqa: E402
    closing,
    connected_components,
    dilate,
    erode,
    opening,
)
from ar_wordsearch.scratch.ncc import match_template_ncc  # noqa: E402
from ar_wordsearch.scratch.warping import warp_perspective  # noqa: E402


# Maximum accepted differences for project-image tests.
LIMITS = {
    "dlt_px": 0.01,
    "ransac_px": 0.5,
    "ransac_outliers_accepted": 3,
    "warp_mean": 1.0,
    "warp_max": 1,
    "ncc_max": 0.001,
    "ncc_best_mismatch": 0,
    "morph_pixels": 0,
    "ccl_mismatch": 0,
}

# Minimum accepted RANSAC quality.
MINIMUMS = {
    "ransac_precision": 0.98,
    "ransac_recall": 0.95,
}

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".wmv", ".mpeg", ".mpg"
}


def project_images():
    """Load project images and the first frame of each supported video."""
    images = []

    image_dir = ROOT / "data" / "input" / "images"
    video_dir = ROOT / "data" / "input" / "videos"

    if image_dir.exists():
        for file_path in sorted(image_dir.glob("*")):
            image = cv2.imread(str(file_path))
            if image is not None:
                images.append((file_path.name, image))

    if video_dir.exists():
        videos = [
            p for p in sorted(video_dir.glob("*"))
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        ]

        for file_path in videos:
            capture = cv2.VideoCapture(str(file_path))
            try:
                ok, frame = capture.read()
                if ok and frame is not None:
                    images.append((file_path.name, frame))
            finally:
                capture.release()

    return images


def same_partition(a, b):
    """Compare component membership, ignoring the numeric label IDs."""
    if a.shape != b.shape:
        return False

    pairs = np.unique(
        np.column_stack([a.ravel(), b.ravel()]),
        axis=0,
    )

    return (
        len(pairs)
        == len(np.unique(a))
        == len(np.unique(b))
    )


def compare_components(binary, connectivity):
    """Compare custom connected components with OpenCV."""
    count_a, labels_a = connected_components(binary, connectivity)
    count_b, labels_b = cv2.connectedComponents(
        binary,
        connectivity=connectivity,
    )

    same = (
        count_a == count_b
        and same_partition(labels_a, labels_b)
    )

    return same, count_a


def check_ransac(corners, target, size):
    """Test RANSAC using known inliers and deliberately added outliers."""
    rng = np.random.default_rng(1)

    # Generate 200 source points.
    points = rng.uniform(
        corners.min(axis=0),
        corners.max(axis=0),
        (200, 2),
    )

    # Create their correct destinations using a known homography.
    known_H = dlt(corners, target)
    moved = apply_homography(known_H, points)

    # Add small noise to all destinations.
    moved += rng.normal(0, 0.5, moved.shape)

    # The first 60 destinations are replaced by random outliers.
    true_inliers = np.ones(200, dtype=bool)
    true_inliers[:60] = False

    moved[:60, 0] = rng.uniform(0, size[0], 60)
    moved[:60, 1] = rng.uniform(0, size[1], 60)

    # Our NumPy implementation.
    H, predicted = ransac_homography(
        points,
        moved,
        threshold=3.0,
        confidence=0.995,
        max_iterations=2000,
        seed=1,
    )

    predicted = np.asarray(predicted).reshape(-1).astype(bool)

    # OpenCV reference, using exactly the same points.
    reference, _ = cv2.findHomography(
        points,
        moved,
        cv2.RANSAC,
        3.0,
    )

    if reference is None:
        raise RuntimeError("OpenCV could not estimate the reference homography.")

    # Compare the two transformations at the four paper corners.
    difference = np.linalg.norm(
        apply_homography(H, corners)
        - apply_homography(reference, corners),
        axis=1,
    )

    true_positive = int(np.count_nonzero(predicted & true_inliers))
    false_positive = int(np.count_nonzero(predicted & ~true_inliers))

    precision = true_positive / max(int(predicted.sum()), 1)
    recall = true_positive / int(true_inliers.sum())

    return {
        "ransac_px": float(difference.max()),
        "ransac_inliers": int(predicted.sum()),
        "ransac_true_positive": true_positive,
        "ransac_outliers_accepted": false_positive,
        "ransac_precision": float(precision),
        "ransac_recall": float(recall),
    }


def check_ncc(warped, rows, cols, template_bank):
    """Compare NCC maps and best template choices on real grid cells."""
    cells = lattice_cells(warped, rows, cols)

    worst_difference = 0.0
    best_matches = []
    templates_used = 0

    # Sample up to 6 cells from the diagonal.
    number_of_cells = min(6, rows, cols)

    # Use a representative subset of the template bank.
    step = max(1, len(template_bank) // 60)
    selected_templates = template_bank[::step]

    if not selected_templates:
        raise RuntimeError("The template bank is empty.")

    for k in range(number_of_cells):
        cell = cells[k][k]

        if cell.ndim == 3:
            cell = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)

        cell = 255 - cell.astype(np.uint8)

        scores_numpy = []
        scores_opencv = []

        for template in selected_templates:
            template = np.asarray(template, dtype=np.uint8)

            if template.ndim == 3:
                template = cv2.cvtColor(
                    template,
                    cv2.COLOR_BGR2GRAY,
                )

            small = cv2.resize(
                template,
                (40, 40),
                interpolation=cv2.INTER_AREA,
            )

            # Constant templates have zero variance and are checked
            # separately by the synthetic edge-case test.
            if float(np.std(small)) < 1e-8:
                continue

            result_numpy = match_template_ncc(cell, small)
            result_opencv = cv2.matchTemplate(
                cell,
                small,
                cv2.TM_CCOEFF_NORMED,
            )

            if not np.all(np.isfinite(result_numpy)):
                raise RuntimeError("NCC produced NaN or infinite values.")

            difference = np.abs(result_numpy - result_opencv)

            worst_difference = max(
                worst_difference,
                float(difference.max()),
            )

            scores_numpy.append(float(result_numpy.max()))
            scores_opencv.append(float(result_opencv.max()))
            templates_used += 1

        if not scores_numpy:
            raise RuntimeError(
                f"No usable templates for NCC cell {k}."
            )

        same_best = (
            int(np.argmax(scores_numpy))
            == int(np.argmax(scores_opencv))
        )
        best_matches.append(int(same_best))

    matched = sum(best_matches)

    return {
        "ncc_max": float(worst_difference),
        "ncc_same_best": f"{matched}/{len(best_matches)}",
        "ncc_best_mismatch": int(len(best_matches) - matched),
        "ncc_cells_tested": int(len(best_matches)),
        "ncc_templates_tested": int(templates_used),
    }


def check_image(image, template_bank):
    """Compare all four T6 algorithms on one real project image."""
    lattice = detect_lattice(image)

    if lattice is None:
        return None

    rows = lattice["rows"]
    cols = lattice["cols"]

    size = (cols * 64, rows * 64)
    corners = lattice["corners"].astype(np.float64)

    target = np.float64([
        [0, 0],
        [size[0], 0],
        [size[0], size[1]],
        [0, size[1]],
    ])

    result = {}

    # ---------------------------------------------------------
    # 1. Homography: DLT
    # ---------------------------------------------------------
    H_numpy = dlt(corners, target)

    H_opencv = cv2.getPerspectiveTransform(
        np.float32(corners),
        np.float32(target),
    )

    projected_numpy = apply_homography(H_numpy, corners)
    projected_opencv = apply_homography(H_opencv, corners)

    result["dlt_px"] = float(
        np.abs(projected_numpy - projected_opencv).max()
    )

    # ---------------------------------------------------------
    # 2. Homography: RANSAC with 30% known outliers
    # ---------------------------------------------------------
    result.update(check_ransac(corners, target, size))

    # ---------------------------------------------------------
    # 3. Inverse Warping
    # ---------------------------------------------------------
    warped_numpy = warp_perspective(image, H_opencv, size)
    warped_opencv = cv2.warpPerspective(
        image,
        H_opencv,
        size,
    )

    if warped_numpy.shape != warped_opencv.shape:
        raise RuntimeError("Warping output shapes do not match.")

    warp_difference = np.abs(
        warped_numpy.astype(np.int16)
        - warped_opencv.astype(np.int16)
    )

    result["warp_mean"] = float(warp_difference.mean())
    result["warp_max"] = int(warp_difference.max())

    # ---------------------------------------------------------
    # 4. NCC on real cells and real letter templates
    # ---------------------------------------------------------
    warped, _, _ = rectify_lattice(
        image,
        lattice["corners"],
        rows,
        cols,
    )

    result.update(
        check_ncc(warped, rows, cols, template_bank)
    )

    # ---------------------------------------------------------
    # 5. Morphology and Connected Components
    # ---------------------------------------------------------
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
    )

    # Test both a full square kernel and a cross-shaped kernel.
    kernels = [
        np.ones((3, 3), np.uint8),
        np.array([
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0],
        ], dtype=np.uint8),
    ]

    morphology_difference = 0

    for kernel in kernels:
        pairs = [
            (erode(binary, kernel), cv2.erode(binary, kernel)),
            (dilate(binary, kernel), cv2.dilate(binary, kernel)),
            (
                opening(binary, kernel),
                cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel),
            ),
            (
                closing(binary, kernel),
                cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel),
            ),
        ]

        morphology_difference += sum(
            int(np.count_nonzero(a != b))
            for a, b in pairs
        )

    result["morph_pixels"] = int(morphology_difference)

    component_mismatch = 0
    component_count = 0

    for connectivity in (4, 8):
        same, count = compare_components(binary, connectivity)

        if not same:
            component_mismatch += 1

        if connectivity == 8:
            component_count = count - 1

    result["ccl_mismatch"] = int(component_mismatch)
    result["components"] = int(component_count)

    return result


def run_edge_case_tests():
    """Test important edge cases using small synthetic inputs."""

    # ---------------------------------------------------------
    # A. Warping: identity-like integer translation
    # ---------------------------------------------------------
    source = np.arange(
        24 * 31,
        dtype=np.uint8,
    ).reshape(24, 31)

    H = np.array([
        [1.0, 0.0, 2.0],
        [0.0, 1.0, 1.0],
        [0.0, 0.0, 1.0],
    ])

    ours = warp_perspective(source, H, (35, 28))
    reference = cv2.warpPerspective(source, H, (35, 28))

    warp_difference = np.abs(
        ours.astype(np.int16) - reference.astype(np.int16)
    )

    # ---------------------------------------------------------
    # B. Morphology and CCL: empty/full/isolated/connected masks
    # ---------------------------------------------------------
    empty = np.zeros((16, 16), np.uint8)
    full = np.full((16, 16), 255, np.uint8)

    single = np.zeros((16, 16), np.uint8)
    single[8, 8] = 255

    diagonal = np.eye(16, dtype=np.uint8) * 255

    blocks = np.zeros((16, 16), np.uint8)
    blocks[1:5, 1:5] = 255
    blocks[10:14, 10:14] = 255

    border = np.zeros((16, 16), np.uint8)
    border[0, :] = 255
    border[-1, :] = 255
    border[:, 0] = 255
    border[:, -1] = 255

    masks = [empty, full, single, diagonal, blocks, border]

    kernels = [
        np.ones((3, 3), np.uint8),
        np.array([
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0],
        ], dtype=np.uint8),
    ]

    morphology_mismatch = 0
    ccl_mismatch = 0

    for mask in masks:
        for kernel in kernels:
            pairs = [
                (erode(mask, kernel), cv2.erode(mask, kernel)),
                (dilate(mask, kernel), cv2.dilate(mask, kernel)),
                (
                    opening(mask, kernel),
                    cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel),
                ),
                (
                    closing(mask, kernel),
                    cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel),
                ),
            ]

            morphology_mismatch += sum(
                int(np.count_nonzero(a != b))
                for a, b in pairs
            )

        for connectivity in (4, 8):
            same, _ = compare_components(mask, connectivity)

            if not same:
                ccl_mismatch += 1

    # ---------------------------------------------------------
    # C. NCC: constant template and constant image
    # ---------------------------------------------------------
    flat_image = np.zeros((12, 12), np.uint8)
    flat_template = np.zeros((4, 4), np.uint8)

    ncc_flat = match_template_ncc(
        flat_image,
        flat_template,
    )

    ncc_constant_finite = bool(np.all(np.isfinite(ncc_flat)))

    return {
        "warp_mean": float(warp_difference.mean()),
        "warp_max": int(warp_difference.max()),
        "morph_pixels": int(morphology_mismatch),
        "ccl_mismatch": int(ccl_mismatch),
        "ncc_constant_finite": ncc_constant_finite,
    }


def image_failures(result):
    """Return failed checks for one project image."""
    failures = []

    for key, limit in LIMITS.items():
        if result[key] > limit:
            failures.append(key)

    for key, minimum in MINIMUMS.items():
        if result[key] < minimum:
            failures.append(key)

    return failures


def edge_case_failures(result):
    """Return failed synthetic edge-case checks."""
    failures = []

    if result["warp_mean"] > 1.0:
        failures.append("synthetic_warp_mean")

    if result["warp_max"] > 1:
        failures.append("synthetic_warp_max")

    if result["morph_pixels"] != 0:
        failures.append("synthetic_morph_pixels")

    if result["ccl_mismatch"] != 0:
        failures.append("synthetic_ccl_mismatch")

    if not result["ncc_constant_finite"]:
        failures.append("ncc_constant_finite")

    return failures


def main():
    template_path = ROOT / "templates" / "templates.npz"

    if not template_path.exists():
        print("ERROR: templates/templates.npz was not found.")
        return 1

    with np.load(template_path, allow_pickle=True) as data:
        template_bank = [
            np.asarray(template, np.uint8)
            for template in data["images"]
        ]

    if not template_bank:
        print("ERROR: No templates were found in templates.npz.")
        return 1

    images = project_images()

    if not images:
        print("ERROR: No readable project images or video frames were found.")
        return 1

    print("=" * 65)
    print("T6: NUMPY IMPLEMENTATIONS VS OPENCV")
    print("=" * 65)

    # First run synthetic edge-case tests.
    edge_result = run_edge_case_tests()
    edge_failures = edge_case_failures(edge_result)

    print("\nSYNTHETIC EDGE-CASE TESTS")
    print(
        ("PASS" if not edge_failures else "FAIL")
        + f" {edge_result}"
    )

    # Then run tests on real project images.
    report = {}
    skipped = []
    image_failure_report = {}

    for name, image in images:
        try:
            result = check_image(image, template_bank)

            if result is None:
                print(f"{name}: SKIPPED - no grid detected")
                skipped.append(name)
                continue

            failures = image_failures(result)
            report[name] = result

            if failures:
                image_failure_report[name] = failures

            print(
                f"{name}: {'PASS' if not failures else 'FAIL'} "
                f"{result}"
            )

            if failures:
                print(f"  Failed checks: {failures}")

        except Exception as exc:
            image_failure_report[name] = [
                f"ERROR: {type(exc).__name__}: {exc}"
            ]
            print(f"{name}: ERROR - {type(exc).__name__}: {exc}")

    all_ok = (
        bool(report)
        and not image_failure_report
        and not edge_failures
    )

    output = {
        "all_pass": bool(all_ok),
        "project_images_tested": len(report),
        "project_images_skipped": skipped,
        "limits": LIMITS,
        "minimums": MINIMUMS,
        "synthetic_edge_tests": edge_result,
        "synthetic_edge_failures": edge_failures,
        "image_failures": image_failure_report,
        "images": report,
    }

    output_path = ROOT / "results" / "t6_comparison.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)

    if all_ok:
        print("ALL PASS")
    else:
        print("CHECK FAILURES - review the report")

    print(f"Report saved to: {output_path}")
    print("=" * 65)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())