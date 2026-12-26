from collections import Counter
from datetime import datetime
from pathlib import Path
import sys
import time

import cv2
import numpy as np


# ============================================================
# 1. PROJECT PATHS AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.solver import load_words

from ar_wordsearch.grid import (
    detect_grid_corners,
    extract_cells,
)

from ar_wordsearch.letters import (
    normalize_glyph,
    normalize_glyph_soft,
)

from ar_wordsearch.tracking import LKHomographyTracker


VIDEO_DIR = PROJECT_ROOT / "data" / "input" / "videos"

# Change this line only when selecting another video.
VIDEO_PATH = VIDEO_DIR / "17.mp4"

WORDS_FILE = PROJECT_ROOT / "data" / "input" / "words.txt"

OUTPUT_DIR = PROJECT_ROOT / "results" / "video_tests"

SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".wmv",
    ".mpeg",
    ".mpg",
}


# ============================================================
# 2. VIDEO AND TRACKING SETTINGS
# ============================================================

SEARCH_INTERVAL = 5
LOCK_CONFIRMATION_FRAMES = 2

# A few consecutive tracking failures are tolerated before re-detection.
MAX_CONSECUTIVE_TRACKING_FAILURES = 2

DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 800

WINDOW_NAME = "AR WORD SEARCH - TRACKING"

WORD_ANIMATION_SECONDS = 0.32

TRACKER_SETTINGS = {
    "max_corners": 500,
    "quality_level": 0.008,
    "min_distance": 4,
    "min_points": 12,
    "min_inliers": 8,
    "min_inlier_ratio": 0.45,
    "ransac_threshold": 3.0,
    "max_reprojection_error": 4.0,
    "max_lk_error": 35.0,
    "forward_backward_threshold": 2.0,
}

MAX_AMBIGUOUS_CELLS_IN_REPORT = 30


# ============================================================
# 3. WORD COLORS (BGR)
# ============================================================

WORD_COLORS = [
    (0, 255, 0),
    (255, 0, 255),
    (255, 255, 0),
    (0, 165, 255),
    (255, 100, 0),
    (0, 255, 255),
    (180, 0, 255),
    (255, 255, 255),
    (100, 255, 100),
    (100, 180, 255),
]


# ============================================================
# 4. VIDEO DISCOVERY AND DISPLAY
# ============================================================

def find_video():
    """Validate and return the selected video."""

    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(
            f"Selected video was not found:\n{VIDEO_PATH}\n\n"
            "Check VIDEO_PATH at the top of run_video.py."
        )

    if VIDEO_PATH.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format: {VIDEO_PATH.suffix}"
        )

    return VIDEO_PATH


def resize_for_display(image):
    """Resize without changing the aspect ratio."""

    height, width = image.shape[:2]

    if height <= 0 or width <= 0:
        raise ValueError("Cannot display an empty frame.")

    scale = min(
        DISPLAY_WIDTH / width,
        DISPLAY_HEIGHT / height,
        1.0,
    )

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )


# ============================================================
# 5. COORDINATE TRANSFORMS
# ============================================================

def warped_points_to_frame(points, inverse_transform):
    """Convert rectified-grid points to original video-frame coordinates."""

    points = np.asarray(points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2).")

    transformed = cv2.perspectiveTransform(
        points.reshape(1, -1, 2),
        np.asarray(inverse_transform, dtype=np.float64),
    )

    return np.round(
        transformed.reshape(-1, 2)
    ).astype(np.int32)


def update_result_with_tracked_pose(result, frame, tracking_result):
    """Update AR transformations after Optical Flow tracking."""

    motion = tracking_result.get("homography")

    if motion is None:
        raise ValueError(
            "Tracking result does not contain a homography."
        )

    motion = np.asarray(motion, dtype=np.float64)

    if motion.shape != (3, 3) or not np.isfinite(motion).all():
        raise ValueError("Tracking homography is invalid.")

    determinant = float(np.linalg.det(motion))

    if not np.isfinite(determinant) or abs(determinant) < 1e-10:
        raise ValueError("Tracking homography is singular.")

    inverse_motion = np.linalg.inv(motion)

    old_inverse = np.asarray(
        result["inverse_transform"],
        dtype=np.float64,
    )

    old_forward = np.asarray(
        result["forward_transform"],
        dtype=np.float64,
    )

    updated = dict(result)

    updated["corners"] = np.asarray(
        tracking_result["corners"],
        dtype=np.float32,
    ).copy()

    updated["inverse_transform"] = (
        motion @ old_inverse
    )

    updated["forward_transform"] = (
        old_forward @ inverse_motion
    )

    updated["original_image"] = frame.copy()

    return updated


# ============================================================
# 6. DRAW GRID AND WORDS
# ============================================================

def draw_grid_boundary(frame, corners):
    """Draw the four tracked grid corners."""

    corners = np.asarray(
        corners,
        dtype=np.float32,
    ).reshape(-1, 2)

    if len(corners) != 4 or not np.isfinite(corners).all():
        return

    polygon = np.round(
        corners
    ).astype(np.int32)

    cv2.polylines(
        frame,
        [polygon.reshape(-1, 1, 2)],
        isClosed=True,
        color=(0, 255, 0),
        thickness=3,
        lineType=cv2.LINE_AA,
    )


def get_word_points(match, layout, inverse_transform):
    """Get original-frame centers of cells belonging to a word."""

    path = match.get("path", [])

    if not path:
        return np.empty((0, 2), dtype=np.int32)

    warped_centers = []

    for row, col in path:

        if not (0 <= row < layout.rows):
            continue

        if not (0 <= col < layout.cols):
            continue

        x_left = layout.x_edges[col]
        x_right = layout.x_edges[col + 1]

        y_top = layout.y_edges[row]
        y_bottom = layout.y_edges[row + 1]

        warped_centers.append((
            (x_left + x_right) / 2.0,
            (y_top + y_bottom) / 2.0,
        ))

    if not warped_centers:
        return np.empty((0, 2), dtype=np.int32)

    return warped_points_to_frame(
        warped_centers,
        inverse_transform,
    )


def get_partial_polyline(points, progress):
    """Return the visible part of the word line."""

    points = np.asarray(
        points,
        dtype=np.float32,
    )

    if len(points) == 0:
        return np.empty((0, 2), dtype=np.int32)

    if len(points) == 1:
        return np.round(points).astype(np.int32)

    progress = float(
        np.clip(progress, 0.0, 1.0)
    )

    if progress <= 0:
        return np.empty((0, 2), dtype=np.int32)

    if progress >= 1:
        return np.round(points).astype(np.int32)

    differences = np.diff(points, axis=0)

    segment_lengths = np.linalg.norm(
        differences,
        axis=1,
    )

    total_length = float(
        segment_lengths.sum()
    )

    if total_length <= 1e-8:
        return np.round(points[:1]).astype(np.int32)

    target_length = total_length * progress

    visible_points = [points[0]]

    accumulated = 0.0

    for index, segment_length in enumerate(segment_lengths):

        start = points[index]
        end = points[index + 1]

        if accumulated + segment_length <= target_length:

            visible_points.append(end)
            accumulated += segment_length

        else:

            remaining = target_length - accumulated

            ratio = (
                remaining / segment_length
                if segment_length > 1e-8
                else 0.0
            )

            current_point = (
                start + ratio * (end - start)
            )

            visible_points.append(current_point)
            break

    return np.round(
        np.asarray(visible_points)
    ).astype(np.int32)


def draw_animated_word(
    frame,
    match,
    layout,
    inverse_transform,
    color,
    progress,
):
    """Draw one word progressively from its first letter to its last."""

    points = get_word_points(
        match,
        layout,
        inverse_transform,
    )

    if len(points) == 0:
        return

    visible_points = get_partial_polyline(
        points,
        progress,
    )

    if len(visible_points) == 0:
        return

    if len(visible_points) >= 2:

        cv2.polylines(
            frame,
            [visible_points.reshape(-1, 1, 2)],
            isClosed=False,
            color=color,
            thickness=5,
            lineType=cv2.LINE_AA,
        )

    completed_points = (
        visible_points
        if progress >= 1.0
        else visible_points[:-1]
    )

    for point in completed_points:

        cv2.circle(
            frame,
            (int(point[0]), int(point[1])),
            6,
            color,
            -1,
            cv2.LINE_AA,
        )

    endpoint = visible_points[-1]

    cv2.circle(
        frame,
        (int(endpoint[0]), int(endpoint[1])),
        9,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


# ============================================================
# 7. FOUND WORDS AND ANIMATION
# ============================================================

def get_found_words(result):
    """Return found words in their original list order."""

    word_results = result.get(
        "word_search_results"
    ) or []

    found_words = []

    color_index = 0

    for word_result in word_results:

        if not word_result.get("found", False):
            continue

        matches = word_result.get("matches", [])

        if not matches:
            continue

        found_words.append({
            "result": word_result,
            "matches": matches,
            "color": WORD_COLORS[
                color_index % len(WORD_COLORS)
            ],
        })

        color_index += 1

    return found_words


def draw_found_words(
    frame,
    result,
    elapsed_frames,
    fps,
):
    """Animate found words sequentially; previous words remain visible."""

    if result is None:
        return

    layout = result["layout"]

    inverse_transform = result["inverse_transform"]

    found_words = get_found_words(result)

    if not found_words:
        return

    frames_per_word = max(
        1,
        int(round(WORD_ANIMATION_SECONDS * fps)),
    )

    for word_index, item in enumerate(found_words):

        word_start = word_index * frames_per_word

        word_elapsed = elapsed_frames - word_start

        if word_elapsed < 0:
            continue

        progress = min(
            1.0,
            word_elapsed / frames_per_word,
        )

        for match in item["matches"]:

            draw_animated_word(
                frame=frame,
                match=match,
                layout=layout,
                inverse_transform=inverse_transform,
                color=item["color"],
                progress=progress,
            )


# ============================================================
# 8. INFORMATION PANEL
# ============================================================

def draw_information_panel(frame, result):
    """Display grid dimensions and word-search results."""

    if result is None:
        return

    word_results = result.get(
        "word_search_results"
    ) or []

    rows = result.get("rows", 0)
    cols = result.get("cols", 0)
    rotation = result.get("rotation", 0)

    exact_count = sum(
        1
        for item in word_results
        if item.get("status") == "found_exact"
    )

    approximate_count = sum(
        1
        for item in word_results
        if item.get("status") == "found_approximate"
    )

    not_found_count = len(word_results) - exact_count - approximate_count

    panel_width = min(
        410,
        max(0, frame.shape[1] - 20),
    )

    panel_height = min(
        95 + len(word_results) * 23,
        max(0, frame.shape[0] - 20),
    )

    if panel_width <= 0 or panel_height <= 0:
        return

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (10, 10),
        (10 + panel_width, 10 + panel_height),
        (20, 20, 20),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.72,
        frame,
        0.28,
        0,
        frame,
    )

    y = 34

    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(
        frame,
        f"GRID: {rows} x {cols} ({rows * cols} cells) | ROT: {rotation}",
        (20, y),
        font,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    y += 23

    cv2.putText(
        frame,
        f"EXACT: {exact_count}  APPROX: {approximate_count}  NOT FOUND: {not_found_count}",
        (20, y),
        font,
        0.43,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    y += 25

    for item in word_results:

        if y >= frame.shape[0] - 10:
            break

        word = item.get("word", "?")
        status = item.get("status", "not_found")

        if status == "found_exact":

            status_text = "EXACT"
            color = (0, 255, 0)

        elif status == "found_approximate":

            status_text = "APPROX"
            color = (0, 165, 255)

        else:

            status_text = "NOT FOUND"
            color = (0, 0, 255)

        cv2.putText(
            frame,
            f"{word}: {status_text}",
            (20, y),
            font,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

        y += 23


# ============================================================
# 9. DRAW COMPLETE FRAME
# ============================================================

def draw_result(
    frame,
    result,
    elapsed_frames,
    fps,
):
    """Draw boundary, animated words and information panel."""

    if result is None:
        return frame

    output = frame.copy()

    draw_grid_boundary(
        output,
        result["corners"],
    )

    draw_found_words(
        output,
        result,
        elapsed_frames,
        fps,
    )

    draw_information_panel(
        output,
        result,
    )

    return output


# ============================================================
# 10. STATE AND TRACKING INFORMATION
# ============================================================

def draw_runtime_status(
    frame,
    state,
    tracking_info,
    processing_fps,
):
    """Display current state and tracking diagnostics."""

    colors = {
        "SEARCH": (0, 165, 255),
        "LOCK": (255, 200, 0),
        "READ": (255, 0, 255),
        "TRACK": (0, 220, 0),
        "LOCK RETRY": (0, 165, 255),
        "READ RETRY": (0, 165, 255),
        "TRACK RETRY": (0, 165, 255),
        "LOST": (0, 0, 255),
    }

    lines = [
        f"STATE: {state}",
        f"PROCESSING FPS: {processing_fps:.1f}",
    ]

    if tracking_info:

        points = tracking_info.get(
            "tracked_points",
            0,
        )

        inliers = tracking_info.get(
            "inliers",
            0,
        )

        ratio = tracking_info.get(
            "inlier_ratio",
            0.0,
        )

        error = tracking_info.get(
            "median_reprojection_error"
        )

        lines.append(
            f"LK: {points} | RANSAC: {inliers} ({ratio:.2f})"
        )

        if error is not None:

            lines.append(
                f"REPROJECTION ERROR: {error:.2f} px"
            )

    font = cv2.FONT_HERSHEY_SIMPLEX

    scale = 0.46
    thickness = 1
    line_height = 20
    padding = 8

    text_width = max(
        cv2.getTextSize(
            line,
            font,
            scale,
            thickness,
        )[0][0]
        for line in lines
    )

    panel_width = min(
        frame.shape[1] - 16,
        text_width + 2 * padding,
    )

    panel_height = (
        line_height * len(lines)
        + 2 * padding
    )

    if panel_width <= 0 or panel_height <= 0:
        return

    x1 = 8

    y1 = max(
        8,
        frame.shape[0] - panel_height - 8,
    )

    x2 = x1 + panel_width
    y2 = min(frame.shape[0] - 1, y1 + panel_height)

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (x1, y1),
        (x2, y2),
        (15, 15, 15),
        -1,
    )

    cv2.addWeighted(
        overlay,
        0.72,
        frame,
        0.28,
        0,
        frame,
    )

    y = y1 + padding + 14

    for index, line in enumerate(lines):

        line_color = (
            colors.get(state, (235, 235, 235))
            if index == 0
            else (235, 235, 235)
        )

        cv2.putText(
            frame,
            line,
            (x1 + padding, y),
            font,
            scale,
            line_color,
            thickness,
            cv2.LINE_AA,
        )

        y += line_height


# ============================================================
# 11. REPORT HELPERS
# ============================================================

def _counter_lines(counter, empty_text="None"):
    """Format a Counter as readable report lines."""

    if not counter:
        return [f"  {empty_text}"]

    return [
        f"  {reason}: {count}"
        for reason, count in counter.most_common()
    ]


def _word_status_counts(word_results):
    """Count exact, approximate and not-found word results."""

    exact = sum(
        1 for item in word_results
        if item.get("status") == "found_exact"
    )

    approximate = sum(
        1 for item in word_results
        if item.get("status") == "found_approximate"
    )

    not_found = len(word_results) - exact - approximate

    return exact, approximate, not_found


def _format_word_results(word_results):
    """Create detailed report lines for all requested words."""

    lines = []

    if not word_results:
        return ["  No word-search results are available."]

    for item in word_results:

        word = str(item.get("word", "?"))
        status = item.get("status", "not_found")
        matches = item.get("matches") or []

        if status == "found_exact":
            label = "EXACT"

        elif status == "found_approximate":
            label = "APPROXIMATE"

        else:
            label = "NOT FOUND / NOT CONFIRMED"

        lines.append(f"  [{label}] {word}")

        if not matches:

            if status not in ("found_exact", "found_approximate"):
                lines.append(
                    "      No acceptable path was found in the recognized grid."
                )

            continue

        best = matches[0]

        direction = best.get("direction", "unknown")
        start = best.get("start")
        end = best.get("end")
        errors = best.get("errors", 0)

        lines.append(
            f"      Direction: {direction} | Recognition mismatches: {errors}"
        )

        if start is not None and end is not None:

            try:
                start_text = (
                    int(start[0]) + 1,
                    int(start[1]) + 1,
                )

                end_text = (
                    int(end[0]) + 1,
                    int(end[1]) + 1,
                )

                lines.append(
                    f"      Start cell: {start_text} | End cell: {end_text}"
                )

            except (TypeError, ValueError, IndexError):
                pass

        mismatches = best.get("mismatches") or []

        for mismatch in mismatches:

            position = mismatch.get("position")
            expected = mismatch.get("expected", "?")
            recognized = mismatch.get("recognized", "?")
            expected_score = mismatch.get("expected_candidate_score")
            score_gap = mismatch.get("score_gap")

            if position is not None:

                try:
                    cell_text = (
                        f"row {int(position[0]) + 1}, "
                        f"column {int(position[1]) + 1}"
                    )

                except (TypeError, ValueError, IndexError):
                    cell_text = str(position)

            else:
                cell_text = "unknown cell"

            detail = (
                f"      Mismatch at {cell_text}: "
                f"expected={expected}, recognized={recognized}"
            )

            if expected_score is not None:
                detail += (
                    f", expected-candidate score={float(expected_score):.4f}"
                )

            if score_gap is not None:
                detail += f", score gap={float(score_gap):.4f}"

            lines.append(detail)

    return lines


def _format_recognition_summary(result):
    """Summarize per-cell recognition and list uncertain cells."""

    lines = []

    if result is None:
        return ["  No successful grid recognition is available."]

    recognition = result.get("recognition") or []

    all_cells = [
        cell
        for row in recognition
        for cell in row
    ]

    total_cells = len(all_cells)

    if total_cells == 0:
        return ["  Recognition matrix is empty."]

    unreadable = sum(
        1
        for cell in all_cells
        if cell.get("letter", "?") == "?"
    )

    ambiguous = sum(
        1
        for cell in all_cells
        if bool(cell.get("ambiguous", False))
    )

    scores = []

    for cell in all_cells:

        try:
            score = float(cell.get("score", 0.0))

        except (TypeError, ValueError):
            continue

        if np.isfinite(score):
            scores.append(score)

    lines.append(f"  Total cells: {total_cells}")
    lines.append(
        f"  Cells with a selected letter: {total_cells - unreadable}"
    )
    lines.append(f"  Unreadable cells ('?'): {unreadable}")
    lines.append(
        f"  Ambiguous cells flagged by recognizer: {ambiguous}"
    )

    if scores:

        lines.append(
            f"  Mean recognition score: {np.mean(scores):.4f}"
        )

        lines.append(
            f"  Median recognition score: {np.median(scores):.4f}"
        )

        lines.append(
            f"  Minimum recognition score: {np.min(scores):.4f}"
        )

        lines.append(
            "  Note: these are similarity scores, not calibrated probabilities."
        )

    if recognition:

        lines.append("  Recognized letter grid:")

        for row in recognition:
            lines.append(
                "    " + " ".join(
                    str(cell.get("letter", "?"))
                    for cell in row
                )
            )

    uncertain_cells = []

    for row_index, row in enumerate(recognition):

        for col_index, cell in enumerate(row):

            if not bool(cell.get("ambiguous", False)):
                continue

            ranking = cell.get("ranking") or []

            top_candidates = []

            for candidate in ranking[:3]:

                try:
                    top_candidates.append(
                        f"{candidate.get('letter', '?')}"
                        f"({float(candidate.get('score', 0.0)):.3f})"
                    )

                except (TypeError, ValueError):
                    continue

            uncertain_cells.append((
                row_index + 1,
                col_index + 1,
                str(cell.get("letter", "?")),
                ", ".join(top_candidates)
                if top_candidates
                else "no candidate details",
            ))

    if uncertain_cells:

        lines.append("  Ambiguous-cell details:")

        for row, col, chosen, candidates in uncertain_cells[
            :MAX_AMBIGUOUS_CELLS_IN_REPORT
        ]:

            lines.append(
                f"    Cell ({row},{col}): "
                f"selected={chosen} | top candidates: {candidates}"
            )

        remaining = (
            len(uncertain_cells)
            - MAX_AMBIGUOUS_CELLS_IN_REPORT
        )

        if remaining > 0:
            lines.append(
                f"    ... and {remaining} more ambiguous cells."
            )

    return lines


# ============================================================
# 12. EXACT MISMATCH CELL DIAGNOSTICS
# ============================================================

def save_mismatch_debug(result, frame_number, pipeline):
    """
    Save the exact cells where word-search results required OCR corrections.

    Images:
        raw   = cell crop before grid-line removal
        clean = cell crop after grid-line removal
        hard  = binary normalized glyph
        soft  = grayscale normalized glyph

    This function must never interrupt the main video processing.
    """

    try:

        word_results = result.get("word_search_results") or []

        positions = {}

        # Collect mismatch locations from the actual selected word matches.
        for word_result in word_results:

            matches = word_result.get("matches") or []

            if not matches:
                continue

            best_match = matches[0]

            for mismatch in best_match.get("mismatches", []):

                position = tuple(mismatch["position"])

                positions.setdefault(position, []).append({
                    "word": word_result.get("word", "?"),
                    "expected": mismatch.get("expected", "?"),
                    "recognized": mismatch.get("recognized", "?"),
                    "expected_score": mismatch.get(
                        "expected_candidate_score"
                    ),
                    "score_gap": mismatch.get("score_gap"),
                })

        if not positions:

            print(
                f"[Frame {frame_number}] "
                "No OCR mismatch cells to save."
            )

            return

        debug_dir = (
            OUTPUT_DIR
            / "cell_debug"
            / f"frame_{frame_number:06d}"
        )

        debug_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Extract cells before strip_grid_lines.
        # This uses the exact same layout and crop margin as the pipeline.
        raw_cells = extract_cells(
            result["warped_image"],
            result["layout"],
            margin=pipeline.cell_margin,
        )

        # These are the actual cells used by recognize_grid().
        clean_cells = result["cells"]

        recognition = result["recognition"]

        # Save the complete rectified grid for context.
        cv2.imwrite(
            str(debug_dir / "warped_grid.png"),
            result["warped_image"],
        )

        report_lines = [
            "=" * 65,
            "EXACT VIDEO OCR MISMATCH CELL REPORT",
            "=" * 65,
            f"Video frame: {frame_number}",
            f"Grid dimensions: {result['rows']} x {result['cols']}",
            f"Number of mismatch cells: {len(positions)}",
            "",
            "Image definitions:",
            "  raw   = before grid-line removal",
            "  clean = after grid-line removal",
            "  hard  = binary normalized glyph",
            "  soft  = grayscale normalized glyph",
            "",
        ]

        print("\n" + "=" * 60)
        print("EXACT OCR CELL DIAGNOSTICS")
        print("=" * 60)

        print("Frame:", frame_number)
        print("Mismatch cells:", len(positions))

        for (row, col), details in sorted(positions.items()):

            if not (
                0 <= row < len(clean_cells)
                and 0 <= col < len(clean_cells[row])
            ):
                report_lines.append(
                    f"Invalid cell position: ({row+1},{col+1})"
                )
                continue

            raw = raw_cells[row][col]
            clean = clean_cells[row][col]

            # Build a descriptive filename.
            expected = details[0]["expected"]
            recognized = details[0]["recognized"]

            name = (
                f"row_{row+1:02d}_col_{col+1:02d}_"
                f"expected_{expected}_recognized_{recognized}"
            )

            image_outputs = {
                f"{name}_raw.png": raw,
                f"{name}_clean.png": clean,
            }

            # Save raw and cleaned cell images.
            for filename, image in image_outputs.items():

                saved = cv2.imwrite(
                    str(debug_dir / filename),
                    image,
                )

                if not saved:
                    print("Could not save:", filename)

            # Generate hard and soft normalized versions.
            try:

                hard = normalize_glyph(clean)

                if not cv2.imwrite(
                    str(debug_dir / f"{name}_hard.png"),
                    hard,
                ):
                    print("Could not save hard image.")

            except Exception as error:

                hard = None

                print(
                    f"Hard normalization failed for "
                    f"({row+1},{col+1}): {error}"
                )

            try:

                soft = normalize_glyph_soft(clean)

                soft_image = np.clip(
                    soft * 255.0,
                    0,
                    255,
                ).astype(np.uint8)

                if not cv2.imwrite(
                    str(debug_dir / f"{name}_soft.png"),
                    soft_image,
                ):
                    print("Could not save soft image.")

            except Exception as error:

                print(
                    f"Soft normalization failed for "
                    f"({row+1},{col+1}): {error}"
                )

            cell_result = recognition[row][col]

            ranking = cell_result.get("ranking") or []

            candidate_details = (
                cell_result.get("candidate_details") or []
            )

            report_lines.extend([
                "-" * 65,
                f"Cell: row {row+1}, column {col+1}",
                f"Selected letter: {cell_result.get('letter')}",
                f"Ambiguous flag: {cell_result.get('ambiguous')}",
                f"Winner margin: {cell_result.get('margin')}",
                f"Shape features: {cell_result.get('shape_features')}",
                "",
                "Related words:",
            ])

            print(f"\nCell ({row+1},{col+1})")

            for detail in details:

                print(
                    f"  Word: {detail['word']} | "
                    f"Expected: {detail['expected']} | "
                    f"Recognized: {detail['recognized']}"
                )

                report_lines.append(
                    f"  Word: {detail['word']} | "
                    f"Expected: {detail['expected']} | "
                    f"Recognized: {detail['recognized']}"
                )

            print(
                "  Selected letter:",
                cell_result.get("letter"),
            )

            print(
                "  Ambiguous flag:",
                cell_result.get("ambiguous"),
            )

            print(
                "  Margin:",
                cell_result.get("margin"),
            )

            print("  Top candidates:")

            report_lines.extend([
                "",
                "Top five ranked candidates:",
            ])

            for candidate in ranking[:5]:

                letter = candidate.get("letter", "?")
                score = float(candidate.get("score", 0.0))

                print(
                    f"    {letter}: {score:.5f}"
                )

                report_lines.append(
                    f"  {letter}: {score:.6f}"
                )

            report_lines.extend([
                "",
                "Candidate feature scores:",
            ])

            print("  Candidate feature details:")

            for candidate in candidate_details[:5]:

                letter = candidate.get("letter", "?")

                feature_names = (
                    "visual_score",
                    "shape_score",
                    "hog_score",
                    "hu_score",
                    "zone_score",
                    "projection_score",
                    "holes_score",
                    "aspect_score",
                )

                feature_values = []

                for feature_name in feature_names:

                    value = candidate.get(feature_name)

                    if value is None:
                        continue

                    feature_values.append(
                        f"{feature_name}={float(value):.4f}"
                    )

                detail_text = ", ".join(feature_values)

                print(f"    {letter}: {detail_text}")

                report_lines.append(
                    f"  {letter}: {detail_text}"
                )

            report_lines.extend([
                "",
                f"Saved image prefix: {name}",
                "",
            ])

        report_lines.extend([
            "=" * 65,
            "END OF CELL REPORT",
            "=" * 65,
        ])

        report_file = debug_dir / "cell_report.txt"

        report_file.write_text(
            "\n".join(report_lines),
            encoding="utf-8",
        )

        print("\nCell images and report saved to:")
        print(debug_dir.resolve())

    except Exception as error:

        # Diagnostic problems must not make a successful video READ fail.
        print(
            f"\n[Frame {frame_number}] "
            f"Cell diagnostic saving failed: "
            f"{type(error).__name__}: {error}"
        )


# ============================================================
# 13. DIAGNOSTIC REPORT HELPERS
# ============================================================

def _counter_lines(counter, empty_text="None"):
    """Format a Counter as readable report lines."""

    if not counter:
        return [f"  {empty_text}"]

    return [
        f"  {reason}: {count}"
        for reason, count in counter.most_common()
    ]


def _word_status_counts(word_results):
    """Count exact, approximate and not-found word results."""

    exact = sum(
        1 for item in word_results
        if item.get("status") == "found_exact"
    )

    approximate = sum(
        1 for item in word_results
        if item.get("status") == "found_approximate"
    )

    not_found = len(word_results) - exact - approximate

    return exact, approximate, not_found


def _format_word_results(word_results):
    """Create detailed report lines for all requested words."""

    lines = []

    if not word_results:
        return ["  No word-search results are available."]

    for item in word_results:

        word = str(item.get("word", "?"))
        status = item.get("status", "not_found")
        matches = item.get("matches") or []

        if status == "found_exact":
            label = "EXACT"

        elif status == "found_approximate":
            label = "APPROXIMATE"

        else:
            label = "NOT FOUND / NOT CONFIRMED"

        lines.append(f"  [{label}] {word}")

        if not matches:

            if status not in ("found_exact", "found_approximate"):
                lines.append(
                    "      No acceptable path was found in the recognized grid."
                )

            continue

        best = matches[0]

        direction = best.get("direction", "unknown")
        start = best.get("start")
        end = best.get("end")
        errors = best.get("errors", 0)

        lines.append(
            f"      Direction: {direction} | Recognition mismatches: {errors}"
        )

        if start is not None and end is not None:

            try:
                start_text = (
                    int(start[0]) + 1,
                    int(start[1]) + 1,
                )

                end_text = (
                    int(end[0]) + 1,
                    int(end[1]) + 1,
                )

                lines.append(
                    f"      Start cell: {start_text} | End cell: {end_text}"
                )

            except (TypeError, ValueError, IndexError):
                pass

        mismatches = best.get("mismatches") or []

        for mismatch in mismatches:

            position = mismatch.get("position")
            expected = mismatch.get("expected", "?")
            recognized = mismatch.get("recognized", "?")
            expected_score = mismatch.get("expected_candidate_score")
            score_gap = mismatch.get("score_gap")

            if position is not None:

                try:
                    cell_text = (
                        f"row {int(position[0]) + 1}, "
                        f"column {int(position[1]) + 1}"
                    )

                except (TypeError, ValueError, IndexError):
                    cell_text = str(position)

            else:
                cell_text = "unknown cell"

            detail = (
                f"      Mismatch at {cell_text}: "
                f"expected={expected}, recognized={recognized}"
            )

            if expected_score is not None:
                detail += (
                    f", expected-candidate score={float(expected_score):.4f}"
                )

            if score_gap is not None:
                detail += f", score gap={float(score_gap):.4f}"

            lines.append(detail)

    return lines


def _format_recognition_summary(result):
    """Summarize per-cell recognition and list uncertain cells."""

    lines = []

    if result is None:
        return ["  No successful grid recognition is available."]

    recognition = result.get("recognition") or []

    all_cells = [
        cell
        for row in recognition
        for cell in row
    ]

    total_cells = len(all_cells)

    if total_cells == 0:
        return ["  Recognition matrix is empty."]

    unreadable = sum(
        1
        for cell in all_cells
        if cell.get("letter", "?") == "?"
    )

    ambiguous = sum(
        1
        for cell in all_cells
        if bool(cell.get("ambiguous", False))
    )

    scores = []

    for cell in all_cells:

        try:
            score = float(cell.get("score", 0.0))

        except (TypeError, ValueError):
            continue

        if np.isfinite(score):
            scores.append(score)

    lines.append(f"  Total cells: {total_cells}")
    lines.append(
        f"  Cells with a selected letter: {total_cells - unreadable}"
    )
    lines.append(f"  Unreadable cells ('?'): {unreadable}")
    lines.append(
        f"  Ambiguous cells flagged by recognizer: {ambiguous}"
    )

    if scores:

        lines.append(
            f"  Mean recognition score: {np.mean(scores):.4f}"
        )

        lines.append(
            f"  Median recognition score: {np.median(scores):.4f}"
        )

        lines.append(
            f"  Minimum recognition score: {np.min(scores):.4f}"
        )

        lines.append(
            "  Note: these are similarity scores, not calibrated probabilities."
        )

    if recognition:

        lines.append("  Recognized letter grid:")

        for row in recognition:
            lines.append(
                "    " + " ".join(
                    str(cell.get("letter", "?"))
                    for cell in row
                )
            )

    uncertain_cells = []

    for row_index, row in enumerate(recognition):

        for col_index, cell in enumerate(row):

            if not bool(cell.get("ambiguous", False)):
                continue

            ranking = cell.get("ranking") or []

            top_candidates = []

            for candidate in ranking[:3]:

                try:
                    top_candidates.append(
                        f"{candidate.get('letter', '?')}"
                        f"({float(candidate.get('score', 0.0)):.3f})"
                    )

                except (TypeError, ValueError):
                    continue

            uncertain_cells.append((
                row_index + 1,
                col_index + 1,
                str(cell.get("letter", "?")),
                ", ".join(top_candidates)
                if top_candidates
                else "no candidate details",
            ))

    if uncertain_cells:

        lines.append("  Ambiguous-cell details:")

        for row, col, chosen, candidates in uncertain_cells[
            :MAX_AMBIGUOUS_CELLS_IN_REPORT
        ]:

            lines.append(
                f"    Cell ({row},{col}): "
                f"selected={chosen} | top candidates: {candidates}"
            )

        remaining = (
            len(uncertain_cells)
            - MAX_AMBIGUOUS_CELLS_IN_REPORT
        )

        if remaining > 0:
            lines.append(
                f"    ... and {remaining} more ambiguous cells."
            )

    return lines


def build_diagnostic_report(
    video_path,
    output_path,
    words,
    video_info,
    stats,
    latest_result,
    read_history,
    tracking_failure_reasons,
    detection_failure_reasons,
    read_failure_reasons,
    pose_failure_reasons,
    run_status,
    started_at,
    finished_at,
):
    """Build a detailed, data-driven text report for this video run."""

    lines = []

    separator = "=" * 72

    lines.extend([
        separator,
        "                    AR WORD SEARCH - DIAGNOSTIC REPORT",
        separator,
        "",
        "RUN INFORMATION",
        f"  Status: {run_status}",
        f"  Started: {started_at}",
        f"  Finished: {finished_at}",
        f"  Input video: {video_path.name}",
        f"  Input path: {video_path}",
        f"  Output video: {output_path}",
        f"  Requested words ({len(words)}): {', '.join(words)}",
        "",
        "VIDEO INFORMATION",
        f"  Resolution: {video_info['width']} x {video_info['height']}",
        f"  Source FPS: {video_info['source_fps']:.2f}",
        f"  Total frames reported by video: {video_info['total_frames']}",
        f"  Estimated source duration: {video_info['duration_seconds']:.2f} seconds",
        f"  Frames actually read: {stats['frames_read']}",
        f"  Read-frame coverage: {stats['frames_read']}/{video_info['total_frames']}",
        f"  Processing wall time: {stats['wall_seconds']:.2f} seconds",
        f"  Time spent inside frame loop: {stats['loop_seconds']:.2f} seconds",
        f"  Average loop FPS: {stats['average_loop_fps']:.2f}",
        f"  Final processing FPS (EMA): {stats['processing_fps_ema']:.2f}",
        "",
        "GRID DETECTION AND INITIALIZATION",
        f"  Full grid detection attempts: {stats['detection_attempts']}",
        f"  Detection / first initialization failures: {stats['failed_detections']}",
        f"  Tracker initialization attempts: {stats['initialization_attempts']}",
        f"  Tracker initialization successes: {stats['initialization_successes']}",
        f"  Tracker initialization failures: {stats['initialization_failures']}",
        f"  Successful full reads (recognition + tracker reinitialization): {stats['successful_reads']}",
        f"  Pipeline recognition attempts: {stats['pipeline_read_attempts']}",
        f"  Pipeline recognition successes: {stats['pipeline_read_successes']}",
        f"  Pipeline recognition failures: {stats['pipeline_read_failures']}",
    ])

    if latest_result is not None:

        rows = int(latest_result.get("rows", 0))
        cols = int(latest_result.get("cols", 0))

        lines.extend([
            f"  Selected grid size: {rows} x {cols}",
            f"  Total grid cells: {rows * cols}",
            f"  Selected orientation / rotation index: {latest_result.get('rotation', 'unknown')}",
            f"  Grid-layout fit score: {float(latest_result.get('grid_score', 0.0)):.4f}",
        ])

        orientation_attempts = (
            latest_result.get("orientation_attempts") or []
        )

        if orientation_attempts:

            lines.append("  Orientation attempts:")

            for attempt in orientation_attempts:

                lines.append(
                    "    "
                    f"rotation={attempt.get('rotation')}, "
                    f"exact={attempt.get('exact')}, "
                    f"approx={attempt.get('approx')}, "
                    f"mean-score={float(attempt.get('mean_score', 0.0)):.4f}"
                )

    else:
        lines.append(
            "  Selected grid size: unavailable (no successful read)"
        )

    lines.extend([
        "",
        "LETTER RECOGNITION",
    ])

    lines.extend(
        _format_recognition_summary(latest_result)
    )

    lines.extend([
        "",
        "WORD SEARCH RESULTS (LATEST SUCCESSFUL READ)",
    ])

    word_results = (
        latest_result.get("word_search_results") or []
        if latest_result is not None
        else []
    )

    if word_results:

        exact, approximate, not_found = _word_status_counts(
            word_results
        )

        lines.extend([
            f"  Requested words: {len(words)}",
            f"  Exact matches: {exact}",
            f"  Approximate matches: {approximate}",
            f"  Not found / not confirmed: {not_found}",
        ])

    else:
        lines.append("  No word-search result is available.")

    lines.extend(
        _format_word_results(word_results)
    )

    if read_history:

        lines.extend([
            "",
            "SUCCESSFUL READ HISTORY",
        ])

        for read_index, read_item in enumerate(
            read_history,
            start=1,
        ):

            read_result = read_item["result"]

            read_words = (
                read_result.get("word_search_results") or []
            )

            exact, approximate, not_found = (
                _word_status_counts(read_words)
            )

            lines.append(
                f"  Read {read_index} at frame {read_item['frame']}: "
                f"grid={read_result.get('rows')}x{read_result.get('cols')}, "
                f"exact={exact}, approximate={approximate}, "
                f"not-found={not_found}"
            )

    else:

        lines.extend([
            "",
            "SUCCESSFUL READ HISTORY",
            "  No successful full read was completed.",
        ])

    update_attempts = stats["tracking_update_attempts"]
    update_successes = stats["tracking_update_successes"]
    update_failures = stats["tracking_update_failures"]

    update_rate = (
        100.0 * update_successes / update_attempts
        if update_attempts
        else 0.0
    )

    lines.extend([
        "",
        "OPTICAL FLOW TRACKING",
        f"  Tracking update attempts (LOCK + READ + TRACK): {update_attempts}",
        f"  Successful tracking updates: {update_successes}",
        f"  Failed tracking updates: {update_failures}",
        f"  Tracking update success rate: {update_rate:.2f}%",
        f"  Successfully tracked frames in TRACK state: {stats['tracked_frames']}",
        f"  Total tracking/read errors (legacy combined counter): {stats['tracking_failures']}",
        f"  Successful LOCK confirmations: {stats['lock_confirmations']}",
        "  Tracking failure reasons:",
    ])

    lines.extend(
        _counter_lines(tracking_failure_reasons)
    )

    lines.append("  Grid detection failure reasons:")

    lines.extend(
        _counter_lines(detection_failure_reasons)
    )

    lines.append("  Recognition / pipeline failure reasons:")

    lines.extend(
        _counter_lines(read_failure_reasons)
    )

    lines.append("  Pose-update failure reasons:")

    lines.extend(
        _counter_lines(pose_failure_reasons)
    )

    lines.extend([
        "",
        "IMPORTANT INTERPRETATION NOTES",
        "  - A word marked APPROXIMATE was found with one or more OCR-letter mismatches.",
        "  - NOT FOUND means no acceptable path was confirmed; it does not prove the word is absent from the physical puzzle.",
        "  - Letter recognition is performed during a full READ. TRACK frames update the board pose; they do not independently re-read every cell.",
        "  - Recognition scores are similarity scores and should not be interpreted as probabilities.",
        "",
        f"Report file: {OUTPUT_DIR / (video_path.stem + '_report.txt')}",
        f"Cell debug directory: {OUTPUT_DIR / 'cell_debug'}",
        separator,
    ])

    return "\n".join(lines)


# ============================================================
# 14. MAIN VIDEO PROCESSING
# ============================================================

def main():

    print("=" * 60)
    print("AR WORD SEARCH - VIDEO WITH OPTICAL FLOW TRACKING")
    print("=" * 60)

    # --------------------------------------------------------
    # Load input
    # --------------------------------------------------------

    video_path = find_video()

    print(f"Selected video: {video_path.name}")
    print(f"Video path: {video_path}")

    if not WORDS_FILE.is_file():
        raise FileNotFoundError(
            f"Words file not found: {WORDS_FILE}"
        )

    words = load_words(WORDS_FILE)

    print(f"Words loaded: {len(words)}")

    pipeline = WordSearchPipeline()

    tracker = LKHomographyTracker(
        **TRACKER_SETTINGS
    )

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not open video:\n{video_path}"
        )

    width = int(
        capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    source_fps = capture.get(
        cv2.CAP_PROP_FPS
    )

    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if width <= 0 or height <= 0:

        capture.release()

        raise RuntimeError(
            "The video reports invalid frame dimensions."
        )

    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 25.0

    estimated_video_duration = (
        total_frames / source_fps
        if total_frames > 0
        else 0.0
    )

    print(f"Resolution: {width} x {height}")
    print(f"Source FPS: {source_fps:.2f}")
    print(f"Total frames: {total_frames}")
    print(f"Estimated duration: {estimated_video_duration:.2f} seconds")

    print(
        f"Detection retry interval: {SEARCH_INTERVAL} frames"
    )

    print(
        "Tracking: Lucas-Kanade Optical Flow + RANSAC Homography"
    )

    # --------------------------------------------------------
    # Prepare output video and report paths
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / f"{video_path.stem}_tracked.mp4"
    )

    report_path = (
        OUTPUT_DIR
        / f"{video_path.stem}_report.txt"
    )

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        source_fps,
        (width, height),
    )

    if not writer.isOpened():

        capture.release()

        raise RuntimeError(
            f"Could not create output video:\n{output_path}"
        )

    # --------------------------------------------------------
    # State machine variables
    # --------------------------------------------------------

    state = "SEARCH"

    current_result = None

    tracking_info = None

    lock_success_count = 0
    tracking_failure_streak = 0

    last_search_frame = -SEARCH_INTERVAL

    animation_start_frame = None

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    frame_count = 0

    detection_attempts = 0

    successful_reads = 0

    tracked_frames = 0

    tracking_failures = 0

    failed_detections = 0

    processing_fps_ema = 0.0

    initialization_attempts = 0
    initialization_successes = 0
    initialization_failures = 0

    pipeline_read_attempts = 0
    pipeline_read_successes = 0
    pipeline_read_failures = 0

    tracking_update_attempts = 0
    tracking_update_successes = 0
    tracking_update_failures = 0

    lock_confirmations = 0
    pose_update_failures = 0

    tracking_failure_reasons = Counter()
    detection_failure_reasons = Counter()
    read_failure_reasons = Counter()
    pose_failure_reasons = Counter()

    read_history = []

    latest_successful_result = None

    paused = False

    last_display_frame = None

    loop_seconds_total = 0.0

    wall_start = time.perf_counter()

    started_at = datetime.now().astimezone().strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )

    run_status = "COMPLETED"

    stop_reason = "END_OF_VIDEO"

    caught_error = None

    print("\nStarting video processing...")

    print(
        "Keys: P = pause/resume | S = snapshot | "
        "R = reset | Q/ESC = quit"
    )

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL,
    )

    try:

        while True:

            # =================================================
            # PAUSE
            # =================================================

            if paused:

                key = cv2.waitKey(30) & 0xFF

                if key in (
                    ord("p"),
                    ord("P"),
                ):

                    paused = False

                elif key in (
                    ord("q"),
                    ord("Q"),
                    27,
                ):

                    print("Processing stopped by user.")

                    stop_reason = "USER_STOP"

                    break

                elif key in (
                    ord("r"),
                    ord("R"),
                ):

                    tracker.reset()

                    current_result = None
                    tracking_info = None

                    lock_success_count = 0
                    tracking_failure_streak = 0
                    animation_start_frame = None

                    state = "SEARCH"

                    last_search_frame = -SEARCH_INTERVAL

                elif (
                    key in (ord("s"), ord("S"))
                    and last_display_frame is not None
                ):

                    snapshot_dir = OUTPUT_DIR / "snapshots"

                    snapshot_dir.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    snapshot_path = (
                        snapshot_dir
                        / f"snapshot_{frame_count:06d}.png"
                    )

                    if cv2.imwrite(
                        str(snapshot_path),
                        last_display_frame,
                    ):

                        print(
                            f"Snapshot saved: {snapshot_path}"
                        )

                    else:

                        print(
                            f"Could not save snapshot: {snapshot_path}"
                        )

                continue

            # =================================================
            # READ NEXT FRAME
            # =================================================

            iteration_start = time.perf_counter()

            ok, frame = capture.read()

            if not ok:

                stop_reason = "END_OF_VIDEO"

                break

            frame_count += 1

            state_label = state
            pose_valid_this_frame = False

            # =================================================
            # LOST
            # =================================================

            if state == "LOST":

                tracker.reset()

                current_result = None
                tracking_info = None

                lock_success_count = 0
                tracking_failure_streak = 0
                animation_start_frame = None

                last_search_frame = (
                    frame_count - SEARCH_INTERVAL
                )

                state = "SEARCH"

                state_label = "LOST"

            # =================================================
            # SEARCH
            # =================================================

            elif state == "SEARCH":

                state_label = "SEARCH"

                should_search = (
                    frame_count - last_search_frame
                    >= SEARCH_INTERVAL
                )

                if should_search:

                    last_search_frame = frame_count

                    detection_attempts += 1

                    try:

                        detected_corners = detect_grid_corners(
                            frame
                        )

                        initialization_attempts += 1

                        initialization = tracker.initialize(
                            frame,
                            detected_corners,
                        )

                        tracking_info = initialization

                        if initialization["success"]:

                            initialization_successes += 1

                            lock_success_count = 0
                            tracking_failure_streak = 0

                            state = "LOCK"

                            state_label = "LOCK"

                        else:

                            initialization_failures += 1

                            tracker.reset()

                            failed_detections += 1

                            reason = str(
                                initialization.get(
                                    "reason",
                                    "unknown initialization failure",
                                )
                            )

                            detection_failure_reasons[reason] += 1

                            print(
                                f"[Frame {frame_count}] "
                                "Could not initialize tracking: "
                                f"{reason}"
                            )

                    except (
                        ValueError,
                        cv2.error,
                        np.linalg.LinAlgError,
                    ) as error:

                        tracker.reset()

                        failed_detections += 1

                        detection_failure_reasons[str(error)] += 1

                        print(
                            f"[Frame {frame_count}] "
                            f"Grid detection failed: {error}"
                        )

            # =================================================
            # LOCK
            # =================================================

            elif state == "LOCK":

                state_label = "LOCK"

                tracking_update_attempts += 1

                tracking_result = tracker.update(
                    frame
                )

                tracking_info = tracking_result

                if tracking_result["success"]:

                    tracking_update_successes += 1
                    tracking_failure_streak = 0

                    lock_success_count += 1

                    if (
                        lock_success_count
                        >= LOCK_CONFIRMATION_FRAMES
                    ):

                        lock_confirmations += 1

                        state = "READ"

                else:

                    tracking_update_failures += 1
                    tracking_failures += 1
                    tracking_failure_streak += 1

                    # A failed intermediate frame breaks consecutive confirmation.
                    lock_success_count = 0

                    reason = str(
                        tracking_result.get(
                            "reason",
                            "unknown tracking failure",
                        )
                    )

                    tracking_failure_reasons[reason] += 1

                    if (
                        tracking_failure_streak
                        > MAX_CONSECUTIVE_TRACKING_FAILURES
                    ):

                        state = "LOST"
                        state_label = "LOST"

                        print(
                            f"[Frame {frame_count}] "
                            f"Lock lost after retries: {reason}"
                        )

                    else:

                        # Keep the last valid tracker reference and retry.
                        state_label = "LOCK RETRY"

                        print(
                            f"[Frame {frame_count}] "
                            f"Temporary lock tracking failure "
                            f"({tracking_failure_streak}/"
                            f"{MAX_CONSECUTIVE_TRACKING_FAILURES}): "
                            f"{reason}"
                        )

            # =================================================
            # READ
            # =================================================

            elif state == "READ":

                state_label = "READ"

                tracking_update_attempts += 1

                tracking_result = tracker.update(
                    frame
                )

                tracking_info = tracking_result

                if not tracking_result["success"]:

                    tracking_update_failures += 1
                    tracking_failures += 1
                    tracking_failure_streak += 1

                    reason = str(
                        tracking_result.get(
                            "reason",
                            "unknown tracking failure",
                        )
                    )

                    tracking_failure_reasons[reason] += 1

                    if (
                        tracking_failure_streak
                        > MAX_CONSECUTIVE_TRACKING_FAILURES
                    ):

                        state = "LOST"
                        state_label = "LOST"

                        print(
                            f"[Frame {frame_count}] "
                            f"Tracking lost before reading after retries: "
                            f"{reason}"
                        )

                    else:

                        # Retry using the last validated reference frame.
                        state_label = "READ RETRY"

                        print(
                            f"[Frame {frame_count}] "
                            f"Temporary tracking failure before read "
                            f"({tracking_failure_streak}/"
                            f"{MAX_CONSECUTIVE_TRACKING_FAILURES}): "
                            f"{reason}"
                        )

                else:

                    tracking_update_successes += 1
                    tracking_failure_streak = 0

                    pipeline_read_attempts += 1

                    try:

                        result = pipeline.process_image(
                            frame,
                            words=words,
                            detected_corners=tracking_result["corners"],
                        )

                        pipeline_read_successes += 1

                        # Save diagnostic images from THIS exact frame.
                        # Diagnostic saving does not interrupt recognition.
                        save_mismatch_debug(
                            result,
                            frame_count,
                            pipeline,
                        )

                        # Reinitialize tracker with the corner ordering
                        # selected by the pipeline's orientation evaluation.

                        initialization_attempts += 1

                        initialization = tracker.initialize(
                            frame,
                            result["corners"],
                        )

                        tracking_info = initialization

                        if not initialization["success"]:

                            initialization_failures += 1

                            raise RuntimeError(
                                "Could not initialize tracking after recognition: "
                                + str(
                                    initialization.get(
                                        "reason",
                                        "unknown reason",
                                    )
                                )
                            )

                        initialization_successes += 1

                        current_result = result

                        pose_valid_this_frame = True
                        tracking_failure_streak = 0

                        latest_successful_result = result

                        successful_reads += 1

                        read_history.append({
                            "frame": frame_count,
                            "result": result,
                        })

                        animation_start_frame = frame_count

                        state = "TRACK"

                    except (
                        ValueError,
                        RuntimeError,
                        cv2.error,
                        np.linalg.LinAlgError,
                    ) as error:

                        tracking_failures += 1

                        read_failure_reasons[str(error)] += 1

                        current_result = None

                        tracker.reset()

                        state = "LOST"

                        state_label = "LOST"

                        print(
                            f"[Frame {frame_count}] "
                            f"Recognition/read failed: {error}"
                        )

            # =================================================
            # TRACK
            # =================================================

            elif state == "TRACK":

                state_label = "TRACK"

                tracking_update_attempts += 1

                tracking_result = tracker.update(
                    frame
                )

                tracking_info = tracking_result

                if tracking_result["success"]:

                    tracking_update_successes += 1
                    tracking_failure_streak = 0

                    try:

                        current_result = update_result_with_tracked_pose(
                            current_result,
                            frame,
                            tracking_result,
                        )

                        tracked_frames += 1
                        pose_valid_this_frame = True

                    except (
                        ValueError,
                        KeyError,
                        np.linalg.LinAlgError,
                    ) as error:

                        pose_update_failures += 1
                        tracking_failures += 1

                        pose_failure_reasons[str(error)] += 1

                        tracker.reset()

                        current_result = None

                        state = "LOST"
                        state_label = "LOST"

                        print(
                            f"[Frame {frame_count}] "
                            f"Pose update failed: {error}"
                        )

                else:

                    tracking_update_failures += 1
                    tracking_failures += 1
                    tracking_failure_streak += 1

                    reason = str(
                        tracking_result.get(
                            "reason",
                            "unknown tracking failure",
                        )
                    )

                    tracking_failure_reasons[reason] += 1

                    if (
                        tracking_failure_streak
                        > MAX_CONSECUTIVE_TRACKING_FAILURES
                    ):

                        current_result = None

                        state = "LOST"
                        state_label = "LOST"

                        print(
                            f"[Frame {frame_count}] "
                            f"Tracking lost after retries: {reason}"
                        )

                    else:

                        # Never draw a stale pose on a frame that failed tracking.
                        # The last valid reference is retained for the next attempt.
                        state_label = "TRACK RETRY"

                        print(
                            f"[Frame {frame_count}] "
                            f"Temporary tracking failure "
                            f"({tracking_failure_streak}/"
                            f"{MAX_CONSECUTIVE_TRACKING_FAILURES}): "
                            f"{reason}"
                        )

            # =================================================
            # DRAW AR RESULTS
            # =================================================

            if (
                current_result is not None
                and state == "TRACK"
                and pose_valid_this_frame
            ):

                elapsed_frames = max(
                    0,
                    frame_count - (
                        animation_start_frame
                        if animation_start_frame is not None
                        else frame_count
                    ),
                )

                output_frame = draw_result(
                    frame,
                    current_result,
                    elapsed_frames,
                    source_fps,
                )

            else:

                output_frame = frame.copy()

                if (
                    state_label == "LOCK"
                    and tracker.corners is not None
                ):

                    draw_grid_boundary(
                        output_frame,
                        tracker.corners,
                    )

            # =================================================
            # DISPLAY STATUS
            # =================================================

            draw_runtime_status(
                output_frame,
                state_label,
                tracking_info,
                processing_fps_ema,
            )

            # =================================================
            # WRITE AND DISPLAY FRAME
            # =================================================

            writer.write(
                output_frame
            )

            last_display_frame = output_frame.copy()

            display_frame = resize_for_display(
                output_frame
            )

            cv2.imshow(
                WINDOW_NAME,
                display_frame,
            )

            key = cv2.waitKey(1) & 0xFF

            # =================================================
            # MEASURE PROCESSING FPS
            # =================================================

            iteration_seconds = max(
                time.perf_counter() - iteration_start,
                1e-9,
            )

            loop_seconds_total += iteration_seconds

            instant_fps = 1.0 / iteration_seconds

            if processing_fps_ema == 0.0:

                processing_fps_ema = instant_fps

            else:

                processing_fps_ema = (
                    0.90 * processing_fps_ema
                    + 0.10 * instant_fps
                )

            # =================================================
            # KEYBOARD CONTROLS
            # =================================================

            if key in (
                ord("q"),
                ord("Q"),
                27,
            ):

                print("Processing stopped by user.")

                stop_reason = "USER_STOP"

                break

            elif key in (
                ord("p"),
                ord("P"),
            ):

                paused = True

            elif key in (
                ord("s"),
                ord("S"),
            ):

                snapshot_dir = OUTPUT_DIR / "snapshots"

                snapshot_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                snapshot_path = (
                    snapshot_dir
                    / f"snapshot_{frame_count:06d}.png"
                )

                if cv2.imwrite(
                    str(snapshot_path),
                    output_frame,
                ):

                    print(
                        f"Snapshot saved: {snapshot_path}"
                    )

                else:

                    print(
                        f"Could not save snapshot: {snapshot_path}"
                    )

            elif key in (
                ord("r"),
                ord("R"),
            ):

                tracker.reset()

                current_result = None
                tracking_info = None

                lock_success_count = 0
                tracking_failure_streak = 0
                animation_start_frame = None

                state = "SEARCH"

                last_search_frame = -SEARCH_INTERVAL

    except Exception as error:

        caught_error = error

        run_status = "ERROR"

        print(
            f"\nUnexpected processing error: "
            f"{type(error).__name__}: {error}"
        )

    finally:

        capture.release()

        writer.release()

        cv2.destroyAllWindows()

    if (
        stop_reason == "USER_STOP"
        and run_status != "ERROR"
    ):

        run_status = "STOPPED BY USER"

    finished_at = datetime.now().astimezone().strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )

    wall_seconds = max(
        time.perf_counter() - wall_start,
        1e-9,
    )

    average_loop_fps = (
        frame_count / loop_seconds_total
        if loop_seconds_total > 0
        else 0.0
    )

    # --------------------------------------------------------
    # Build statistics
    # --------------------------------------------------------

    stats = {
        "frames_read": frame_count,
        "detection_attempts": detection_attempts,
        "successful_reads": successful_reads,
        "tracked_frames": tracked_frames,
        "tracking_failures": tracking_failures,
        "failed_detections": failed_detections,
        "processing_fps_ema": processing_fps_ema,

        "initialization_attempts": initialization_attempts,
        "initialization_successes": initialization_successes,
        "initialization_failures": initialization_failures,

        "pipeline_read_attempts": pipeline_read_attempts,
        "pipeline_read_successes": pipeline_read_successes,
        "pipeline_read_failures": pipeline_read_failures,

        "tracking_update_attempts": tracking_update_attempts,
        "tracking_update_successes": tracking_update_successes,
        "tracking_update_failures": tracking_update_failures,

        "lock_confirmations": lock_confirmations,
        "pose_update_failures": pose_update_failures,

        "wall_seconds": wall_seconds,
        "loop_seconds": loop_seconds_total,
        "average_loop_fps": average_loop_fps,
    }

    video_info = {
        "width": width,
        "height": height,
        "source_fps": float(source_fps),
        "total_frames": total_frames,
        "duration_seconds": estimated_video_duration,
    }

    # --------------------------------------------------------
    # Create diagnostic report
    # --------------------------------------------------------

    report_text = build_diagnostic_report(
        video_path=video_path,
        output_path=output_path,
        words=words,
        video_info=video_info,
        stats=stats,
        latest_result=latest_successful_result,
        read_history=read_history,
        tracking_failure_reasons=tracking_failure_reasons,
        detection_failure_reasons=detection_failure_reasons,
        read_failure_reasons=read_failure_reasons,
        pose_failure_reasons=pose_failure_reasons,
        run_status=run_status,
        started_at=started_at,
        finished_at=finished_at,
    )

    try:

        report_path.write_text(
            report_text,
            encoding="utf-8",
        )

        report_saved = True

    except OSError as error:

        report_saved = False

        print(
            f"Could not save diagnostic report: {error}"
        )

    # ========================================================
    # FINAL CONSOLE REPORT
    # ========================================================

    print("\n" + "=" * 72)

    print("VIDEO PROCESSING FINISHED - DIAGNOSTIC SUMMARY")

    print("=" * 72)

    print(f"Status: {run_status}")

    print(f"Video: {video_path.name}")

    print(f"Resolution: {width} x {height}")

    print(
        f"Duration: {estimated_video_duration:.2f} seconds "
        f"| FPS: {source_fps:.2f}"
    )

    print(
        f"Frames read: {frame_count}/{total_frames}"
    )

    print()

    print("GRID / READING")

    print(
        f"  Grid detection attempts: {detection_attempts}"
    )

    print(
        f"  Detection/initialization failures: {failed_detections}"
    )

    print(
        f"  Tracker initialization: "
        f"{initialization_successes}/{initialization_attempts} successful"
    )

    print(
        f"  Successful full reads: {successful_reads}"
    )

    if latest_successful_result is not None:

        rows = latest_successful_result.get("rows", 0)
        cols = latest_successful_result.get("cols", 0)

        print(
            f"  Grid size: {rows} x {cols} "
            f"({rows * cols} cells)"
        )

        recognition = (
            latest_successful_result.get("recognition") or []
        )

        cells = [
            cell
            for row in recognition
            for cell in row
        ]

        ambiguous_count = sum(
            1
            for cell in cells
            if cell.get("ambiguous", False)
        )

        unreadable_count = sum(
            1
            for cell in cells
            if cell.get("letter", "?") == "?"
        )

        print(
            f"  Ambiguous cells: {ambiguous_count}"
        )

        print(
            f"  Unreadable cells: {unreadable_count}"
        )

        word_results = (
            latest_successful_result.get("word_search_results") or []
        )

        exact, approximate, not_found = (
            _word_status_counts(word_results)
        )

        print("\nWORD SEARCH")

        print(
            f"  Exact: {exact} | "
            f"Approximate: {approximate} | "
            f"Not found/not confirmed: {not_found}"
        )

        for line in _format_word_results(word_results):
            print(line)

    else:

        print(
            "  Grid size: unavailable (no successful full read)"
        )

        print(
            "  Word results: unavailable"
        )

    update_rate = (
        100.0 * tracking_update_successes / tracking_update_attempts
        if tracking_update_attempts
        else 0.0
    )

    print("\nTRACKING")

    print(
        f"  Tracking update attempts: {tracking_update_attempts}"
    )

    print(
        f"  Successful tracking updates: {tracking_update_successes}"
    )

    print(
        f"  Failed tracking updates: {tracking_update_failures}"
    )

    print(
        f"  Tracking update success rate: {update_rate:.2f}%"
    )

    print(
        f"  Successfully tracked frames in TRACK state: {tracked_frames}"
    )

    print(
        f"  Combined tracking/read errors: {tracking_failures}"
    )

    if tracking_failure_reasons:

        print("  Tracking failure reasons:")

        for reason, count in tracking_failure_reasons.most_common():
            print(f"    {reason}: {count}")

    print("\nPERFORMANCE")

    print(
        f"  Average loop FPS: {average_loop_fps:.2f}"
    )

    print(
        f"  Final processing FPS (EMA): {processing_fps_ema:.2f}"
    )

    print(
        f"  Processing wall time: {wall_seconds:.2f} seconds"
    )

    print("\nSAVED OUTPUTS")

    print(
        f"  Video: {output_path}"
    )

    if report_saved:

        print(
            f"  Diagnostic report: {report_path}"
        )

    else:

        print(
            "  Diagnostic report: NOT SAVED (see error above)"
        )

    print(
        f"  Cell diagnostics: {OUTPUT_DIR / 'cell_debug'}"
    )

    print("=" * 72)

    if caught_error is not None:
        raise caught_error


# ============================================================
# 15. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()