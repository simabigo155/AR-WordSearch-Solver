from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.grid import (
    detect_grid_corners,
    rectify_grid,
    infer_grid_layout,
    extract_cells,
    draw_grid_layout,
    strip_grid_lines,
    GridLayout,
)

from ar_wordsearch.lattice import (
    CELL,
    detect_lattice,
    rectify_lattice,
    lattice_cells,
)

from ar_wordsearch.letters import (
    load_templates,
    recognize_grid,
)

from ar_wordsearch.solver import (
    load_words,
    solve_word_search,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_TEMPLATES_PATH = (
    PROJECT_ROOT / "templates" / "templates.npz"
)

DEFAULT_WORDS_PATH = (
    PROJECT_ROOT / "data" / "input" / "words.txt"
)


# ============================================================
# WORD SEARCH PIPELINE
# ============================================================

class WordSearchPipeline:
    """Coordinate grid validation, perspective correction,
    recognition, and word searching.

    Grid dimensions are inferred dynamically. A detected quadrilateral
    is not accepted until visibility, lattice quality, cell occupancy,
    and recognition evidence have been checked.
    """

    def __init__(
        self,
        templates_path=DEFAULT_TEMPLATES_PATH,
        min_grid_size=4,
        max_grid_size=32,
        cell_margin=0.04,
        min_visible_fraction=0.72,
        min_layout_score=0.42,
        min_unmatched_mean_score=0.74,
        max_unmatched_ambiguous_ratio=0.45,
        min_cell_occupancy=0.40,
    ):
        if not isinstance(min_grid_size, int):
            raise ValueError("min_grid_size must be an integer.")

        if not isinstance(max_grid_size, int):
            raise ValueError("max_grid_size must be an integer.")

        if min_grid_size < 2 or max_grid_size < min_grid_size:
            raise ValueError("Invalid grid-size range.")

        if not isinstance(cell_margin, (int, float)):
            raise ValueError("cell_margin must be numeric.")

        if not 0 <= cell_margin < 0.25:
            raise ValueError("cell_margin must be in [0, 0.25).")

        if not 0.0 < min_visible_fraction <= 1.0:
            raise ValueError("min_visible_fraction must be in (0, 1].")

        if not 0.0 <= min_layout_score <= 1.0:
            raise ValueError("min_layout_score must be in [0, 1].")

        if not 0.0 <= min_unmatched_mean_score <= 1.0:
            raise ValueError(
                "min_unmatched_mean_score must be in [0, 1]."
            )

        if not 0.0 <= max_unmatched_ambiguous_ratio <= 1.0:
            raise ValueError(
                "max_unmatched_ambiguous_ratio must be in [0, 1]."
            )

        if not 0.0 <= min_cell_occupancy <= 1.0:
            raise ValueError("min_cell_occupancy must be in [0, 1].")

        self.min_grid_size = min_grid_size
        self.max_grid_size = max_grid_size
        self.cell_margin = float(cell_margin)
        self.min_visible_fraction = float(min_visible_fraction)
        self.min_layout_score = float(min_layout_score)
        self.min_unmatched_mean_score = float(min_unmatched_mean_score)
        self.max_unmatched_ambiguous_ratio = float(
            max_unmatched_ambiguous_ratio
        )
        self.min_cell_occupancy = float(min_cell_occupancy)

        # Load templates once and reuse them across video frames.
        self.templates = load_templates(templates_path)

        if not self.templates:
            raise ValueError("The templates file contains no letters.")

        # Template descriptors are computed once; doing it now keeps the
        # first real reading fast.
        blank = np.full((CELL, CELL), 255, np.uint8)
        blank[16:48, 28:36] = 0
        recognize_grid([[blank]], self.templates)

    # ========================================================
    # VISIBLE GRID CHECK
    # ========================================================

    @staticmethod
    def _visible_fraction(corners, image_shape):
        """Return the fraction of the quadrilateral inside the video frame."""

        points = np.asarray(corners, dtype=np.float32).reshape(4, 2)

        if not np.isfinite(points).all():
            raise ValueError("Grid corners contain non-finite coordinates.")

        polygon = points.reshape(-1, 1, 2)
        area = abs(float(cv2.contourArea(polygon)))

        if area < 100.0:
            raise ValueError("Detected grid region is too small.")

        height, width = image_shape[:2]

        frame_polygon = np.array(
            [
                [0.0, 0.0],
                [float(width - 1), 0.0],
                [float(width - 1), float(height - 1)],
                [0.0, float(height - 1)],
            ],
            dtype=np.float32,
        ).reshape(-1, 1, 2)

        try:
            intersection_area, _ = cv2.intersectConvexConvex(
                polygon.astype(np.float32),
                frame_polygon,
            )
        except cv2.error as error:
            raise ValueError(
                f"Could not calculate visible grid area: {error}"
            ) from error

        fraction = float(intersection_area) / max(area, 1e-6)

        return float(np.clip(fraction, 0.0, 1.0))

    # ========================================================
    # READ ONE GRID ORIENTATION
    # ========================================================

    def _read_sheet(self, image, corners, rotation, lattice=None):
        """Warp, infer layout, extract cells, and recognize one orientation."""

        rolled = np.roll(
            np.asarray(corners, dtype=np.float32),
            -rotation,
            axis=0,
        )

        if lattice is not None:
            # Ruled grid: its size is already known from the cell lines.
            rows, cols = lattice["rows"], lattice["cols"]
            if rotation % 2:
                rows, cols = cols, rows
            warped, forward_matrix, inverse_matrix = rectify_lattice(
                image, rolled, rows, cols
            )
            layout = GridLayout(
                rows=rows,
                cols=cols,
                x_edges=tuple(float(c * CELL) for c in range(cols + 1)),
                y_edges=tuple(float(r * CELL) for r in range(rows + 1)),
                score=1.0,
                x_spacing=float(CELL),
                y_spacing=float(CELL),
                component_count=rows * cols,
            )
            cells = lattice_cells(warped, rows, cols)

        else:
            warped, forward_matrix, inverse_matrix = rectify_grid(
                image,
                rolled,
                return_transform=True,
                assume_ordered=True,
            )

            layout = infer_grid_layout(
                warped,
                min_grid_size=self.min_grid_size,
                max_grid_size=self.max_grid_size,
            )

            if layout.score < self.min_layout_score:
                raise ValueError(
                    f"Grid layout quality is too low ({layout.score:.3f})."
                )

            if layout.occupancy < self.min_cell_occupancy:
                raise ValueError(
                    "Grid cell occupancy is too low "
                    f"({layout.occupancy:.3f})."
                )

            # Remove printed grid lines before extracting letters.
            clean = strip_grid_lines(warped, layout)

            cells = extract_cells(
                clean,
                layout,
                margin=self.cell_margin,
            )

        recognition = recognize_grid(
            cells,
            self.templates,
        )

        all_results = [
            result
            for row in recognition
            for result in row
        ]

        if not all_results:
            raise ValueError("Recognition returned an empty grid.")

        scores = [
            float(result.get("score", 0.0))
            for result in all_results
        ]

        scores = [
            score for score in scores
            if np.isfinite(score)
        ]

        ambiguous_count = sum(
            1
            for result in all_results
            if bool(result.get("ambiguous", False))
        )

        unreadable_count = sum(
            1
            for result in all_results
            if result.get("letter", "?") == "?"
        )

        total_cells = len(all_results)

        return {
            "rotation": rotation,
            "corners": rolled,
            "warped": warped,
            "forward": forward_matrix,
            "inverse": inverse_matrix,
            "layout": layout,
            "cells": cells,
            "recognition": recognition,
            "mean_score": (
                float(np.mean(scores))
                if scores else 0.0
            ),
            "median_score": (
                float(np.median(scores))
                if scores else 0.0
            ),
            "min_score": (
                float(np.min(scores))
                if scores else 0.0
            ),
            "ambiguous_count": int(ambiguous_count),
            "ambiguous_ratio": (
                ambiguous_count / max(1, total_cells)
            ),
            "unreadable_count": int(unreadable_count),
            "unreadable_ratio": (
                unreadable_count / max(1, total_cells)
            ),
            "total_cells": int(total_cells),
        }

    # ========================================================
    # WORD SEARCH
    # ========================================================

    @staticmethod
    def _solve(sheet, words):

        recognition = sheet["recognition"]

        return solve_word_search(
            letter_grid=[
                [
                    result["letter"]
                    for result in row
                ]
                for row in recognition
            ],
            words=words,
            confidence_grid=[
                [
                    result["score"]
                    for result in row
                ]
                for row in recognition
            ],
            candidates_grid=[
                [
                    result["candidates"]
                    for result in row
                ]
                for row in recognition
            ],
        )

    @staticmethod
    def _tally(results):

        exact = sum(
            1
            for result in results
            if result.get("status") == "found_exact"
        )

        approximate = sum(
            1
            for result in results
            if result.get("status") == "found_approximate"
        )

        return exact, approximate

    @staticmethod
    def _quality_key(sheet):
        """Rank orientations by word evidence first, then image quality."""

        exact = int(sheet.get("exact", 0))
        approximate = int(sheet.get("approx", 0))
        matched = exact + approximate

        layout = sheet["layout"]

        quality = (
            0.55 * float(sheet["mean_score"])
            + 0.25 * float(layout.score)
            + 0.15 * (1.0 - float(sheet["ambiguous_ratio"]))
            + 0.05 * float(layout.occupancy)
        )

        return (
            exact,
            approximate,
            matched,
            quality,
        )

    def _validate_selected_sheet(self, sheet, words):
        """Reject geometrically valid-looking but unreadable false grids."""

        layout = sheet["layout"]

        if layout.score < self.min_layout_score:
            raise ValueError(
                f"Rejected grid: low geometric score ({layout.score:.3f})."
            )

        if layout.occupancy < self.min_cell_occupancy:
            raise ValueError(
                "Rejected grid: insufficient letter occupancy "
                f"({layout.occupancy:.3f})."
            )

        if sheet["unreadable_ratio"] > 0.15:
            raise ValueError(
                "Rejected grid: too many unreadable cells "
                f"({sheet['unreadable_ratio']:.1%})."
            )

        exact = int(sheet.get("exact", 0))
        approximate = int(sheet.get("approx", 0))
        matched_words = exact + approximate

        # A requested word cannot fit if both grid dimensions are shorter
        # than the word. This is dynamic and does not assume a 12x12 grid.
        if words:
            longest_word = max(
                len(str(word).strip())
                for word in words
            )

            if max(layout.rows, layout.cols) < longest_word:
                raise ValueError(
                    "Rejected grid: its dimensions "
                    f"{layout.rows}x{layout.cols} cannot contain the longest "
                    f"requested word ({longest_word} letters)."
                )

        # When no requested words are found, demand stronger visual evidence.
        if words is not None and len(words) > 0 and matched_words == 0:

            if sheet["mean_score"] < self.min_unmatched_mean_score:
                raise ValueError(
                    "Rejected grid: no requested words were found and "
                    "the mean letter score is too low "
                    f"({sheet['mean_score']:.3f})."
                )

            if (
                sheet["ambiguous_ratio"]
                > self.max_unmatched_ambiguous_ratio
            ):
                raise ValueError(
                    "Rejected grid: no requested words were found and "
                    "too many cells are ambiguous "
                    f"({sheet['ambiguous_ratio']:.1%})."
                )

    # ========================================================
    # VALIDATE TRACKED CORNERS
    # ========================================================

    @staticmethod
    def _validate_supplied_corners(corners):
        """Validate four supplied corners without changing their order."""

        points = np.asarray(
            corners,
            dtype=np.float32,
        )

        if points.size != 8:
            raise ValueError(
                "detected_corners must contain exactly four 2D points."
            )

        points = points.reshape(4, 2)

        if not np.isfinite(points).all():
            raise ValueError(
                "detected_corners contains invalid coordinates."
            )

        contour = np.round(
            points
        ).astype(
            np.int32
        ).reshape(-1, 1, 2)

        if not cv2.isContourConvex(contour):
            raise ValueError(
                "detected_corners must form a convex quadrilateral."
            )

        area = abs(
            float(cv2.contourArea(contour))
        )

        if area < 100:
            raise ValueError(
                "Detected grid area is too small."
            )

        return points

    # ========================================================
    # PROCESS IMAGE OR VIDEO FRAME
    # ========================================================

    def process_image(
        self,
        image,
        words_file=DEFAULT_WORDS_PATH,
        words=None,
        detected_corners=None,
        first_rotation=0,
    ):
        """Process one image or video frame.

        Rows and columns are inferred dynamically. Tracked corners are
        checked for visibility before recognition. Four orientations are
        evaluated, and poor false-grid reads are rejected.
        """

        # 1. Validate image
        if (
            image is None
            or not isinstance(image, np.ndarray)
            or image.size == 0
        ):
            raise ValueError(
                "Expected a non-empty image array."
            )

        if image.ndim == 2:
            pass

        elif image.ndim == 3 and image.shape[2] in (3, 4):
            pass

        else:
            raise ValueError(
                "Image must be grayscale, BGR, or BGRA."
            )

        # 2. Load words when they were not supplied
        if words is None and words_file is not None:
            words = load_words(words_file)

        if words is not None:
            words = [
                str(word).strip().upper()
                for word in words
                if str(word).strip()
            ]

        # 3. Detect grid. The cell lines are the most accurate evidence, so
        # they are preferred even when tracked corners were supplied.
        seen = {}
        lattice = detect_lattice(image, info=seen)

        if lattice is None and seen.get("ruled") and detected_corners is None:
            # Guessing from the letters would give a wrong grid size here.
            raise ValueError("The grid is only partly visible or covered.")

        if lattice is not None:
            corners = lattice["corners"]
        elif detected_corners is None:
            corners = detect_grid_corners(image)
        else:
            corners = self._validate_supplied_corners(
                detected_corners
            )

        visible_fraction = self._visible_fraction(
            corners,
            image.shape,
        )

        if visible_fraction < self.min_visible_fraction:
            raise ValueError(
                "Rejected grid: only "
                f"{visible_fraction:.1%} of the detected region is visible. "
                "Wait until the complete grid returns into the frame."
            )

        # 4. Try the four possible orientations.
        attempts = []
        orientation_failures = []
        chosen = None

        for rotation in [(first_rotation + k) % 4 for k in range(4)]:

            try:
                sheet = self._read_sheet(
                    image,
                    corners,
                    rotation,
                    lattice,
                )

                if words is None:
                    sheet["results"] = None
                    sheet["exact"] = 0
                    sheet["approx"] = 0

                else:
                    sheet["results"] = self._solve(
                        sheet,
                        words,
                    )

                    sheet["exact"], sheet["approx"] = self._tally(
                        sheet["results"]
                    )

                attempts.append(sheet)

                # Stop when every requested word is found exactly.
                # A list may contain absent words, so "most words found" is
                # already decisive: the wrong orientations find none or one.
                if (
                    words is not None
                    and len(words) > 0
                    and sheet["exact"] >= max(2, (3 * len(words) + 4) // 5)
                ):
                    chosen = sheet
                    break

            except (
                ValueError,
                cv2.error,
                np.linalg.LinAlgError,
            ) as error:

                orientation_failures.append(
                    f"rotation {rotation}: {error}"
                )

        if not attempts:
            detail = " | ".join(orientation_failures)

            raise ValueError(
                "No orientation produced a valid grid layout. "
                + detail
            )

        # 5. Select orientation with strongest word evidence, then quality.
        if chosen is None:
            # Orientation = the one in which the search finds most words.
            # On a tie take the clearest letters, favouring the upright view.
            chosen = max(
                attempts,
                key=lambda item: (
                    item["exact"],
                    item["mean_score"]
                    + (0.04 if item.get("rotation") == 0 else 0.0),
                ),
            )

        # 6. Reject false grids and very poor reads.
        # A ruled grid was already validated geometrically; only refuse it
        # when its cells are mostly unreadable.
        if lattice is None:
            self._validate_selected_sheet(chosen, words)
        elif chosen["unreadable_ratio"] > 0.35:
            raise ValueError(
                "Rejected grid: too many unreadable cells "
                f"({chosen['unreadable_ratio']:.1%})."
            )

        layout = chosen["layout"]
        recognition = chosen["recognition"]

        # 7. Build recognition matrices
        letter_grid = [
            [
                result["letter"]
                for result in row
            ]
            for row in recognition
        ]

        confidence_grid = [
            [
                result["score"]
                for result in row
            ]
            for row in recognition
        ]

        margin_grid = [
            [
                result.get("margin", 0.0)
                for result in row
            ]
            for row in recognition
        ]

        candidates_grid = [
            [
                result.get("candidates", [])
                for result in row
            ]
            for row in recognition
        ]

        orientation_summaries = [
            {
                "rotation": attempt["rotation"],
                "rows": attempt["layout"].rows,
                "cols": attempt["layout"].cols,
                "exact": attempt["exact"],
                "approx": attempt["approx"],
                "mean_score": attempt["mean_score"],
                "grid_score": attempt["layout"].score,
                "ambiguous_ratio": attempt["ambiguous_ratio"],
                "occupancy": attempt["layout"].occupancy,
            }
            for attempt in attempts
        ]

        return {
            "original_image": image.copy(),
            "corners": chosen["corners"],
            "rotation": chosen["rotation"],
            "warped_image": chosen["warped"],
            "forward_transform": chosen["forward"],
            "inverse_transform": chosen["inverse"],
            "layout": layout,
            "rows": layout.rows,
            "cols": layout.cols,
            "from_lines": lattice is not None,
            "cells": chosen["cells"],
            "recognition": recognition,
            "letter_grid": letter_grid,
            "confidence_grid": confidence_grid,
            "margin_grid": margin_grid,
            "candidates_grid": candidates_grid,
            "grid_visualization": draw_grid_layout(
                chosen["warped"],
                layout,
            ),
            "grid_score": layout.score,
            "grid_occupancy": layout.occupancy,
            "component_count": layout.component_count,
            "visible_fraction": visible_fraction,
            "mean_recognition_score": chosen["mean_score"],
            "ambiguous_ratio": chosen["ambiguous_ratio"],
            "unreadable_ratio": chosen["unreadable_ratio"],
            "words": words,
            "word_search_results": chosen["results"],
            "orientation_attempts": orientation_summaries,
            "orientation_failures": orientation_failures,
        }


# ============================================================
# CONVENIENCE FUNCTION
# ============================================================

def process_image(
    image,
    words_file=DEFAULT_WORDS_PATH,
    templates_path=DEFAULT_TEMPLATES_PATH,
):
    """Convenience function for processing a single image."""

    pipeline = WordSearchPipeline(
        templates_path=templates_path,
    )

    return pipeline.process_image(
        image,
        words_file=words_file,
    )