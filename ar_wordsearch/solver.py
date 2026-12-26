
from pathlib import Path
from typing import Any


# The eight possible search directions.
# Each direction is represented by (row_step, column_step).
DIRECTIONS = {
    "يمين": (0, 1),
    "يسار": (0, -1),
    "أسفل": (1, 0),
    "أعلى": (-1, 0),
    "أسفل-يمين": (1, 1),
    "أسفل-يسار": (1, -1),
    "أعلى-يمين": (-1, 1),
    "أعلى-يسار": (-1, -1),
}


def load_words(file_path: str | Path) -> list[str]:
    """
    Load 5 to 10 English words from a text file.
    Each word must be written on a separate line.
    """

    path = Path(file_path)

    # Resolve relative paths from the project root.
    if not path.is_absolute():
        project_root = Path(__file__).resolve().parent.parent
        path = project_root / path

    if not path.is_file():
        raise FileNotFoundError(
            f"Word list file was not found: {path}"
        )

    with path.open("r", encoding="utf-8-sig") as file:
        words = [
            line.strip().upper()
            for line in file
            if line.strip()
        ]

    if not 5 <= len(words) <= 10:
        raise ValueError(
            f"The word list must contain 5 to 10 words. "
            f"Found: {len(words)}."
        )

    for index, word in enumerate(words, start=1):
        if not all("A" <= char <= "Z" for char in word):
            raise ValueError(
                f"Invalid word on line {index}: {word}. "
                "Only English letters A-Z are allowed."
            )

    # Prevent duplicate words.
    if len(words) != len(set(words)):
        raise ValueError(
            "The word list contains duplicate words."
        )

    return words


def _normalize_word(word: str) -> str:
    """Normalize a word before searching."""
    if not isinstance(word, str):
        raise TypeError("Each word must be a string.")

    return "".join(word.upper().split())


def _normalize_grid(grid: list) -> list[list[str]]:
    """Validate the letter grid and convert letters to uppercase."""
    if not isinstance(grid, (list, tuple)) or not grid:
        raise ValueError("The letter grid must be a non-empty list.")

    normalized = []

    for row in grid:
        if isinstance(row, str):
            cells = list(row)
        elif isinstance(row, (list, tuple)):
            cells = list(row)
        else:
            raise TypeError(
                "Each grid row must be a string or a list."
            )

        normalized_row = []

        for cell in cells:
            if not isinstance(cell, str) or len(cell) != 1:
                raise ValueError(
                    "Each grid cell must contain exactly one character."
                )

            normalized_row.append(cell.upper())

        normalized.append(normalized_row)

    cols = len(normalized[0])

    if cols == 0:
        raise ValueError("Grid rows cannot be empty.")

    if any(len(row) != cols for row in normalized):
        raise ValueError(
            "All grid rows must have the same number of columns."
        )

    return normalized


def _normalize_confidence_grid(
    confidence_grid: list | None,
    rows: int,
    cols: int,
) -> list[list[float]] | None:
    """Validate the confidence matrix."""
    if confidence_grid is None:
        return None

    if not isinstance(confidence_grid, (list, tuple)):
        raise TypeError(
            "Confidence grid must be a list or tuple."
        )

    if len(confidence_grid) != rows:
        raise ValueError(
            "Confidence grid row count does not match letter grid."
        )

    normalized = []

    for row in confidence_grid:
        if not isinstance(row, (list, tuple)):
            raise TypeError(
                "Each confidence row must be a list or tuple."
            )

        if len(row) != cols:
            raise ValueError(
                "Confidence grid column count does not match letter grid."
            )

        normalized_row = []

        for value in row:
            score = float(value)

            if not 0.0 <= score <= 1.0:
                raise ValueError(
                    "Confidence scores must be between 0 and 1."
                )

            normalized_row.append(score)

        normalized.append(normalized_row)

    return normalized


def _normalize_candidates_grid(
    candidates_grid: list | None,
    rows: int,
    cols: int,
) -> list[list[list[dict[str, Any]]]] | None:
    """Validate per-cell ranked alternatives supplied by the recognizer."""
    if candidates_grid is None:
        return None

    if not isinstance(candidates_grid, (list, tuple)) or len(candidates_grid) != rows:
        raise ValueError("Candidates grid row count does not match letter grid.")

    normalized = []

    for row in candidates_grid:
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise ValueError(
                "Candidates grid column count does not match letter grid."
            )

        normalized_row = []

        for cell_candidates in row:
            if cell_candidates is None:
                normalized_row.append([])
                continue

            if not isinstance(cell_candidates, (list, tuple)):
                raise TypeError(
                    "Each candidates-grid cell must be a list or tuple."
                )

            best_by_letter = {}

            for candidate in cell_candidates:
                if not isinstance(candidate, dict):
                    raise TypeError(
                        "Each candidate must be a dictionary."
                    )

                letter = candidate.get("letter")

                if not isinstance(letter, str) or len(letter) != 1:
                    raise ValueError(
                        "Each candidate must contain one letter."
                    )

                letter = letter.upper()
                score = float(candidate.get("score"))

                if not 0.0 <= score <= 1.0:
                    raise ValueError(
                        "Candidate scores must be between 0 and 1."
                    )

                allowed_gap = candidate.get("allowed_gap")
                if allowed_gap is not None:
                    allowed_gap = float(allowed_gap)
                    if not 0.0 <= allowed_gap <= 1.0:
                        raise ValueError(
                            "Candidate allowed_gap must be between 0 and 1."
                        )

                current = best_by_letter.get(letter)
                if current is None or score > current[0]:
                    best_by_letter[letter] = (score, allowed_gap)

            normalized_row.append([
                {
                    "letter": letter,
                    "score": score_and_gap[0],
                    "allowed_gap": score_and_gap[1],
                }
                for letter, score_and_gap in sorted(
                    best_by_letter.items(),
                    key=lambda item: item[1][0],
                    reverse=True,
                )
            ])

        normalized.append(normalized_row)

    return normalized


def _get_path(
    start_row: int,
    start_col: int,
    direction_row: int,
    direction_col: int,
    length: int,
    rows: int,
    cols: int,
) -> list[tuple[int, int]] | None:
    """Generate a word path and check grid boundaries."""
    path = []

    for index in range(length):
        row = start_row + index * direction_row
        col = start_col + index * direction_col

        if not (0 <= row < rows and 0 <= col < cols):
            return None

        path.append((row, col))

    return path


def _evaluate_path(
    grid: list[list[str]],
    path: list[tuple[int, int]],
    word: str,
    confidence_grid: list[list[float]] | None,
    max_errors: int,
    low_confidence_threshold: float,
    candidates_grid: list | None = None,
    max_score_gap: float = 0.12,
) -> dict[str, Any] | None:
    """Score a candidate word path using visual winners and alternatives.

    A mismatch is accepted only when the expected character is explicitly
    present among the recognizer's retained alternatives and its score is
    sufficiently close to that cell's leading score. The path confidence is
    computed from the expected character's score, not the wrong winner's.
    """

    mismatches = []
    expected_scores = []
    score_gaps = []

    for index, (row, col) in enumerate(path):
        actual_letter = grid[row][col]
        expected_letter = word[index]

        winner_score = (
            confidence_grid[row][col]
            if confidence_grid is not None
            else None
        )

        if actual_letter == expected_letter:
            if winner_score is not None:
                expected_scores.append(winner_score)

            elif candidates_grid is not None:
                cell_candidates = candidates_grid[row][col]

                exact_score = next(
                    (
                        c["score"]
                        for c in cell_candidates
                        if c["letter"] == expected_letter
                    ),
                    None,
                )

                if exact_score is not None:
                    expected_scores.append(exact_score)

            continue

        if candidates_grid is not None:
            cell_candidates = candidates_grid[row][col] or []

            expected_score = next(
                (
                    c["score"]
                    for c in cell_candidates
                    if c["letter"] == expected_letter
                ),
                None,
            )

            if expected_score is None:
                return None

            candidate_winner_score = max(
                (
                    c["score"]
                    for c in cell_candidates
                ),
                default=winner_score or 0.0,
            )

            score_gap = max(
                0.0,
                candidate_winner_score - expected_score,
            )

            # New recognizer outputs carry a per-cell allowance derived from
            # that cell's visual quality. Older callers remain compatible and
            # fall back to max_score_gap.
            expected_candidate = next(
                c for c in cell_candidates
                if c["letter"] == expected_letter
            )
            allowed_gap = expected_candidate.get("allowed_gap")
            if allowed_gap is None:
                allowed_gap = max_score_gap

            if score_gap > allowed_gap:
                return None

            expected_scores.append(float(expected_score))
            score_gaps.append(float(score_gap))

            mismatches.append({
                "position": (row, col),
                "expected": expected_letter,
                "recognized": actual_letter,
                "confidence": (
                    float(winner_score)
                    if winner_score is not None
                    else None
                ),
                "expected_candidate_score": float(expected_score),
                "score_gap": float(score_gap),
            })

        else:
            # Without alternatives, do not guess from word context alone.
            if (
                winner_score is None
                or winner_score >= low_confidence_threshold
            ):
                return None

            expected_scores.append(float(winner_score))
            score_gaps.append(float(winner_score))

            mismatches.append({
                "position": (row, col),
                "expected": expected_letter,
                "recognized": actual_letter,
                "confidence": float(winner_score),
                "expected_candidate_score": None,
                "score_gap": None,
            })

        if len(mismatches) > max_errors:
            return None

    average_confidence = (
        sum(expected_scores) / len(expected_scores)
        if expected_scores
        else None
    )

    average_score_gap = (
        sum(score_gaps) / len(score_gaps)
        if score_gaps
        else 0.0
    )

    return {
        "path": path,
        "errors": len(mismatches),
        "mismatches": mismatches,
        "average_confidence": average_confidence,
        "average_score_gap": average_score_gap,
    }


def _find_matches(
    grid: list[list[str]],
    word: str,
    confidence_grid: list[list[float]] | None,
    max_errors: int,
    low_confidence_threshold: float,
    candidates_grid: list | None = None,
    max_candidate_score_gap: float = 0.12,
) -> list[dict[str, Any]]:
    """Search for a word in all positions and eight directions."""

    rows = len(grid)
    cols = len(grid[0])

    matches = []
    seen_paths = set()

    for start_row in range(rows):
        for start_col in range(cols):
            for direction_name, (dr, dc) in DIRECTIONS.items():

                path = _get_path(
                    start_row,
                    start_col,
                    dr,
                    dc,
                    len(word),
                    rows,
                    cols,
                )

                if path is None:
                    continue

                evaluation = _evaluate_path(
                    grid,
                    path,
                    word,
                    confidence_grid,
                    max_errors,
                    low_confidence_threshold,
                    candidates_grid,
                    max_score_gap=max_candidate_score_gap,
                )

                if evaluation is None:
                    continue

                # Avoid reporting the same physical path twice.
                reverse_path = tuple(reversed(path))
                path_key = min(tuple(path), reverse_path)

                if path_key in seen_paths:
                    continue

                seen_paths.add(path_key)

                matches.append({
                    "word": word,
                    "start": path[0],
                    "end": path[-1],
                    "direction": direction_name,
                    "path": evaluation["path"],
                    "errors": evaluation["errors"],
                    "mismatches": evaluation["mismatches"],
                    "average_confidence": evaluation["average_confidence"],
                    "average_score_gap": evaluation["average_score_gap"],
                    "match_type": (
                        "exact"
                        if evaluation["errors"] == 0
                        else "approximate"
                    ),
                })

    # Prefer fewer recognition errors, then higher confidence.
    matches.sort(
        key=lambda match: (
            match["errors"],
            -(
                match["average_confidence"]
                if match["average_confidence"] is not None
                else 0.0
            ),
            match["average_score_gap"],
        )
    )

    return matches


def solve_word_search(
    letter_grid: list,
    words: list[str],
    confidence_grid: list | None = None,
    max_errors: int = 1,
    low_confidence_threshold: float = 0.55,
    candidates_grid: list | None = None,
    max_candidate_score_gap: float = 0.12,
) -> list[dict[str, Any]]:
    """
    Search for words in a letter grid using eight directions.

    Parameters
    ----------
    letter_grid:
        Recognized letter matrix.

    words:
        List of words to find.

    confidence_grid:
        Optional confidence matrix with the same dimensions
        as the letter grid.

    max_errors:
        Maximum number of allowed recognition mismatches.

    low_confidence_threshold:
        A mismatch is allowed only when the cell confidence
        is below this threshold.

    Returns
    -------
    list of dictionaries:
        One result per requested word, including matching paths.
    """

    if not isinstance(words, (list, tuple)):
        raise TypeError(
            "Words must be provided as a list or tuple."
        )

    if not isinstance(max_errors, int) or max_errors < 0:
        raise ValueError(
            "max_errors must be a non-negative integer."
        )

    if not 0.0 <= low_confidence_threshold <= 1.0:
        raise ValueError(
            "low_confidence_threshold must be between 0 and 1."
        )

    if not 0.0 <= max_candidate_score_gap <= 1.0:
        raise ValueError(
            "max_candidate_score_gap must be between 0 and 1."
        )

    grid = _normalize_grid(letter_grid)

    rows = len(grid)
    cols = len(grid[0])

    confidence = _normalize_confidence_grid(
        confidence_grid,
        rows,
        cols,
    )

    normalized_candidates = _normalize_candidates_grid(
        candidates_grid,
        rows,
        cols,
    )

    results = []

    for original_word in words:
        word = _normalize_word(original_word)

        if not word:
            results.append({
                "word": original_word,
                "found": False,
                "matches": [],
                "status": "invalid_word",
            })
            continue

        if len(word) > max(rows, cols):
            results.append({
                "word": original_word,
                "found": False,
                "matches": [],
                "status": "not_found",
            })
            continue

        # First: search for exact matches.
        matches = _find_matches(
            grid=grid,
            word=word,
            confidence_grid=confidence,
            max_errors=0,
            low_confidence_threshold=low_confidence_threshold,
            candidates_grid=normalized_candidates,
            max_candidate_score_gap=max_candidate_score_gap,
        )

        # Second: try approximate matching only if no exact
        # match exists and confidence information is available.
        if (
            not matches
            and (
                confidence is not None
                or normalized_candidates is not None
            )
            and max_errors > 0
        ):
            matches = _find_matches(
                grid=grid,
                word=word,
                confidence_grid=confidence,
                max_errors=max_errors,
                low_confidence_threshold=low_confidence_threshold,
                candidates_grid=normalized_candidates,
                max_candidate_score_gap=max_candidate_score_gap,
            )

        results.append({
            "word": original_word,
            "found": bool(matches),
            "matches": matches,
            "status": (
                "found_exact"
                if matches and matches[0]["errors"] == 0
                else "found_approximate"
                if matches
                else "not_found"
            ),
        })

    return results
