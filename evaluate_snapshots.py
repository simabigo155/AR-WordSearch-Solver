"""قياس دقة القراءة على لقطات الكاميرا.

    python evaluate_snapshots.py
    python evaluate_snapshots.py --words data/input/words_example_2.txt

المدخلات:  results/snapshots/*.png        (لقطات خام، تُحفظ بزر S)
           data/input/ground_truth.txt    (الحروف الصحيحة، سطر لكل صف)
المخرجات:  results/snapshot_evaluation/   (CSV + ملخص JSON + صورة لكل لقطة)
"""
import argparse
import collections
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.lattice import detect_lattice
from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.solver import load_words, solve_word_search

ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def load_ground_truth(path):
    if not path.is_file():
        raise SystemExit(f"Ground-truth file not found: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = "".join(line.upper().split())
        if not row:
            continue
        if not all("A" <= ch <= "Z" for ch in row):
            raise SystemExit(f"Invalid characters in ground truth: {line}")
        rows.append(list(row))
    if not rows or len({len(r) for r in rows}) != 1:
        raise SystemExit("Ground truth must have rows of equal length.")
    return rows


def evaluate(pipeline, image, truth, words, expected):
    """Run the same detection + reading as the application on one image.
    The orientation is chosen by the system, never using the ground truth."""
    row = {"grid_found": 0, "size": "-", "size_ok": 0, "letters_correct": 0,
           "letters_total": len(truth) * len(truth[0]), "letter_accuracy": 0.0,
           "words_correct": 0, "words_expected": len(expected),
           "doubtful": 0, "false_words": 0, "time_ms": 0, "note": ""}
    start = time.perf_counter()
    try:
        result = pipeline.process_image(image, words=words)
    except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
        row["note"] = str(error)[:80]
        row["time_ms"] = round(1000 * (time.perf_counter() - start))
        return row, [], None
    row["time_ms"] = round(1000 * (time.perf_counter() - start))
    row["grid_found"] = 1
    row["size"] = f"{result['rows']}x{result['cols']}"
    mistakes = []
    if (result["rows"], result["cols"]) == (len(truth), len(truth[0])):
        row["size_ok"] = 1
        for true_row, read_row in zip(truth, result["letter_grid"]):
            for true, read in zip(true_row, read_row):
                if true == read:
                    row["letters_correct"] += 1
                else:
                    mistakes.append((true, read))
    row["letter_accuracy"] = round(
        100 * row["letters_correct"] / row["letters_total"], 2)
    for item in result["word_search_results"]:
        if not item["found"]:
            continue
        real = expected.get(item["word"], [])
        path = set(item["matches"][0]["path"])
        if row["size_ok"] and path in real:
            row["words_correct"] += 1
            row["doubtful"] += item["matches"][0]["errors"] > 0
        else:
            row["false_words"] += 1
    return row, mistakes, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", default=ROOT / "results" / "snapshots")
    parser.add_argument("--truth",
                        default=ROOT / "data" / "input" / "ground_truth.txt")
    parser.add_argument("--words",
                        default=ROOT / "data" / "input" / "words.txt")
    args = parser.parse_args()

    truth = load_ground_truth(Path(args.truth))
    words = load_words(Path(args.words).resolve())
    # which listed words really are in the grid, and where
    expected = {item["word"]: [set(m["path"]) for m in item["matches"]]
                for item in solve_word_search(truth, words, max_errors=0)
                if item["found"]}

    files = sorted(p for p in Path(args.snapshots).glob("*")
                   if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise SystemExit(f"No snapshots in {args.snapshots}. "
                         "Run the camera and press S.")
    print(f"Grid {len(truth)}x{len(truth[0])}, "
          f"{len(expected)}/{len(words)} listed words are in it, "
          f"{len(files)} images\n")

    out = ROOT / "results" / "snapshot_evaluation"
    out.mkdir(parents=True, exist_ok=True)
    pipeline = WordSearchPipeline()
    rows, confusion = [], collections.Counter()
    for path in files:
        image = cv2.imread(str(path))
        if image is None:
            continue
        row, mistakes, result = evaluate(pipeline, image, truth, words,
                                         expected)
        confusion.update(mistakes)
        rows.append({"image": path.name, **row})
        print(f"{path.name:22s} size {row['size']:6s} "
              f"letters {row['letter_accuracy']:6.2f}%  words "
              f"{row['words_correct']}/{row['words_expected']}  "
              f"false {row['false_words']}  {row['time_ms']} ms  {row['note']}")
        lattice = detect_lattice(image)
        if lattice:                         # picture of what was detected
            cv2.polylines(image, [np.int32(lattice["corners"])], True,
                          (0, 255, 0), 2)
        cv2.imwrite(str(out / f"{path.stem}_detected.png"), image)

    with open(out / "accuracy_results.csv", "w", newline="",
              encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    sized = [r for r in rows if r["size_ok"]]
    total_words = sum(r["words_expected"] for r in rows)
    summary = {
        "images": len(rows),
        "grid_size_correct": len(sized),
        "letter_accuracy_on_correct_grids": round(float(np.mean(
            [r["letter_accuracy"] for r in sized])), 2) if sized else 0,
        "letter_accuracy_all_images": round(float(np.mean(
            [r["letter_accuracy"] for r in rows])), 2),
        "word_recall": round(100 * sum(r["words_correct"] for r in rows)
                             / max(1, total_words), 2),
        "false_words": sum(r["false_words"] for r in rows),
        "median_time_ms": float(np.median([r["time_ms"] for r in rows])),
        "top_confusions": [f"{a}->{b}: {n}"
                           for (a, b), n in confusion.most_common(5)],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSUMMARY")
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
