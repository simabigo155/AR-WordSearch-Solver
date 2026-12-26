"""Experiments of the report (filters, thresholds, blur, confusion, limits).

    python tools/report_experiments.py   -> results/experiments.json
Uses the videos 11-17 and data/ground_truth/camping_10x10.txt.
"""
import collections
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ar_wordsearch.lattice import (detect_lattice, lattice_cells,  # noqa: E402
                                   rectify_lattice)
from ar_wordsearch.letters import load_templates, recognize_grid  # noqa: E402

GT = (ROOT / "data/ground_truth/camping_10x10.txt").read_text().split()
T = load_templates(str(ROOT / "templates/templates.npz"))


def frames():
    out = []
    for v in range(11, 18):
        cap = cv2.VideoCapture(str(ROOT / f"data/input/videos/{v}.mp4"))
        n = int(cap.get(7))
        for i in np.linspace(5, n - 8, 4).astype(int):
            cap.set(1, int(i))
            ok, f = cap.read()
            r = ok and detect_lattice(f)
            if r and (r["rows"], r["cols"]) == (10, 10):
                out.append((f, r["corners"]))
    return out


def read(frame, corners):
    flat, _, _ = rectify_lattice(frame, corners, 10, 10)
    return recognize_grid(lattice_cells(flat, 10, 10), T)


def accuracy(items):
    good = total = 0
    for frame, corners in items:
        for row, truth in zip(read(frame, corners), GT):
            good += sum(c["letter"] == t for c, t in zip(row, truth))
            total += 10
    return round(100 * good / total, 1)


def motion(image, length):
    kernel = np.zeros((length, length), np.float32)
    kernel[length // 2] = 1.0 / length
    return cv2.filter2D(image, -1, kernel)


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / max(1e-9, np.mean((a.astype(float) - b) ** 2)))


def main():
    data = frames()
    sample = data[::3]
    rng = np.random.default_rng(0)
    result = {"frames": len(data), "sample": len(sample)}

    filters = {"none": lambda x: x,
               "gaussian5": lambda x: cv2.GaussianBlur(x, (5, 5), 0),
               "median5": lambda x: cv2.medianBlur(x, 5),
               "bilateral": lambda x: cv2.bilateralFilter(x, 7, 50, 50)}
    gauss = [np.clip(f + rng.normal(0, 25, f.shape), 0, 255).astype(np.uint8)
             for f, _ in sample]
    pepper = []
    for f, _ in sample:
        g = f.copy()
        u = rng.random(f.shape[:2])
        g[u < 0.03], g[u > 0.97] = 0, 255
        pepper.append(g)
    for noise, images in (("gaussian", gauss), ("saltpepper", pepper)):
        for name, apply in filters.items():
            start = time.perf_counter()
            out = [apply(g) for g in images]
            ms = 1000 * (time.perf_counter() - start) / len(out)
            result[f"filter/{noise}/{name}"] = {
                "psnr": round(float(np.mean([psnr(o, f) for o, (f, _)
                                             in zip(out, sample)])), 1),
                "ms": round(ms, 1),
                "accuracy": accuracy([(o, c) for o, (_, c)
                                      in zip(out, sample)])}

    # Otsu against adaptive threshold under uneven light (F1 of the ink mask)
    scores = collections.defaultdict(list)
    for frame, corners in sample:
        flat, _, _ = rectify_lattice(frame, corners, 10, 10)
        gray = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY)
        _, truth = cv2.threshold(gray, 0, 255, 1 + cv2.THRESH_OTSU)
        dark = (gray * np.linspace(1, 0.3, gray.shape[1])).astype(np.uint8)
        _, otsu = cv2.threshold(dark, 0, 255, 1 + cv2.THRESH_OTSU)
        adaptive = cv2.adaptiveThreshold(dark, 255, 1, 1, 41, 9)
        for name, mask in (("otsu", otsu), ("adaptive", adaptive)):
            both = np.logical_and(mask > 0, truth > 0).sum()
            scores[name].append(2 * both / ((mask > 0).sum()
                                            + (truth > 0).sum()))
    result["threshold_f1"] = {k: round(float(np.mean(v)), 3)
                              for k, v in scores.items()}

    result["motion_blur"] = {str(n): accuracy(
        [(motion(f, n), c) for f, c in sample]) for n in (3, 5, 9, 13)}

    confusion = np.zeros((26, 26), int)
    for frame, corners in data:
        for row, truth in zip(read(frame, corners), GT):
            for cell, t in zip(row, truth):
                if cell["letter"] != "?":
                    confusion[ord(t) - 65, ord(cell["letter"]) - 65] += 1
    errors = sorted(((int(confusion[a, b]), chr(65 + a), chr(65 + b))
                     for a in range(26) for b in range(26)
                     if a != b and confusion[a, b]), reverse=True)
    total = int(confusion.sum())
    result["confusion"] = {"cells": total,
                           "errors": total - int(np.trace(confusion)),
                           "top": errors[:6]}
    share = confusion / np.maximum(confusion.sum(1, keepdims=True), 1)
    image = cv2.resize((255 - 255 * np.sqrt(share)).astype(np.uint8),
                       (520, 520), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((560, 560), 255, np.uint8)
    canvas[30:550, 30:550] = image
    for i in range(26):
        cv2.putText(canvas, chr(65 + i), (34 + 20 * i, 22), 0, 0.45, 0, 1)
        cv2.putText(canvas, chr(65 + i), (8, 46 + 20 * i), 0, 0.45, 0, 1)
    cv2.imwrite(str(ROOT / "results/confusion_matrix.png"), canvas)

    # smallest cell: shrink the frame until reading fails
    small = {}
    for scale in (0.8, 0.65, 0.55, 0.45, 0.38):
        shrunk = [(cv2.resize(f, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA), c * scale)
                  for f, c in sample]
        cell = np.mean([np.sqrt(cv2.contourArea(c)) / 10 for _, c in shrunk])
        found = sum(bool(detect_lattice(f)) for f, _ in shrunk)
        small[str(round(float(cell)))] = {
            "accuracy": accuracy(shrunk), "detected": f"{found}/{len(shrunk)}"}
    result["cell_pixels"] = small

    # largest tilt: rotate a flat view of the grid about its vertical axis
    frame, corners = data[0]
    flat, _, _ = rectify_lattice(frame, corners, 10, 10)
    page = cv2.copyMakeBorder(flat, 80, 80, 80, 80, 0, value=(255, 255, 255))
    h, w = page.shape[:2]
    tilt = {}
    for angle in (0, 20, 35, 50, 60, 70):
        a = np.radians(angle)
        points = np.float32([[-w / 2, -h / 2], [w / 2, -h / 2],
                             [w / 2, h / 2], [-w / 2, h / 2]])
        depth = 1600 + points[:, 0] * np.sin(a)
        moved = np.float32(np.column_stack(
            [points[:, 0] * np.cos(a) * 1600 / depth + 640,
             points[:, 1] * 1600 / depth + 480]))
        view = cv2.warpPerspective(page, cv2.getPerspectiveTransform(
            np.float32([[0, 0], [w, 0], [w, h], [0, h]]), moved),
            (1280, 960), borderValue=(90, 90, 90))
        r = detect_lattice(view)
        ok = bool(r) and (r["rows"], r["cols"]) == (10, 10)
        tilt[str(angle)] = accuracy([(view, r["corners"])]) if ok else None
    result["tilt_degrees"] = tilt
    (ROOT / "results/experiments.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
