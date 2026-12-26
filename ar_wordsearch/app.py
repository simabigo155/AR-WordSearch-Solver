"""Live AR word search: camera, video file or folder of images.

States: SEARCH -> LOCK -> READ -> TRACK -> LOST -> SEARCH.
Every frame only tracks the grid; letters are read in a background thread,
so the picture never freezes. Readings are combined by voting per cell.
"""
import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from ar_wordsearch.grid import order_points
from ar_wordsearch.lattice import (detect_lattice, lattice_cells,
                                   rectify_lattice)
from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.solver import load_words, solve_word_search
from ar_wordsearch.tracking import LKHomographyTracker

ROOT = Path(__file__).resolve().parent.parent
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
COLORS = [(0, 200, 0), (255, 0, 255), (255, 200, 0), (0, 165, 255),
          (255, 90, 0), (0, 230, 255), (180, 0, 255), (60, 60, 255),
          (100, 255, 100), (200, 120, 60)]

LOCK_FRAMES = 3          # steady frames needed before the first reading
CHECK_EVERY = 6          # re-measure the grid lines to cancel tracker drift
MAX_TRACK_FAILURES = 4
MAX_COVERED_FRAMES = 20  # almost every cell changed: sheet gone / replaced
PATCH = 20               # pixels per cell in the occlusion reference
# seconds each state stays visible, and time to draw one word
LOCK_SECONDS, READ_SECONDS, LOST_SECONDS, DRAW_SECONDS = 0.7, 0.8, 1.0, 0.7
SEARCH_READS = 3         # readings before a missing word is NOT FOUND
DECIDE_SECONDS = 0.3     # NOT FOUND verdicts appear one by one
RECOVER_SECONDS = 3.0    # longer than this: forget the pose and search again
HINTS = {"SEARCH": "Looking for the sheet", "LOCK": "Locking the grid",
         "READ": "Reading letters and searching words",
         "TRACK": "Tracking and drawing", "LOST": "Sheet lost"}


def _similarity(a, b):
    """Per-cell NCC of the letter areas; tolerates a slight misalignment."""
    m = 4   # leave the cell lines out: they look the same everywhere

    def unit(x):
        x = x - x.mean(axis=(2, 3), keepdims=True)
        return x / (np.linalg.norm(x, axis=(2, 3), keepdims=True) + 1e-6)

    core = unit(a[:, :, m:-m, m:-m])
    best = None
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            other = unit(b[:, :, m + dy:PATCH - m + dy,
                           m + dx:PATCH - m + dx])
            score = (core * other).sum(axis=(2, 3))
            best = score if best is None else np.maximum(best, score)
    return best


def _has_letters(frame, lattice):
    """A word-search grid has a letter in nearly every cell (a keyboard,
    a window or an empty table usually does not)."""
    rows, cols = lattice["rows"], lattice["cols"]
    flat, _, _ = rectify_lattice(frame, lattice["corners"], rows, cols)
    good = 0
    for row in lattice_cells(flat, rows, cols):
        for cell in row:
            inner = cell[8:-8, 8:-8]
            ink = np.mean(inner < 0.7 * np.percentile(inner, 95))
            good += 0.03 < ink < 0.55
    return good >= 0.7 * rows * cols


def _outline(width, height):
    return np.float32([[0, 0], [width - 1, 0],
                       [width - 1, height - 1], [0, height - 1]])


def _best_shift(corners, reference):
    """k such that np.roll(corners, -k) is closest to reference."""
    errors = [np.linalg.norm(np.roll(corners, -k, axis=0) - reference,
                             axis=1).max() for k in range(4)]
    k = int(np.argmin(errors))
    return k, float(errors[k])


def _hand_mask(frame, corners):
    """Skin-coloured pixels over the grid (colour threshold in YCrCb).

    The paper colour is measured in every frame (low percentile of Cr inside
    the grid), so the test follows the lamp and the camera white balance.
    """
    inside = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillConvexPoly(inside, np.int32(corners), 255)
    x, y, w, h = cv2.boundingRect(np.int32(corners))
    x0, y0 = max(0, x - w // 8), max(0, y - h // 8)
    x1, y1 = x + w + w // 8, y + h + h // 8
    ycc = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2YCrCb)
    ycc = cv2.GaussianBlur(ycc, (5, 5), 0).astype(np.int16)
    mask = np.zeros(frame.shape[:2], np.uint8)
    paper = inside[y0:y1, x0:x1] > 0
    if not paper.any():
        return mask > 0
    base_cr = np.percentile(ycc[:, :, 1][paper], 20)
    base_cb = np.percentile(ycc[:, :, 2][paper], 80)
    paper_y = np.percentile(ycc[:, :, 0][paper], 75)
    skin = ((ycc[:, :, 1] - base_cr > 6)
            & (base_cb - ycc[:, :, 2] > 9)
            & (ycc[:, :, 0] > 40)
            # skin is darker than the paper; a lamp spot is brighter
            & (ycc[:, :, 0] < 0.88 * paper_y)).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    hole = max(9, w // 30) | 1          # nails and highlights inside a finger
    skin = cv2.morphologyEx(
        skin, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hole, hole)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(skin)
    big = stats[:, cv2.CC_STAT_AREA] > 0.001 * w * h   # ignore colour noise
    big[0] = False
    # a hand always comes from outside; a warm spot inside the grid is not one
    outside = np.unique(labels[~paper])
    big &= np.isin(np.arange(count), outside)
    skin = big[labels].astype(np.uint8) * 255
    size = max(5, w // 60) | 1
    mask[y0:y1, x0:x1] = cv2.dilate(skin, np.ones((size, size), np.uint8))
    return mask > 0


class Anchor:
    """ORB key points of the solved sheet. Finds it again in any pose, with or
    without cell lines, even when partly covered."""

    def __init__(self, frame, corners):
        self.orb = cv2.ORB_create(1500, fastThreshold=10)
        center = corners.mean(axis=0)
        area = np.zeros(frame.shape[:2], np.uint8)   # grid + title + margin
        cv2.fillConvexPoly(area, np.int32(center + 1.5 * (corners - center)),
                           255)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.points, self.features = self.orb.detectAndCompute(gray, area)
        self.corners = np.float32(corners)

    def locate(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points, features = self.orb.detectAndCompute(gray, None)
        if self.features is None or features is None or len(points) < 12:
            return None
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
            self.features, features, k=2)
        good = [p[0] for p in pairs
                if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        if len(good) < 12:
            return None
        matrix, inliers = cv2.findHomography(
            np.float32([self.points[m.queryIdx].pt for m in good]),
            np.float32([points[m.trainIdx].pt for m in good]),
            cv2.RANSAC, 4.0)
        if matrix is None or inliers.sum() < 12:
            return None
        found = cv2.perspectiveTransform(self.corners[None], matrix)[0]
        if not cv2.isContourConvex(found) or cv2.contourArea(found) < 6400:
            return None
        return found


class Sheet:
    """Everything known about the sheet currently in front of the camera."""

    def __init__(self, words):
        self.words = words
        self.rotation = None
        self.shape = None       # (rows, cols) in reading orientation
        self.size = None        # (width, height) of the rectified grid
        self.edges = None       # (x_edges, y_edges)
        self.votes = []
        self.reads = 0
        self.letters = None
        self.found = {}         # word -> (match, colour); drawn once only
        self.reference = None
        self.clean = None       # flat grid as it looked when it was read
        self.trail = []         # hidden pixels of the last frames
        self.anchor = None
        self.progress = {}      # word -> drawn fraction (0..1)
        self.missing = set()    # words declared NOT FOUND
        self.wait = 0.0
        self.hits = None        # consecutive frames each cell looked covered

    def flat(self, frame, corners):
        """Top view of the grid with the lighting flattened."""
        rows, cols = self.shape
        size = (cols * PATCH, rows * PATCH)
        matrix = cv2.getPerspectiveTransform(np.float32(corners),
                                             _outline(*size))
        gray = cv2.cvtColor(cv2.warpPerspective(frame, matrix, size),
                            cv2.COLOR_BGR2GRAY)
        paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                                 np.ones((13, 13), np.uint8))
        return cv2.divide(gray, paper, scale=235), matrix

    def obstacle(self, frame, corners):
        """Pixels of a pen or other object lying on the grid."""
        hidden = np.zeros(frame.shape[:2], bool)
        if self.clean is None:
            return hidden
        now, matrix = self.flat(frame, corners)
        was = cv2.erode(self.clean, np.ones((7, 7), np.uint8))
        new = ((now < 165) & (was > 205)).astype(np.uint8)
        new = cv2.morphologyEx(new, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(new)
        big = stats[:, cv2.CC_STAT_AREA] > 0.12 * PATCH * PATCH
        big[0] = False
        if not big.any():
            return hidden
        blob = cv2.dilate(big[labels].astype(np.uint8) * 255,
                          np.ones((7, 7), np.uint8))
        back = cv2.warpPerspective(
            blob, matrix, (frame.shape[1], frame.shape[0]),
            flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        return back > 100

    def quality(self, frame, corners, hand=None):
        """How well the letters under this pose match the letters that were
        read (median over cells not hidden by the hand). None if unknown."""
        turned = np.roll(corners, -self.rotation, axis=0)
        score = _similarity(self.reference, self.patches(frame, turned))
        rows, cols = self.shape
        size = (cols * PATCH, rows * PATCH)
        # cells washed out by strong light carry no information: skip them
        visible = ~self.glare(frame, turned)
        if hand is not None:
            matrix = cv2.getPerspectiveTransform(np.float32(turned),
                                                 _outline(*size))
            flat = cv2.warpPerspective(hand.astype(np.uint8) * 255, matrix,
                                       size)
            visible &= cv2.resize(flat, (cols, rows),
                                  interpolation=cv2.INTER_AREA) < 50
        if visible.mean() < 0.15:
            return None
        return float(np.median(score[visible]))

    def glare(self, frame, turned):
        """Cells that are bright and almost flat (burnt by strong light)."""
        rows, cols = self.shape
        size = (cols * PATCH, rows * PATCH)
        matrix = cv2.getPerspectiveTransform(np.float32(turned),
                                             _outline(*size))
        gray = cv2.cvtColor(cv2.warpPerspective(frame, matrix, size),
                            cv2.COLOR_BGR2GRAY).astype(np.float32)
        cells = gray.reshape(rows, PATCH, cols, PATCH).swapaxes(1, 2)
        cells = cells[:, :, 4:-4, 4:-4]
        mean, spread = cells.mean(axis=(2, 3)), cells.std(axis=(2, 3))
        return (spread < 10) & (mean > max(200.0, np.percentile(mean, 60)))

    def animate(self, seconds):
        """Grow the lines one word after the other."""
        for word in self.words:
            if word in self.found and self.progress.get(word, 0.0) < 1.0:
                self.progress[word] = min(
                    1.0, self.progress.get(word, 0.0) + seconds / DRAW_SECONDS)
                return
        if self.reads < SEARCH_READS:
            return
        for word in self.words:
            if word not in self.found and word not in self.missing:
                self.wait += seconds
                if self.wait >= DECIDE_SECONDS:
                    self.missing.add(word)
                    self.wait = 0.0
                return

    def status(self, word):
        if word in self.found:
            if self.progress.get(word, 0.0) >= 1.0:
                return "FOUND (?)" if self.found[word][0]["errors"] else "FOUND"
            return "drawing..." if self.progress.get(word, 0.0) else "searching..."
        return "NOT FOUND" if word in self.missing else "searching..."

    def add_reading(self, result, rotation, covered):
        rows, cols = result["rows"], result["cols"]
        height, width = result["warped_image"].shape[:2]
        if self.found and (self.shape != (rows, cols)
                           or self.rotation != rotation):
            return      # a disagreeing reading never erases found words
        if self.shape != (rows, cols) or self.rotation != rotation:
            self.__init__(self.words)
            self.shape, self.rotation = (rows, cols), rotation
            self.votes = [[[{}, 0] for _ in range(cols)] for _ in range(rows)]
            covered = None
        self.size = (width, height)
        self.edges = (result["layout"].x_edges, result["layout"].y_edges)
        for r in range(rows):
            for c in range(cols):
                cell = result["recognition"][r][c]
                if cell["letter"] == "?" or (covered is not None
                                             and covered[r, c]):
                    continue
                scores, _ = self.votes[r][c]
                for item in cell["candidates"][:5]:
                    letter = item["letter"]
                    scores[letter] = scores.get(letter, 0.0) + item["score"]
                self.votes[r][c][1] += 1
        self.reads += 1
        self._solve()

    def _solve(self):
        letters, confidence, candidates = [], [], []
        for row in self.votes:
            letters.append([]), confidence.append([]), candidates.append([])
            for scores, count in row:
                ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:5]
                ranked = [(k, min(1.0, v / count)) for k, v in ranked]
                letters[-1].append(ranked[0][0] if ranked else "?")
                confidence[-1].append(ranked[0][1] if ranked else 0.0)
                candidates[-1].append(
                    [{"letter": k, "score": v, "allowed_gap": 0.10}
                     for k, v in ranked])
        self.letters = letters
        results = solve_word_search(letters, self.words,
                                    confidence_grid=confidence,
                                    candidates_grid=candidates)
        for index, item in enumerate(results):
            if not item["found"]:
                continue
            word, match = item["word"], item["matches"][0]
            # A doubtful match needs several readings and a long enough word.
            if match["errors"] and (self.reads < 3 or len(word) < 4):
                continue
            old = self.found.get(word)
            if old is None or (old[0]["errors"] and not match["errors"]):
                self.found[word] = (match, COLORS[index % len(COLORS)])

    def patches(self, frame, corners):
        """Small normalised picture of every cell, for occlusion tests."""
        rows, cols = self.shape
        width, height = cols * PATCH, rows * PATCH
        matrix = cv2.getPerspectiveTransform(
            np.float32(corners), _outline(width, height))
        flat = cv2.warpPerspective(frame, matrix, (width, height))
        flat = cv2.cvtColor(flat, cv2.COLOR_BGR2GRAY).astype(np.float32)
        flat = cv2.GaussianBlur(flat, (3, 3), 0)
        cells = flat.reshape(rows, PATCH, cols, PATCH).swapaxes(1, 2).copy()
        cells -= cells.mean(axis=(2, 3), keepdims=True)
        cells /= np.linalg.norm(cells, axis=(2, 3), keepdims=True) + 1e-6
        return cells

    def covered(self, patches):
        """Cells hidden for several frames (tilt and light changes are
        absorbed by slowly updating the reference of visible cells)."""
        if self.reference is None:
            return np.zeros(self.shape, bool)
        score = _similarity(self.reference, patches)
        if self.hits is None:
            self.hits = np.zeros(self.shape, int)
        self.hits = np.where(score < 0.2, self.hits + 1, 0)
        good = score > 0.6
        self.reference[good] = (0.85 * self.reference[good]
                                + 0.15 * patches[good])
        hidden = (self.hits >= 5).astype(np.uint8)
        number, labels, stats, _ = cv2.connectedComponentsWithStats(
            hidden, connectivity=8)
        large = stats[:, cv2.CC_STAT_AREA] >= 3
        large[0] = False
        return large[labels]

    def draw(self, frame, corners, covered):
        width, height = self.size
        xs, ys = self.edges
        rows, cols = self.shape
        layer = np.zeros((height, width, 3), np.uint8)
        thickness = max(4, int(0.28 * width / cols))
        for word, (match, color) in self.found.items():
            part = self.progress.get(word, 0.0)
            if part <= 0:
                continue
            points = [(int((xs[c] + xs[c + 1]) / 2),
                       int((ys[r] + ys[r + 1]) / 2)) for r, c in match["path"]]
            end = tuple(int(a + part * (b - a))
                        for a, b in zip(points[0], points[-1]))
            cv2.line(layer, points[0], end, color, thickness,
                     cv2.LINE_AA)
        # light must not cut a line: ignore "covered" on burnt cells
        covered = covered & ~self.glare(frame, corners)
        for r, c in zip(*np.nonzero(covered)):
            layer[int(ys[r]):int(ys[r + 1]), int(xs[c]):int(xs[c + 1])] = 0
        matrix = cv2.getPerspectiveTransform(
            _outline(width, height), np.float32(corners))
        size = (frame.shape[1], frame.shape[0])
        warped = cv2.warpPerspective(layer, matrix, size)
        hidden = _hand_mask(frame, corners) | self.obstacle(frame, corners)
        self.trail = (self.trail + [hidden])[-3:]
        for older in self.trail:
            if older.shape == hidden.shape:
                hidden = hidden | older
        mask = (warped.max(axis=2) > 8) & ~hidden
        cover = warped[mask].astype(np.float32)
        weight = np.minimum(1.0, cover.max(axis=1, keepdims=True) / 150.0)
        cover = cover * (255.0 / np.maximum(cover.max(axis=1,
                                                      keepdims=True), 1.0))
        alpha = 0.55 * weight
        frame[mask] = ((1 - alpha) * frame[mask]
                       + alpha * cover).astype(np.uint8)


class Reader:
    """Runs one slow reading at a time in a background thread."""

    def __init__(self, pipeline, words, threaded=True):
        self.pipeline, self.words, self.threaded = pipeline, words, threaded
        self.thread, self.done = None, None

    @property
    def busy(self):
        return self.thread is not None or self.done is not None

    def submit(self, frame, corners, rotation, tag):
        job = (frame.copy(),
               None if corners is None else corners.copy(), rotation, tag)
        if self.threaded:
            self.thread = threading.Thread(
                target=self._run, args=job, daemon=True)
            self.thread.start()
        else:
            self._run(*job)

    def _run(self, frame, corners, rotation, tag):
        started = time.monotonic()
        try:
            result = self.pipeline.process_image(
                frame, words=self.words, detected_corners=corners,
                first_rotation=rotation or 0)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
            result = None
            self.error = str(error)
        self.seconds = time.monotonic() - started
        self.done = (result, frame, corners, tag)

    def poll(self):
        if self.done is None or (self.thread and self.thread.is_alive()):
            return None
        done, self.done, self.thread = self.done, None, None
        return done


class ARWordSearch:
    def __init__(self, words, threaded=True):
        self.words = words
        self.reader = Reader(WordSearchPipeline(), words, threaded)
        self.tracker = LKHomographyTracker(
            max_corners=300, quality_level=0.01, min_distance=5,
            min_points=12, min_inliers=8, min_inlier_ratio=0.45,
            ransac_threshold=3.0, max_reprojection_error=4.0,
            max_lk_error=35.0, forward_backward_threshold=2.0)
        self.debug = False
        # image folders have no time line: no holding, no animation
        self.timed = threaded
        self.generation = 0
        self.memory = None
        self.errors = []        # (time, method, reprojection error in px)
        self.times = {}         # seconds per stage
        self.clock = time.monotonic()
        self.reset(forget=True)

    def _record(self, method, detected):
        """Reprojection error at the four grid corners: projected (tracked)
        corners against corners measured independently in this frame."""
        error = float(np.linalg.norm(detected - self.corners, axis=1).mean())
        side = np.sqrt(cv2.contourArea(np.float32(detected)))
        if error < 0.25 * side:     # larger means a different object
            self.errors.append((time.time(), method, error))

    def _set(self, state):
        self.state, self.since = state, time.monotonic()

    def _age(self):
        return time.monotonic() - self.since if self.timed else 1e9

    def reset(self, state="SEARCH", forget=False):
        """Drop the tracked pose. A solved sheet is remembered, so it comes
        back at once when it returns; forget=True (key R) erases it."""
        if forget:
            self.memory = None
        elif getattr(self, "sheet", None) is not None and self.sheet.found:
            self.memory = self.sheet
        self.tracker.reset()
        self.sheet = Sheet(self.words)
        self._set(state)
        self.corners = None     # tracked, order fixed at lock time
        self.drawn = None       # smoothed copy used for drawing
        self.generation += 1    # readings of an older sheet are ignored
        self.index = self.steady = self.failures = 0
        self.covered_frames = self.missing = self.mismatch = 0
        self.next_read = self.empty_reads = self.bad = 0
        self.ruled = False      # does this grid have cell lines?
        self.hand = None        # hand pixels of the current frame
        self.hand_share = 0.0
        self.recover_since = None
        self.recovered = (0.0, 0.0)     # (seconds needed, when)
        self.unhealthy = 0
        self.tracker.ignore = None
        self.hidden = None

    def _lose(self):
        self.reset("LOST")

    def _lock(self, frame, corners):
        if self.tracker.initialize(frame, corners)["success"]:
            self.corners = self.drawn = np.float32(corners)
            self.steady = 0
            self._set("LOCK")
            return True
        self.tracker.reset()
        return False

    def _recall(self, frame, corners):
        """Is this the sheet solved before? Compare in all four rotations."""
        old = self.memory
        if old is None or old.reference is None:
            return False
        scores = []
        for rotation in range(4):
            turned = np.roll(corners, -rotation, axis=0)
            scores.append(_similarity(old.reference,
                                      old.patches(frame, turned)))
        rotation = int(np.argmax([np.median(x) for x in scores]))
        score = scores[rotation]
        # another puzzle of the same size only shares the lines: low score
        if np.median(score) < 0.72 or np.mean(score > 0.6) < 0.65:
            return False
        if not self._lock(frame, corners):
            return False
        old.rotation, old.hits = rotation, None
        self.sheet = old
        return True

    def _recall_anchor(self, frame):
        old = self.memory
        if old is None or old.anchor is None:
            return False
        turned = old.anchor.locate(frame)
        if turned is None:
            return False
        score = _similarity(old.reference, old.patches(frame, turned))
        if np.median(score) < 0.6:          # same title, other puzzle
            return False
        if not self._lock(frame, np.roll(turned, old.rotation, axis=0)):
            return False
        old.hits = None
        self.sheet = old
        return True

    def _apply(self, frame, corners):
        if not self.tracker.initialize(frame, corners)["success"]:
            return False
        self.corners = self.drawn = np.float32(corners)
        self.sheet.hits = self.hidden = None
        return True

    def _shifted(self, rows, cols):
        """The current pose moved by whole cells (rows, cols)."""
        height, width = self.sheet.shape
        turned = np.roll(self.corners, -self.sheet.rotation, axis=0)
        matrix = cv2.getPerspectiveTransform(_outline(width + 1, height + 1),
                                             np.float32(turned))
        moved = _outline(width + 1, height + 1) + (cols, rows)
        turned = cv2.perspectiveTransform(np.float32(moved)[None], matrix)[0]
        return np.roll(turned, self.sheet.rotation, axis=0)

    def _recover(self, frame):
        """The letters no longer match the pose: find the right one."""
        sheet, candidates = self.sheet, []
        for rows in (-1, 0, 1):             # slipped by a row or a column?
            for cols in (-1, 0, 1):
                if rows or cols:
                    candidates.append(self._shifted(rows, cols))
        if sheet.anchor is not None:
            turned = sheet.anchor.locate(frame)
            if turned is not None:
                candidates.append(np.roll(turned, sheet.rotation, axis=0))
        lattice = detect_lattice(frame)
        if lattice:
            for k in range(4):
                candidates.append(np.roll(lattice["corners"], -k, axis=0))
        best, best_quality = None, 0.6
        for corners in candidates:
            quality = sheet.quality(frame, corners, self.hand)
            if quality is not None and quality > best_quality:
                best, best_quality = corners, quality
        return best is not None and self._apply(frame, best)

    def _check_health(self, frame):
        """Start / finish a recovery. Returns False if the sheet was lost."""
        sheet = self.sheet
        if sheet.reference is None or self.index % 3:
            return True
        quality = sheet.quality(frame, self.corners, self.hand)
        if quality is None:
            return True
        self.unhealthy = self.unhealthy + 1 if quality < 0.5 else 0
        if self.recover_since is None:
            if self.unhealthy >= 2:
                self.recover_since = time.monotonic()
            return True
        spent = time.monotonic() - self.recover_since
        if quality >= 0.5 or self._recover(frame):
            self.recovered = (spent, time.monotonic())
            self.recover_since, self.unhealthy = None, 0
        elif spent > RECOVER_SECONDS:
            self._lose()
            return False
        return True

    def _correct(self, frame):
        """Fix drift with the key points; keep the better of the two poses."""
        sheet = self.sheet
        if sheet.anchor is None:
            return False
        turned = sheet.anchor.locate(frame)
        if turned is None:
            return False
        corners = np.float32(np.roll(turned, sheet.rotation, axis=0))
        side = np.sqrt(cv2.contourArea(corners))
        self._record("keypoints", corners)
        if np.linalg.norm(corners - self.corners, axis=1).max() < 0.012 * side:
            return True
        new = sheet.quality(frame, corners, self.hand)
        old = sheet.quality(frame, self.corners, self.hand)
        if new is None or old is None or new < max(0.4, old + 0.03):
            return False
        return self._apply(frame, corners)

    def _search(self, frame):
        self.index += 1
        if self.index % 3 == 0 and self._recall_anchor(frame):
            return
        seen = {}
        lattice = detect_lattice(frame, info=seen)
        if lattice is None:
            # weak light or low contrast: try again with boosted contrast
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boosted = cv2.createCLAHE(2.5, (8, 8)).apply(gray)
            lattice = detect_lattice(boosted, info=seen)
        if lattice:
            self.missing = 0
            if _has_letters(frame, lattice):
                if not self._recall(frame, lattice["corners"]):
                    self._lock(frame, lattice["corners"])
            return
        # Grids without cell lines: the slower letter-based detector.
        self.missing = 0 if seen.get("ruled") else self.missing + 1
        if self.missing >= 45 and not self.reader.busy:
            self.missing = 0
            self.reader.submit(frame, None, None, self.generation)

    def _measure(self, frame):
        """Snap the tracked corners back onto the printed lines."""
        x, y, w, h = cv2.boundingRect(np.int32(self.corners))
        x0, y0 = max(0, x - w // 5), max(0, y - h // 5)
        lattice = detect_lattice(frame[y0:y + h + h // 5,
                                       x0:x + w + w // 5])
        if not lattice:
            return False
        lattice["corners"] += (x0, y0)
        self.ruled = True
        shift, error = _best_shift(lattice["corners"], self.corners)
        rows, cols = lattice["rows"], lattice["cols"]
        if self.sheet.shape:
            if (self.sheet.rotation + shift) % 2:
                rows, cols = cols, rows
            if (rows, cols) != self.sheet.shape:
                self.mismatch += 1
                if self.mismatch >= 4:      # another sheet
                    self._lose()
                return False
        self.mismatch = 0
        corners = np.roll(lattice["corners"], -shift, axis=0)
        side = np.sqrt(cv2.contourArea(corners))
        if error > 0.25 * side:
            return False
        if self.sheet.reference is not None:
            # never accept a pose under which the letters fit worse
            new = self.sheet.quality(frame, corners, self.hand)
            old = self.sheet.quality(frame, self.corners, self.hand)
            if new is None or (old is not None and new < old - 0.02):
                return False
        self._record("lines", corners)
        if error > 0.008 * side:      # tiny differences only cause shaking
            if not self.tracker.initialize(frame, corners)["success"]:
                return False
            self.corners = corners
        return True

    def _collect(self, frame):
        done = self.reader.poll()
        if done is None:
            return
        self.times["read"] = self.reader.seconds
        result, read_frame, sent_corners, generation = done
        if generation != self.generation or result is None:
            return
        matched = sum(bool(x["found"]) for x in result["word_search_results"])
        if sent_corners is None:            # unruled grid found by the reader
            # only trust it if it really contains the words
            if self.state != "SEARCH" or matched < 2:
                return
            corners = order_points(result["corners"])
            if not self._lock(read_frame, corners):
                return
            update = self.tracker.update(frame)
            if not update["success"]:
                self.reset()
                return
            self.corners = self.drawn = np.float32(update["corners"])
            sent_corners = corners
        if self.corners is None:
            return
        rotation, error = _best_shift(sent_corners, result["corners"])
        if error > 0.08 * np.sqrt(cv2.contourArea(np.float32(sent_corners))):
            return
        sheet = self.sheet
        turned = np.roll(sent_corners, -rotation, axis=0)
        covered = None
        if (sheet.shape == (result["rows"], result["cols"])
                and sheet.reference is not None):
            covered = _similarity(sheet.reference,
                                  sheet.patches(read_frame, turned)) < 0.3
        sheet.add_reading(result, rotation, covered)
        if sheet.reference is None and sheet.found:
            sheet.reference = sheet.patches(read_frame, turned)
            sheet.anchor = Anchor(read_frame, np.float32(turned))
            sheet.clean = sheet.flat(read_frame, turned)[0]
        # something with no words at all is probably not our puzzle
        self.empty_reads = 0 if sheet.found else self.empty_reads + 1
        if self.empty_reads >= 6:
            self.reset()

    def process(self, frame):
        """Handle one BGR frame and return it with the drawings."""
        now = started = time.monotonic()
        elapsed, self.clock = min(0.1, now - self.clock), now
        self._collect(frame)
        covered = None
        if self.state == "LOST" and self._age() >= LOST_SECONDS:
            self._set("SEARCH")
        if self.state == "LOST":
            # keep the message visible, but take the sheet back at once
            self.index += 1
            if self.index % 3 == 0 and not self._recall_anchor(frame):
                lattice = detect_lattice(frame)
                if lattice and self.memory is not None:
                    self._recall(frame, lattice["corners"])
        elif self.state == "SEARCH":
            self._search(frame)
        else:
            covered = self._track(frame)
        analysed = time.monotonic()
        output = frame.copy()
        if self.corners is not None:
            if self.state == "TRACK" and self.drawn is not None:
                if self.timed:
                    self.sheet.animate(elapsed)
                else:
                    for _ in self.words:
                        self.sheet.animate(1e9)
                corners = np.roll(self.drawn, -self.sheet.rotation, axis=0)
                if covered is None:
                    covered = np.zeros(self.sheet.shape, bool)
                if self.recover_since is None:
                    self.sheet.draw(output, corners, covered)
            color = (0, 220, 0) if self.state == "TRACK" else (0, 220, 255)
            cv2.polylines(output, [np.int32(self.drawn)], True,
                          color, 2, cv2.LINE_AA)
        # time of each stage, smoothed (reading runs in its own thread)
        for name, value in (("track", analysed - started),
                            ("draw", time.monotonic() - analysed)):
            old = self.times.get(name, value)
            self.times[name] = 0.9 * old + 0.1 * value
        return output

    def _track(self, frame):
        hand = _hand_mask(frame, self.corners)
        inside = np.zeros(hand.shape, np.uint8)
        cv2.fillConvexPoly(inside, np.int32(self.corners), 1)
        self.hand_share = float(hand[inside > 0].mean()) if inside.any() else 0.0
        self.hand = hand if self.hand_share > 0.02 else None
        self.tracker.ignore = self.hand
        update = self.tracker.update(frame)
        if not update["success"]:
            self.failures += 1
            self.steady = 0
            # fast motion: try to recover directly from the grid lines
            if self.hand is not None and self.failures <= 90:
                # keep the grid where it is while the hand is over it
                if self.failures % 5 == 0:
                    self._correct(frame)
                return self.hidden
            if self._measure(frame) or (self.corners is not None
                                        and self._correct(frame)):
                self.failures = 0
                self.drawn = self.corners
            elif self.corners is not None and self.failures > MAX_TRACK_FAILURES:
                self._lose()
            return None
        self.failures = 0
        previous, self.corners = self.corners, np.float32(update["corners"])
        self.index += 1

        height, width = frame.shape[:2]
        side = np.sqrt(abs(cv2.contourArea(self.corners)))
        inside = cv2.intersectConvexConvex(
            self.corners, _outline(width, height))[0]
        if side < 80 or inside < 0.6 * cv2.contourArea(self.corners):
            self._lose()
            return None

        # line-based correction first; key points for grids without lines
        if (self.hand is None and self.index % CHECK_EVERY == 0
                and (self.ruled or self.index < 40)):
            self._measure(frame)
            if self.corners is None:
                return None

        motion = np.linalg.norm(self.corners - previous, axis=1).max() / side
        self.steady = self.steady + 1 if motion < 0.02 else 0
        # Smooth small jitter, follow real movement at once.
        offset = np.linalg.norm(self.corners - self.drawn, axis=1).max() / side
        alpha = float(np.clip((offset - 0.003) / 0.015, 0.05, 1.0))
        self.drawn = self.drawn + alpha * (self.corners - self.drawn)

        if not self._check_health(frame):
            return None
        sheet = self.sheet
        if (self.corners is not None and self.index % 8 == 2
                and not (self.ruled and self.bad == 0)):
            self._correct(frame)
        covered = self.hidden
        if sheet.reference is not None and (covered is None
                                            or self.index % 2 == 0):
            covered = sheet.covered(sheet.patches(
                frame, np.roll(self.corners, -sheet.rotation, axis=0)))
            self.hidden = covered
            self.bad = self.bad + 1 if covered.mean() > 0.4 else 0
            if covered.mean() > 0.7:
                self.covered_frames += 1
                if (self.covered_frames > MAX_COVERED_FRAMES // 2
                        and not self._correct(frame)):
                    self._lose()
                    return None
            else:
                self.covered_frames = 0

        # state machine: LOCK -> READ -> TRACK, each visible long enough
        if self.state == "LOCK" and self._age() >= (
                LOCK_SECONDS if self.timed else 0):
            self._set("TRACK" if sheet.found and sheet.progress else "READ")
        elif (self.state == "READ"
              and (sheet.found or sheet.reads >= SEARCH_READS)
              and self._age() >= (READ_SECONDS if self.timed else 0)):
            self._set("TRACK")

        complete = len(sheet.found) == len(self.words)
        if (self.state != "LOCK" and not self.reader.busy
                and self.index >= self.next_read
                and self.steady >= LOCK_FRAMES
                and self.recover_since is None
                and (covered is None or covered.mean() < 0.35)
                and not (complete and sheet.reads >= SEARCH_READS)):
            self.reader.submit(frame, self.corners, sheet.rotation,
                               self.generation)
            self.next_read = self.index + (4 if sheet.reads < 5 else 30)
        return covered

    def status_bar(self, frame, fps):
        height, width = frame.shape[:2]
        scale = max(0.45, width / 2000)
        line = int(34 * scale)
        items = [(f"{self.state}: {HINTS[self.state]}  FPS {fps:.0f}  reads {self.sheet.reads}",
                  (255, 255, 255))]
        if self.times:
            items.append((" ".join(f"{k} {v * 1000:.0f}ms"
                                   for k, v in self.times.items()),
                          (200, 200, 200)))
        if self.recover_since is not None:
            spent = time.monotonic() - self.recover_since
            items.append((f"RECOVERING {spent:.1f}s / max "
                          f"{RECOVER_SECONDS:.0f}s", (0, 220, 255)))
        elif time.monotonic() - self.recovered[1] < 2.0:
            items.append((f"Recovered in {self.recovered[0]:.1f}s",
                          (0, 255, 0)))
        elif self.corners is not None and self.hand is not None:
            items.append(("Hand: grid held", (0, 220, 255)))
        if self.errors and self.corners is not None:
            items.append((f"reproj {self.errors[-1][2]:.1f}px",
                          (255, 255, 255)))
        x, y, places = 10, line, []
        for text, color in items:
            (w, _), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
            if x + w > width - 10:
                x, y = 10, y + line
            places.append((text, (x, y), color))
            x += w + int(30 * scale)
        frame[:y + line // 2] = (frame[:y + line // 2] * 0.3).astype(np.uint8)
        for text, position, color in places:
            cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, 2, cv2.LINE_AA)
        self.word_panel(frame, scale, line)
        if self.debug and self.sheet.letters:
            for i, row in enumerate(self.sheet.letters):
                cv2.putText(frame, " ".join(row), (10, y + line * (i + 2)),
                            cv2.FONT_HERSHEY_PLAIN, 1.2, (0, 0, 255), 2)


    def word_panel(self, frame, scale, line):
        """One entry per word at the bottom: searching / FOUND / NOT FOUND."""
        height, width = frame.shape[:2]
        columns = max(1, min(len(self.words), int(width // (460 * scale))))
        rows = (len(self.words) + columns - 1) // columns
        top = height - rows * line - line // 2
        frame[top:] = (frame[top:] * 0.3).astype(np.uint8)
        for i, word in enumerate(self.words):
            status = self.sheet.status(word)
            color = (170, 170, 170)
            if word in self.sheet.found and status != "searching...":
                color = self.sheet.found[word][1]
            elif status == "NOT FOUND":
                color = (90, 90, 255)
            position = (10 + (i % columns) * (width // columns),
                        top + (i // columns + 1) * line)
            cv2.putText(frame, f"{word}: {status}", position,
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2,
                        cv2.LINE_AA)


class Source:
    """Camera index, video file or folder of images behind one interface."""

    def __init__(self, source):
        self.images = self.capture = None
        self.live = str(source).isdigit()
        self.fps = 30.0
        path = Path(str(source))
        if not self.live and not path.exists() and (ROOT / path).exists():
            path = ROOT / path
        if not self.live and path.is_dir():
            self.images = sorted(p for p in path.iterdir()
                                 if p.suffix.lower() in IMAGE_TYPES)
            return
        self.capture = cv2.VideoCapture(int(source) if self.live else str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"Could not open source: {source}")
        if self.live:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        if np.isfinite(fps) and 1 <= fps <= 120:
            self.fps = fps

    def read(self):
        if self.images is None:
            ok, frame = self.capture.read()
            return frame if ok else None
        while self.images:
            frame = cv2.imread(str(self.images.pop(0)))
            if frame is not None:
                return frame
        return None


def save_snapshot(results, raw, drawn):
    """Key S: keep the RAW camera frame for the accuracy test (and, apart,
    the same moment with the drawings for the report)."""
    folder = results / "snapshots"
    folder.mkdir(parents=True, exist_ok=True)
    number = 1
    while (folder / f"snapshot_{number:02d}.png").exists():
        number += 1
    name = f"snapshot_{number:02d}.png"
    cv2.imwrite(str(folder / name), raw)
    (results / "snapshots_ar").mkdir(exist_ok=True)
    cv2.imwrite(str(results / "snapshots_ar" / name), drawn)
    total = len(list(folder.glob("snapshot_*.png")))
    print(f"Saved {folder / name}  ({total} snapshots)")
    return f"Saved {name}  ({total}/10)"


def run(source, words_file, mirror=False, save=None, display=True,
        debug=False):
    words = load_words(words_file)
    stream = Source(source)
    folder = stream.images is not None
    # A folder holds unrelated pictures: read each one completely.
    app = ARWordSearch(words, threaded=not folder)
    app.debug = debug
    writer, paused, fps, output = None, False, 0.0, None
    note, note_until = "", 0.0
    print("Keys: P pause | S snapshot | R reset | D debug | Q quit")
    results = ROOT / "results"
    while True:
        started = time.perf_counter()
        if not paused:
            frame = stream.read()
            if frame is None:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            if folder:
                app.reset(forget=True)
                for _ in range(12):
                    output = app.process(frame)
            else:
                output = app.process(frame)
            app.status_bar(output, fps)
            if save and not folder:
                if writer is None:
                    Path(save).parent.mkdir(parents=True, exist_ok=True)
                    writer = cv2.VideoWriter(
                        str(save), cv2.VideoWriter_fourcc(*"mp4v"),
                        stream.fps, (output.shape[1], output.shape[0]))
                writer.write(output)
        key = 255
        if display:
            shown = output
            scale = min(1.0, 1100 / shown.shape[1], 700 / shown.shape[0])
            if scale < 1:
                shown = cv2.resize(shown, None, fx=scale, fy=scale)
            if time.time() < note_until:   # on screen only, never saved
                shown = shown.copy()
                cv2.putText(shown, note, (20, shown.shape[0] // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3,
                            cv2.LINE_AA)
            cv2.imshow("AR Word Search", shown)
            wait = 1
            if folder:
                wait = 1500
            elif not stream.live:   # play files at their real speed
                wait = int(1000 * (1 / stream.fps
                                   - (time.perf_counter() - started)))
            key = cv2.waitKey(max(1, wait if not paused else 30)) & 0xFF
        elif not stream.live:       # keep file timing without a window
            time.sleep(max(0.0, 1 / stream.fps
                           - (time.perf_counter() - started)))
        if key in (ord("q"), ord("Q"), 27):
            break
        if key in (ord("p"), ord("P")):
            paused = not paused
        if key in (ord("r"), ord("R")):
            app.reset(forget=True)
        if key in (ord("d"), ord("D")):
            app.debug = not app.debug
        if key in (ord("s"), ord("S")):
            note, note_until = save_snapshot(results, frame, output), \
                time.time() + 1.5
        if folder and not paused:
            name = results / "snapshots_ar" / f"{time.time_ns()}.png"
            name.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(name), output)
        if not paused:
            now = 1.0 / max(1e-6, time.perf_counter() - started)
            fps = now if not fps else 0.9 * fps + 0.1 * now
    if app.errors:
        report = results / "reprojection_error.csv"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("time,method,error_px\n" + "".join(
            f"{t:.3f},{m},{e:.3f}\n" for t, m, e in app.errors))
        values = np.array([e for _, _, e in app.errors])
        print(f"Reprojection error: mean {values.mean():.2f}px, "
              f"median {np.median(values):.2f}px -> {report}")
    if writer:
        writer.release()
        print(f"Saved video: {save}")
    cv2.destroyAllWindows()
    return app


def main(argv=None, source="0", words=ROOT / "data" / "input" / "words.txt"):
    parser = argparse.ArgumentParser(description="Real-time AR word search")
    parser.add_argument("--source", default=str(source),
                        help="camera index, video file or image folder")
    parser.add_argument("--words", default=str(words))
    parser.add_argument("--mirror", action="store_true",
                        help="flip a mirrored webcam picture")
    parser.add_argument("--save", help="write the output video here")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)
    save = args.save
    if save is None and not args.source.isdigit():
        save = ROOT / "results" / "video_tests" / (
            Path(args.source).stem + "_tracked.mp4")
    run(args.source, Path(args.words).resolve(), args.mirror, save,
        not args.no_display, args.debug)
