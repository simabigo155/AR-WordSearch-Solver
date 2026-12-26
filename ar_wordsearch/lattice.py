"""Grid detection from the printed cell lines.

Every cell of a ruled word-search grid is a small four-sided hole in the
adaptive-threshold image. Finding those holes gives the grid position, its
size (rows x cols) and an accurate homography fitted on all cells at once,
instead of relying on four corners and on guessing the pitch from letters.

Classical computer vision only (OpenCV + NumPy).
"""
import cv2
import numpy as np

from ar_wordsearch.grid import order_points

CELL = 64                      # cell side (pixels) in the rectified grid
MIN_SIDE, MAX_SIDE = 7, 18     # accepted rows/cols (project range is 8..16)


def _gray(image):
    if image.ndim == 2:
        return image
    code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(image, code)


def _order(points):
    """Order four corners: top-left, top-right, bottom-right, bottom-left."""
    center = points.mean(axis=0)
    angle = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    points = points[np.argsort(angle)]
    return np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)


def _cell_holes(binary):
    """Return groups (one per ink component) of square-like holes."""
    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return []
    frame_area = float(binary.size)
    groups = {}
    for index, contour in enumerate(contours):
        parent = hierarchy[0][index][3]
        if parent < 0:
            continue
        area = cv2.contourArea(contour)
        if area < 90 or area > frame_area / 40:
            continue
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0 or area / hull_area < 0.85:
            continue
        quad = cv2.approxPolyDP(hull, 0.08 * cv2.arcLength(hull, True), True)
        if len(quad) != 4:
            continue
        (w, h) = cv2.minAreaRect(contour)[1]
        if min(w, h) <= 0 or max(w, h) / min(w, h) > 2.2:
            continue
        if area / (w * h) < 0.65:
            continue
        groups.setdefault(parent, []).append(
            (area, _order(quad.reshape(4, 2).astype(np.float32)))
        )
    result = []
    for holes in groups.values():
        if len(holes) < 25:
            continue
        median = np.median([a for a, _ in holes])
        similar = [q for a, q in holes if 0.55 * median < a < 1.7 * median]
        if len(similar) >= 25:
            result.append(np.asarray(similar, dtype=np.float32))
    result.sort(key=len, reverse=True)
    return result


def _index_cells(quads):
    """Give every hole an integer (column, row) by walking between neighbours."""
    centers = quads.mean(axis=1)
    count = len(centers)
    # local axes of each cell: vector to the right and vector downwards
    right = ((quads[:, 1] - quads[:, 0]) + (quads[:, 2] - quads[:, 3])) / 2
    down = ((quads[:, 3] - quads[:, 0]) + (quads[:, 2] - quads[:, 1])) / 2
    index = [None] * count
    best = {}
    for seed in np.argsort(np.linalg.norm(centers - centers.mean(0), axis=1)):
        if index[seed] is not None:
            continue
        index[seed] = (0, 0)
        component, stack = {int(seed): (0, 0)}, [int(seed)]
        while stack:
            i = stack.pop()
            basis = np.column_stack([right[i], down[i]])
            if abs(np.linalg.det(basis)) < 1e-3:
                continue
            steps = np.linalg.solve(basis, (centers - centers[i]).T).T
            steps /= 1.08  # centre pitch is a little larger than the hole
            near = np.round(steps)
            ok = (
                (np.abs(near).sum(axis=1) == 1)
                & (np.abs(steps - near).max(axis=1) < 0.35)
            )
            for j in np.flatnonzero(ok):
                if index[j] is None:
                    c, r = index[i]
                    index[j] = (c + int(near[j, 0]), r + int(near[j, 1]))
                    component[int(j)] = index[j]
                    stack.append(int(j))
        if len(component) > len(best):
            best = component
    return best


def detect_lattice(image, max_side=1280, info=None):
    """Locate a ruled grid.

    Returns a dict (corners TL,TR,BR,BL in image coordinates, rows, cols) or
    None when the frame does not contain a readable ruled grid. If `info`
    is a dict, info["ruled"] tells whether ruled cells were seen at all
    (True + None means: the grid is only partly visible or covered).
    """
    info = {} if info is None else info
    gray = _gray(image)
    scale = min(1.0, max_side / max(gray.shape))
    small = gray if scale == 1.0 else cv2.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    blurred = cv2.GaussianBlur(small, (3, 3), 0)
    best = None
    for block, offset in ((31, 10), (21, 5), (51, 12)):
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block, offset
        )
        groups = _cell_holes(binary)
        if info is not None and groups and len(groups[0]) >= 30:
            info["ruled"] = True
        for quads in groups[:2]:
            found = _fit(quads, binary)
            if found and (best is None or (found["cells"], found["fill"])
                          > (best["cells"], best["fill"])):
                best = found
        if best and best["cells"] >= 0.97 * best["rows"] * best["cols"]:
            break
    if best is None and not (info or {}).get("ruled"):
        best = _detect_framed(small)
    if best:
        best["corners"] = (best["corners"] / scale).astype(np.float32)
    return best


def _grow(binary, homography, cols, rows):
    """Add rows/columns whose cell lines clearly continue past the grid.

    Guards against a row or column whose holes were not detected, which
    would otherwise give a wrong grid size.
    """
    unit, extra = 24, 2
    shift = np.float64([[unit, 0, extra * unit], [0, unit, extra * unit],
                        [0, 0, 1]])
    size = ((cols + 2 * extra) * unit + 1, (rows + 2 * extra) * unit + 1)
    flat = cv2.warpPerspective(
        binary, homography @ np.linalg.inv(shift), size,
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
    )
    flat = cv2.dilate((flat > 90).astype(np.uint8), np.ones((5, 5), np.uint8))
    # which pixels of the flat view really come from inside the picture
    valid = cv2.warpPerspective(
        np.ones_like(binary), homography @ np.linalg.inv(shift), size,
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST
    )

    def has_line(x0, y0, x1, y1):
        part = flat[max(0, y0):y1, max(0, x0):x1]
        if part.size == 0:
            return 0.0
        axis = 1 if (x1 - x0) > (y1 - y0) else 0
        seen = valid[max(0, y0):y1, max(0, x0):x1].astype(np.float32)
        count = seen.sum(axis=axis)
        ink = (part * seen).sum(axis=axis)
        # a line cut by the picture border still counts on its visible part
        ratio = np.where(count >= 6, ink / np.maximum(count, 1), 0.0)
        return float(ratio.max())

    def cut_off(box):
        """Do the inner lines run past the outline into the picture border?"""
        left, top, right, bottom = [(v + extra) * unit for v in box]
        for side in range(4):
            vote = []
            vertical = side in (1, 3)  # which lines we expect to continue
            first, last = (box[0], box[2]) if vertical else (box[1], box[3])
            edge = (left, top, right, bottom)[side]
            sign = -1 if side < 2 else 1
            a, b = sorted((edge + 3 * sign, edge + unit * sign))
            if vertical:
                area = valid[a:b, left:right]
            else:
                area = valid[top:bottom, a:b]
            if area.size == 0 or area.mean() > 0.75:
                continue  # the next cell is in view: _grow already saw it
            for k in range(first + 1, last):
                m = (k + extra) * unit
                window = ((slice(a, b), slice(m - 3, m + 4)) if vertical
                          else (slice(m - 3, m + 4), slice(a, b)))
                seen = valid[window].astype(np.float32)
                ink = flat[window] * seen
                axis = 0 if vertical else 1
                count = seen.sum(axis=axis)
                if count.max(initial=0) < 1:
                    continue
                vote.append(np.max(ink.sum(axis=axis)
                                   / np.maximum(count, 1)) > 0.85)
            if len(vote) >= 0.6 * (last - first) and np.mean(vote) > 0.7:
                return True
        return False

    box = [0, 0, cols, rows]  # left, top, right, bottom
    for side in range(4):
        for _ in range(extra):
            left, top, right, bottom = box
            outer = (left - 1, top - 1, right + 1, bottom + 1)[side]
            trial = list(box)
            trial[side] = outer
            lo, hi = sorted((box[side], outer))
            a, b = (lo + extra) * unit, (hi + extra) * unit
            votes = []
            if side in (0, 2):     # new column: horizontal lines continue
                for k in range(top, bottom + 1):
                    y = (k + extra) * unit
                    votes.append(has_line(a + 4, y - 4, b - 4, y + 5) > 0.85)
                edge = (outer + extra) * unit
                closing = has_line(edge - 4, (top + extra) * unit,
                                   edge + 5, (bottom + extra) * unit)
            else:                  # new row: vertical lines continue
                for k in range(left, right + 1):
                    x = (k + extra) * unit
                    votes.append(has_line(x - 4, a + 4, x + 5, b - 4) > 0.85)
                edge = (outer + extra) * unit
                closing = has_line((left + extra) * unit, edge - 4,
                                   (right + extra) * unit, edge + 5)
            # the closing line may itself lie outside the picture
            if side in (0, 2):
                band = valid[(top + extra) * unit:(bottom + extra) * unit, edge]
            else:
                band = valid[edge, (left + extra) * unit:(right + extra) * unit]
            if band.size and band.mean() < 0.6:
                closing = 1.0
            if np.mean(votes) < 0.9 or closing < 0.85:
                break
            box = trial
    return None if cut_off(box) else box


def _fit(quads, binary):
    cells = _index_cells(quads)
    if len(cells) < 25:
        return None
    ids = np.array(list(cells.keys()))
    grid = np.array(list(cells.values()), dtype=np.float32)
    # Drop sparse outer rows/columns (a stray square in a drawing or title).
    keep = np.ones(len(grid), bool)
    changed = True
    while changed and keep.sum() >= 25:
        changed = False
        for axis in (0, 1):
            other = 1 - axis
            span = np.ptp(grid[keep, other]) + 1
            for edge in (grid[keep, axis].min(), grid[keep, axis].max()):
                line = keep & (grid[:, axis] == edge)
                if line.sum() < 0.4 * span:
                    keep &= ~line
                    changed = True
    grid, ids = grid[keep], ids[keep]
    if len(grid) < 25:
        return None
    grid -= grid.min(axis=0)
    cols, rows = (grid.max(axis=0) + 1).astype(int)
    if not (MIN_SIDE <= cols <= MAX_SIDE and MIN_SIDE <= rows <= MAX_SIDE):
        return None
    fill = len({tuple(g) for g in grid}) / float(rows * cols)
    if fill < 0.55:
        return None
    centers = quads[ids].mean(axis=1)
    homography, _ = cv2.findHomography(grid + 0.5, centers, cv2.RANSAC, 4.0)
    if homography is None:
        return None
    projected = cv2.perspectiveTransform((grid + 0.5)[None], homography)[0]
    pitch = np.sqrt(np.median([cv2.contourArea(quads[i]) for i in ids]))
    if np.median(np.linalg.norm(projected - centers, axis=1)) > 0.15 * pitch:
        return None
    box = _grow(binary, homography, cols, rows)
    if box is None:
        return None
    left, top, right, bottom = box
    cols, rows = right - left, bottom - top
    if not (MIN_SIDE <= cols <= MAX_SIDE and MIN_SIDE <= rows <= MAX_SIDE):
        return None
    outline = np.float32(
        [[left, top], [right, top], [right, bottom], [left, bottom]]
    )
    corners = cv2.perspectiveTransform(outline[None], homography)[0]
    height, width = binary.shape
    # Up to 40% of an outer cell may leave the picture (the letter is still
    # visible); a grid that continues further is rejected by _grow.
    margin = -0.4 * pitch
    if (corners.min() < margin
            or corners[:, 0].max() > width - 1 - margin
            or corners[:, 1].max() > height - 1 - margin):
        return None
    # make "top-left" the image top-left so that rotation 0 is the upright one
    ordered = order_points(corners)
    shift = int(np.argmin(np.linalg.norm(corners - ordered[0], axis=1)))
    if shift % 2:
        rows, cols = cols, rows
    return {"corners": ordered, "rows": int(rows), "cols": int(cols),
            "fill": fill, "cells": len(grid)}


def rectify_lattice(image, corners, rows, cols):
    """Warp the grid so that every cell is exactly CELL x CELL pixels."""
    width, height = cols * CELL, rows * CELL
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    forward = cv2.getPerspectiveTransform(
        np.asarray(corners, np.float32), target
    )
    warped = cv2.warpPerspective(
        image, forward, (width, height), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE
    )
    return warped, forward, np.linalg.inv(forward)


def lattice_cells(warped, rows, cols):
    """Cut the letters out of their cells, without the surrounding lines.

    Inside each cell the white hole that holds the centre is located, so a
    slightly bent page (lines not exactly on the ideal positions) is fine.
    """
    gray = _gray(warped)
    # Background normalisation: divide by the local paper brightness, so a
    # shadow (even a sharp shadow edge inside a cell) disappears.
    background = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    )
    gray = cv2.divide(gray, background, scale=235)
    pad = CELL // 8
    padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    binary = cv2.adaptiveThreshold(
        padded, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 41, 9
    )
    long = int(CELL * 0.8)
    lines = cv2.bitwise_or(
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((1, long), np.uint8)),
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((long, 1), np.uint8)),
    )
    lines = cv2.dilate(lines, np.ones((5, 5), np.uint8)) > 0
    clean = padded.copy()
    paper = cv2.dilate(padded, np.ones((23, 23), np.uint8))
    clean[lines] = paper[lines]
    cells = []
    for r in range(rows):
        row = []
        for c in range(cols):
            margin = int(CELL * 0.04)
            y, x = r * CELL + pad + margin, c * CELL + pad + margin
            side = CELL - 2 * margin
            row.append(clean[y:y + side, x:x + side].copy())
        cells.append(row)
    return cells


def _axis_positions(values, pitch):
    """Cluster 1-D letter centres; return (integer index of each value, count)."""
    order = np.argsort(values)
    groups = np.split(order, np.flatnonzero(
        np.diff(values[order]) > 0.5 * pitch) + 1)
    biggest = max(len(g) for g in groups)
    groups = [g for g in groups if len(g) >= 0.4 * biggest]
    index = np.full(len(values), -1)
    means = [values[g].mean() for g in groups]
    position = 0
    for k, group in enumerate(groups):
        if k:
            position += max(1, int(round((means[k] - means[k - 1]) / pitch)))
        index[group] = position
    return index, position + 1


def _grid_in_frame(gray, quad):
    """Are the letters inside this quadrilateral laid out as a grid?"""
    edges = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    width = (edges[0] + edges[2]) / 2
    height = (edges[1] + edges[3]) / 2
    zoom = 640.0 / max(width, height)
    size = (int(width * zoom), int(height * zoom))
    if min(size) < 300:
        return None
    target = np.float32([[0, 0], [size[0], 0], size, [0, size[1]]])
    matrix = cv2.getPerspectiveTransform(quad, target)
    flat = cv2.warpPerspective(gray, matrix, size)
    binary = cv2.adaptiveThreshold(
        flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 41, 12)
    count, _, stats, centers = cv2.connectedComponentsWithStats(binary)
    w, h = stats[1:, 2], stats[1:, 3]
    x, y = stats[1:, 0], stats[1:, 1]
    centers = centers[1:]
    keep = ((h >= 10) & (h <= 80) & (w >= 2) & (w <= 80)
            & (x > 3) & (y > 3)
            & (x + w < size[0] - 3) & (y + h < size[1] - 3))
    if keep.sum() < 36:
        return None
    typical = np.median(h[keep])
    keep &= (h > 0.7 * typical) & (h < 1.4 * typical)
    points = centers[keep]
    if not 36 <= len(points) <= 420:
        return None
    distances = np.linalg.norm(points[:, None] - points[None], axis=2)
    np.fill_diagonal(distances, 1e9)
    pitch = np.median(distances.min(axis=1))
    col, cols = _axis_positions(points[:, 0], pitch)
    row, rows = _axis_positions(points[:, 1], pitch)
    if not (MIN_SIDE <= rows <= MAX_SIDE and MIN_SIDE <= cols <= MAX_SIDE):
        return None
    good = (col >= 0) & (row >= 0)
    cells = np.float32(np.column_stack([col[good], row[good]]))
    taken = np.zeros((rows, cols), bool)
    taken[cells[:, 1].astype(int), cells[:, 0].astype(int)] = True
    filled = float(taken.mean())
    # a footer or title line must not count as an extra row of the grid
    if (filled < 0.75 or taken.mean(axis=1).min() < 0.6
            or taken.mean(axis=0).min() < 0.6):
        return None
    homography, inliers = cv2.findHomography(
        cells + 0.5, np.float32(points[good]), cv2.RANSAC, 0.3 * pitch)
    if homography is None or inliers.sum() < 0.75 * good.sum():
        return None
    # refine: give every letter the cell it falls in, then fit again
    for tolerance in (0.45, 0.35, 0.25):
        where = cv2.perspectiveTransform(
            np.float32(points)[None], np.linalg.inv(homography))[0]
        nearest = np.floor(where)
        use = ((np.abs(where - nearest - 0.5).max(axis=1) < tolerance)
               & (nearest >= 0).all(axis=1)
               & (nearest < (cols, rows)).all(axis=1))
        if use.sum() < 0.7 * rows * cols:
            return None
        homography, _ = cv2.findHomography(
            np.float32(nearest[use] + 0.5), np.float32(points[use]), 0)
    error = np.linalg.norm(cv2.perspectiveTransform(
        np.float32(nearest[use] + 0.5)[None], homography)[0]
        - points[use], axis=1)
    if np.median(error) > 0.15 * pitch:
        return None
    outline = np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]])
    inner = cv2.perspectiveTransform(outline[None], homography)
    corners = cv2.perspectiveTransform(inner, np.linalg.inv(matrix))[0]
    # the letters must use the whole frame (not one half of a bigger box)
    share = cv2.contourArea(corners) / max(1.0, cv2.contourArea(quad))
    if share < 0.6 or share > 1.3:
        return None
    return {"corners": corners.astype(np.float32), "rows": int(rows),
            "cols": int(cols), "fill": filled, "cells": int(good.sum())}


def _detect_framed(gray):
    """Grid without cell lines: letters inside a printed frame."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    area_min = 0.015 * gray.size
    tried = []
    for block, offset in ((31, 7), (15, 4)):
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, block, offset)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE,
                                  np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(
            binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        quads = []
        for contour in contours:
            if cv2.contourArea(contour) < area_min:
                continue
            hull = cv2.convexHull(contour)
            quad = cv2.approxPolyDP(
                hull, 0.02 * cv2.arcLength(hull, True), True)
            if len(quad) == 4:
                quads.append(_order(quad.reshape(4, 2).astype(np.float32)))
        quads.sort(key=cv2.contourArea, reverse=True)
        for quad in quads[:8]:
            if any(np.abs(quad - old).max() < 8 for old in tried):
                continue
            tried.append(quad)
            found = _grid_in_frame(gray, quad)
            if found:
                return found
    return None
