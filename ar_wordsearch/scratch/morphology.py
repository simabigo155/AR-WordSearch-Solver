"""Binary/grey morphology and connected-component labelling (NumPy only)."""
import numpy as np


def _filter(image, kernel, reduce, fill):
    """Min or max over the pixels selected by the structuring element.

    Loops run over the KERNEL cells only; each step shifts the whole image.
    Outside the image we use a neutral value (like OpenCV's default).
    """
    kernel = np.asarray(kernel).astype(bool)
    kh, kw = kernel.shape
    ay, ax = kh // 2, kw // 2                       # anchor = centre
    padded = np.pad(image, ((ay, kh - 1 - ay), (ax, kw - 1 - ax)),
                    constant_values=fill)
    h, w = image.shape
    out = np.full_like(image, fill)
    for dy, dx in zip(*np.nonzero(kernel)):
        out = reduce(out, padded[dy:dy + h, dx:dx + w])
    return out


def erode(image, kernel, iterations=1):
    """A pixel survives only if the whole element fits (minimum)."""
    for _ in range(iterations):
        image = _filter(image, kernel, np.minimum, np.iinfo(image.dtype).max)
    return image


def dilate(image, kernel, iterations=1):
    """A pixel turns on if the element touches any foreground (maximum)."""
    for _ in range(iterations):
        image = _filter(image, kernel, np.maximum, np.iinfo(image.dtype).min)
    return image


def opening(image, kernel):
    """Erosion then dilation: removes small specks."""
    return dilate(erode(image, kernel), kernel)


def closing(image, kernel):
    """Dilation then erosion: fills small holes and gaps."""
    return erode(dilate(image, kernel), kernel)


def connected_components(binary, connectivity=8):
    """Label foreground blobs. Returns (count including background, labels).

    Run-based two-pass algorithm with union-find: (1) cut every row into runs
    of foreground pixels, (2) merge runs that touch a run of the row above,
    (3) give one consecutive number to every merged set.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    foreground = binary > 0
    h, w = foreground.shape
    edges = np.diff(np.pad(foreground, ((0, 0), (1, 1))).astype(np.int8),
                    axis=1)
    rows, starts = np.nonzero(edges == 1)           # run = [start, end)
    _, ends = np.nonzero(edges == -1)
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]           # path compression
            i = parent[i]
        return i

    touch = 1 if connectivity == 8 else 0           # diagonals count in 8
    first = np.searchsorted(rows, np.arange(h + 1))
    for row in range(1, h):
        i, i_end = first[row - 1], first[row]
        j, j_end = first[row], first[row + 1]
        while i < i_end and j < j_end:
            if starts[i] < ends[j] + touch and starts[j] < ends[i] + touch:
                a, b = find(i), find(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            if ends[i] < ends[j]:                   # advance the run that
                i += 1                              # finishes first
            else:
                j += 1

    labels = np.zeros((h, w), np.int32)
    numbers = {}
    for k in range(len(rows)):
        number = numbers.setdefault(find(k), len(numbers) + 1)
        labels[rows[k], starts[k]:ends[k]] = number
    return len(numbers) + 1, labels
