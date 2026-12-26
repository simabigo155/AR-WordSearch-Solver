import unittest

import cv2
import numpy as np

from ar_wordsearch.lattice import detect_lattice
from ar_wordsearch.solver import solve_word_search


def ruled_grid(rows, cols, cell=48, pad=80):
    image = np.full((rows * cell + 2 * pad, cols * cell + 2 * pad), 255,
                    np.uint8)
    for r in range(rows + 1):
        y = pad + r * cell
        cv2.line(image, (pad, y), (pad + cols * cell, y), 0, 2)
    for c in range(cols + 1):
        x = pad + c * cell
        cv2.line(image, (x, pad), (x, pad + rows * cell), 0, 2)
    return image


class LatticeTests(unittest.TestCase):
    def test_sizes_from_8_to_16(self):
        for rows, cols in [(8, 8), (10, 12), (13, 9), (16, 16)]:
            found = detect_lattice(ruled_grid(rows, cols))
            self.assertIsNotNone(found)
            self.assertEqual((found["rows"], found["cols"]), (rows, cols))

    def test_blank_frame_is_rejected(self):
        self.assertIsNone(detect_lattice(np.full((480, 640), 200, np.uint8)))

    def test_cut_off_grid_is_rejected(self):
        image = ruled_grid(10, 10)[:80 + 9 * 48 + 20]
        self.assertIsNone(detect_lattice(image))


class SolverTests(unittest.TestCase):
    def test_eight_directions_and_absent_word(self):
        grid = ["CAT", "XAX", "XXT"]
        result = solve_word_search(grid, ["CAT", "TAC", "DOG"])
        self.assertEqual([r["found"] for r in result], [True, True, False])


if __name__ == "__main__":
    unittest.main()
