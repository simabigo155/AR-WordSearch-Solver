import unittest

import numpy as np

from ar_wordsearch.scratch.homography import (apply_homography, dlt,
                                              ransac_homography)
from ar_wordsearch.scratch.morphology import (closing, connected_components,
                                              opening)
from ar_wordsearch.scratch.ncc import match_template_ncc
from ar_wordsearch.scratch.warping import warp_perspective

TRUE_H = np.array([[1.1, 0.2, 30], [-0.1, 0.9, 20], [1e-4, 2e-4, 1.0]])


class ScratchTests(unittest.TestCase):
    def test_dlt_recovers_homography(self):
        points = np.float64([[0, 0], [200, 0], [200, 100], [0, 100]])
        H = dlt(points, apply_homography(TRUE_H, points))
        np.testing.assert_allclose(H, TRUE_H, atol=1e-8)

    def test_ransac_ignores_outliers(self):
        rng = np.random.default_rng(0)
        points = rng.uniform(0, 500, (100, 2))
        target = apply_homography(TRUE_H, points)
        target[:40] += rng.uniform(50, 200, (40, 2))
        H, inliers = ransac_homography(points, target)
        self.assertEqual(int(inliers.sum()), 60)
        np.testing.assert_allclose(H, TRUE_H, atol=1e-6)

    def test_identity_warp(self):
        image = np.arange(100, dtype=np.uint8).reshape(10, 10)
        np.testing.assert_array_equal(
            warp_perspective(image, np.eye(3), (10, 10)), image)

    def test_ncc_ignores_brightness_and_contrast(self):
        image = np.random.default_rng(2).uniform(0, 100, (30, 30))
        response = match_template_ncc(2 * image + 40, image[5:15, 7:17])
        self.assertEqual(np.unravel_index(response.argmax(), response.shape),
                         (5, 7))
        self.assertAlmostEqual(float(response.max()), 1.0, places=6)

    def test_opening_closing_and_components(self):
        image = np.zeros((12, 12), np.uint8)
        image[2:8, 2:8] = 255
        image[4, 4] = 0
        image[10, 10] = 255
        kernel = np.ones((3, 3), np.uint8)
        self.assertEqual(opening(image, kernel)[10, 10], 0)
        self.assertEqual(closing(image, kernel)[4, 4], 255)
        diagonal = np.eye(3, dtype=np.uint8)
        self.assertEqual(connected_components(diagonal, 8)[0], 2)
        self.assertEqual(connected_components(diagonal, 4)[0], 4)


if __name__ == "__main__":
    unittest.main()
