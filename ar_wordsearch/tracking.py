"""Planar word-search grid tracking with LK Optical Flow and RANSAC."""

import cv2
import numpy as np


class LKHomographyTracker:
    """Track the four ordered corners of a word-search grid."""

    def __init__(
        self,
        max_corners=350,
        quality_level=0.01,
        min_distance=5,
        min_points=12,
        min_inliers=8,
        min_inlier_ratio=0.45,
        ransac_threshold=3.0,
        max_reprojection_error=4.0,
        max_lk_error=35.0,
        forward_backward_threshold=2.0,
        max_corner_margin=0.40,
        min_area_ratio=0.20,
        max_area_ratio=5.0,
    ):
        self.max_corners = int(max_corners)
        self.quality_level = float(quality_level)
        self.min_distance = int(min_distance)
        self.min_points = int(min_points)
        self.min_inliers = int(min_inliers)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.ransac_threshold = float(ransac_threshold)
        self.max_reprojection_error = float(max_reprojection_error)
        self.max_lk_error = float(max_lk_error)
        self.forward_backward_threshold = float(forward_backward_threshold)
        self.max_corner_margin = float(max_corner_margin)
        self.min_area_ratio = float(min_area_ratio)
        self.max_area_ratio = float(max_area_ratio)

        if self.min_points < 4 or self.min_inliers < 4:
            raise ValueError(
                "min_points and min_inliers must be at least 4."
            )

        if self.min_inliers > self.min_points:
            raise ValueError(
                "min_inliers cannot exceed min_points."
            )

        if self.max_corners < self.min_points:
            raise ValueError(
                "max_corners must be >= min_points."
            )

        if not 0.0 < self.min_inlier_ratio <= 1.0:
            raise ValueError(
                "min_inlier_ratio must be in (0, 1]."
            )

        if self.ransac_threshold <= 0:
            raise ValueError(
                "ransac_threshold must be positive."
            )

        if self.max_reprojection_error <= 0:
            raise ValueError(
                "max_reprojection_error must be positive."
            )

        if self.max_lk_error <= 0:
            raise ValueError(
                "max_lk_error must be positive."
            )

        if self.forward_backward_threshold <= 0:
            raise ValueError(
                "forward_backward_threshold must be positive."
            )

        if not 0.0 <= self.max_corner_margin < 1.0:
            raise ValueError(
                "max_corner_margin must be in [0, 1)."
            )

        if not (
            0 < self.min_area_ratio <= self.max_area_ratio
        ):
            raise ValueError(
                "Invalid area-ratio limits."
            )

        self.lk_params = {
            "winSize": (31, 31),
            "maxLevel": 4,
            "criteria": (
                cv2.TERM_CRITERIA_EPS
                | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
            "minEigThreshold": 1e-5,
        }
        self.ignore = None      # pixels that are not the sheet (a hand)

        self.reset()

    # --------------------------------------------------------
    # State
    # --------------------------------------------------------

    @property
    def initialized(self):
        return (
            self.previous_gray is not None
            and self.previous_points is not None
            and self._corners is not None
        )

    @property
    def corners(self):
        return (
            None
            if self._corners is None
            else self._corners.copy()
        )

    def reset(self):
        """Clear the current tracking reference."""

        self.previous_gray = None
        self.previous_points = None
        self._corners = None
        self.previous_area = None
        self.frame_shape = None

        self.last_result = {
            "success": False,
            "reason": "not_initialized",
            "corners": None,
            "homography": None,
            "tracked_points": 0,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "median_reprojection_error": None,
        }

    # --------------------------------------------------------
    # Image preprocessing
    # --------------------------------------------------------

    @staticmethod
    def _gray(frame):
        """Convert a supported image to uint8 grayscale."""

        if (
            not isinstance(frame, np.ndarray)
            or frame.size == 0
        ):
            raise ValueError(
                "frame must be a non-empty NumPy image."
            )

        if frame.ndim == 2:
            gray = frame

        elif frame.ndim == 3 and frame.shape[2] == 3:
            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2GRAY,
            )

        elif frame.ndim == 3 and frame.shape[2] == 4:
            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_BGRA2GRAY,
            )

        else:
            raise ValueError(
                "frame must be grayscale, BGR, or BGRA."
            )

        if gray.dtype != np.uint8:
            gray = cv2.normalize(
                gray,
                None,
                0,
                255,
                cv2.NORM_MINMAX,
            ).astype(np.uint8)

        return gray

    # --------------------------------------------------------
    # Geometry validation
    # --------------------------------------------------------

    @staticmethod
    def _validate_corners(corners):
        """Validate four finite convex corners without reordering."""

        points = np.asarray(
            corners,
            dtype=np.float32,
        )

        if points.size != 8:
            raise ValueError(
                "corners must contain exactly four 2D points."
            )

        points = points.reshape(4, 2)

        if not np.isfinite(points).all():
            raise ValueError(
                "corners contain non-finite coordinates."
            )

        contour = np.round(
            points
        ).astype(
            np.int32
        ).reshape(-1, 1, 2)

        if not cv2.isContourConvex(contour):
            raise ValueError(
                "corners must form a convex quadrilateral."
            )

        area = abs(
            float(cv2.contourArea(contour))
        )

        if area < 100:
            raise ValueError(
                "detected grid area is too small."
            )

        return points, area

    def _within_tracking_margin(self, corners, frame_shape):
        """Apply the same boundary allowance at initialization and update."""

        height, width = frame_shape[:2]

        margin_x = width * self.max_corner_margin
        margin_y = height * self.max_corner_margin

        return bool(
            np.all(corners[:, 0] >= -margin_x)
            and np.all(corners[:, 0] <= width - 1 + margin_x)
            and np.all(corners[:, 1] >= -margin_y)
            and np.all(corners[:, 1] <= height - 1 + margin_y)
        )

    # --------------------------------------------------------
    # Feature detection
    # --------------------------------------------------------

    def _features(self, gray, corners):
        """Detect tracking features inside the grid polygon."""

        mask = np.zeros(
            gray.shape[:2],
            dtype=np.uint8,
        )

        polygon = np.round(
            corners
        ).astype(
            np.int32
        ).reshape(-1, 1, 2)

        # The polygon is clipped naturally to the visible image.
        cv2.fillConvexPoly(
            mask,
            polygon,
            255,
        )

        if self.ignore is not None:
            mask[self.ignore] = 0

        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=7,
            useHarrisDetector=False,
        )

        if points is None:
            return np.empty(
                (0, 1, 2),
                dtype=np.float32,
            )

        return points.astype(
            np.float32
        ).reshape(-1, 1, 2)

    # --------------------------------------------------------
    # Initialization
    # --------------------------------------------------------

    def initialize(self, frame, corners):
        """Initialize tracking after the grid has been detected."""

        gray = self._gray(frame)

        points, area = self._validate_corners(
            corners
        )

        # Use the same margin rule as _valid_pose.
        if not self._within_tracking_margin(
            points,
            gray.shape,
        ):
            self.reset()

            return self._failure(
                "initial_corners_outside_tracking_margin"
            )

        features = self._features(
            gray,
            points,
        )

        if len(features) < self.min_points:
            self.reset()

            return self._failure(
                "not_enough_initial_features",
                tracked_points=len(features),
            )

        self.previous_gray = gray.copy()
        self.previous_points = features.copy()

        self._corners = points.copy()

        self.previous_area = area
        self.frame_shape = gray.shape

        self.last_result = {
            "success": True,
            "reason": "initialized",
            "corners": points.copy(),
            "homography": np.eye(
                3,
                dtype=np.float64,
            ),
            "tracked_points": int(len(features)),
            "inliers": int(len(features)),
            "inlier_ratio": 1.0,
            "median_reprojection_error": 0.0,
        }

        return dict(self.last_result)

    # --------------------------------------------------------
    # Failure information
    # --------------------------------------------------------

    def _failure(
        self,
        reason,
        tracked_points=0,
        inliers=0,
        inlier_ratio=0.0,
        median_error=None,
    ):
        """Store diagnostics when tracking fails."""

        self.last_result = {
            "success": False,
            "reason": reason,
            "corners": self.corners,
            "homography": None,
            "tracked_points": int(tracked_points),
            "inliers": int(inliers),
            "inlier_ratio": float(inlier_ratio),
            "median_reprojection_error": median_error,
        }

        return dict(self.last_result)

    # --------------------------------------------------------
    # Pose validation
    # --------------------------------------------------------

    def _valid_pose(self, candidate, frame_shape):
        """Validate the transformed grid geometry and corner orientation."""

        if not np.isfinite(candidate).all():
            return False, "tracked_corners_not_finite", None

        contour = np.round(
            candidate
        ).astype(
            np.int32
        ).reshape(-1, 1, 2)

        if not cv2.isContourConvex(contour):
            return False, "tracked_corners_not_convex", None

        # The corner order must not flip during tracking.
        previous_contour = np.round(
            self._corners
        ).astype(
            np.int32
        ).reshape(-1, 1, 2)

        signed_area = float(
            cv2.contourArea(contour, oriented=True)
        )
        previous_signed_area = float(
            cv2.contourArea(previous_contour, oriented=True)
        )

        if signed_area * previous_signed_area <= 0:
            return False, "tracked_corner_order_flipped", None

        area = abs(
            float(cv2.contourArea(contour))
        )

        if area < 100 or self.previous_area is None:
            return False, "tracked_area_invalid", area

        ratio = area / self.previous_area

        if not (
            self.min_area_ratio
            <= ratio
            <= self.max_area_ratio
        ):
            return False, "tracked_area_changed_too_much", area

        if not self._within_tracking_margin(
            candidate,
            frame_shape,
        ):
            return False, "tracked_grid_outside_tracking_margin", area

        return True, "ok", area

    # --------------------------------------------------------
    # Tracking update
    # --------------------------------------------------------

    def update(self, frame):
        """
        Track the board into the next frame.

        Uses forward/backward Lucas-Kanade verification and a robust
        RANSAC homography. The stored reference is committed only after
        all tracking and geometry checks succeed.
        """

        if not self.initialized:
            return self._failure("not_initialized")

        gray = self._gray(frame)

        if gray.shape != self.frame_shape:
            return self._failure("frame_size_changed")

        # A. Forward Optical Flow
        try:
            current, status, lk_error = cv2.calcOpticalFlowPyrLK(
                self.previous_gray,
                gray,
                self.previous_points,
                None,
                **self.lk_params,
            )
        except cv2.error:
            return self._failure("optical_flow_error")

        if current is None or status is None:
            return self._failure("optical_flow_failed")

        status = status.reshape(-1).astype(bool)

        if lk_error is None:
            lk_error = np.zeros(
                len(status),
                dtype=np.float32,
            )
        else:
            lk_error = lk_error.reshape(-1)

        previous_all = self.previous_points.reshape(-1, 2)
        current_all = current.reshape(-1, 2)

        if not (
            len(previous_all)
            == len(current_all)
            == len(status)
            == len(lk_error)
        ):
            return self._failure(
                "invalid_optical_flow_output"
            )

        previous_good = previous_all[status]
        current_good = current_all[status]
        errors = lk_error[status]

        height, width = gray.shape[:2]

        valid = (
            np.isfinite(previous_good).all(axis=1)
            & np.isfinite(current_good).all(axis=1)
            & np.isfinite(errors)
            & (errors <= self.max_lk_error)
            & (current_good[:, 0] >= 0)
            & (current_good[:, 0] < width)
            & (current_good[:, 1] >= 0)
            & (current_good[:, 1] < height)
        )

        if self.ignore is not None and len(current_good):
            # a point that now sits on the hand must not move the grid
            x = np.clip(current_good[:, 0], 0, width - 1).astype(int)
            y = np.clip(current_good[:, 1], 0, height - 1).astype(int)
            valid &= ~self.ignore[np.nan_to_num(y), np.nan_to_num(x)]

        previous_good = previous_good[valid]
        current_good = current_good[valid]

        if len(previous_good) < self.min_points:
            return self._failure(
                "too_few_tracked_points",
                tracked_points=len(previous_good),
            )

        # B. Backward Optical Flow: reject points that do not return
        # close to their original positions.
        try:
            backward, backward_status, backward_error = (
                cv2.calcOpticalFlowPyrLK(
                    gray,
                    self.previous_gray,
                    current_good.reshape(-1, 1, 2),
                    None,
                    **self.lk_params,
                )
            )
        except cv2.error:
            return self._failure(
                "backward_optical_flow_error",
                tracked_points=len(previous_good),
            )

        if backward is None or backward_status is None:
            return self._failure(
                "backward_optical_flow_failed",
                tracked_points=len(previous_good),
            )

        backward = backward.reshape(-1, 2)
        backward_status = backward_status.reshape(-1).astype(bool)

        if not (
            len(backward)
            == len(backward_status)
            == len(previous_good)
        ):
            return self._failure(
                "invalid_backward_optical_flow_output",
                tracked_points=len(previous_good),
            )

        if backward_error is None:
            backward_errors = np.zeros(
                len(backward_status),
                dtype=np.float32,
            )
        else:
            backward_errors = backward_error.reshape(-1)

        forward_backward_error = np.linalg.norm(
            backward - previous_good,
            axis=1,
        )

        consistent = (
            backward_status
            & np.isfinite(backward).all(axis=1)
            & np.isfinite(backward_errors)
            & (backward_errors <= self.max_lk_error)
            & np.isfinite(forward_backward_error)
            & (
                forward_backward_error
                <= self.forward_backward_threshold
            )
        )

        previous_good = previous_good[consistent]
        current_good = current_good[consistent]

        if len(previous_good) < self.min_points:
            return self._failure(
                "forward_backward_check_failed",
                tracked_points=len(previous_good),
            )

        # C. Robust Homography using RANSAC
        try:
            homography, mask = cv2.findHomography(
                previous_good,
                current_good,
                cv2.RANSAC,
                self.ransac_threshold,
                maxIters=2000,
                confidence=0.995,
            )
        except cv2.error:
            return self._failure(
                "ransac_homography_error",
                tracked_points=len(previous_good),
            )

        if homography is None or mask is None:
            return self._failure(
                "ransac_homography_failed",
                tracked_points=len(previous_good),
            )

        homography = np.asarray(
            homography,
            dtype=np.float64,
        )

        if (
            homography.shape != (3, 3)
            or not np.isfinite(homography).all()
        ):
            return self._failure(
                "invalid_homography",
                tracked_points=len(previous_good),
            )

        if abs(float(np.linalg.det(homography))) < 1e-12:
            return self._failure(
                "singular_homography",
                tracked_points=len(previous_good),
            )

        inliers = mask.reshape(-1).astype(bool)
        inlier_count = int(inliers.sum())
        inlier_ratio = inlier_count / max(1, len(previous_good))

        if (
            inlier_count < self.min_inliers
            or inlier_ratio < self.min_inlier_ratio
        ):
            return self._failure(
                "not_enough_ransac_inliers",
                tracked_points=len(previous_good),
                inliers=inlier_count,
                inlier_ratio=inlier_ratio,
            )

        # D. Reprojection Error
        projected = cv2.perspectiveTransform(
            previous_good[inliers].reshape(1, -1, 2),
            homography,
        ).reshape(-1, 2)

        actual = current_good[inliers]
        reprojection = np.linalg.norm(
            projected - actual,
            axis=1,
        )
        median_error = float(np.median(reprojection))

        if (
            not np.isfinite(median_error)
            or median_error > self.max_reprojection_error
        ):
            return self._failure(
                "reprojection_error_too_high",
                tracked_points=len(previous_good),
                inliers=inlier_count,
                inlier_ratio=inlier_ratio,
                median_error=median_error,
            )

        # E. Update the four grid corners
        new_corners = cv2.perspectiveTransform(
            self._corners.reshape(1, 4, 2),
            homography,
        ).reshape(4, 2)

        valid_pose, reason, new_area = self._valid_pose(
            new_corners,
            gray.shape,
        )

        if not valid_pose:
            return self._failure(
                reason,
                tracked_points=len(previous_good),
                inliers=inlier_count,
                inlier_ratio=inlier_ratio,
                median_error=median_error,
            )

        # F. Refresh tracking features inside the updated grid
        refreshed = self._features(
            gray,
            new_corners,
        )

        if len(refreshed) >= self.min_points:
            next_points = refreshed
        else:
            inlier_points = current_good[inliers]

            if len(inlier_points) < self.min_points:
                return self._failure(
                    "too_few_points_after_refresh",
                    tracked_points=len(previous_good),
                    inliers=inlier_count,
                    inlier_ratio=inlier_ratio,
                    median_error=median_error,
                )

            next_points = inlier_points.reshape(
                -1,
                1,
                2,
            ).astype(np.float32)

        # G. Commit the new reference only after all checks pass.
        # On failure, previous_gray/previous_points/corners remain unchanged.
        self.previous_gray = gray.copy()
        self.previous_points = next_points.copy()
        self._corners = new_corners.astype(np.float32)
        self.previous_area = new_area

        self.last_result = {
            "success": True,
            "reason": "tracked",
            "corners": self._corners.copy(),
            "homography": homography,
            "tracked_points": int(len(previous_good)),
            "inliers": inlier_count,
            "inlier_ratio": float(inlier_ratio),
            "median_reprojection_error": median_error,
        }

        return dict(self.last_result)