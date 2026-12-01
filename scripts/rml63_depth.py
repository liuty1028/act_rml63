"""Wrist depth registration and model input preparation."""

import math

import numpy as np

ALIGNMENT_VERSION = "observation-ready-v1"
FIXED_TOLERANCE_NS = 20_000_000
DEPTH_TOLERANCE_NS = 1_000_000
AVAILABILITY_NS = 75_000_000
HEIGHT = 480
WIDTH = 640
DEPTH_KEY = "observation.images.wrist_depth"
DEPTH_MIN_M = 0.15
DEPTH_MAX_M = 1.50


def camera_intrinsics(stream):
    """Read the calibrated pinhole intrinsics of a recorded 640x480 stream."""
    camera = stream["intrinsics"]
    if (camera["height"], camera["width"]) != (HEIGHT, WIDTH):
        raise ValueError("Camera calibration must match the 640x480 image grid")
    if not np.all(np.asarray(camera["coeffs"]) == 0):
        raise ValueError("Registration requires zero distortion coefficients")
    values = np.array([camera[key] for key in ("fx", "fy", "ppx", "ppy")])
    if not np.isfinite(values).all() or min(values[:2]) <= 0:
        raise ValueError("Invalid camera intrinsics")
    return values


class WristDepthRegistration:
    """Project recorded Z16 into the color grid, retaining the nearest surface."""

    def __init__(self, camera):
        self.scale = float(camera["depth_scale_m"])
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid wrist depth scale")
        streams = camera["streams"]
        self.color_intrinsics = camera_intrinsics(streams["rgb"])
        fx, fy, cx, cy = camera_intrinsics(streams["depth"])
        extrinsics = camera["depth_to_rgb_extrinsics"]
        # The RealSense SDK serializes its 3x3 rotation in column-major order.
        rotation = np.asarray(extrinsics["rotation"], dtype=np.float64).reshape(3, 3, order="F")
        self.translation = np.asarray(extrinsics["translation_m"], dtype=np.float64)
        if (self.translation.shape != (3,) or not np.isfinite(self.translation).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)):
            raise ValueError("Invalid wrist depth-to-RGB extrinsics")
        y, x = np.indices((HEIGHT, WIDTH))
        self.rays = (
            rotation[:, 0, None, None] * ((x - cx) / fx)
            + rotation[:, 1, None, None] * ((y - cy) / fy)
            + rotation[:, 2, None, None]
        )

    def register_mm(self, raw):
        if raw.shape != (HEIGHT, WIDTH) or raw.dtype != np.uint16:
            raise ValueError("Expected a 640x480 uint16 Z16 depth image")
        measured = raw > 0
        points = self.rays[:, measured] * (raw[measured] * self.scale) + self.translation[:, None]
        forward = points[2] > 0
        x, y, z = points[:, forward]
        fx, fy, cx, cy = self.color_intrinsics
        u = np.rint(fx * x / z + cx)
        v = np.rint(fy * y / z + cy)
        inside = (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
        pixels = v[inside].astype(np.intp) * WIDTH + u[inside].astype(np.intp)
        z_buffer = np.full(HEIGHT * WIDTH, np.inf)
        np.minimum.at(z_buffer, pixels, z[inside])
        millimetres = np.rint(z_buffer * 1000)
        encodable = millimetres <= np.iinfo(np.uint16).max
        output = np.zeros(HEIGHT * WIDTH, dtype=np.uint16)
        output[encodable] = np.maximum(1, millimetres[encodable]).astype(np.uint16)
        return output.reshape(HEIGHT, WIDTH, 1)


def depth_model_input(depth, *, unit="m", minimum_m=DEPTH_MIN_M, maximum_m=DEPTH_MAX_M):
    """Convert [1,H,W] or [B,1,H,W] physical depth to distance and mask channels."""
    import torch

    if depth.ndim not in (3, 4) or depth.shape[-3] != 1:
        raise ValueError("Expected a single-channel depth tensor")
    if unit not in ("m", "mm"):
        raise ValueError("Depth unit must be m or mm")
    if not (math.isfinite(minimum_m) and math.isfinite(maximum_m) and 0 < minimum_m < maximum_m):
        raise ValueError("Depth range must be finite, positive and increasing")
    depth = depth.to(dtype=torch.float32)
    if unit == "mm":
        depth = depth / 1000
    valid = torch.isfinite(depth) & (depth >= minimum_m) & (depth <= maximum_m)
    normalized = torch.where(valid, (depth - minimum_m) / (maximum_m - minimum_m), 0)
    return torch.cat((normalized, valid.to(depth.dtype)), dim=-3)
