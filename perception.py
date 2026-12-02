"""Yaw-stabilized G1 ray fan for local traversability in MuJoCo.

Angles are negative to the right and positive to the left. Rows are sectors;
columns 0–1 measure horizontal clearance and 2–4 measure the apparent vertical
distance to the surface. An intact horizontal ray with no return is free to its
range limit. An intact downward ray with no return sees unsupported space.
An unavailable measurement (including a disconnected sensor) is NaN.
"""

from pathlib import Path

import numpy as np


SECTOR_ANGLES = np.deg2rad(np.arange(-90.0, 91.0, 10.0))
PROBE_DISTANCES = np.array([0.45, 0.95, 1.55])
HORIZONTAL_HEIGHTS = (0.30, 0.70)
MAX_RANGE = 4.0
NOMINAL_CHEST = 1.0
OBSTACLE_DISTANCE = 1.45
TERRAIN_MASK = np.array([0, 0, 0, 0, 0, 1], dtype=np.uint8)
MODEL_VERSION = 1


def _scan_mujoco(model, data, origin, yaw, ground_z, geomgroup):
    import mujoco

    origin = np.asarray(origin, dtype=np.float64)
    ground_z = origin[2] - NOMINAL_CHEST if ground_z is None else float(ground_z)
    height = origin[2] - ground_z
    values = np.full((len(SECTOR_ANGLES), 5), np.nan, dtype=np.float32)
    geom_ids = np.full(values.shape, -1, dtype=np.int32)
    if not np.all(np.isfinite([*origin, yaw, height])) or not 0.4 < height < 1.6:
        return values, geom_ids
    mask = TERRAIN_MASK if geomgroup is None else np.asarray(geomgroup, dtype=np.uint8)
    if mask.shape != (6,):
        raise ValueError('geomgroup must contain the six MuJoCo geom-group flags')
    angles = yaw + SECTOR_ANGLES
    horizontal = np.column_stack((np.cos(angles), np.sin(angles), np.zeros(len(angles))))
    eye = origin.copy()
    hit = np.empty(1, dtype=np.int32)
    for channel in range(5):
        if channel < 2:
            eye[2] = ground_z + HORIZONTAL_HEIGHTS[channel]
            directions = horizontal
        else:
            eye[2] = origin[2]
            distance = PROBE_DISTANCES[channel - 2]
            directions = horizontal * (distance / np.hypot(distance, height))
            directions[:, 2] = -height / np.hypot(distance, height)
        for row, direction in enumerate(directions):
            length = mujoco.mj_ray(model, data, eye, direction, mask, 1, -1, hit)
            if length < 0 or length > MAX_RANGE:
                values[row, channel] = MAX_RANGE
                continue
            geom_ids[row, channel] = hit[0]
            if channel < 2:
                values[row, channel] = length
            else:
                # Correct for chest height; a hit on estimated ground reads 1 m.
                values[row, channel] = NOMINAL_CHEST - height - length * direction[2]
    return values, geom_ids


def scan_mujoco(model, data, origin, yaw, *, ground_z=None, geomgroup=None):
    """Read a (19, 5) float32 fan. ground_z is a local estimate, not a terrain map."""
    return _scan_mujoco(model, data, origin, yaw, ground_z, geomgroup)[0]


def make_network():
    """Construct the per-sector network. Torch is optional for ONNX deployment."""
    import torch
    from torch import nn

    class SectorNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(nn.Linear(9, 48), nn.SiLU(), nn.Linear(48, 32),
                                        nn.SiLU(), nn.Linear(32, 2))

        def logits(self, rays):
            horizontal = rays[..., :2] - OBSTACLE_DISTANCE
            depth = (rays[..., 2:] - NOMINAL_CHEST).clamp(-1.0, 1.2) * 5.0
            difference = depth[..., 1:] - depth[..., :-1]
            features = torch.cat((horizontal, horizontal.amin(-1, keepdim=True), depth,
                                  difference, depth.amax(-1, keepdim=True)), dim=-1)
            return self.layers(features)

        def forward(self, rays):
            return self.logits(rays).sigmoid()

    return SectorNet()


class Perception:
    """Load the trained portable ONNX or PyTorch model; inference accepts one scan."""

    def __init__(self, path):
        path = Path(path)
        if path.suffix.lower() == '.onnx':
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(path), sess_options=options,
                                                providers=['CPUExecutionProvider'])
            self.model = None
        else:
            import torch
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            if checkpoint['version'] != MODEL_VERSION:
                raise ValueError('Unsupported perception checkpoint version')
            self.model = make_network().eval()
            self.model.load_state_dict(checkpoint['state_dict'])
            self.session = None

    def predict(self, scan):
        scan = np.asarray(scan, dtype=np.float32)
        if scan.shape != (len(SECTOR_ANGLES), 5):
            raise ValueError(f'Expected a (19, 5) ray scan, received {scan.shape}')
        valid = np.isfinite(scan).all(axis=1)
        finite_scan = np.ascontiguousarray(np.where(valid[:, None], scan, 0.0)[None, ...])
        if self.session is not None:
            risks = self.session.run(None, {'rays': finite_scan})[0][0]
        else:
            import torch
            with torch.inference_mode():
                risks = self.model(torch.from_numpy(finite_scan))[0].numpy()
        forward = np.abs(SECTOR_ANGLES) <= np.deg2rad(20)
        return {
            'obstacle': np.where(valid, risks[:, 0], 1.0),
            'edge': np.where(valid, risks[:, 1], 1.0),
            'clearance': np.where(valid, finite_scan[0, :, :2].min(axis=1), 0.0),
            'valid': valid,
            'stop': bool(valid[forward].sum() < 3),
        }
