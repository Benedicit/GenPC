import os

import numpy as np

from utils.dataUtils import load_xyz

UP_DOWN_FLIP = np.diag([1.0, -1.0, -1.0])


def rotation_about_x(degrees):
    angle = np.radians(degrees)
    return np.array([
        [1, 0, 0],
        [0, np.cos(angle), -np.sin(angle)],
        [0, np.sin(angle), np.cos(angle)],
    ])


def estimate_pitch_degrees(points, min_degrees=-50.0, max_degrees=5.0, floor_thickness=0.01):
    candidate_degrees = np.arange(min_degrees, max_degrees + 0.01, 0.5)
    support_counts = []
    for degrees in candidate_degrees:
        heights = (points @ rotation_about_x(degrees).T)[:, 1]
        floor_height = np.quantile(heights, 0.005)
        support_counts.append((heights < floor_height + floor_thickness).sum())
    return candidate_degrees[int(np.argmax(support_counts))]


def estimate_canonical_rotation(floor_points):
    pitch_degrees = estimate_pitch_degrees(floor_points @ UP_DOWN_FLIP.T)
    return rotation_about_x(pitch_degrees) @ UP_DOWN_FLIP, pitch_degrees


def canonical_rotation(cfg, flag):
    if not cfg.level_redwood:
        return np.eye(3)

    rotation_path = f"{cfg.output_path}/{flag}/canonical_rotation.npy"
    if not os.path.exists(rotation_path):
        partial_points, _ = load_xyz(f"{cfg.data_path}/{flag}.ply")
        complete_points, _ = load_xyz(f"{cfg.data_path}/GT/{flag}.ply")
        floor_points = np.concatenate([partial_points[::5], complete_points[::3]])
        rotation, pitch_degrees = estimate_canonical_rotation(floor_points)
        print(f"{flag}: estimated pitch {pitch_degrees} degrees")
        np.save(rotation_path, rotation)
    return np.load(rotation_path)
