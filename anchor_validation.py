"""Compare independently accepted Ultimate field-registration anchors.

Reads video_registration.py outputs; does not rerun anchor discovery or modify them.
Agreement is a diagnostic, not proof of correct registration.
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from field_registration.temporal import estimate_frame_homography

# A 180-degree field rotation produces the same unlabeled Ultimate field.
FIELD_ROTATION = np.array([[-1., 0., 37.], [0., -1., 100.], [0., 0., 1.]])


def read_frame(cap, frame_number):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
    ok, image = cap.read()
    return image if ok else None


def image_sample_points(width, height, columns=9, rows=7, margin=0.1):
    xs = np.linspace(width * margin, width * (1 - margin), columns)
    ys = np.linspace(height * margin, height * (1 - margin), rows)
    xx, yy = np.meshgrid(xs, ys)
    return np.column_stack([xx.ravel(), yy.ravel()])


def project_points(H, points):
    p = np.column_stack([points, np.ones(len(points))])
    q = (H @ p.T).T
    valid = np.isfinite(q).all(axis=1) & (np.abs(q[:, 2]) > 1e-9)
    out = np.full((len(points), 2), np.nan)
    out[valid] = q[valid, :2] / q[valid, 2, None]
    return out, valid


def compare_mappings(H_direct, H_propagated, width, height,
                     grid_columns=9, grid_rows=7):
    """Compare image-to-field mappings on a grid in the same target image.

    Returns field-coordinate disagreement in metres, minimizing over the
    field's 180-degree coordinate ambiguity. No camera-model depth sign
    assumption is made here: only finite mapped points are used.
    """
    points = image_sample_points(width, height, grid_columns, grid_rows)
    direct, valid_direct = project_points(H_direct, points)
    propagated, valid_propagated = project_points(H_propagated, points)
    valid = valid_direct & valid_propagated
    # Avoid unstable points close to the projective horizon, where the
    # field-coordinate extrapolation can be arbitrarily large.
    valid &= np.isfinite(direct).all(axis=1) & np.isfinite(propagated).all(axis=1)
    if valid.sum() < 6:
        return {"median_error_m": np.nan, "p90_error_m": np.nan,
                "points_compared": int(valid.sum()), "orientation": None}

    errors_by_orientation = []
    for label, transform in (("same", np.eye(3)), ("rotated_180", FIELD_ROTATION)):
        alternative, valid_alt = project_points(transform, propagated[valid])
        usable = valid_alt & np.isfinite(alternative).all(axis=1)
        if usable.sum() < 6:
            continue
        error = np.linalg.norm(direct[valid][usable] - alternative[usable], axis=1)
        errors_by_orientation.append((float(np.median(error)), float(np.percentile(error, 90)),
                                      int(usable.sum()), label))

    if not errors_by_orientation:
        return {"median_error_m": np.nan, "p90_error_m": np.nan,
                "points_compared": 0, "orientation": None}
    median, p90, count, orientation = min(errors_by_orientation, key=lambda x: x[0])
    return {"median_error_m": median, "p90_error_m": p90,
            "points_compared": count, "orientation": orientation}


def load_anchors(output_dir):
    output = Path(output_dir)
    frames = pd.read_csv(output / "frames.csv")
    anchors = frames.loc[frames["method"].eq("anchor"), "frame_number"].astype(int).tolist()
    return sorted(set(anchors))


def compare_anchor_homographies(video_path, anchor_a, anchor_b,
                                output_dir="registration_output",
                                min_inliers=25, min_ratio=0.35):
    """Compare anchor B's independent registration to A propagated into B.

    A low error means the registrations are mutually consistent under the
    SIFT-estimated image transform, NOT necessarily correct on the field plane.
    """
    result = {"anchor_a": int(anchor_a), "anchor_b": int(anchor_b),
              "status": "uncomparable", "sift_matches": 0, "sift_inliers": 0,
              "inlier_ratio": 0.0, "median_error_m": np.nan,
              "p90_error_m": np.nan, "points_compared": 0, "orientation": None}
    if anchor_a == anchor_b:
        result["status"] = "same_anchor"
        return result

    output = Path(output_dir)
    with np.load(output / "homographies.npz", allow_pickle=False) as matrices:
        key_a, key_b = f"frame_{anchor_a}", f"frame_{anchor_b}"
        if key_a not in matrices.files or key_b not in matrices.files:
            result["status"] = "missing_homography"
            return result
        H_a, H_b = matrices[key_a].copy(), matrices[key_b].copy()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    image_a = read_frame(cap, anchor_a)
    image_b = read_frame(cap, anchor_b)
    cap.release()
    if image_a is None or image_b is None:
        result["status"] = "read_failed"
        return result

    # T maps pixels in B to pixels in A.
    estimate = estimate_frame_homography(image_b, image_a)
    if estimate is None:
        result["status"] = "sift_failed"
        return result
    T, matches, inliers = estimate
    ratio = inliers / matches if matches else 0.0
    result.update(sift_matches=int(matches), sift_inliers=int(inliers),
                  inlier_ratio=float(ratio))
    if inliers < min_inliers or ratio < min_ratio:
        result["status"] = "low_sift_quality"
        return result
    H_from_a = H_a @ T
    if not np.isfinite(H_from_a).all() or np.linalg.matrix_rank(H_from_a) < 3:
        result["status"] = "invalid_composition"
        return result

    h, w = image_b.shape[:2]
    metrics = compare_mappings(H_b, H_from_a, w, h)
    result.update(metrics)
    result["status"] = "comparable" if np.isfinite(result["median_error_m"]) else "insufficient_points"
    return result


def compare_all_anchors(video_path, output_dir="registration_output",
                        max_gap=None, min_inliers=25, min_ratio=0.35):
    anchors = load_anchors(output_dir)
    rows = []
    for i, a in enumerate(anchors):
        for b in anchors[i + 1:]:
            if max_gap is not None and b - a > max_gap:
                continue
            row = compare_anchor_homographies(video_path, a, b, output_dir,
                                               min_inliers, min_ratio)
            rows.append(row)
            print(f"{a} -> {b}: {row['status']}, "
                  f"inliers={row['sift_inliers']}/{row['sift_matches']}, "
                  f"median={row['median_error_m']:.3f} m", flush=True)
    columns = ["anchor_a", "anchor_b", "status", "sift_matches", "sift_inliers",
               "inlier_ratio", "median_error_m", "p90_error_m", "points_compared", "orientation"]
    table = pd.DataFrame(rows, columns=columns)
    destination = Path(output_dir) / "anchor_consistency.csv"
    table.to_csv(destination, index=False)
    print(f"Saved {destination}")
    return table



# Consensus groups: every pair of anchors must agree.
"""Analyze pairwise agreement among independently registered field anchors.

This is a diagnostic, not a ground-truth correctness classifier.
"""
from itertools import combinations



def load_comparisons(csv_path):
    df = pd.read_csv(csv_path)
    required = {"anchor_a", "anchor_b", "status", "median_error_m"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    return df


def agreement_edges(df, threshold, min_inliers=25, min_ratio=0.35):
    """Return nodes and undirected edges that meet all comparison requirements."""
    nodes = set(df["anchor_a"].dropna().astype(int)) | set(df["anchor_b"].dropna().astype(int))
    edges = set()
    for row in df.itertuples(index=False):
        a, b = int(row.anchor_a), int(row.anchor_b)
        if a == b or row.status != "comparable":
            continue
        error = float(row.median_error_m)
        if not np.isfinite(error) or error > threshold:
            continue
        inliers = getattr(row, "sift_inliers", np.nan)
        ratio = getattr(row, "inlier_ratio", np.nan)
        if not np.isfinite(inliers) or not np.isfinite(ratio):
            continue
        if inliers < min_inliers or ratio < min_ratio:
            continue
        edges.add(tuple(sorted((a, b))))
    return sorted(nodes), edges


def maximal_agreement_groups(nodes, edges):
    """Enumerate maximal cliques: every pair in a group must agree.

    Intended for a modest number of anchors; exhaustive clique enumeration can
    become expensive for large graphs.
    """
    adjacency = {n: set() for n in nodes}
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    maximal = []
    for size in range(1, len(nodes) + 1):
        for group in combinations(nodes, size):
            if all(b in adjacency[a] for a, b in combinations(group, 2)):
                maximal.append(group)
    maximal = [g for g in maximal if not any(set(g) < set(other) for other in maximal)]
    return sorted(maximal, key=lambda g: (-len(g), g))


def analyze_consensus(df, threshold, min_inliers=25, min_ratio=0.35):
    nodes, edges = agreement_edges(df, threshold, min_inliers, min_ratio)
    groups = maximal_agreement_groups(nodes, edges)
    largest_size = len(groups[0]) if groups else 0
    largest_groups = [g for g in groups if len(g) == largest_size]
    return {"threshold": threshold, "anchors": nodes, "edges": edges,
            "groups": groups, "largest_groups": largest_groups,
            "unique_largest": len(largest_groups) == 1 and largest_size >= 2}


def sensitivity_table(df, thresholds, min_inliers=25, min_ratio=0.35):
    rows = []
    for threshold in thresholds:
        result = analyze_consensus(df, threshold, min_inliers, min_ratio)
        rows.append({
            "threshold_m": threshold,
            "agreement_edges": len(result["edges"]),
            "maximal_groups": str(result["groups"]),
            "largest_groups": str(result["largest_groups"]),
            "unique_largest": result["unique_largest"]
        })
    return pd.DataFrame(rows)

