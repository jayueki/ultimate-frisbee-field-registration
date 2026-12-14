import cv2
import numpy as np
import pandas as pd
from itertools import combinations, permutations
from .detection import angle_difference


def line_intersection(line1, line2):
    if angle_difference(line1, line2) < 10:
        return None

    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2
    A = np.array([[y1-y2, x2-x1], [y3-y4, x4-x3]], dtype=float)
    B = np.array([x2*y1-x1*y2, x4*y3-x3*y4], dtype=float)

    try:
        point = np.linalg.solve(A, B)
        return point if np.isfinite(point).all() else None
    except np.linalg.LinAlgError:
        return None


def generate_correspondences(candidates):
    correspondences = []
    field_y = [0, 18, 82, 100]

    for s1, s2 in permutations(range(len(candidates)), 2):
        remaining = [i for i in range(len(candidates)) if i not in (s1, s2)]

        for t1, t2 in combinations(remaining, 2):
            lines = []
            for i in (s1, s2, t1, t2):
                row = candidates.iloc[i]
                lines.append([row.x1, row.y1, row.x2, row.y2])

            a, b, c, d = lines
            points = [
                line_intersection(a, c),
                line_intersection(b, c),
                line_intersection(a, d),
                line_intersection(b, d)
            ]

            if any(p is None for p in points):
                continue

            image_points = np.float32(points)
            if not np.isfinite(image_points).all() or cv2.contourArea(image_points[[0, 1, 3, 2]]) < 100:
                continue

            for y1, y2 in permutations(field_y, 2):
                field_points = np.float32([[0, y1], [37, y1], [0, y2], [37, y2]])
                correspondences.append({
                    "line_ids": tuple(int(candidates.iloc[i].candidate_id) for i in (s1, s2, t1, t2)),
                    "image_points": image_points,
                    "field_points": field_points
                })

    return correspondences


def estimate_homographies(correspondences):
    hypotheses = []

    for i, corr in enumerate(correspondences):
        H = cv2.getPerspectiveTransform(corr["image_points"], corr["field_points"])

        if not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
            continue

        # Retain the original numerical safeguard
        if np.linalg.cond(H) > 1e12:
            continue

        hypotheses.append({
            "hypothesis_id": i,
            "line_ids": corr["line_ids"],
            "image_points": corr["image_points"],
            "field_points": corr["field_points"],
            "H": H
        })

    return hypotheses


def image_line(candidate_id, lines):
    row = lines.loc[candidate_id]
    return np.cross(
        np.array([row.x1, row.y1, 1.0]),
        np.array([row.x2, row.y2, 1.0])
    )


def quad_focal_length(quad, lines, cx, cy):
    sidelines, transverse = quad
    v1 = np.cross(image_line(sidelines[0], lines), image_line(sidelines[1], lines))
    v2 = np.cross(image_line(transverse[0], lines), image_line(transverse[1], lines))

    numerator = (v1[0]-cx*v1[2])*(v2[0]-cx*v2[2]) + (v1[1]-cy*v1[2])*(v2[1]-cy*v2[2])
    denominator = v1[2]*v2[2]

    # Scale-independent near-infinity check
    scale = np.linalg.norm(v1)*np.linalg.norm(v2)
    if scale == 0 or abs(denominator)/scale < 1e-12:
        return np.nan

    f_squared = -numerator/denominator
    return np.sqrt(f_squared) if f_squared > 0 else np.nan


def horizon_roll(quad, lines):
    sidelines, transverse = quad
    v1 = np.cross(image_line(sidelines[0], lines), image_line(sidelines[1], lines))
    v2 = np.cross(image_line(transverse[0], lines), image_line(transverse[1], lines))
    horizon = np.cross(v1, v2)
    a, b = horizon[:2]

    if np.hypot(a, b) == 0:
        return np.nan

    angle = np.degrees(np.arctan2(-a, b)) % 180
    return min(angle, 180-angle)


def ground_side_normalise(H, points):
    w = H[2, :2] @ points.T + H[2, 2]

    if np.all(w > 0):
        return H
    if np.all(w < 0):
        return -H
    return None


def camera_consistency(H, cx, cy, f_grid):
    Hf = np.linalg.inv(H)
    u = Hf[0]-cx*Hf[2]
    v = Hf[1]-cy*Hf[2]
    w = Hf[2]

    a = np.column_stack((u[0]/f_grid, v[0]/f_grid, np.full(len(f_grid), w[0])))
    b = np.column_stack((u[1]/f_grid, v[1]/f_grid, np.full(len(f_grid), w[1])))

    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        residual = (np.sum(a*b, axis=1)/(na*nb))**2 + ((na-nb)/(na+nb))**2

    residual[~np.isfinite(residual)] = np.inf
    k = int(np.argmin(residual))
    return float(residual[k]), float(f_grid[k]), 0 < k < len(f_grid)-1


def camera_center(H, f, cx, cy):
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=float)
    M = np.linalg.inv(K) @ np.linalg.inv(H)
    M /= np.linalg.norm(M[:, 0])

    R_approx = np.column_stack((M[:, 0], M[:, 1], np.cross(M[:, 0], M[:, 1])))
    U, _, Vt = np.linalg.svd(R_approx)
    R = U @ Vt
    return -R.T @ M[:, 2]


def group_quads(hypotheses):
    quads = {}

    for hyp in hypotheses:
        s1, s2, t1, t2 = hyp["line_ids"]
        key = (tuple(sorted((s1, s2))), tuple(sorted((t1, t2))))
        quads.setdefault(key, []).append(hyp)

    return quads


def overlay_signature(H):
    corners = np.array([[0, 0, 1], [37, 0, 1], [0, 100, 1], [37, 100, 1]], dtype=float)
    q = (np.linalg.inv(H) @ corners.T).T

    if np.any(np.abs(q[:, 2]) < 1e-12):
        return None

    q = q[:, :2] / q[:, 2:3]
    if not np.isfinite(q).all():
        return None

    return q[np.lexsort((q[:, 1], q[:, 0]))]


def group_overlays(accepted, tolerance=1.0):
    groups = []

    for _, row in accepted.iterrows():
        signature = overlay_signature(row["H"])
        if signature is None:
            continue

        matched = False
        for group in groups:
            if np.allclose(signature, group["signature"], rtol=0, atol=tolerance):
                group["hypotheses"].append(row.to_dict())
                matched = True
                break

        if not matched:
            groups.append({"signature": signature, "hypotheses": [row.to_dict()]})

    return groups


def validate_homographies(hypotheses, candidates, reference,
                          min_focal=300, max_focal=20000,
                          tolerance=0.002, max_roll=3.0):

    h, w = reference.shape[:2]
    cx, cy = w/2, h/2
    f_grid = np.geomspace(min_focal, max_focal, 400)
    lines = candidates.set_index("candidate_id")
    quads = group_quads(hypotheses)
    results = []
    rejections = []

    for quad, members in quads.items():
        quad_f = quad_focal_length(quad, lines, cx, cy)

        if not np.isfinite(quad_f) or not min_focal <= quad_f <= max_focal:
            rejections.append({"quad": quad, "reason": "focal_range", "count": len(members)})
            continue

        roll = horizon_roll(quad, lines)
        if not np.isfinite(roll) or roll > max_roll:
            rejections.append({"quad": quad, "reason": "horizon_roll", "count": len(members)})
            continue

        for hyp in members:
            points = []
            for candidate_id in hyp["line_ids"]:
                row = lines.loc[candidate_id]
                points.extend([[row.x1, row.y1], [row.x2, row.y2]])
            points = np.float64(points)

            Hn = ground_side_normalise(hyp["H"], points)

            if Hn is None:
                rejections.append({"quad": quad, "reason": "evidence_sign", "count": 1})
                continue

            if np.linalg.det(Hn) >= 0:
                rejections.append({"quad": quad, "reason": "orientation", "count": 1})
                continue

            residual, focal, interior = camera_consistency(Hn, cx, cy, f_grid)
            if not interior or residual > tolerance:
                rejections.append({"quad": quad, "reason": "camera_consistency", "count": 1})
                continue

            C = camera_center(Hn, focal, cx, cy)
            accepted = (
                np.isfinite(C).all()
                and (C[0] < 0 or C[0] > 37)
                and 0 <= C[1] <= 100
                and C[2] > 0
            )

            if not accepted:
                rejections.append({"quad": quad, "reason": "camera_position", "count": 1})
                continue

            results.append({
                "hypothesis_id": hyp["hypothesis_id"],
                "quad": quad,
                "line_ids": hyp["line_ids"],
                "camera_residual": residual,
                "focal_length": focal,
                "roll_deg": roll,
                "camera_x": C[0],
                "camera_y": C[1],
                "camera_height": C[2],
                "H": Hn
            })

    columns = ["hypothesis_id", "quad", "line_ids", "camera_residual",
               "focal_length", "roll_deg", "camera_x", "camera_y", "camera_height", "H"]

    return pd.DataFrame(results, columns=columns), pd.DataFrame(
        rejections, columns=["quad", "reason", "count"]
    )
