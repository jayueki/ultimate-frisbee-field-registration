import cv2
import numpy as np
import pandas as pd
from .detection import angle_difference, perpendicular_distance


def load_frame_window(video_path, target_frame, radius=5):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, target_frame - radius)
    end = min(total_frames - 1, target_frame + radius)
    frames = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for i in range(start, end + 1):
        ret, image = cap.read()
        if not ret:
            break
        frames.append({"frame_number": i, "image": image})

    cap.release()
    return frames


def sift_mask(image):
    h, w = image.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    mask[int(h*0.861):int(h*0.975), int(w*0.136):int(w*0.865)] = 0
    return mask


def estimate_frame_homography(source, reference):
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(source, sift_mask(source))
    kp2, des2 = sift.detectAndCompute(reference, sift_mask(reference))

    if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
        return None

    matches = cv2.BFMatcher().knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.75*n.distance]
    if len(good) < 4:
        return None

    p1 = np.float32([kp1[m.queryIdx].pt for m in good])
    p2 = np.float32([kp2[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 5.0)

    if H is None or mask is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        return None

    return H, len(good), int(mask.sum())


def project_candidates(frames, candidates_list, frame_homographies):
    rows = []

    for frame, candidates in zip(frames, candidates_list):
        frame_number = frame["frame_number"]
        H = frame_homographies.get(frame_number)
        if H is None or candidates.empty:
            continue

        for _, line in candidates.iterrows():
            points = np.float32([[[line.x1, line.y1], [line.x2, line.y2]]])
            projected = cv2.perspectiveTransform(points, H)[0]
            if not np.isfinite(projected).all():
                continue

            rows.append({
                "source_frame": frame_number,
                "source_candidate_id": int(line.candidate_id),
                "x1": projected[0, 0], "y1": projected[0, 1],
                "x2": projected[1, 0], "y2": projected[1, 1],
                "total_hough_length": line.total_hough_length
            })

    return pd.DataFrame(rows, columns=[
        "source_frame", "source_candidate_id", "x1", "y1", "x2", "y2", "total_hough_length"
    ])


def temporal_same_line(line1, line2, max_angle=1.5, max_d=16):
    a = np.array([line1.x1, line1.y1, line1.x2, line1.y2])
    b = np.array([line2.x1, line2.y1, line2.x2, line2.y2])

    if angle_difference(a, b) > max_angle:
        return False

    distance = (perpendicular_distance(a, b) + perpendicular_distance(b, a)) / 2
    return distance <= max_d


def consolidate_temporal_candidates(projected_candidates):
    columns = ["candidate_id", "x1", "y1", "x2", "y2", "total_hough_length",
               "temporal_support", "source_frames", "member_indices"]

    if projected_candidates.empty:
        return pd.DataFrame(columns=columns)

    df = projected_candidates.reset_index(drop=True)
    neighbours = [[] for _ in range(len(df))]

    for i in range(len(df)):
        for j in range(i+1, len(df)):
            if temporal_same_line(df.iloc[i], df.iloc[j]):
                neighbours[i].append(j)
                neighbours[j].append(i)

    groups, visited = [], set()
    for i in range(len(df)):
        if i in visited:
            continue
        group, stack = [], [i]
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            group.append(current)
            stack.extend(neighbours[current])
        groups.append(group)

    candidates = []
    for candidate_id, group in enumerate(groups):
        group_df = df.iloc[group]
        points = group_df[["x1", "y1", "x2", "y2"]].to_numpy().reshape(-1, 2)
        weights = np.repeat(group_df["total_hough_length"].to_numpy(), 2)

        if weights.sum() <= 0:
            continue

        center = np.average(points, axis=0, weights=weights)
        _, _, vt = np.linalg.svd((points-center)*np.sqrt(weights[:, None]), full_matrices=False)
        direction = vt[0]
        projections = (points-center) @ direction
        start = center + projections.min()*direction
        end = center + projections.max()*direction
        source_frames = sorted(group_df["source_frame"].unique().tolist())

        candidates.append({
            "candidate_id": candidate_id,
            "x1": start[0], "y1": start[1],
            "x2": end[0], "y2": end[1],
            "total_hough_length": group_df["total_hough_length"].sum(),
            "temporal_support": len(source_frames),
            "source_frames": source_frames,
            "member_indices": group
        })

    return pd.DataFrame(candidates, columns=columns).sort_values(
        "temporal_support", ascending=False
    ).reset_index(drop=True)
