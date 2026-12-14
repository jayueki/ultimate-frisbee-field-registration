import cv2
import numpy as np
import pandas as pd


def get_edges(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 30, 100)

    h, w = edges.shape
    edges[int(h*0.861):int(h*0.975), int(w*0.136):int(w*0.865)] = 0
    return edges


def detect_lines(edges):
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=50)
    if lines is None:
        return np.empty((0, 4), dtype=np.int32)
    return lines.reshape(-1, 4)


def angle_difference(line1, line2):
    a1 = np.degrees(np.arctan2(line1[3]-line1[1], line1[2]-line1[0]))
    a2 = np.degrees(np.arctan2(line2[3]-line2[1], line2[2]-line2[0]))
    diff = abs(a1-a2) % 180
    return min(diff, 180-diff)


def perpendicular_distance(reference, other):
    p1, p2 = np.array(reference[:2], float), np.array(reference[2:], float)
    q1, q2 = np.array(other[:2], float), np.array(other[2:], float)
    direction = p2-p1
    length = np.linalg.norm(direction)
    if length < 1e-10:
        return np.inf
    perp = np.array([-direction[1], direction[0]]) / length
    return (abs(np.dot(q1-p1, perp)) + abs(np.dot(q2-p1, perp))) / 2


def along_line_gap(line1, line2):
    p1, p2 = np.array(line1[:2], float), np.array(line1[2:], float)
    q1, q2 = np.array(line2[:2], float), np.array(line2[2:], float)
    direction = p2-p1
    length = np.linalg.norm(direction)
    if length < 1e-10:
        return np.inf

    unit = direction / length
    a1, a2 = sorted([np.dot(p1, unit), np.dot(p2, unit)])
    b1, b2 = sorted([np.dot(q1, unit), np.dot(q2, unit)])
    return max(0, b1-a2, a1-b2)


def same_candidate(line1, line2, max_angle=1.5, max_d=16, max_gap=180):
    if angle_difference(line1, line2) > max_angle:
        return False

    distance = (perpendicular_distance(line1, line2) + perpendicular_distance(line2, line1)) / 2
    if distance > max_d:
        return False

    gap = min(along_line_gap(line1, line2), along_line_gap(line2, line1))
    return gap <= max_gap


def consolidate_hough_lines(lines):
    columns = ["candidate_id", "x1", "y1", "x2", "y2", "hough_support", "total_hough_length"]
    if len(lines) == 0:
        return pd.DataFrame(columns=columns)

    neighbours = [[] for _ in range(len(lines))]
    for i in range(len(lines)):
        for j in range(i+1, len(lines)):
            if same_candidate(lines[i], lines[j]):
                neighbours[i].append(j)
                neighbours[j].append(i)

    groups, visited = [], set()
    for i in range(len(lines)):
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
        group_lines = lines[group]
        points = group_lines.reshape(-1, 2).astype(float)
        center = points.mean(axis=0)
        _, _, vt = np.linalg.svd(points-center)
        direction = vt[0]
        projections = (points-center) @ direction
        start = center + projections.min()*direction
        end = center + projections.max()*direction
        lengths = np.linalg.norm(group_lines[:, 2:].astype(float)-group_lines[:, :2].astype(float), axis=1)

        candidates.append({
            "candidate_id": candidate_id,
            "x1": start[0], "y1": start[1],
            "x2": end[0], "y2": end[1],
            "hough_support": len(group),
            "total_hough_length": lengths.sum()
        })

    return pd.DataFrame(candidates, columns=columns)
