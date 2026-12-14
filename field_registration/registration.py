import numpy as np
import pandas as pd
from .detection import get_edges, detect_lines, consolidate_hough_lines
from .temporal import load_frame_window, estimate_frame_homography, project_candidates, consolidate_temporal_candidates
from .geometry import generate_correspondences, estimate_homographies, validate_homographies, group_overlays


def register_anchor(video_path, target_frame, radius=5):
    result = {
        "frame_number": target_frame,
        "registered": False,
        "status": "failed",
        "H": None,
        "orientation_homographies": [],
        "orientation_unresolved": False,
        "frame_homographies": {},
        "sift_diagnostics": [],
        "diagnostics": {},
        "accepted": pd.DataFrame(),
        "rejections": pd.DataFrame()
    }

    # Load temporal window
    frames = load_frame_window(video_path, target_frame, radius)
    if not frames or target_frame not in [f["frame_number"] for f in frames]:
        result["status"] = "frame_load_failed"
        return result

    reference = next(f["image"] for f in frames if f["frame_number"] == target_frame)
    result["reference"] = reference

    # Detect and consolidate lines in each frame
    candidates_list = []
    for frame in frames:
        edges = get_edges(frame["image"])
        lines = detect_lines(edges)
        candidates_list.append(consolidate_hough_lines(lines))

    # Estimate frame-to-reference SIFT homographies
    frame_homographies = {}
    sift_diagnostics = []

    for frame in frames:
        frame_number = frame["frame_number"]

        if frame_number == target_frame:
            frame_homographies[frame_number] = np.eye(3)
            continue

        estimate = estimate_frame_homography(frame["image"], reference)

        if estimate is None:
            frame_homographies[frame_number] = None
            sift_diagnostics.append({
                "frame_number": frame_number,
                "matches": 0,
                "inliers": 0,
                "inlier_ratio": 0.0
            })
            continue

        H, matches, inliers = estimate
        frame_homographies[frame_number] = H
        sift_diagnostics.append({
            "frame_number": frame_number,
            "matches": matches,
            "inliers": inliers,
            "inlier_ratio": inliers/matches
        })

    result["frame_homographies"] = frame_homographies
    result["sift_diagnostics"] = sift_diagnostics

    # Project and aggregate candidates across frames
    projected = project_candidates(frames, candidates_list, frame_homographies)
    temporal = consolidate_temporal_candidates(projected)

    # Majority voting across the intended temporal window
    min_support = len(frames)//2 + 1
    reliable = temporal[temporal["temporal_support"] >= min_support].reset_index(drop=True)

    result["diagnostics"] = {
        "window_frames": len(frames),
        "aligned_frames": sum(H is not None for H in frame_homographies.values()),
        "projected_candidates": len(projected),
        "temporal_candidates": len(temporal),
        "reliable_candidates": len(reliable),
        "min_support": min_support
    }

    # At least four candidate lines are required
    if len(reliable) < 4:
        result["status"] = "insufficient_lines"
        return result

    # Generate image-to-field correspondences
    correspondences = generate_correspondences(reliable)
    hypotheses = estimate_homographies(correspondences)

    result["diagnostics"]["correspondences"] = len(correspondences)
    result["diagnostics"]["valid_homographies"] = len(hypotheses)

    if not hypotheses:
        result["status"] = "no_homographies"
        return result

    # Apply restricted camera validation
    accepted, rejections = validate_homographies(hypotheses, reliable, reference)
    result["accepted"] = accepted
    result["rejections"] = rejections

    # Identify distinct projected field overlays
    overlays = group_overlays(accepted)
    result["diagnostics"]["accepted_hypotheses"] = len(accepted)
    result["diagnostics"]["distinct_overlays"] = len(overlays)

    if len(overlays) == 0:
        result["status"] = "no_valid_registration"
        return result

    if len(overlays) > 1:
        result["status"] = "ambiguous"
        return result

    # One projected geometry survives; preserve coordinate-orientation alternatives
    survivors = overlays[0]["hypotheses"]
    result["orientation_homographies"] = [hyp["H"] for hyp in survivors]
    result["orientation_unresolved"] = len(survivors) > 1
    result["H"] = survivors[0]["H"]
    result["registered"] = True
    result["status"] = "registered"
    result["selected_hypothesis"] = survivors[0]["hypothesis_id"]
    result["selected_quad"] = survivors[0]["quad"]

    return result
