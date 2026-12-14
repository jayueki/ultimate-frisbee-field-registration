import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

FIELD_LINES = [
    ((0, 0), (0, 100)), ((37, 0), (37, 100)),
    ((0, 0), (37, 0)), ((0, 18), (37, 18)),
    ((0, 82), (37, 82)), ((0, 100), (37, 100)),
]
KEYPOINT_IDS = {31, 32, 34, 35, 39, 40, 41, 42}


def load_original_modules(repo):
    src = (Path(repo) / 'src').resolve()
    if not src.is_dir():
        raise FileNotFoundError(f'Expected original repository src/ at {src}')
    sys.path.insert(0, str(src))
    from tasks.keypoints import KeypointsExtractor
    from tasks.homography import calculate_homography_matrix
    return KeypointsExtractor, calculate_homography_matrix


def detect_keypoints(model, frame, frame_number, conf):
    prediction = model.predict(source=frame, conf=conf, verbose=False)[0]
    rows = []
    if prediction.boxes is None:
        return rows
    boxes = prediction.boxes
    xywhn = boxes.xywhn.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    confidences = boxes.conf.cpu().numpy()
    for cls_id, xywh, confidence in zip(cls_ids, xywhn, confidences):
        if int(cls_id) in KEYPOINT_IDS:
            rows.append({
                'frame': frame_number, 'cls': int(cls_id),
                'x': float(xywh[0]), 'y': float(xywh[1]),
                'conf': float(confidence),
            })
    return rows


def normalized_to_pixel_homography(H_normalized, width, height):
    # Original code uses YOLO-normalized (x,y) coordinates as homography inputs.
    # H_pixel = H_normalized @ diag(1/width, 1/height, 1).
    return H_normalized @ np.diag([1.0 / width, 1.0 / height, 1.0])


def estimate_nn_homographies(detections, sizes, extractor_class, calculate_h,
                             conf_threshold=0.5, max_lookback=60):
    df = pd.DataFrame(detections, columns=['frame', 'cls', 'x', 'y', 'conf'])
    # Original extractor expects this schema, even when there are no detections.
    extractor = extractor_class(df, conf_threshold=conf_threshold,
                                max_lookback=max_lookback)
    results = []
    homographies = {}
    for frame_number, (width, height) in enumerate(sizes):
        quad = extractor.get_4_best_keypoint_pairs(frame_number)
        status = 'unregistered'
        source_frame = None
        if quad is not None:
            # Determine which frame supplied the selected keypoints, mirroring
            # the original extractor's first-successful-frame lookback.
            for candidate_frame in range(frame_number, max(-1, frame_number - max_lookback), -1):
                q = extractor._get_4_best_keypoint_pairs_internal(
                    extractor._all_frames_augmented_df[
                        extractor._all_frames_augmented_df['frame'] == candidate_frame
                    ], frame_no=candidate_frame
                )
                if q is not None:
                    source_frame = candidate_frame
                    break
            try:
                Hn = calculate_h(quad)
                H = normalized_to_pixel_homography(Hn, width, height)
                if (H is not None and H.shape == (3, 3)
                        and np.isfinite(H).all()
                        and np.linalg.matrix_rank(H) == 3
                        and np.linalg.cond(H) < 1e12):
                    H = H / np.linalg.norm(H)
                    homographies[f'frame_{frame_number}'] = H
                    status = 'direct' if source_frame == frame_number else 'lookback'
            except (cv2.error, ValueError, np.linalg.LinAlgError):
                pass
        results.append({
            'frame_number': frame_number,
            'registered': status != 'unregistered',
            'status': status,
            'source_frame': source_frame if status != 'unregistered' else None,
            'lookback_distance': frame_number - source_frame if status != 'unregistered' else None,
            'keypoints_in_frame': int((df['frame'] == frame_number).sum()),
        })
    return pd.DataFrame(results), homographies


def draw_field_model(frame, H, color=(0, 0, 255)):
    out = frame.copy()
    height, width = frame.shape[:2]
    H_inv = np.linalg.inv(H)
    # H has arbitrary sign. Normalize the inverse so the visible field evidence
    # is on the positive projective branch where possible.
    mid = np.array([18.5, 50.0, 1.0])
    if (H_inv @ mid)[2] < 0:
        H_inv = -H_inv
    for start, end in FIELD_LINES:
        pts = np.linspace(start, end, 501)
        hom = np.column_stack([pts, np.ones(len(pts))])
        q = (H_inv @ hom.T).T
        for a, b in zip(q[:-1], q[1:]):
            if a[2] <= 1e-9 or b[2] <= 1e-9:
                continue
            p = a[:2] / a[2]
            r = b[:2] / b[2]
            if not np.isfinite(np.r_[p, r]).all():
                continue
            if max(np.abs(np.r_[p, r])) > 1e6:
                continue
            p = tuple(np.rint(p).astype(int))
            r = tuple(np.rint(r).astype(int))
            visible, p, r = cv2.clipLine((0, 0, width, height), p, r)
            if visible:
                cv2.line(out, p, r, color, 2, cv2.LINE_AA)
    return out


def save_previews(video_path, output_dir, homographies, interval=10,
                  save_all=False):
    if interval < 1:
        raise ValueError('preview interval must be >= 1')
    preview_dir = output_dir / 'previews'
    preview_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video {video_path}')
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if save_all or index % interval == 0:
            H = homographies.get(f'frame_{index}')
            if H is not None:
                frame = draw_field_model(frame, H)
                label = 'NN registered'
                color = (0, 200, 0)
            else:
                label = 'NN unregistered'
                color = (0, 0, 255)
            cv2.putText(frame, f'Frame {index} | {label}', (24, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
            cv2.imwrite(str(preview_dir / f'frame_{index:06d}.png'), frame)
        index += 1
    cap.release()


def run(video_path, repo, output_dir, conf_threshold=0.5,
        max_lookback=60, preview_interval=10, save_all=False):
    from ultralytics import YOLO
    extractor_class, calculate_h = load_original_modules(repo)
    model_path = Path(repo) / 'src' / 'data' / 'model' / 'best.pt'
    if not model_path.exists():
        raise FileNotFoundError(f'Model weights not found: {model_path}')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open video {video_path}')
    detections, sizes = [], []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        height, width = frame.shape[:2]
        sizes.append((width, height))
        detections.extend(detect_keypoints(model, frame, index, conf_threshold))
        if index % 25 == 0:
            print(f'Processed frame {index}', flush=True)
        index += 1
    cap.release()
    if not sizes:
        raise ValueError('No frames decoded')
    summary, homographies = estimate_nn_homographies(
        detections, sizes, extractor_class, calculate_h,
        conf_threshold=conf_threshold, max_lookback=max_lookback
    )
    summary.to_csv(output_dir / 'frames.csv', index=False)
    np.savez_compressed(output_dir / 'homographies.npz', **homographies)
    pd.DataFrame(detections, columns=['frame', 'cls', 'x', 'y', 'conf']).to_csv(
        output_dir / 'keypoint_detections.csv', index=False
    )
    save_previews(video_path, output_dir, homographies,
                  interval=preview_interval, save_all=save_all)
    counts = summary['status'].value_counts().to_dict()
    text = (
        f'Total frames: {len(summary)}\n'
        f'Valid homographies: {len(homographies)}\n'
        f'Direct: {counts.get("direct", 0)}\n'
        f'Lookback: {counts.get("lookback", 0)}\n'
        f'Unregistered: {counts.get("unregistered", 0)}\n'
        f'Availability: {len(homographies)/len(summary):.2%}\n'
        'NOTE: availability is not visual correctness. Lookback is the original\n'
        'baseline behavior and does not compensate for camera movement.\n'
    )
    (output_dir / 'summary.txt').write_text(text)
    print('\n' + text)


def main():
    video_path = './data/film_data/open_bronze/possession20.mp4'
    repo = './web-app'
    output_dir = './results/neural_network/open_bronze_possession20'
    conf_threshold = 0.5
    max_lookback = 60
    preview_interval = 10
    save_all = False

    run(video_path, repo, output_dir, conf_threshold,
        max_lookback, preview_interval, save_all)


if __name__ == '__main__':
    main()
