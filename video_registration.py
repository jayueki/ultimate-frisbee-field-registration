from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from field_registration import register_anchor, draw_field_model
from field_registration.temporal import estimate_frame_homography
from anchor_validation import compare_all_anchors, analyze_consensus


def read_frame(cap, frame_number):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
    success, image = cap.read()
    return image if success else None


def find_anchor(video_path, center, total, radius, search_radius, search_step, cache):
    offsets = [0]
    for distance in range(search_step, search_radius + 1, search_step):
        offsets.extend([-distance, distance])

    for offset in offsets:
        number = center + offset
        if not 0 <= number < total:
            continue
        if number not in cache:
            cache[number] = register_anchor(str(video_path), number, radius=radius)
        result = cache[number]
        print(f"  frame {number}: {result['status']}", flush=True)
        if result['registered']:
            return result
    return None


def propagate_homography(anchor_H, T, image_shape):
    if T is None:
        return None
    T = np.asarray(T, dtype=float).copy()
    h, w = image_shape[:2]
    depth = T[2] @ np.array([w / 2, h / 2, 1.0])
    if not np.isfinite(depth) or abs(depth) < 1e-10:
        return None
    if depth < 0:
        T = -T
    H = np.asarray(anchor_H, dtype=float) @ T
    norm = np.linalg.norm(H)
    if not np.isfinite(H).all() or not np.isfinite(norm) or norm == 0:
        return None
    if np.linalg.matrix_rank(H) < 3:
        return None
    return H / norm


def attempt_propagation(cap, anchor_image, anchor_H, frame_number, min_inliers, min_ratio):
    image = read_frame(cap, frame_number)
    if image is None:
        return None, 'read_failed', 0, 0, 0.0
    estimate = estimate_frame_homography(image, anchor_image)
    if estimate is None:
        return None, 'sift_failed', 0, 0, 0.0
    T, matches, inliers = estimate
    ratio = inliers / matches if matches else 0.0
    if inliers < min_inliers or ratio < min_ratio:
        return None, 'low_sift_quality', matches, inliers, ratio
    H = propagate_homography(anchor_H, T, image.shape)
    if H is None:
        return None, 'invalid_homography', matches, inliers, ratio
    return H, 'propagated', matches, inliers, ratio


def save_results(output, records, attempts, preview_video=None, preview_every=0):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    matrices = {f'frame_{i}': row['H'] for i, row in records.items() if row['H'] is not None}
    np.savez_compressed(output / 'homographies.npz', **matrices)
    pd.DataFrame([{k: v for k, v in row.items() if k != 'H'} for row in records.values()]).to_csv(
        output / 'frames.csv', index=False)
    pd.DataFrame(attempts).to_csv(output / 'anchors.csv', index=False)

    if preview_video is not None and preview_every > 0:
        preview_dir = output / 'previews'
        preview_dir.mkdir(exist_ok=True)
        cap = cv2.VideoCapture(str(preview_video))
        for number in range(0, len(records), preview_every):
            H = records[number]['H']
            if H is None:
                continue
            image = read_frame(cap, number)
            if image is None:
                continue
            overlay = draw_field_model(image, H)
            cv2.imwrite(str(preview_dir / f'frame_{number:06d}.png'),
                        cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        cap.release()


def register_video(video_path, output_dir, anchor_interval=20, radius=5,
                   search_radius=2, search_step=1, max_distance=100,
                   min_inliers=25, min_ratio=0.35, consensus_threshold=2.0,
                   preview_every=10):
    video_path = Path(video_path)
    output = Path(output_dir)
    discovery = output / 'anchor_discovery'
    if (discovery / 'frames.csv').exists() or (output / 'frames.csv').exists():
        raise FileExistsError(f'Results already exist in {output}. Use a new output directory.')

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        raise ValueError('Video has no frames')

    # 1. Find independent anchors across the entire video.
    cache = {}
    anchors = {}
    for center in range(anchor_interval, total, anchor_interval):
        print(f'\nSearching near frame {center}/{total - 1}', flush=True)
        result = find_anchor(video_path, center, total, radius, search_radius, search_step, cache)
        if result is not None:
            number = int(result['frame_number'])
            anchors[number] = result
            print(f"  selected anchor {number}: {result['selected_quad']}", flush=True)

    attempts = []
    for number, result in sorted(cache.items()):
        attempts.append({'frame_number': number, 'status': result['status'],
                         'registered': result['registered'], **result.get('diagnostics', {})})

    records = {i: {'frame_number': i, 'status': 'unregistered', 'method': 'none',
                   'anchor': None, 'distance': None, 'matches': None, 'inliers': None,
                   'inlier_ratio': None, 'orientation_unresolved': None, 'H': None}
               for i in range(total)}

    for number, result in anchors.items():
        records[number].update(status='registered', method='anchor', anchor=number,
                               distance=0, orientation_unresolved=result['orientation_unresolved'],
                               H=result['H'])
    save_results(discovery, records, attempts)
    print(f'\nFound {len(anchors)} anchors: {sorted(anchors)}', flush=True)

    # 2. Compare anchors and select the largest mutually agreeing group.
    if len(anchors) < 2:
        print('Not enough anchors for consensus. Discovery results saved.')
        cap.release()
        return None

    comparisons = compare_all_anchors(str(video_path), str(discovery),
                                      min_inliers=min_inliers, min_ratio=min_ratio)
    consensus = analyze_consensus(comparisons, consensus_threshold, min_inliers, min_ratio)
    print(f"Agreement groups: {consensus['groups']}", flush=True)
    if not consensus['unique_largest']:
        print('No unique consensus group. Discovery results saved.')
        cap.release()
        return None
    selected = list(consensus['largest_groups'][0])
    print(f'Selected anchors: {selected}', flush=True)

    # 3. Clear registrations and propagate only from consensus anchors.
    for number in range(total):
        records[number].update(status='unregistered', method='none', anchor=None,
                               distance=None, matches=None, inliers=None,
                               inlier_ratio=None, orientation_unresolved=None, H=None)

    for number in selected:
        result = anchors[number]
        records[number].update(status='registered', method='anchor', anchor=number,
                               distance=0, orientation_unresolved=result['orientation_unresolved'],
                               H=result['H'])

    for number in selected:
        print(f'\nPropagating anchor {number}', flush=True)
        result = anchors[number]
        anchor_image = result['reference']
        anchor_H = result['H']
        for direction in (-1, 1):
            for distance in range(1, max_distance + 1):
                target = number + direction * distance
                if not 0 <= target < total:
                    break
                H, status, matches, inliers, ratio = attempt_propagation(
                    cap, anchor_image, anchor_H, target, min_inliers, min_ratio)
                if H is None:
                    print(f'  stopped at {target}: {status} ({inliers}/{matches})', flush=True)
                    break
                current = records[target]
                if current['method'] == 'anchor':
                    continue
                if current['H'] is not None and current['distance'] <= distance:
                    continue
                current.update(status='registered', method='propagated', anchor=number,
                               distance=distance, matches=matches, inliers=inliers,
                               inlier_ratio=ratio,
                               orientation_unresolved=result['orientation_unresolved'], H=H)
    cap.release()

    attempts_df = pd.DataFrame(attempts)
    attempts_df['consensus_selected'] = attempts_df['frame_number'].isin(selected)
    save_results(output, records, attempts_df.to_dict('records'), video_path, preview_every)
    comparisons.to_csv(output / 'anchor_consistency.csv', index=False)
    pd.DataFrame({'anchor': sorted(anchors),
                  'selected': [a in selected for a in sorted(anchors)]}).to_csv(
                      output / 'selected_anchors.csv', index=False)
    pd.DataFrame([{'threshold_m': consensus_threshold, 'selected_anchors': str(selected),
                   'all_groups': str(consensus['groups'])}]).to_csv(
                       output / 'consensus_summary.csv', index=False)

    registered = sum(row['H'] is not None for row in records.values())
    print(f'\nRegistered: {registered}/{total} frames')
    print(f'Anchors: {len(selected)}; propagated: {registered - len(selected)}')
    print(f'Saved to {output}')
    return records


def main():
    video_path = './data/film_data/open_bronze/possession20.mp4'
    output_dir = './results/mine/open_bronze_possession20'

    anchor_interval = 20
    radius = 5
    search_radius = 2
    search_step = 1
    max_distance = 100
    min_inliers = 25
    min_ratio = 0.35
    consensus_threshold = 2.0
    preview_every = 10

    register_video(video_path, output_dir, anchor_interval, radius,
                   search_radius, search_step, max_distance,
                   min_inliers, min_ratio, consensus_threshold, preview_every)


if __name__ == '__main__':
    main()