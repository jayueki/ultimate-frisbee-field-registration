import cv2
import numpy as np


def draw_field_model(image, H):
    field_lines = [
        [(0, 0), (0, 100)],
        [(37, 0), (37, 100)],
        [(0, 0), (37, 0)],
        [(0, 18), (37, 18)],
        [(0, 82), (37, 82)],
        [(0, 100), (37, 100)]
    ]

    output = image.copy()
    H_inv = np.linalg.inv(H)
    h, w = image.shape[:2]

    for start, end in field_lines:
        points = np.linspace(start, end, 501)
        homogeneous = np.column_stack((points, np.ones(len(points))))
        projected_h = (H_inv @ homogeneous.T).T

        for p1, p2 in zip(projected_h[:-1], projected_h[1:]):
            if p1[2] <= 0 or p2[2] <= 0:
                continue

            q1 = p1[:2] / p1[2]
            q2 = p2[:2] / p2[2]

            if not np.isfinite([*q1, *q2]).all() or np.max(np.abs([*q1, *q2])) > 1e6:
                continue

            a = tuple(np.round(q1).astype(int))
            b = tuple(np.round(q2).astype(int))
            visible, a, b = cv2.clipLine((0, 0, w, h), a, b)

            if visible:
                cv2.line(output, a, b, (0, 0, 255), 2, cv2.LINE_AA)

    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
