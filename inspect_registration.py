from pathlib import Path
import cv2
import numpy as np
from field_registration import draw_field_model


def inspect_propagation(video_path, output_dir):
    cap = cv2.VideoCapture(video_path)
    homographies = np.load(Path(output_dir) / "homographies.npz")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    save_path = str(Path(output_dir) / "overlay.mp4")
    writer = cv2.VideoWriter(
        save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )

    frame_number = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        key = f"frame_{frame_number}"

        if key in homographies.files:
            H = homographies[key]
            frame = cv2.cvtColor(draw_field_model(frame, H), cv2.COLOR_RGB2BGR)

        writer.write(frame)
        frame_number += 1

    cap.release()
    writer.release()
    homographies.close()

    print(f"Saved {save_path}")


def main():
    video_path = "./data/film_data/open_bronze/possession20.mp4"
    output_dir = "./results/neural_network/open_bronze_possession20"

    inspect_propagation(video_path, output_dir)


if __name__ == "__main__":
    main()