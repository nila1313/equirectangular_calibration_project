import cv2
import numpy as np
import argparse
import csv
from pathlib import Path


def read_csv_rows(csv_path):
    rows = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append(row)

    return rows


def load_error_rows_sorted(error_csv):
    rows = read_csv_rows(error_csv)

    for row in rows:
        row["rms_error_px"] = float(row["rms_error_px"])
        row["mean_error_px"] = float(row["mean_error_px"])
        row["max_error_px"] = float(row["max_error_px"])
        row["corners"] = int(row["corners"])

    rows = sorted(
        rows,
        key=lambda r: r["rms_error_px"],
        reverse=True
    )

    return rows


def draw_reprojection_overlay(
    image,
    observed_points,
    projected_points,
    charuco_ids,
    frame_name,
    source,
    rms_error
):
    overlay = image.copy()

    observed_points = observed_points.reshape(-1, 2)
    projected_points = projected_points.reshape(-1, 2)
    charuco_ids = charuco_ids.flatten()

    for observed, projected, cid in zip(observed_points, projected_points, charuco_ids):
        ox, oy = int(round(observed[0])), int(round(observed[1]))
        px, py = int(round(projected[0])), int(round(projected[1]))

        # observed point = green
        cv2.circle(
            overlay,
            (ox, oy),
            6,
            (0, 255, 0),
            -1
        )

        # projected point = red
        cv2.circle(
            overlay,
            (px, py),
            5,
            (0, 0, 255),
            -1
        )

        # line between observed and projected
        cv2.line(
            overlay,
            (ox, oy),
            (px, py),
            (255, 0, 255),
            2
        )

        cv2.putText(
            overlay,
            str(int(cid)),
            (ox + 6, oy - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1
        )

    title = f"{frame_name} | {source} | RMS={rms_error:.3f}px"

    cv2.putText(
        overlay,
        title,
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        3
    )

    cv2.putText(
        overlay,
        title,
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 0, 0),
        1
    )

    legend_y = 85

    cv2.circle(overlay, (40, legend_y), 6, (0, 255, 0), -1)
    cv2.putText(
        overlay,
        "green = detected / selected image point",
        (60, legend_y + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2
    )

    cv2.circle(overlay, (40, legend_y + 35), 6, (0, 0, 255), -1)
    cv2.putText(
        overlay,
        "red = model reprojected point",
        (60, legend_y + 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 255),
        2
    )

    cv2.line(
        overlay,
        (34, legend_y + 70),
        (52, legend_y + 70),
        (255, 0, 255),
        2
    )

    cv2.putText(
        overlay,
        "magenta line = reprojection error",
        (60, legend_y + 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 0, 255),
        2
    )

    return overlay


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--calibration_npz",
        default="outputs/calibrate_safe_best_corner_dataset/fisheye_safe_best_corner_calibration_result.npz"
    )

    parser.add_argument(
        "--error_csv",
        default="outputs/calibrate_safe_best_corner_dataset/fisheye_safe_best_corner_reprojection_errors.csv"
    )

    parser.add_argument(
        "--frames_dir",
        default="frames/A_prime_equirectangular_dense"
    )

    parser.add_argument(
        "--points_dir",
        default="outputs/best_corner_dataset/points"
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/safe_reprojection_overlays"
    )

    parser.add_argument(
        "--top_n",
        type=int,
        default=10
    )

    args = parser.parse_args()

    calibration_npz = Path(args.calibration_npz)
    error_csv = Path(args.error_csv)
    frames_dir = Path(args.frames_dir)
    points_dir = Path(args.points_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if not calibration_npz.exists():
        raise FileNotFoundError(f"Could not find calibration result: {calibration_npz}")

    if not error_csv.exists():
        raise FileNotFoundError(f"Could not find error CSV: {error_csv}")

    calibration = np.load(calibration_npz, allow_pickle=True)

    K = calibration["K"]
    D = calibration["D"]

    rvecs = calibration["rvecs"]
    tvecs = calibration["tvecs"]
    frame_names = calibration["frame_names"]

    frame_to_index = {}

    for i, frame_name in enumerate(frame_names):
        frame_to_index[str(frame_name)] = i

    error_rows = load_error_rows_sorted(error_csv)

    selected_rows = error_rows[:args.top_n]

    print()
    print(f"Creating reprojection overlays for top {len(selected_rows)} worst frames.")
    print()

    for row in selected_rows:
        frame_name = row["frame"]
        source = row["selected_source"]
        rms_error = row["rms_error_px"]

        if frame_name not in frame_to_index:
            print(f"Skipping {frame_name}: not found in calibration result.")
            continue

        frame_index = frame_to_index[frame_name]

        image_path = frames_dir / frame_name
        points_path = points_dir / f"{Path(frame_name).stem}_best_corners.npz"

        image = cv2.imread(str(image_path))

        if image is None:
            print(f"Skipping {frame_name}: could not read image.")
            continue

        if not points_path.exists():
            print(f"Skipping {frame_name}: missing points file {points_path}")
            continue

        point_data = np.load(points_path, allow_pickle=True)

        object_points = point_data["object_points"].astype(np.float64).reshape(-1, 1, 3)
        image_points = point_data["image_points"].astype(np.float64).reshape(-1, 1, 2)
        charuco_ids = point_data["charuco_ids"]

        rvec = np.asarray(rvecs[frame_index], dtype=np.float64).reshape(1, 1, 3)
        tvec = np.asarray(tvecs[frame_index], dtype=np.float64).reshape(1, 1, 3)

        projected_points, _ = cv2.fisheye.projectPoints(
            object_points,
            rvec,
            tvec,
            K,
            D
        )

        overlay = draw_reprojection_overlay(
            image=image,
            observed_points=image_points,
            projected_points=projected_points,
            charuco_ids=charuco_ids,
            frame_name=frame_name,
            source=source,
            rms_error=rms_error
        )

        output_path = output_dir / f"{Path(frame_name).stem}_reprojection_overlay.jpg"

        cv2.imwrite(str(output_path), overlay)

        print(
            f"{frame_name}: source={source}, "
            f"rms={rms_error:.4f}px -> {output_path}"
        )

    print()
    print("Done.")
    print("Saved overlays in:")
    print(output_dir)


if __name__ == "__main__":
    main()