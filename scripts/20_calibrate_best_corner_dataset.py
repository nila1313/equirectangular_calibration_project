import cv2
import numpy as np
import argparse
import csv
from pathlib import Path


def read_summary_csv(summary_csv):
    rows = []

    with open(summary_csv, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    return rows


def get_image_size(frames_dir, frame_name):
    image_path = Path(frames_dir) / frame_name

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not read image for size: {image_path}")

    h, w = image.shape[:2]

    return (w, h)


def load_valid_points(summary_rows, min_corners):
    object_points = []
    image_points = []
    frame_names = []
    selected_sources = []
    corner_counts = []

    for row in summary_rows:
        valid_text = str(row["valid_for_calibration"])

        if valid_text != "True":
            continue

        selected_corners = int(row["selected_corners"])

        if selected_corners < min_corners:
            continue

        npz_path = Path(row["saved_npz"])

        if not npz_path.exists():
            print(f"Skipping missing NPZ: {npz_path}")
            continue

        data = np.load(npz_path, allow_pickle=True)

        obj = data["object_points"].astype(np.float64)
        img = data["image_points"].astype(np.float64)

        obj = obj.reshape(-1, 1, 3)
        img = img.reshape(-1, 1, 2)

        object_points.append(obj)
        image_points.append(img)

        frame_names.append(row["frame"])
        selected_sources.append(row["selected_source"])
        corner_counts.append(selected_corners)

    return object_points, image_points, frame_names, selected_sources, corner_counts


def compute_fisheye_reprojection_errors(
    object_points,
    image_points,
    rvecs,
    tvecs,
    K,
    D,
    frame_names,
    selected_sources,
    corner_counts
):
    rows = []

    all_squared_errors = []
    all_point_count = 0

    for i in range(len(object_points)):
        projected_points, _ = cv2.fisheye.projectPoints(
            object_points[i],
            rvecs[i],
            tvecs[i],
            K,
            D
        )

        error_vectors = image_points[i].reshape(-1, 2) - projected_points.reshape(-1, 2)

        squared_errors = np.sum(error_vectors ** 2, axis=1)

        rms_error = float(np.sqrt(np.mean(squared_errors)))
        mean_error = float(np.mean(np.sqrt(squared_errors)))
        max_error = float(np.max(np.sqrt(squared_errors)))

        all_squared_errors.extend(squared_errors.tolist())
        all_point_count += len(squared_errors)

        rows.append({
            "frame": frame_names[i],
            "selected_source": selected_sources[i],
            "corners": corner_counts[i],
            "rms_error_px": rms_error,
            "mean_error_px": mean_error,
            "max_error_px": max_error
        })

    overall_rms = float(np.sqrt(np.mean(all_squared_errors))) if all_squared_errors else 0.0

    return overall_rms, rows


def write_error_csv(error_rows, output_csv):
    fieldnames = [
        "frame",
        "selected_source",
        "corners",
        "rms_error_px",
        "mean_error_px",
        "max_error_px"
    ]

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in error_rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--summary_csv",
        default="outputs/best_corner_dataset/best_corner_dataset_summary.csv"
    )

    parser.add_argument(
        "--frames_dir",
        default="frames/A_prime_equirectangular_dense"
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/calibrate_best_corner_dataset"
    )

    parser.add_argument("--min_corners", type=int, default=6)

    args = parser.parse_args()

    summary_csv = Path(args.summary_csv)
    frames_dir = Path(args.frames_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if not summary_csv.exists():
        raise FileNotFoundError(f"Could not find summary CSV: {summary_csv}")

    summary_rows = read_summary_csv(summary_csv)

    object_points, image_points, frame_names, selected_sources, corner_counts = load_valid_points(
        summary_rows,
        args.min_corners
    )

    if len(object_points) == 0:
        raise RuntimeError("No valid calibration frames found.")

    image_size = get_image_size(
        frames_dir,
        frame_names[0]
    )

    print()
    print("Calibration input:")
    print(f"  Valid frames used: {len(object_points)}")
    print(f"  Image size: {image_size}")
    print(f"  Min corners per frame: {args.min_corners}")
    print()

    print("Frames used:")
    for frame_name, source, count in zip(frame_names, selected_sources, corner_counts):
        print(f"  {frame_name}: source={source}, corners={count}")

    K = np.zeros((3, 3), dtype=np.float64)
    D = np.zeros((4, 1), dtype=np.float64)

    rvecs = [
        np.zeros((1, 1, 3), dtype=np.float64)
        for _ in object_points
    ]

    tvecs = [
        np.zeros((1, 1, 3), dtype=np.float64)
        for _ in object_points
    ]

    flags = (
        cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
        + cv2.fisheye.CALIB_FIX_SKEW
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        200,
        1e-7
    )

    print()
    print("Running OpenCV fisheye calibration...")
    print()

    rms = cv2.fisheye.calibrate(
        object_points,
        image_points,
        image_size,
        K,
        D,
        rvecs,
        tvecs,
        flags,
        criteria
    )

    overall_rms, error_rows = compute_fisheye_reprojection_errors(
        object_points,
        image_points,
        rvecs,
        tvecs,
        K,
        D,
        frame_names,
        selected_sources,
        corner_counts
    )

    result_npz = output_dir / "fisheye_best_corner_calibration_result.npz"
    error_csv = output_dir / "fisheye_best_corner_reprojection_errors.csv"

    np.savez(
        result_npz,
        model="fisheye_best_corner_dataset",
        K=K,
        D=D,
        rvecs=np.array(rvecs, dtype=object),
        tvecs=np.array(tvecs, dtype=object),
        frame_names=np.array(frame_names),
        selected_sources=np.array(selected_sources),
        corner_counts=np.array(corner_counts),
        image_width=image_size[0],
        image_height=image_size[1],
        opencv_reported_rms=rms,
        computed_overall_rms=overall_rms
    )

    write_error_csv(error_rows, error_csv)

    print("Calibration finished.")
    print()
    print("OpenCV reported RMS:")
    print(rms)

    print()
    print("Computed overall reprojection RMS:")
    print(overall_rms)

    print()
    print("Camera matrix K:")
    print(K)

    print()
    print("Distortion coefficients D:")
    print(D.ravel())

    print()
    print("Saved calibration result:")
    print(result_npz)

    print()
    print("Saved per-frame reprojection errors:")
    print(error_csv)

    print()
    print("Worst frames by RMS error:")
    sorted_errors = sorted(
        error_rows,
        key=lambda x: x["rms_error_px"],
        reverse=True
    )

    for row in sorted_errors[:10]:
        print(
            f"  {row['frame']}: "
            f"source={row['selected_source']}, "
            f"corners={row['corners']}, "
            f"rms={row['rms_error_px']:.4f}px, "
            f"mean={row['mean_error_px']:.4f}px, "
            f"max={row['max_error_px']:.4f}px"
        )


if __name__ == "__main__":
    main()