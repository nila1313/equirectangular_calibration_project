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


def read_bad_helper_frames(bad_helper_csv):
    bad_frames = set()

    bad_helper_csv = Path(bad_helper_csv)

    if not bad_helper_csv.exists():
        print(f"No bad helper CSV found: {bad_helper_csv}")
        return bad_frames

    rows = read_csv_rows(bad_helper_csv)

    for row in rows:
        bad_frames.add(row["frame"])

    return bad_frames


def get_image_size(frames_dir, frame_name):
    image_path = Path(frames_dir) / frame_name
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    h, w = image.shape[:2]
    return (w, h)


def load_points(summary_rows, bad_frames, min_corners):
    object_points = []
    image_points = []
    frame_names = []
    selected_sources = []
    corner_counts = []

    skipped_bad = []

    for row in summary_rows:
        if row["valid_for_calibration"] != "True":
            continue

        frame_name = row["frame"]
        source = row["selected_source"]
        selected_corners = int(row["selected_corners"])

        if selected_corners < min_corners:
            continue

        if source == "helper_mapped_back" and frame_name in bad_frames:
            skipped_bad.append(frame_name)
            continue

        npz_path = Path(row["saved_npz"])

        if not npz_path.exists():
            print(f"Skipping missing NPZ: {npz_path}")
            continue

        data = np.load(npz_path, allow_pickle=True)

        obj = data["object_points"].astype(np.float64).reshape(-1, 1, 3)
        img = data["image_points"].astype(np.float64).reshape(-1, 1, 2)

        object_points.append(obj)
        image_points.append(img)
        frame_names.append(frame_name)
        selected_sources.append(source)
        corner_counts.append(selected_corners)

    return object_points, image_points, frame_names, selected_sources, corner_counts, skipped_bad


def compute_reprojection_errors(
    object_points,
    image_points,
    rvecs,
    tvecs,
    K,
    D,
    frame_names,
    sources,
    counts
):
    rows = []
    all_squared_errors = []

    for i in range(len(object_points)):
        projected_points, _ = cv2.fisheye.projectPoints(
            object_points[i],
            rvecs[i],
            tvecs[i],
            K,
            D
        )

        diff = image_points[i].reshape(-1, 2) - projected_points.reshape(-1, 2)
        distances = np.sqrt(np.sum(diff ** 2, axis=1))

        rms = float(np.sqrt(np.mean(distances ** 2)))
        mean = float(np.mean(distances))
        max_error = float(np.max(distances))

        all_squared_errors.extend((distances ** 2).tolist())

        rows.append({
            "frame": frame_names[i],
            "selected_source": sources[i],
            "corners": counts[i],
            "rms_error_px": rms,
            "mean_error_px": mean,
            "max_error_px": max_error
        })

    overall_rms = float(np.sqrt(np.mean(all_squared_errors)))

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


def save_used_frames_csv(frame_names, sources, counts, output_csv):
    fieldnames = [
        "frame",
        "selected_source",
        "corners"
    ]

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for frame, source, count in zip(frame_names, sources, counts):
            writer.writerow({
                "frame": frame,
                "selected_source": source,
                "corners": count
            })


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--summary_csv",
        default="outputs/best_corner_dataset/best_corner_dataset_summary.csv"
    )

    parser.add_argument(
        "--bad_helper_csv",
        default="outputs/diagnose_best_corner_calibration/bad_helper_frames.csv"
    )

    parser.add_argument(
        "--frames_dir",
        default="frames/A_prime_equirectangular_dense"
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/calibrate_safe_best_corner_dataset"
    )

    parser.add_argument("--min_corners", type=int, default=6)

    args = parser.parse_args()

    summary_csv = Path(args.summary_csv)
    bad_helper_csv = Path(args.bad_helper_csv)
    frames_dir = Path(args.frames_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if not summary_csv.exists():
        raise FileNotFoundError(f"Could not find summary CSV: {summary_csv}")

    summary_rows = read_csv_rows(summary_csv)
    bad_frames = read_bad_helper_frames(bad_helper_csv)

    (
        object_points,
        image_points,
        frame_names,
        sources,
        counts,
        skipped_bad
    ) = load_points(
        summary_rows,
        bad_frames,
        args.min_corners
    )

    if len(object_points) == 0:
        raise RuntimeError("No valid calibration frames found.")

    image_size = get_image_size(frames_dir, frame_names[0])
    width, height = image_size

    print()
    print("Safe calibration input:")
    print(f"  Frames used: {len(object_points)}")
    print(f"  Image size: {image_size}")
    print(f"  Min corners: {args.min_corners}")

    print()
    print("Skipped bad helper frames:")
    if len(skipped_bad) == 0:
        print("  None")
    else:
        for frame in skipped_bad:
            print(f"  {frame}")

    print()
    print("Frames used:")
    for frame, source, count in zip(frame_names, sources, counts):
        print(f"  {frame}: source={source}, corners={count}")

    K = np.array([
        [width / 2.0, 0.0, width / 2.0],
        [0.0, width / 2.0, height / 2.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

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
        cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
        + cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
        + cv2.fisheye.CALIB_FIX_SKEW
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        200,
        1e-7
    )

    print()
    print("Running safe OpenCV fisheye calibration...")
    print()

    calib_result = cv2.fisheye.calibrate(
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

    # Some OpenCV versions return only RMS.
    # Other versions return: RMS, K, D, rvecs, tvecs.
    if isinstance(calib_result, tuple):
        rms = calib_result[0]
        K = calib_result[1]
        D = calib_result[2]
        rvecs = calib_result[3]
        tvecs = calib_result[4]
    else:
        rms = calib_result

    overall_rms, error_rows = compute_reprojection_errors(
        object_points,
        image_points,
        rvecs,
        tvecs,
        K,
        D,
        frame_names,
        sources,
        counts
    )

    result_npz = output_dir / "fisheye_safe_best_corner_calibration_result.npz"
    error_csv = output_dir / "fisheye_safe_best_corner_reprojection_errors.csv"
    used_frames_csv = output_dir / "fisheye_safe_best_corner_used_frames.csv"

    rvecs_array = np.array(
        [np.asarray(r, dtype=np.float64).reshape(1, 1, 3) for r in rvecs],
        dtype=np.float64
    )

    tvecs_array = np.array(
        [np.asarray(t, dtype=np.float64).reshape(1, 1, 3) for t in tvecs],
        dtype=np.float64
    )

    np.savez(
        result_npz,
        model="fisheye_safe_best_corner_dataset",
        K=K,
        D=D,
        rvecs=rvecs_array,
        tvecs=tvecs_array,
        frame_names=np.array(frame_names),
        selected_sources=np.array(sources),
        corner_counts=np.array(counts),
        skipped_bad_helper_frames=np.array(skipped_bad),
        image_width=image_size[0],
        image_height=image_size[1],
        opencv_reported_rms=float(rms),
        computed_overall_rms=float(overall_rms)
    )

    write_error_csv(error_rows, error_csv)
    save_used_frames_csv(frame_names, sources, counts, used_frames_csv)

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
    print("Saved reprojection errors:")
    print(error_csv)

    print()
    print("Saved used frames:")
    print(used_frames_csv)

    print()
    print("Worst frames:")
    sorted_rows = sorted(
        error_rows,
        key=lambda r: r["rms_error_px"],
        reverse=True
    )

    for row in sorted_rows[:10]:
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