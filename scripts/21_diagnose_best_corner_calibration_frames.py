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
        raise FileNotFoundError(f"Could not read image: {image_path}")

    h, w = image.shape[:2]
    return (w, h)


def load_valid_rows(summary_rows, min_corners):
    valid_rows = []

    for row in summary_rows:
        if row["valid_for_calibration"] != "True":
            continue

        if int(row["selected_corners"]) < min_corners:
            continue

        npz_path = Path(row["saved_npz"])

        if not npz_path.exists():
            continue

        valid_rows.append(row)

    return valid_rows


def load_points_from_rows(rows):
    object_points = []
    image_points = []
    frame_names = []
    sources = []
    counts = []

    for row in rows:
        data = np.load(row["saved_npz"], allow_pickle=True)

        obj = data["object_points"].astype(np.float64).reshape(-1, 1, 3)
        img = data["image_points"].astype(np.float64).reshape(-1, 1, 2)

        object_points.append(obj)
        image_points.append(img)
        frame_names.append(row["frame"])
        sources.append(row["selected_source"])
        counts.append(int(row["selected_corners"]))

    return object_points, image_points, frame_names, sources, counts


def try_fisheye_calibration(rows, image_size):
    object_points, image_points, frame_names, sources, counts = load_points_from_rows(rows)

    K = np.array([
        [image_size[0] / 2.0, 0, image_size[0] / 2.0],
        [0, image_size[0] / 2.0, image_size[1] / 2.0],
        [0, 0, 1.0]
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

    return rms, K, D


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
        default="outputs/diagnose_best_corner_calibration"
    )

    parser.add_argument("--min_corners", type=int, default=6)

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = read_summary_csv(args.summary_csv)
    valid_rows = load_valid_rows(summary_rows, args.min_corners)

    if len(valid_rows) == 0:
        raise RuntimeError("No valid rows found.")

    image_size = get_image_size(args.frames_dir, valid_rows[0]["frame"])

    print()
    print("Diagnostic input:")
    print(f"  Valid rows: {len(valid_rows)}")
    print(f"  Image size: {image_size}")
    print()

    print("Step 1: Try direct-only valid frames")

    direct_rows = [
        row for row in valid_rows
        if row["selected_source"] == "direct"
    ]

    try:
        rms, K, D = try_fisheye_calibration(direct_rows, image_size)
        print(f"  Direct-only calibration OK. RMS = {rms}")
    except Exception as e:
        print("  Direct-only calibration FAILED.")
        print(e)

    print()
    print("Step 2: Try helper frames one by one with direct frames")

    helper_rows = [
        row for row in valid_rows
        if row["selected_source"] == "helper_mapped_back"
    ]

    good_helper = []
    bad_helper = []

    for helper_row in helper_rows:
        test_rows = direct_rows + good_helper + [helper_row]

        print()
        print(f"Testing helper frame: {helper_row['frame']}")

        try:
            rms, K, D = try_fisheye_calibration(test_rows, image_size)
            print(f"  OK. RMS = {rms}")
            good_helper.append(helper_row)
        except Exception as e:
            print("  FAILED.")
            print(e)
            bad_helper.append(helper_row)

    print()
    print("Diagnostic result:")
    print(f"  Direct valid frames: {len(direct_rows)}")
    print(f"  Good helper frames: {len(good_helper)}")
    print(f"  Bad helper frames: {len(bad_helper)}")

    print()
    print("Good helper frames:")
    for row in good_helper:
        print(
            f"  {row['frame']}: "
            f"corners={row['selected_corners']}, "
            f"direct={row['direct_corners']}, "
            f"helper={row['helper_corners']}"
        )

    print()
    print("Bad helper frames:")
    for row in bad_helper:
        print(
            f"  {row['frame']}: "
            f"corners={row['selected_corners']}, "
            f"direct={row['direct_corners']}, "
            f"helper={row['helper_corners']}"
        )

    good_csv = output_dir / "good_helper_frames.csv"
    bad_csv = output_dir / "bad_helper_frames.csv"

    fieldnames = [
        "frame",
        "selected_source",
        "selected_corners",
        "direct_corners",
        "helper_corners",
        "saved_npz"
    ]

    with open(good_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in good_helper:
            writer.writerow({key: row[key] for key in fieldnames})

    with open(bad_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in bad_helper:
            writer.writerow({key: row[key] for key in fieldnames})

    print()
    print("Saved:")
    print(good_csv)
    print(bad_csv)


if __name__ == "__main__":
    main()