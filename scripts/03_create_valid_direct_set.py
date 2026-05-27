import os
import csv
import shutil
import argparse
from pathlib import Path


def make_detected_visualization_name(frame_name):
    """
    Convert:
        frame_00123.jpg
    to:
        frame_00123_detected.jpg
    """

    path = Path(frame_name)
    return f"{path.stem}_detected.jpg"


def read_detection_summary(csv_path):
    """
    Read detection_summary.csv from the direct detection step.
    """

    rows = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append(row)

    return rows


def is_valid_row(row, min_corners):
    """
    Decide whether a frame belongs to A_valid_direct_detection.
    """

    try:
        valid = int(row["valid"])
        num_charuco_corners = int(row["num_charuco_corners"])
    except Exception:
        return False

    return valid == 1 and num_charuco_corners >= min_corners


def copy_file_if_exists(src, dst):
    """
    Copy a file if it exists.
    """

    if not os.path.exists(src):
        print(f"Warning: missing file: {src}")
        return False

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return True


def create_valid_direct_set(
    summary_csv,
    input_frames_dir,
    input_visualizations_dir,
    output_frames_dir,
    output_visualizations_dir,
    output_csv,
    min_corners
):
    os.makedirs(output_frames_dir, exist_ok=True)
    os.makedirs(output_visualizations_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    rows = read_detection_summary(summary_csv)

    valid_rows = []

    for row in rows:
        if is_valid_row(row, min_corners):
            valid_rows.append(row)

    print("Creating A_valid_direct_detection")
    print("---------------------------------")
    print(f"Input summary CSV: {summary_csv}")
    print(f"Total rows in summary: {len(rows)}")
    print(f"Minimum ChArUco corners: {min_corners}")
    print(f"Valid selected frames: {len(valid_rows)}")
    print()

    copied_frames = 0
    copied_visualizations = 0

    for row in valid_rows:
        frame_name = row["frame_name"]

        src_frame = os.path.join(input_frames_dir, frame_name)
        dst_frame = os.path.join(output_frames_dir, frame_name)

        if copy_file_if_exists(src_frame, dst_frame):
            copied_frames += 1

        vis_name = make_detected_visualization_name(frame_name)

        src_vis = os.path.join(input_visualizations_dir, vis_name)
        dst_vis = os.path.join(output_visualizations_dir, vis_name)

        if copy_file_if_exists(src_vis, dst_vis):
            copied_visualizations += 1

    # Save filtered CSV
    if len(valid_rows) > 0:
        fieldnames = list(valid_rows[0].keys())

        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for row in valid_rows:
                writer.writerow(row)

    print("Done.")
    print(f"Copied valid original frames: {copied_frames}")
    print(f"Copied valid visualization images: {copied_visualizations}")
    print(f"Filtered CSV saved to: {output_csv}")
    print()
    print(f"Open valid frames folder:")
    print(f"open {output_frames_dir}")
    print()
    print(f"Open valid visualization folder:")
    print(f"open {output_visualizations_dir}")

    # Basic spatial information
    centers_x = []
    centers_y = []
    corners = []

    for row in valid_rows:
        if row["center_x"] != "" and row["center_y"] != "":
            centers_x.append(float(row["center_x"]))
            centers_y.append(float(row["center_y"]))
            corners.append(int(row["num_charuco_corners"]))

    if len(centers_x) > 0:
        print()
        print("Spatial summary of valid detections")
        print("-----------------------------------")
        print(f"center_x range: {min(centers_x):.2f} to {max(centers_x):.2f}")
        print(f"center_y range: {min(centers_y):.2f} to {max(centers_y):.2f}")
        print(f"corner count range: {min(corners)} to {max(corners)}")
        print(f"average corners: {sum(corners) / len(corners):.2f}")


def main():
    parser = argparse.ArgumentParser(
        description="Create clean A_valid_direct_detection set from direct ChArUco detection results."
    )

    parser.add_argument(
        "--summary_csv",
        default="outputs/direct_detection/detection_summary.csv",
        help="Path to detection_summary.csv from direct detection"
    )

    parser.add_argument(
        "--input_frames_dir",
        default="frames/A_prime_equirectangular_dense",
        help="Folder containing original extracted frames"
    )

    parser.add_argument(
        "--input_visualizations_dir",
        default="outputs/direct_detection/visualizations",
        help="Folder containing detection visualization images"
    )

    parser.add_argument(
        "--output_frames_dir",
        default="frames/A_valid_direct_detection",
        help="Output folder for valid original frames"
    )

    parser.add_argument(
        "--output_visualizations_dir",
        default="outputs/A_valid_direct_detection/visualizations",
        help="Output folder for valid detection visualizations"
    )

    parser.add_argument(
        "--output_csv",
        default="outputs/A_valid_direct_detection/valid_detection_summary.csv",
        help="Filtered CSV for valid direct detections"
    )

    parser.add_argument(
        "--min_corners",
        type=int,
        default=6,
        help="Minimum number of ChArUco corners required"
    )

    args = parser.parse_args()

    create_valid_direct_set(
        summary_csv=args.summary_csv,
        input_frames_dir=args.input_frames_dir,
        input_visualizations_dir=args.input_visualizations_dir,
        output_frames_dir=args.output_frames_dir,
        output_visualizations_dir=args.output_visualizations_dir,
        output_csv=args.output_csv,
        min_corners=args.min_corners
    )


if __name__ == "__main__":
    main()