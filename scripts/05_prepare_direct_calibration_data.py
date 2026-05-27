import cv2
import numpy as np
import os
import csv
import argparse


DEFAULT_SQUARES_X = 7
DEFAULT_SQUARES_Y = 7
DEFAULT_SQUARE_LENGTH = 0.14285714285714285
DEFAULT_MARKER_LENGTH = 0.10
DEFAULT_DICTIONARY = "DICT_4X4_100"


def get_aruco_dictionary(dictionary_name):
    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(f"Dictionary {dictionary_name} does not exist in cv2.aruco")

    dictionary_id = getattr(cv2.aruco, dictionary_name)
    return cv2.aruco.getPredefinedDictionary(dictionary_id)


def create_charuco_board(squares_x, squares_y, square_length, marker_length, dictionary):
    if hasattr(cv2.aruco, "CharucoBoard"):
        try:
            return cv2.aruco.CharucoBoard(
                (squares_x, squares_y),
                square_length,
                marker_length,
                dictionary
            )
        except Exception:
            pass

    if hasattr(cv2.aruco, "CharucoBoard_create"):
        return cv2.aruco.CharucoBoard_create(
            squares_x,
            squares_y,
            square_length,
            marker_length,
            dictionary
        )

    raise RuntimeError("Could not create ChArUco board.")


def get_charuco_object_points(board):
    """
    Get the 3D coordinates of all ChArUco chessboard corners.

    For a flat board:
        Z = 0

    charuco_id indexes into this array.
    """

    if hasattr(board, "getChessboardCorners"):
        corners = board.getChessboardCorners()
        return np.asarray(corners, dtype=np.float32)

    if hasattr(board, "chessboardCorners"):
        return np.asarray(board.chessboardCorners, dtype=np.float32)

    raise RuntimeError("Could not access ChArUco board object points.")


def read_valid_summary(csv_path):
    rows = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append(row)

    return rows


def prepare_calibration_data(
    valid_csv,
    detections_dir,
    output_dir,
    squares_x,
    squares_y,
    square_length,
    marker_length,
    dictionary_name,
    min_corners
):
    os.makedirs(output_dir, exist_ok=True)

    dictionary = get_aruco_dictionary(dictionary_name)

    board = create_charuco_board(
        squares_x=squares_x,
        squares_y=squares_y,
        square_length=square_length,
        marker_length=marker_length,
        dictionary=dictionary
    )

    all_board_corners_3d = get_charuco_object_points(board)

    rows = read_valid_summary(valid_csv)

    all_object_points = []
    all_image_points = []
    all_charuco_ids = []
    all_frame_names = []

    image_width = None
    image_height = None

    long_csv_path = os.path.join(output_dir, "calibration_points_long.csv")
    summary_csv_path = os.path.join(output_dir, "calibration_frame_summary.csv")
    npz_path = os.path.join(output_dir, "direct_calibration_data.npz")

    total_rows = 0
    used_frames = 0
    skipped_frames = 0

    with open(long_csv_path, "w", newline="") as long_csv, open(summary_csv_path, "w", newline="") as summary_csv:
        long_writer = csv.writer(long_csv)
        summary_writer = csv.writer(summary_csv)

        long_writer.writerow([
            "frame_name",
            "charuco_id",
            "object_x",
            "object_y",
            "object_z",
            "image_x",
            "image_y"
        ])

        summary_writer.writerow([
            "frame_name",
            "used",
            "num_corners",
            "image_width",
            "image_height",
            "reason"
        ])

        for row in rows:
            total_rows += 1

            frame_name = row["frame_name"]
            detection_npz = row["detection_npz"]

            if detection_npz == "":
                skipped_frames += 1
                summary_writer.writerow([
                    frame_name,
                    0,
                    0,
                    "",
                    "",
                    "missing detection_npz"
                ])
                continue

            detection_path = os.path.join(detections_dir, detection_npz)

            if not os.path.exists(detection_path):
                skipped_frames += 1
                summary_writer.writerow([
                    frame_name,
                    0,
                    0,
                    "",
                    "",
                    f"file not found: {detection_path}"
                ])
                continue

            data = np.load(detection_path, allow_pickle=True)

            charuco_corners = data["charuco_corners"]
            charuco_ids = data["charuco_ids"]

            frame_image_width = int(data["image_width"])
            frame_image_height = int(data["image_height"])

            if image_width is None:
                image_width = frame_image_width
                image_height = frame_image_height

            image_points = charuco_corners.reshape(-1, 2).astype(np.float32)
            ids = charuco_ids.reshape(-1).astype(int)

            if len(ids) < min_corners:
                skipped_frames += 1
                summary_writer.writerow([
                    frame_name,
                    0,
                    len(ids),
                    frame_image_width,
                    frame_image_height,
                    f"less than min_corners={min_corners}"
                ])
                continue

            object_points = all_board_corners_3d[ids].astype(np.float32)

            all_object_points.append(object_points)
            all_image_points.append(image_points)
            all_charuco_ids.append(ids)
            all_frame_names.append(frame_name)

            used_frames += 1

            summary_writer.writerow([
                frame_name,
                1,
                len(ids),
                frame_image_width,
                frame_image_height,
                "ok"
            ])

            for i in range(len(ids)):
                obj = object_points[i]
                img = image_points[i]

                long_writer.writerow([
                    frame_name,
                    int(ids[i]),
                    float(obj[0]),
                    float(obj[1]),
                    float(obj[2]),
                    float(img[0]),
                    float(img[1])
                ])

    np.savez(
        npz_path,
        object_points=np.array(all_object_points, dtype=object),
        image_points=np.array(all_image_points, dtype=object),
        charuco_ids=np.array(all_charuco_ids, dtype=object),
        frame_names=np.array(all_frame_names, dtype=object),
        image_width=image_width,
        image_height=image_height,
        squares_x=squares_x,
        squares_y=squares_y,
        square_length=square_length,
        marker_length=marker_length,
        dictionary_name=dictionary_name
    )

    print("Prepared direct calibration data")
    print("--------------------------------")
    print(f"Input valid CSV: {valid_csv}")
    print(f"Detections folder: {detections_dir}")
    print(f"Total rows in valid CSV: {total_rows}")
    print(f"Used frames: {used_frames}")
    print(f"Skipped frames: {skipped_frames}")
    print()
    print(f"Image size: {image_width} x {image_height}")
    print()
    print("Saved:")
    print(f"1. {npz_path}")
    print(f"2. {long_csv_path}")
    print(f"3. {summary_csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare 2D-3D calibration data from direct ChArUco detections."
    )

    parser.add_argument(
        "--valid_csv",
        default="outputs/A_valid_direct_detection/valid_detection_summary.csv",
        help="CSV file containing valid direct detections"
    )

    parser.add_argument(
        "--detections_dir",
        default="outputs/direct_detection/detections_npz",
        help="Folder containing .npz detection files from direct detection step"
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/direct_calibration_data",
        help="Output folder for prepared calibration data"
    )

    parser.add_argument("--squares_x", type=int, default=DEFAULT_SQUARES_X)
    parser.add_argument("--squares_y", type=int, default=DEFAULT_SQUARES_Y)
    parser.add_argument("--square_length", type=float, default=DEFAULT_SQUARE_LENGTH)
    parser.add_argument("--marker_length", type=float, default=DEFAULT_MARKER_LENGTH)
    parser.add_argument("--dictionary", default=DEFAULT_DICTIONARY)

    parser.add_argument(
        "--min_corners",
        type=int,
        default=6,
        help="Minimum ChArUco corners per frame"
    )

    args = parser.parse_args()

    prepare_calibration_data(
        valid_csv=args.valid_csv,
        detections_dir=args.detections_dir,
        output_dir=args.output_dir,
        squares_x=args.squares_x,
        squares_y=args.squares_y,
        square_length=args.square_length,
        marker_length=args.marker_length,
        dictionary_name=args.dictionary,
        min_corners=args.min_corners
    )


if __name__ == "__main__":
    main()