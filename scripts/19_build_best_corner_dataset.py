import cv2
import numpy as np
import argparse
import csv
from pathlib import Path


def get_aruco_dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)


def create_charuco_board(squares_x, squares_y, square_length, marker_length, aruco_dict):
    try:
        board = cv2.aruco.CharucoBoard(
            (squares_x, squares_y),
            square_length,
            marker_length,
            aruco_dict
        )
    except Exception:
        board = cv2.aruco.CharucoBoard_create(
            squares_x,
            squares_y,
            square_length,
            marker_length,
            aruco_dict
        )

    return board


def get_charuco_object_corners(board):
    if hasattr(board, "getChessboardCorners"):
        return board.getChessboardCorners()

    return board.chessboardCorners


def detect_direct_charuco(image, board, aruco_dict):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if hasattr(cv2.aruco, "CharucoDetector"):
        detector = cv2.aruco.CharucoDetector(board)
        charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)
    else:
        parameters = cv2.aruco.DetectorParameters()

        if hasattr(cv2.aruco, "ArucoDetector"):
            detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
            marker_corners, marker_ids, rejected = detector.detectMarkers(gray)
        else:
            marker_corners, marker_ids, rejected = cv2.aruco.detectMarkers(
                gray,
                aruco_dict,
                parameters=parameters
            )

        if marker_ids is None or len(marker_ids) == 0:
            charuco_corners = None
            charuco_ids = None
        else:
            retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                marker_corners,
                marker_ids,
                gray,
                board
            )

    if charuco_ids is None or charuco_corners is None:
        return None, None

    return (
        charuco_corners.reshape(-1, 2).astype(np.float32),
        charuco_ids.reshape(-1, 1).astype(np.int32)
    )


def make_object_points(charuco_ids, object_corners):
    object_points = []

    for cid in charuco_ids.flatten():
        object_points.append(object_corners[int(cid)])

    return np.array(object_points, dtype=np.float32)


def draw_points_overlay(image, points, ids, source):
    overlay = image.copy()

    if source == "helper_mapped_back":
        color = (255, 0, 255)   # magenta
    else:
        color = (0, 255, 0)     # green

    for point, cid in zip(points.reshape(-1, 2), ids.flatten()):
        x, y = int(point[0]), int(point[1])

        cv2.circle(overlay, (x, y), 5, color, -1)

        cv2.putText(
            overlay,
            str(int(cid)),
            (x + 5, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1
        )

    cv2.putText(
        overlay,
        f"source: {source}, corners: {len(ids)}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2
    )

    return overlay


def read_comparison_csv(csv_path):
    rows = []

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append(row)

    return rows


def safe_int(value, default=0):
    try:
        return int(float(value))
    except Exception:
        return default


def write_summary_csv(summary_rows, output_csv):
    fieldnames = [
        "frame",
        "status",
        "selected_source",
        "selected_corners",
        "direct_corners",
        "helper_corners",
        "valid_for_calibration",
        "saved_npz"
    ]

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in summary_rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("frames_dir")

    parser.add_argument(
        "--comparison_csv",
        default="outputs/batch_flatten_helper_compare/comparison_flatten_helper_vs_direct.csv"
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/best_corner_dataset"
    )

    parser.add_argument("--squares_x", type=int, default=7)
    parser.add_argument("--squares_y", type=int, default=7)

    parser.add_argument("--square_length", type=float, default=0.14285714285714285)
    parser.add_argument("--marker_length", type=float, default=0.10)

    parser.add_argument("--min_corners", type=int, default=6)

    args = parser.parse_args()

    frames_dir = Path(args.frames_dir)
    comparison_csv = Path(args.comparison_csv)
    output_dir = Path(args.output_dir)

    points_dir = output_dir / "points"
    overlays_dir = output_dir / "overlays"

    points_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    if not comparison_csv.exists():
        raise FileNotFoundError(f"Could not find comparison CSV: {comparison_csv}")

    comparison_rows = read_comparison_csv(comparison_csv)

    aruco_dict = get_aruco_dictionary()

    board = create_charuco_board(
        args.squares_x,
        args.squares_y,
        args.square_length,
        args.marker_length,
        aruco_dict
    )

    object_corners = get_charuco_object_corners(board)

    summary_rows = []

    for row in comparison_rows:
        frame_name = row["frame"]
        frame_path = frames_dir / frame_name

        image = cv2.imread(str(frame_path))

        if image is None:
            summary_rows.append({
                "frame": frame_name,
                "status": "could_not_read",
                "selected_source": "none",
                "selected_corners": 0,
                "direct_corners": 0,
                "helper_corners": 0,
                "valid_for_calibration": False,
                "saved_npz": ""
            })
            continue

        direct_points, direct_ids = detect_direct_charuco(
            image,
            board,
            aruco_dict
        )

        direct_count = 0 if direct_ids is None else len(direct_ids)
        helper_count = safe_int(row.get("helper_chosen_charuco", 0), default=0)

        selected_source = "direct"
        selected_points = direct_points
        selected_ids = direct_ids

        saved_helper_npz = row.get("saved_npz", "").strip()

        use_helper = (
            helper_count > direct_count
            and saved_helper_npz != ""
            and Path(saved_helper_npz).exists()
        )

        if use_helper:
            helper_data = np.load(saved_helper_npz)

            selected_source = "helper_mapped_back"
            selected_points = helper_data["mapped_original_corners"].reshape(-1, 2).astype(np.float32)
            selected_ids = helper_data["charuco_ids"].reshape(-1, 1).astype(np.int32)

        selected_count = 0 if selected_ids is None else len(selected_ids)
        valid = selected_count >= args.min_corners

        saved_npz_path = ""

        if selected_count > 0:
            object_points = make_object_points(
                selected_ids,
                object_corners
            )

            output_npz = points_dir / f"{Path(frame_name).stem}_best_corners.npz"

            np.savez(
                output_npz,
                frame=frame_name,
                selected_source=selected_source,
                image_points=selected_points.reshape(-1, 1, 2),
                object_points=object_points.reshape(-1, 1, 3),
                charuco_ids=selected_ids,
                selected_corners=selected_count,
                direct_corners=direct_count,
                helper_corners=helper_count,
                valid_for_calibration=valid
            )

            overlay = draw_points_overlay(
                image,
                selected_points,
                selected_ids,
                selected_source
            )

            overlay_path = overlays_dir / f"{Path(frame_name).stem}_selected_overlay.jpg"
            cv2.imwrite(str(overlay_path), overlay)

            saved_npz_path = str(output_npz)

        summary_rows.append({
            "frame": frame_name,
            "status": "ok",
            "selected_source": selected_source if selected_count > 0 else "none",
            "selected_corners": selected_count,
            "direct_corners": direct_count,
            "helper_corners": helper_count,
            "valid_for_calibration": valid,
            "saved_npz": saved_npz_path
        })

        print(
            f"{frame_name}: "
            f"direct={direct_count}, "
            f"helper={helper_count}, "
            f"selected={selected_count}, "
            f"source={selected_source}, "
            f"valid={valid}"
        )

    summary_csv = output_dir / "best_corner_dataset_summary.csv"
    write_summary_csv(summary_rows, summary_csv)

    valid_rows = [
        row for row in summary_rows
        if row["valid_for_calibration"] is True
    ]

    helper_used_rows = [
        row for row in summary_rows
        if row["selected_source"] == "helper_mapped_back"
    ]

    print()
    print("Finished building best-corner dataset.")
    print()
    print(f"Total frames: {len(summary_rows)}")
    print(f"Valid calibration frames: {len(valid_rows)}")
    print(f"Frames using helper mapped-back corners: {len(helper_used_rows)}")
    print()
    print("Saved summary CSV:")
    print(summary_csv)


if __name__ == "__main__":
    main()