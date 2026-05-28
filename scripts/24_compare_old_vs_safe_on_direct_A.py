import cv2
import numpy as np
import argparse
import csv
from pathlib import Path


IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]


def list_images(frames_dir):
    frames_dir = Path(frames_dir)
    paths = []

    for ext in IMAGE_EXTENSIONS:
        paths.extend(frames_dir.glob(f"*{ext}"))

    return sorted(paths)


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
            return None, None

        retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            marker_corners,
            marker_ids,
            gray,
            board
        )

    if charuco_corners is None or charuco_ids is None:
        return None, None

    image_points = charuco_corners.reshape(-1, 2).astype(np.float64)
    charuco_ids = charuco_ids.reshape(-1, 1).astype(np.int32)

    return image_points, charuco_ids


def make_object_points(charuco_ids, object_corners):
    object_points = []

    for cid in charuco_ids.flatten():
        object_points.append(object_corners[int(cid)])

    return np.array(object_points, dtype=np.float64)


def load_calibration(calibration_path):
    data = np.load(calibration_path, allow_pickle=True)

    K = data["K"].astype(np.float64)
    D = data["D"].astype(np.float64).reshape(4, 1)

    return K, D


def estimate_pose_and_error(object_points, image_points, K, D):
    object_points = object_points.reshape(-1, 3).astype(np.float64)
    image_points = image_points.reshape(-1, 2).astype(np.float64)

    if len(object_points) < 4:
        return None

    try:
        undistorted_points = cv2.fisheye.undistortPoints(
            image_points.reshape(-1, 1, 2),
            K,
            D,
            P=np.eye(3, dtype=np.float64)
        ).reshape(-1, 2)

        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            undistorted_points,
            np.eye(3, dtype=np.float64),
            None,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not ok:
            return None

        projected_points, _ = cv2.fisheye.projectPoints(
            object_points.reshape(-1, 1, 3),
            rvec,
            tvec,
            K,
            D
        )

        projected_points = projected_points.reshape(-1, 2)

        diff = image_points - projected_points
        distances = np.sqrt(np.sum(diff ** 2, axis=1))

        rms = float(np.sqrt(np.mean(distances ** 2)))
        mean = float(np.mean(distances))
        max_error = float(np.max(distances))

        return {
            "rms": rms,
            "mean": mean,
            "max": max_error,
            "point_count": len(distances),
            "squared_errors": (distances ** 2).tolist()
        }

    except Exception:
        return None


def write_csv(rows, output_csv):
    fieldnames = [
        "frame",
        "corners",
        "old_rms_px",
        "old_mean_px",
        "old_max_px",
        "new_rms_px",
        "new_mean_px",
        "new_max_px",
        "winner",
        "rms_difference_new_minus_old"
    ]

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--frames_dir",
        default="frames/A_prime_equirectangular_dense"
    )

    parser.add_argument(
        "--old_calibration",
        default="outputs/fisheye_calibration/B_min8_evaluate_all_A/fisheye_calibration_result.npz"
    )

    parser.add_argument(
        "--new_calibration",
        default="outputs/calibrate_safe_best_corner_dataset/fisheye_safe_best_corner_calibration_result.npz"
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/compare_old_vs_safe_on_direct_A"
    )

    parser.add_argument("--squares_x", type=int, default=7)
    parser.add_argument("--squares_y", type=int, default=7)
    parser.add_argument("--square_length", type=float, default=0.14285714285714285)
    parser.add_argument("--marker_length", type=float, default=0.10)
    parser.add_argument("--min_corners", type=int, default=6)

    args = parser.parse_args()

    frames_dir = Path(args.frames_dir)
    old_calibration = Path(args.old_calibration)
    new_calibration = Path(args.new_calibration)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    if not old_calibration.exists():
        raise FileNotFoundError(f"Could not find old calibration: {old_calibration}")

    if not new_calibration.exists():
        raise FileNotFoundError(f"Could not find new calibration: {new_calibration}")

    old_K, old_D = load_calibration(old_calibration)
    new_K, new_D = load_calibration(new_calibration)

    aruco_dict = get_aruco_dictionary()

    board = create_charuco_board(
        args.squares_x,
        args.squares_y,
        args.square_length,
        args.marker_length,
        aruco_dict
    )

    object_corners = get_charuco_object_corners(board)

    image_paths = list_images(frames_dir)

    rows = []

    old_all_sq_errors = []
    new_all_sq_errors = []

    old_wins = 0
    new_wins = 0
    ties = 0
    skipped = 0

    print()
    print("Comparing calibrations on the same direct-detection frames.")
    print(f"Frames found: {len(image_paths)}")
    print()

    for image_path in image_paths:
        image = cv2.imread(str(image_path))

        if image is None:
            skipped += 1
            continue

        image_points, charuco_ids = detect_direct_charuco(
            image,
            board,
            aruco_dict
        )

        if image_points is None or charuco_ids is None:
            skipped += 1
            continue

        corner_count = len(charuco_ids)

        if corner_count < args.min_corners:
            skipped += 1
            continue

        object_points = make_object_points(
            charuco_ids,
            object_corners
        )

        old_error = estimate_pose_and_error(
            object_points,
            image_points,
            old_K,
            old_D
        )

        new_error = estimate_pose_and_error(
            object_points,
            image_points,
            new_K,
            new_D
        )

        if old_error is None or new_error is None:
            skipped += 1
            continue

        old_all_sq_errors.extend(old_error["squared_errors"])
        new_all_sq_errors.extend(new_error["squared_errors"])

        diff = new_error["rms"] - old_error["rms"]

        if abs(diff) < 1e-9:
            winner = "tie"
            ties += 1
        elif diff < 0:
            winner = "new_safe_best"
            new_wins += 1
        else:
            winner = "old_B_min8"
            old_wins += 1

        rows.append({
            "frame": image_path.name,
            "corners": corner_count,
            "old_rms_px": old_error["rms"],
            "old_mean_px": old_error["mean"],
            "old_max_px": old_error["max"],
            "new_rms_px": new_error["rms"],
            "new_mean_px": new_error["mean"],
            "new_max_px": new_error["max"],
            "winner": winner,
            "rms_difference_new_minus_old": diff
        })

        print(
            f"{image_path.name}: "
            f"corners={corner_count}, "
            f"old={old_error['rms']:.4f}px, "
            f"new={new_error['rms']:.4f}px, "
            f"winner={winner}"
        )

    output_csv = output_dir / "old_B_min8_vs_new_safe_best_on_direct_A.csv"

    write_csv(rows, output_csv)

    old_overall_rms = float(np.sqrt(np.mean(old_all_sq_errors))) if old_all_sq_errors else 0.0
    new_overall_rms = float(np.sqrt(np.mean(new_all_sq_errors))) if new_all_sq_errors else 0.0

    print()
    print("Finished comparison.")
    print()
    print(f"Evaluation frames used: {len(rows)}")
    print(f"Skipped frames: {skipped}")
    print()
    print("Overall RMS on same direct-detection evaluation set:")
    print(f"  Old B_min8:       {old_overall_rms:.6f} px")
    print(f"  New safe-best:    {new_overall_rms:.6f} px")
    print()
    print("Frame wins:")
    print(f"  Old B_min8 wins:    {old_wins}")
    print(f"  New safe-best wins: {new_wins}")
    print(f"  Ties:               {ties}")
    print()
    print("Saved comparison CSV:")
    print(output_csv)

    print()
    print("Worst new-safe frames:")
    worst_new = sorted(
        rows,
        key=lambda r: float(r["new_rms_px"]),
        reverse=True
    )

    for row in worst_new[:10]:
        print(
            f"  {row['frame']}: "
            f"old={float(row['old_rms_px']):.4f}px, "
            f"new={float(row['new_rms_px']):.4f}px, "
            f"diff={float(row['rms_difference_new_minus_old']):+.4f}px"
        )


if __name__ == "__main__":
    main()