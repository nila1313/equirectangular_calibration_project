import cv2
import numpy as np
import os
import argparse
import csv
from pathlib import Path


# -------------------------------------------------
# ChArUco board settings
# Change these only if your board is different.
# -------------------------------------------------
DEFAULT_SQUARES_X = 7
DEFAULT_SQUARES_Y = 7
DEFAULT_SQUARE_LENGTH = 0.14285714285714285
DEFAULT_MARKER_LENGTH = 0.10
DEFAULT_DICTIONARY = "DICT_4X4_100"


def get_aruco_dictionary(dictionary_name):
    """
    Get OpenCV ArUco dictionary by name.
    Example: DICT_4X4_100
    """

    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(f"Dictionary {dictionary_name} does not exist in cv2.aruco")

    dictionary_id = getattr(cv2.aruco, dictionary_name)
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)

    return dictionary


def create_charuco_board(
    squares_x,
    squares_y,
    square_length,
    marker_length,
    dictionary
):
    """
    Create ChArUco board.
    Supports both newer and older OpenCV APIs.
    """

    # Newer OpenCV API
    if hasattr(cv2.aruco, "CharucoBoard"):
        try:
            board = cv2.aruco.CharucoBoard(
                (squares_x, squares_y),
                square_length,
                marker_length,
                dictionary
            )
            return board
        except Exception:
            pass

    # Older OpenCV API
    if hasattr(cv2.aruco, "CharucoBoard_create"):
        board = cv2.aruco.CharucoBoard_create(
            squares_x,
            squares_y,
            square_length,
            marker_length,
            dictionary
        )
        return board

    raise RuntimeError("Could not create ChArUco board. Check your OpenCV version.")


def create_detector_parameters():
    """
    Create ArUco detector parameters.
    Supports both newer and older OpenCV APIs.
    """

    if hasattr(cv2.aruco, "DetectorParameters"):
        return cv2.aruco.DetectorParameters()

    if hasattr(cv2.aruco, "DetectorParameters_create"):
        return cv2.aruco.DetectorParameters_create()

    raise RuntimeError("Could not create detector parameters.")


def detect_charuco_direct(image, board, dictionary):
    """
    Detect ChArUco corners directly on the input image.
    Returns marker corners, marker IDs, ChArUco corners, ChArUco IDs.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    parameters = create_detector_parameters()

    # Detect ArUco markers first
    marker_corners, marker_ids, rejected = cv2.aruco.detectMarkers(
        gray,
        dictionary,
        parameters=parameters
    )

    if marker_ids is None or len(marker_ids) == 0:
        return marker_corners, marker_ids, None, None

    # Refine ChArUco corner locations
    result = cv2.aruco.interpolateCornersCharuco(
        marker_corners,
        marker_ids,
        gray,
        board
    )

    retval = result[0]
    charuco_corners = result[1]
    charuco_ids = result[2]

    if charuco_corners is None or charuco_ids is None:
        return marker_corners, marker_ids, None, None

    if len(charuco_corners) == 0:
        return marker_corners, marker_ids, None, None

    return marker_corners, marker_ids, charuco_corners, charuco_ids


def compute_detection_stats(charuco_corners):
    """
    Compute simple statistics from detected ChArUco corners:
    center x/y and bounding box.
    """

    if charuco_corners is None or len(charuco_corners) == 0:
        return None

    points = charuco_corners.reshape(-1, 2)

    center_x = float(np.mean(points[:, 0]))
    center_y = float(np.mean(points[:, 1]))

    min_x = float(np.min(points[:, 0]))
    max_x = float(np.max(points[:, 0]))
    min_y = float(np.min(points[:, 1]))
    max_y = float(np.max(points[:, 1]))

    bbox_width = max_x - min_x
    bbox_height = max_y - min_y
    bbox_area = bbox_width * bbox_height

    return {
        "center_x": center_x,
        "center_y": center_y,
        "min_x": min_x,
        "max_x": max_x,
        "min_y": min_y,
        "max_y": max_y,
        "bbox_width": bbox_width,
        "bbox_height": bbox_height,
        "bbox_area": bbox_area
    }


def draw_detection(
    image,
    marker_corners,
    marker_ids,
    charuco_corners,
    charuco_ids,
    valid,
    frame_name
):
    """
    Draw detected markers and ChArUco corners for visual checking.
    """

    vis = image.copy()

    if marker_ids is not None and len(marker_ids) > 0:
        cv2.aruco.drawDetectedMarkers(vis, marker_corners, marker_ids)

    if charuco_corners is not None and charuco_ids is not None:
        cv2.aruco.drawDetectedCornersCharuco(
            vis,
            charuco_corners,
            charuco_ids,
            (0, 0, 255)
        )

    status_text = "VALID" if valid else "INVALID / NO CHARUCO"
    color = (0, 255, 0) if valid else (0, 0, 255)

    cv2.putText(
        vis,
        f"{frame_name}: {status_text}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        color,
        2
    )

    if charuco_corners is not None:
        cv2.putText(
            vis,
            f"ChArUco corners: {len(charuco_corners)}",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            color,
            2
        )

    return vis


def get_image_files(input_dir):
    """
    Get image files from input directory.
    """

    image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]

    files = []
    for ext in image_extensions:
        files.extend(Path(input_dir).glob(f"*{ext}"))
        files.extend(Path(input_dir).glob(f"*{ext.upper()}"))

    files = sorted(files)

    return files


def main():
    parser = argparse.ArgumentParser(
        description="Detect ChArUco corners directly on equirectangular frames."
    )

    parser.add_argument(
        "--input_dir",
        default="frames/A_prime_equirectangular_dense",
        help="Folder containing extracted frames"
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/direct_detection",
        help="Folder where detection outputs will be saved"
    )

    parser.add_argument(
        "--squares_x",
        type=int,
        default=DEFAULT_SQUARES_X,
        help="Number of ChArUco squares in X direction"
    )

    parser.add_argument(
        "--squares_y",
        type=int,
        default=DEFAULT_SQUARES_Y,
        help="Number of ChArUco squares in Y direction"
    )

    parser.add_argument(
        "--square_length",
        type=float,
        default=DEFAULT_SQUARE_LENGTH,
        help="Length of one square"
    )

    parser.add_argument(
        "--marker_length",
        type=float,
        default=DEFAULT_MARKER_LENGTH,
        help="Length of one ArUco marker"
    )

    parser.add_argument(
        "--dictionary",
        default=DEFAULT_DICTIONARY,
        help="ArUco dictionary name, for example DICT_4X4_100"
    )

    parser.add_argument(
        "--min_corners",
        type=int,
        default=6,
        help="Minimum number of ChArUco corners required to mark frame as valid"
    )

    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir

    visual_dir = os.path.join(output_dir, "visualizations")
    detections_dir = os.path.join(output_dir, "detections_npz")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(visual_dir, exist_ok=True)
    os.makedirs(detections_dir, exist_ok=True)

    dictionary = get_aruco_dictionary(args.dictionary)

    board = create_charuco_board(
        args.squares_x,
        args.squares_y,
        args.square_length,
        args.marker_length,
        dictionary
    )

    image_files = get_image_files(input_dir)

    if len(image_files) == 0:
        raise FileNotFoundError(f"No images found in: {input_dir}")

    summary_csv_path = os.path.join(output_dir, "detection_summary.csv")

    total_frames = 0
    valid_frames = 0

    with open(summary_csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)

        writer.writerow([
            "frame_name",
            "valid",
            "num_markers",
            "num_charuco_corners",
            "center_x",
            "center_y",
            "min_x",
            "max_x",
            "min_y",
            "max_y",
            "bbox_width",
            "bbox_height",
            "bbox_area",
            "image_width",
            "image_height",
            "detection_npz"
        ])

        for image_path in image_files:
            total_frames += 1

            frame_name = image_path.name
            image = cv2.imread(str(image_path))

            if image is None:
                print(f"Could not read image: {image_path}")
                continue

            image_height, image_width = image.shape[:2]

            marker_corners, marker_ids, charuco_corners, charuco_ids = detect_charuco_direct(
                image,
                board,
                dictionary
            )

            num_markers = 0 if marker_ids is None else len(marker_ids)
            num_charuco_corners = 0 if charuco_corners is None else len(charuco_corners)

            valid = num_charuco_corners >= args.min_corners

            if valid:
                valid_frames += 1

            stats = compute_detection_stats(charuco_corners)

            if stats is None:
                stats = {
                    "center_x": "",
                    "center_y": "",
                    "min_x": "",
                    "max_x": "",
                    "min_y": "",
                    "max_y": "",
                    "bbox_width": "",
                    "bbox_height": "",
                    "bbox_area": ""
                }

            detection_npz_name = ""

            if charuco_corners is not None and charuco_ids is not None:
                detection_npz_name = frame_name.replace(".jpg", ".npz").replace(".png", ".npz")
                detection_npz_path = os.path.join(detections_dir, detection_npz_name)

                np.savez(
                    detection_npz_path,
                    frame_name=frame_name,
                    charuco_corners=charuco_corners,
                    charuco_ids=charuco_ids,
                    marker_ids=marker_ids if marker_ids is not None else np.array([]),
                    image_width=image_width,
                    image_height=image_height
                )

            vis = draw_detection(
                image,
                marker_corners,
                marker_ids,
                charuco_corners,
                charuco_ids,
                valid,
                frame_name
            )

            vis_path = os.path.join(
                visual_dir,
                frame_name.replace(".jpg", "_detected.jpg").replace(".png", "_detected.jpg")
            )

            cv2.imwrite(vis_path, vis)

            writer.writerow([
                frame_name,
                int(valid),
                num_markers,
                num_charuco_corners,
                stats["center_x"],
                stats["center_y"],
                stats["min_x"],
                stats["max_x"],
                stats["min_y"],
                stats["max_y"],
                stats["bbox_width"],
                stats["bbox_height"],
                stats["bbox_area"],
                image_width,
                image_height,
                detection_npz_name
            ])

            print(
                f"{frame_name}: markers={num_markers}, "
                f"charuco={num_charuco_corners}, valid={valid}"
            )

    print()
    print("Done.")
    print(f"Total frames processed: {total_frames}")
    print(f"Valid frames: {valid_frames}")
    print(f"Summary CSV: {summary_csv_path}")
    print(f"Visualizations: {visual_dir}")
    print(f"Detections: {detections_dir}")


if __name__ == "__main__":
    main()