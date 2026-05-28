import cv2
import numpy as np
import argparse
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


def detect_charuco_new_api(gray, board):
    """
    New OpenCV API.
    Some OpenCV versions do not have interpolateCornersCharuco.
    They use CharucoDetector instead.
    """

    detector = cv2.aruco.CharucoDetector(board)

    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)

    return marker_corners, marker_ids, charuco_corners, charuco_ids


def detect_charuco_old_api(gray, board, aruco_dict):
    """
    Old OpenCV API.
    This works only if interpolateCornersCharuco exists.
    """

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
        return marker_corners, marker_ids, None, None

    retval, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners,
        marker_ids,
        gray,
        board
    )

    return marker_corners, marker_ids, charuco_corners, charuco_ids


def detect_charuco(gray, board, aruco_dict):
    """
    This function chooses the correct method depending on your OpenCV version.
    """

    if hasattr(cv2.aruco, "CharucoDetector"):
        print("Using new OpenCV CharucoDetector API")
        return detect_charuco_new_api(gray, board)

    if hasattr(cv2.aruco, "interpolateCornersCharuco"):
        print("Using old OpenCV interpolateCornersCharuco API")
        return detect_charuco_old_api(gray, board, aruco_dict)

    raise RuntimeError(
        "Your OpenCV aruco module does not support ChArUco detection. "
        "Install opencv-contrib-python."
    )


def enhance_image(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=1.8,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    blurred = cv2.GaussianBlur(enhanced, (0, 0), 1.0)

    sharpened = cv2.addWeighted(
        enhanced,
        1.25,
        blurred,
        -0.25,
        0
    )

    return sharpened


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("input_image")
    parser.add_argument("--output_dir", default="outputs/charuco_rectified_one_frame")

    parser.add_argument("--squares_x", type=int, default=7)
    parser.add_argument("--squares_y", type=int, default=7)

    parser.add_argument("--square_length", type=float, default=1.0)
    parser.add_argument("--marker_length", type=float, default=0.7)

    parser.add_argument("--square_px", type=int, default=180)
    parser.add_argument("--margin", type=int, default=120)

    args = parser.parse_args()

    image = cv2.imread(args.input_image)

    if image is None:
        raise FileNotFoundError(f"Could not read input image: {args.input_image}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    aruco_dict = get_aruco_dictionary()

    board = create_charuco_board(
        args.squares_x,
        args.squares_y,
        args.square_length,
        args.marker_length,
        aruco_dict
    )

    marker_corners, marker_ids, charuco_corners, charuco_ids = detect_charuco(
        gray,
        board,
        aruco_dict
    )

    if marker_ids is None or len(marker_ids) == 0:
        raise RuntimeError("No ArUco markers detected. Cannot rectify board.")

    print(f"Detected ArUco markers: {len(marker_ids)}")

    if charuco_ids is None or charuco_corners is None:
        raise RuntimeError("No ChArUco corners detected. Cannot rectify board.")

    num_charuco = len(charuco_ids)
    print(f"Detected ChArUco corners: {num_charuco}")

    if num_charuco < 4:
        raise RuntimeError("Need at least 4 ChArUco corners for homography.")

    object_corners = get_charuco_object_corners(board)

    image_points = charuco_corners.reshape(-1, 2).astype(np.float32)

    board_points = []

    for corner_id in charuco_ids.flatten():
        object_point = object_corners[int(corner_id)]

        x = object_point[0] / args.square_length
        y = object_point[1] / args.square_length

        px = args.margin + x * args.square_px
        py = args.margin + y * args.square_px

        board_points.append([px, py])

    board_points = np.array(board_points, dtype=np.float32)

    H, inlier_mask = cv2.findHomography(
        image_points,
        board_points,
        cv2.RANSAC,
        5.0
    )

    if H is None:
        raise RuntimeError("Could not compute homography.")

    inliers = int(inlier_mask.sum())
    print(f"Homography inliers: {inliers} / {num_charuco}")

    output_width = args.squares_x * args.square_px + 2 * args.margin
    output_height = args.squares_y * args.square_px + 2 * args.margin

    rectified = cv2.warpPerspective(
        image,
        H,
        (output_width, output_height),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    enhanced = enhance_image(rectified)

    overlay = image.copy()

    if marker_corners is not None and marker_ids is not None:
        cv2.aruco.drawDetectedMarkers(overlay, marker_corners, marker_ids)

    try:
        cv2.aruco.drawDetectedCornersCharuco(
            overlay,
            charuco_corners,
            charuco_ids,
            (0, 255, 0)
        )
    except Exception:
        pass

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_name = Path(args.input_image).stem

    overlay_path = output_dir / f"{input_name}_charuco_detection_overlay.jpg"
    raw_path = output_dir / f"{input_name}_charuco_rectified_raw.jpg"
    enhanced_path = output_dir / f"{input_name}_charuco_rectified_enhanced.jpg"

    cv2.imwrite(str(overlay_path), overlay)
    cv2.imwrite(str(raw_path), rectified)
    cv2.imwrite(str(enhanced_path), enhanced)

    print()
    print("Saved detection overlay:")
    print(overlay_path)

    print()
    print("Saved rectified raw board:")
    print(raw_path)

    print()
    print("Saved rectified enhanced board:")
    print(enhanced_path)


if __name__ == "__main__":
    main()