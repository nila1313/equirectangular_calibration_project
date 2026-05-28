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


def detect_aruco_markers(gray, aruco_dict):
    parameters = cv2.aruco.DetectorParameters()

    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
        corners, ids, rejected = detector.detectMarkers(gray)
    else:
        corners, ids, rejected = cv2.aruco.detectMarkers(
            gray,
            aruco_dict,
            parameters=parameters
        )

    return corners, ids


def get_board_marker_object_points(board):
    if hasattr(board, "getIds"):
        board_ids = board.getIds()
    else:
        board_ids = board.ids

    if hasattr(board, "getObjPoints"):
        board_obj_points = board.getObjPoints()
    else:
        board_obj_points = board.objPoints

    board_ids = np.array(board_ids).flatten().astype(int)

    marker_object_dict = {}

    for idx, marker_id in enumerate(board_ids):
        obj = np.array(board_obj_points[idx], dtype=np.float32)

        if obj.ndim == 3:
            obj = obj.reshape(-1, 3)

        marker_object_dict[int(marker_id)] = obj

    return marker_object_dict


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
    parser.add_argument("--output_dir", default="outputs/marker_corner_rectified_one_frame")

    parser.add_argument("--squares_x", type=int, default=7)
    parser.add_argument("--squares_y", type=int, default=7)

    parser.add_argument("--square_length", type=float, default=1.0)
    parser.add_argument("--marker_length", type=float, default=0.7)

    parser.add_argument("--square_px", type=int, default=180)
    parser.add_argument("--margin", type=int, default=120)

    parser.add_argument("--ransac_thresh", type=float, default=8.0)

    args = parser.parse_args()

    image = cv2.imread(args.input_image)

    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.input_image}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    aruco_dict = get_aruco_dictionary()

    board = create_charuco_board(
        args.squares_x,
        args.squares_y,
        args.square_length,
        args.marker_length,
        aruco_dict
    )

    marker_object_dict = get_board_marker_object_points(board)

    marker_corners, marker_ids = detect_aruco_markers(gray, aruco_dict)

    if marker_ids is None or len(marker_ids) == 0:
        raise RuntimeError("No ArUco markers detected.")

    print(f"Detected ArUco markers: {len(marker_ids)}")

    image_points = []
    board_points = []

    used_marker_ids = []

    for detected_corners, detected_id in zip(marker_corners, marker_ids.flatten()):
        detected_id = int(detected_id)

        if detected_id not in marker_object_dict:
            continue

        img_pts = detected_corners.reshape(4, 2).astype(np.float32)
        obj_pts = marker_object_dict[detected_id].reshape(4, 3).astype(np.float32)

        for img_pt, obj_pt in zip(img_pts, obj_pts):
            x_board = obj_pt[0] / args.square_length
            y_board = obj_pt[1] / args.square_length

            px = args.margin + x_board * args.square_px
            py = args.margin + y_board * args.square_px

            image_points.append(img_pt)
            board_points.append([px, py])

        used_marker_ids.append(detected_id)

    image_points = np.array(image_points, dtype=np.float32)
    board_points = np.array(board_points, dtype=np.float32)

    print(f"Used board marker IDs: {used_marker_ids}")
    print(f"Total marker corner correspondences: {len(image_points)}")

    if len(image_points) < 4:
        raise RuntimeError("Need at least 4 marker corner points for homography.")

    H, inlier_mask = cv2.findHomography(
        image_points,
        board_points,
        cv2.RANSAC,
        args.ransac_thresh
    )

    if H is None:
        raise RuntimeError("Could not compute homography.")

    inliers = int(inlier_mask.sum())
    total = len(inlier_mask)

    print(f"Homography inliers: {inliers} / {total}")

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

    enhanced_rot180 = cv2.rotate(enhanced, cv2.ROTATE_180)

    overlay = image.copy()
    cv2.aruco.drawDetectedMarkers(overlay, marker_corners, marker_ids)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_name = Path(args.input_image).stem

    overlay_path = output_dir / f"{input_name}_marker_detection_overlay.jpg"
    raw_path = output_dir / f"{input_name}_marker_rectified_raw.jpg"
    enhanced_path = output_dir / f"{input_name}_marker_rectified_enhanced.jpg"
    rotated_path = output_dir / f"{input_name}_marker_rectified_enhanced_rot180.jpg"

    cv2.imwrite(str(overlay_path), overlay)
    cv2.imwrite(str(raw_path), rectified)
    cv2.imwrite(str(enhanced_path), enhanced)
    cv2.imwrite(str(rotated_path), enhanced_rot180)

    print()
    print("Saved marker detection overlay:")
    print(overlay_path)

    print()
    print("Saved marker-corner rectified raw board:")
    print(raw_path)

    print()
    print("Saved marker-corner rectified enhanced board:")
    print(enhanced_path)

    print()
    print("Saved rotated enhanced version:")
    print(rotated_path)


if __name__ == "__main__":
    main()
    