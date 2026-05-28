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


def find_nearest_point_index(point, points, max_distance=2.0):
    distances = np.linalg.norm(points - point, axis=1)
    idx = int(np.argmin(distances))

    if distances[idx] <= max_distance:
        return idx

    return None


def warp_triangle(source, target, source_triangle, target_triangle):
    source_triangle = np.float32(source_triangle)
    target_triangle = np.float32(target_triangle)

    source_rect = cv2.boundingRect(source_triangle)
    target_rect = cv2.boundingRect(target_triangle)

    sx, sy, sw, sh = source_rect
    tx, ty, tw, th = target_rect

    if sw <= 0 or sh <= 0 or tw <= 0 or th <= 0:
        return

    source_crop = source[sy:sy + sh, sx:sx + sw]

    source_triangle_crop = source_triangle - np.array([sx, sy], dtype=np.float32)
    target_triangle_crop = target_triangle - np.array([tx, ty], dtype=np.float32)

    warp_matrix = cv2.getAffineTransform(
        source_triangle_crop,
        target_triangle_crop
    )

    warped_crop = cv2.warpAffine(
        source_crop,
        warp_matrix,
        (tw, th),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REFLECT_101
    )

    mask = np.zeros((th, tw), dtype=np.uint8)
    cv2.fillConvexPoly(
        mask,
        np.int32(target_triangle_crop),
        255
    )

    target_region = target[ty:ty + th, tx:tx + tw]

    if target_region.shape[:2] != mask.shape[:2]:
        return

    warped_crop_masked = cv2.bitwise_and(
        warped_crop,
        warped_crop,
        mask=mask
    )

    target_region_masked = cv2.bitwise_and(
        target_region,
        target_region,
        mask=cv2.bitwise_not(mask)
    )

    target[ty:ty + th, tx:tx + tw] = cv2.add(
        target_region_masked,
        warped_crop_masked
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
    parser.add_argument("--output_dir", default="outputs/piecewise_flattened_one_frame")

    parser.add_argument("--squares_x", type=int, default=7)
    parser.add_argument("--squares_y", type=int, default=7)

    parser.add_argument("--square_length", type=float, default=1.0)
    parser.add_argument("--marker_length", type=float, default=0.7)

    parser.add_argument("--square_px", type=int, default=180)
    parser.add_argument("--margin", type=int, default=120)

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

    source_points = []
    target_points = []
    used_marker_ids = []

    for detected_corners, detected_id in zip(marker_corners, marker_ids.flatten()):
        detected_id = int(detected_id)

        if detected_id not in marker_object_dict:
            continue

        image_marker_corners = detected_corners.reshape(4, 2).astype(np.float32)
        object_marker_corners = marker_object_dict[detected_id].reshape(4, 3).astype(np.float32)

        for img_pt, obj_pt in zip(image_marker_corners, object_marker_corners):
            x_board = obj_pt[0] / args.square_length
            y_board = obj_pt[1] / args.square_length

            target_x = args.margin + x_board * args.square_px
            target_y = args.margin + y_board * args.square_px

            source_points.append(img_pt)
            target_points.append([target_x, target_y])

        used_marker_ids.append(detected_id)

    source_points = np.array(source_points, dtype=np.float32)
    target_points = np.array(target_points, dtype=np.float32)

    print(f"Used marker IDs: {used_marker_ids}")
    print(f"Total point correspondences: {len(source_points)}")

    if len(source_points) < 6:
        raise RuntimeError("Not enough marker corners for piecewise flattening.")

    output_width = args.squares_x * args.square_px + 2 * args.margin
    output_height = args.squares_y * args.square_px + 2 * args.margin

    output = np.zeros(
        (output_height, output_width, 3),
        dtype=np.uint8
    )

    subdiv = cv2.Subdiv2D((0, 0, output_width, output_height))

    for pt in target_points:
        subdiv.insert((float(pt[0]), float(pt[1])))

    triangle_list = subdiv.getTriangleList()

    used_triangles = 0

    for triangle in triangle_list:
        p1 = np.array([triangle[0], triangle[1]], dtype=np.float32)
        p2 = np.array([triangle[2], triangle[3]], dtype=np.float32)
        p3 = np.array([triangle[4], triangle[5]], dtype=np.float32)

        idx1 = find_nearest_point_index(p1, target_points)
        idx2 = find_nearest_point_index(p2, target_points)
        idx3 = find_nearest_point_index(p3, target_points)

        if idx1 is None or idx2 is None or idx3 is None:
            continue

        if len({idx1, idx2, idx3}) < 3:
            continue

        source_triangle = np.array([
            source_points[idx1],
            source_points[idx2],
            source_points[idx3]
        ], dtype=np.float32)

        target_triangle = np.array([
            target_points[idx1],
            target_points[idx2],
            target_points[idx3]
        ], dtype=np.float32)

        warp_triangle(
            image,
            output,
            source_triangle,
            target_triangle
        )

        used_triangles += 1

    print(f"Used triangles: {used_triangles}")

    enhanced = enhance_image(output)
    enhanced_rot180 = cv2.rotate(enhanced, cv2.ROTATE_180)

    overlay = image.copy()
    cv2.aruco.drawDetectedMarkers(overlay, marker_corners, marker_ids)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_name = Path(args.input_image).stem

    overlay_path = output_dir / f"{input_name}_piecewise_marker_overlay.jpg"
    raw_path = output_dir / f"{input_name}_piecewise_flattened_raw.jpg"
    enhanced_path = output_dir / f"{input_name}_piecewise_flattened_enhanced.jpg"
    rotated_path = output_dir / f"{input_name}_piecewise_flattened_enhanced_rot180.jpg"

    cv2.imwrite(str(overlay_path), overlay)
    cv2.imwrite(str(raw_path), output)
    cv2.imwrite(str(enhanced_path), enhanced)
    cv2.imwrite(str(rotated_path), enhanced_rot180)

    print()
    print("Saved marker overlay:")
    print(overlay_path)

    print()
    print("Saved piecewise flattened raw image:")
    print(raw_path)

    print()
    print("Saved piecewise flattened enhanced image:")
    print(enhanced_path)

    print()
    print("Saved rotated enhanced image:")
    print(rotated_path)


if __name__ == "__main__":
    main()