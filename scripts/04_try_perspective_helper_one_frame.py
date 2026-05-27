import cv2
import numpy as np
import os
import csv
import argparse
from pathlib import Path


# -------------------------------------------------
# Your ChArUco board settings
# -------------------------------------------------
DEFAULT_SQUARES_X = 7
DEFAULT_SQUARES_Y = 7
DEFAULT_SQUARE_LENGTH = 0.14285714285714285
DEFAULT_MARKER_LENGTH = 0.10
DEFAULT_DICTIONARY = "DICT_4X4_100"


# -------------------------------------------------
# ChArUco utilities
# -------------------------------------------------
def get_aruco_dictionary(dictionary_name):
    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(f"Dictionary {dictionary_name} does not exist in cv2.aruco")

    dictionary_id = getattr(cv2.aruco, dictionary_name)
    return cv2.aruco.getPredefinedDictionary(dictionary_id)


def create_charuco_board(squares_x, squares_y, square_length, marker_length, dictionary):
    """
    Create ChArUco board.
    Supports newer and older OpenCV versions.
    """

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

    raise RuntimeError("Could not create ChArUco board. Check OpenCV version.")


def create_detector_parameters():
    if hasattr(cv2.aruco, "DetectorParameters"):
        return cv2.aruco.DetectorParameters()

    if hasattr(cv2.aruco, "DetectorParameters_create"):
        return cv2.aruco.DetectorParameters_create()

    raise RuntimeError("Could not create detector parameters.")


def detect_charuco(image, board, dictionary):
    """
    Detect ArUco markers and ChArUco corners in an image.
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    parameters = create_detector_parameters()

    marker_corners, marker_ids, rejected = cv2.aruco.detectMarkers(
        gray,
        dictionary,
        parameters=parameters
    )

    if marker_ids is None or len(marker_ids) == 0:
        return marker_corners, marker_ids, None, None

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


def draw_charuco_detection(image, marker_corners, marker_ids, charuco_corners, charuco_ids, title):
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

    num_corners = 0 if charuco_corners is None else len(charuco_corners)

    cv2.putText(
        vis,
        title,
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    cv2.putText(
        vis,
        f"ChArUco corners: {num_corners}",
        (30, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    return vis


# -------------------------------------------------
# Equirectangular to perspective mapping
# -------------------------------------------------
def build_equirectangular_to_perspective_maps(
    image_width,
    image_height,
    fov,
    yaw,
    pitch,
    output_width,
    output_height
):
    """
    Build map_x and map_y.

    For every pixel in the perspective helper image,
    map_x/map_y tell us where that pixel came from in the original image.

    This assumes the input image is equirectangular.
    """

    fov_rad = np.deg2rad(fov)
    yaw_rad = np.deg2rad(yaw)
    pitch_rad = np.deg2rad(pitch)

    focal = output_width / (2.0 * np.tan(fov_rad / 2.0))

    x = np.linspace(-output_width / 2.0, output_width / 2.0, output_width)
    y = np.linspace(-output_height / 2.0, output_height / 2.0, output_height)

    x, y = np.meshgrid(x, y)

    z = np.ones_like(x) * focal

    directions = np.stack([x, -y, z], axis=-1)
    directions = directions / np.linalg.norm(directions, axis=-1, keepdims=True)

    yaw_matrix = np.array([
        [np.cos(yaw_rad), 0, np.sin(yaw_rad)],
        [0, 1, 0],
        [-np.sin(yaw_rad), 0, np.cos(yaw_rad)]
    ])

    pitch_matrix = np.array([
        [1, 0, 0],
        [0, np.cos(pitch_rad), -np.sin(pitch_rad)],
        [0, np.sin(pitch_rad), np.cos(pitch_rad)]
    ])

    rotation_matrix = yaw_matrix @ pitch_matrix
    directions = directions @ rotation_matrix.T

    longitude = np.arctan2(directions[..., 0], directions[..., 2])
    latitude = np.arcsin(directions[..., 1])

    map_x = (longitude / (2.0 * np.pi) + 0.5) * image_width
    map_y = (0.5 - latitude / np.pi) * image_height

    return map_x.astype(np.float32), map_y.astype(np.float32)


def extract_perspective_view(original, fov, yaw, pitch, output_width, output_height):
    image_height, image_width = original.shape[:2]

    map_x, map_y = build_equirectangular_to_perspective_maps(
        image_width=image_width,
        image_height=image_height,
        fov=fov,
        yaw=yaw,
        pitch=pitch,
        output_width=output_width,
        output_height=output_height
    )

    perspective = cv2.remap(
        original,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP
    )

    return perspective, map_x, map_y


# -------------------------------------------------
# Mapping detected perspective points back to original
# -------------------------------------------------
def bilinear_sample(map_array, x, y):
    h, w = map_array.shape[:2]

    x = np.clip(x, 0, w - 1)
    y = np.clip(y, 0, h - 1)

    x0 = int(np.floor(x))
    y0 = int(np.floor(y))

    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)

    dx = x - x0
    dy = y - y0

    value = (
        map_array[y0, x0] * (1 - dx) * (1 - dy)
        + map_array[y0, x1] * dx * (1 - dy)
        + map_array[y1, x0] * (1 - dx) * dy
        + map_array[y1, x1] * dx * dy
    )

    return float(value)


def map_points_from_perspective_to_original(points, map_x, map_y):
    """
    points are ChArUco corners detected in the perspective helper image.
    This maps them back to original equirectangular image coordinates.
    """

    mapped_points = []

    for point in points:
        px = float(point[0])
        py = float(point[1])

        original_x = bilinear_sample(map_x, px, py)
        original_y = bilinear_sample(map_y, px, py)

        mapped_points.append([original_x, original_y])

    return np.array(mapped_points, dtype=np.float32)


def draw_mapped_points_on_original(original, mapped_points, charuco_ids, title):
    vis = original.copy()

    if mapped_points is not None and charuco_ids is not None:
        for i, point in enumerate(mapped_points):
            x, y = point
            charuco_id = int(charuco_ids[i][0])

            cv2.circle(
                vis,
                (int(round(x)), int(round(y))),
                5,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                vis,
                f"id={charuco_id}",
                (int(round(x)) + 5, int(round(y)) - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1
            )

    num_points = 0 if mapped_points is None else len(mapped_points)

    cv2.putText(
        vis,
        title,
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    cv2.putText(
        vis,
        f"Mapped perspective ChArUco corners: {num_points}",
        (30, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    return vis


def draw_comparison(original, direct_corners, direct_ids, mapped_points, mapped_ids):
    """
    Draw direct detection and perspective-helper mapped points on the same original image.

    Green circles = direct detection on original image
    Red circles   = perspective-helper detection mapped back to original image
    """

    vis = original.copy()

    if direct_corners is not None and direct_ids is not None:
        direct_points = direct_corners.reshape(-1, 2)

        for i, point in enumerate(direct_points):
            x, y = point
            cid = int(direct_ids[i][0])

            cv2.circle(
                vis,
                (int(round(x)), int(round(y))),
                6,
                (0, 255, 0),
                2
            )

            cv2.putText(
                vis,
                f"D{cid}",
                (int(round(x)) + 4, int(round(y)) - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1
            )

    if mapped_points is not None and mapped_ids is not None:
        for i, point in enumerate(mapped_points):
            x, y = point
            cid = int(mapped_ids[i][0])

            cv2.circle(
                vis,
                (int(round(x)), int(round(y))),
                4,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                vis,
                f"P{cid}",
                (int(round(x)) + 4, int(round(y)) + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 255),
                1
            )

    direct_count = 0 if direct_corners is None else len(direct_corners)
    perspective_count = 0 if mapped_points is None else len(mapped_points)

    cv2.putText(
        vis,
        "Green = direct original detection",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 0),
        2
    )

    cv2.putText(
        vis,
        "Red = perspective-helper mapped back",
        (30, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 255),
        2
    )

    cv2.putText(
        vis,
        f"Direct corners: {direct_count} | Perspective-helper corners: {perspective_count}",
        (30, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    return vis


# -------------------------------------------------
# Main
# -------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Try perspective-helper ChArUco detection on one equirectangular frame."
    )

    parser.add_argument(
        "--input_image",
        required=True,
        help="Path to one original frame"
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/perspective_helper_one_frame",
        help="Output folder"
    )

    parser.add_argument("--fov", type=float, default=80)
    parser.add_argument("--yaw", type=float, default=0)
    parser.add_argument("--pitch", type=float, default=0)

    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)

    parser.add_argument("--squares_x", type=int, default=DEFAULT_SQUARES_X)
    parser.add_argument("--squares_y", type=int, default=DEFAULT_SQUARES_Y)
    parser.add_argument("--square_length", type=float, default=DEFAULT_SQUARE_LENGTH)
    parser.add_argument("--marker_length", type=float, default=DEFAULT_MARKER_LENGTH)
    parser.add_argument("--dictionary", default=DEFAULT_DICTIONARY)

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    original = cv2.imread(args.input_image)

    if original is None:
        raise FileNotFoundError(f"Could not read image: {args.input_image}")

    dictionary = get_aruco_dictionary(args.dictionary)

    board = create_charuco_board(
        args.squares_x,
        args.squares_y,
        args.square_length,
        args.marker_length,
        dictionary
    )

    frame_name = Path(args.input_image).name

    print("Perspective-helper one-frame test")
    print("---------------------------------")
    print(f"Input image: {args.input_image}")
    print(f"Output folder: {args.output_dir}")
    print(f"FOV: {args.fov}")
    print(f"Yaw: {args.yaw}")
    print(f"Pitch: {args.pitch}")
    print()

    # 1. Direct detection on original image
    direct_marker_corners, direct_marker_ids, direct_charuco_corners, direct_charuco_ids = detect_charuco(
        original,
        board,
        dictionary
    )

    direct_count = 0 if direct_charuco_corners is None else len(direct_charuco_corners)

    direct_vis = draw_charuco_detection(
        original,
        direct_marker_corners,
        direct_marker_ids,
        direct_charuco_corners,
        direct_charuco_ids,
        title="Direct detection on original"
    )

    direct_vis_path = os.path.join(args.output_dir, "01_direct_detection_original.jpg")
    cv2.imwrite(direct_vis_path, direct_vis)

    # 2. Extract perspective helper view
    perspective, map_x, map_y = extract_perspective_view(
        original,
        fov=args.fov,
        yaw=args.yaw,
        pitch=args.pitch,
        output_width=args.width,
        output_height=args.height
    )

    perspective_path = os.path.join(args.output_dir, "02_perspective_view.jpg")
    cv2.imwrite(perspective_path, perspective)

    # 3. Detect ChArUco in perspective helper view
    perspective_marker_corners, perspective_marker_ids, perspective_charuco_corners, perspective_charuco_ids = detect_charuco(
        perspective,
        board,
        dictionary
    )

    perspective_count = 0 if perspective_charuco_corners is None else len(perspective_charuco_corners)

    perspective_vis = draw_charuco_detection(
        perspective,
        perspective_marker_corners,
        perspective_marker_ids,
        perspective_charuco_corners,
        perspective_charuco_ids,
        title="Detection in perspective helper view"
    )

    perspective_detection_path = os.path.join(args.output_dir, "03_perspective_detection.jpg")
    cv2.imwrite(perspective_detection_path, perspective_vis)

    # 4. Map perspective ChArUco corners back to original image
    mapped_points = None

    if perspective_charuco_corners is not None and perspective_charuco_ids is not None:
        perspective_points = perspective_charuco_corners.reshape(-1, 2)

        mapped_points = map_points_from_perspective_to_original(
            perspective_points,
            map_x,
            map_y
        )

    mapped_vis = draw_mapped_points_on_original(
        original,
        mapped_points,
        perspective_charuco_ids,
        title="Perspective-helper corners mapped back to original"
    )

    mapped_vis_path = os.path.join(args.output_dir, "04_mapped_back_to_original.jpg")
    cv2.imwrite(mapped_vis_path, mapped_vis)

    # 5. Comparison visualization
    comparison_vis = draw_comparison(
        original,
        direct_charuco_corners,
        direct_charuco_ids,
        mapped_points,
        perspective_charuco_ids
    )

    comparison_path = os.path.join(args.output_dir, "05_comparison_direct_vs_perspective_mapped.jpg")
    cv2.imwrite(comparison_path, comparison_vis)

    # 6. Save mapped points CSV
    csv_path = os.path.join(args.output_dir, "06_perspective_mapped_corners.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "charuco_id",
            "perspective_x",
            "perspective_y",
            "original_mapped_x",
            "original_mapped_y"
        ])

        if mapped_points is not None and perspective_charuco_ids is not None:
            perspective_points = perspective_charuco_corners.reshape(-1, 2)

            for i in range(len(mapped_points)):
                writer.writerow([
                    int(perspective_charuco_ids[i][0]),
                    float(perspective_points[i][0]),
                    float(perspective_points[i][1]),
                    float(mapped_points[i][0]),
                    float(mapped_points[i][1])
                ])

    print("Done.")
    print(f"Direct original ChArUco corners: {direct_count}")
    print(f"Perspective-helper ChArUco corners: {perspective_count}")
    print()
    print("Saved files:")
    print(f"1. {direct_vis_path}")
    print(f"2. {perspective_path}")
    print(f"3. {perspective_detection_path}")
    print(f"4. {mapped_vis_path}")
    print(f"5. {comparison_path}")
    print(f"6. {csv_path}")


if __name__ == "__main__":
    main()