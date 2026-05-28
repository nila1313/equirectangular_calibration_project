import cv2
import numpy as np
import argparse
from pathlib import Path


clicked_points = []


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


def draw_clicked_points(display_image, points):
    image = display_image.copy()

    labels = [
        "top-left",
        "top-right",
        "bottom-right",
        "bottom-left"
    ]

    for i, point in enumerate(points):
        x, y = int(point[0]), int(point[1])

        cv2.circle(image, (x, y), 7, (0, 0, 255), -1)

        cv2.putText(
            image,
            f"{i + 1}: {labels[i]}",
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    if len(points) < 4:
        instruction = f"Click point {len(points) + 1}: {labels[len(points)]}"
    else:
        instruction = "Press ENTER to continue"

    cv2.putText(
        image,
        instruction,
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        3
    )

    return image


def mouse_callback(event, x, y, flags, param):
    global clicked_points

    if event == cv2.EVENT_LBUTTONDOWN:
        scale = param["scale"]

        original_x = x / scale
        original_y = y / scale

        if len(clicked_points) < 4:
            clicked_points.append([original_x, original_y])
            print(f"Clicked point {len(clicked_points)}: ({original_x:.1f}, {original_y:.1f})")


def select_four_points(image, max_display_width):
    global clicked_points
    clicked_points = []

    h, w = image.shape[:2]

    scale = min(1.0, max_display_width / w)

    display_width = int(w * scale)
    display_height = int(h * scale)

    display_image = cv2.resize(
        image,
        (display_width, display_height),
        interpolation=cv2.INTER_AREA
    )

    print()
    print("Click 4 board corners in this exact order:")
    print("1. top-left")
    print("2. top-right")
    print("3. bottom-right")
    print("4. bottom-left")
    print()
    print("After 4 clicks, press ENTER.")
    print("Press q to quit.")
    print()

    window_name = "Click 4 board corners"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    cv2.setMouseCallback(
        window_name,
        mouse_callback,
        {"scale": scale}
    )

    while True:
        shown = draw_clicked_points(
            display_image,
            np.array(clicked_points) * scale
        )

        cv2.imshow(window_name, shown)

        key = cv2.waitKey(20) & 0xFF

        if key == ord("q"):
            cv2.destroyAllWindows()
            raise RuntimeError("User quit before selecting 4 points.")

        if key == 13 or key == 10:
            if len(clicked_points) == 4:
                break
            else:
                print(f"You clicked {len(clicked_points)} points. You need exactly 4.")

    cv2.destroyAllWindows()

    return np.array(clicked_points, dtype=np.float32)


def detect_charuco(image, board, aruco_dict):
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

    num_markers = 0 if marker_ids is None else len(marker_ids)
    num_charuco = 0 if charuco_ids is None else len(charuco_ids)

    return {
        "marker_corners": marker_corners,
        "marker_ids": marker_ids,
        "charuco_corners": charuco_corners,
        "charuco_ids": charuco_ids,
        "num_markers": num_markers,
        "num_charuco": num_charuco,
    }


def draw_flat_detection_overlay(image, detection_result):
    overlay = image.copy()

    marker_corners = detection_result["marker_corners"]
    marker_ids = detection_result["marker_ids"]
    charuco_corners = detection_result["charuco_corners"]
    charuco_ids = detection_result["charuco_ids"]

    if marker_corners is not None and marker_ids is not None:
        cv2.aruco.drawDetectedMarkers(
            overlay,
            marker_corners,
            marker_ids
        )

    if charuco_corners is not None and charuco_ids is not None:
        try:
            cv2.aruco.drawDetectedCornersCharuco(
                overlay,
                charuco_corners,
                charuco_ids,
                (0, 255, 0)
            )
        except Exception:
            for point, corner_id in zip(charuco_corners.reshape(-1, 2), charuco_ids.flatten()):
                x, y = int(point[0]), int(point[1])
                cv2.circle(overlay, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(
                    overlay,
                    str(int(corner_id)),
                    (x + 5, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1
                )

    return overlay


def draw_mapped_points_on_original(image, mapped_points, charuco_ids, clicked_points):
    overlay = image.copy()

    cv2.polylines(
        overlay,
        [clicked_points.astype(np.int32)],
        isClosed=True,
        color=(0, 255, 0),
        thickness=3
    )

    for i, point in enumerate(clicked_points):
        x, y = int(point[0]), int(point[1])
        cv2.circle(overlay, (x, y), 8, (0, 0, 255), -1)
        cv2.putText(
            overlay,
            str(i + 1),
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    for point, corner_id in zip(mapped_points.reshape(-1, 2), charuco_ids.flatten()):
        x, y = int(point[0]), int(point[1])

        cv2.circle(
            overlay,
            (x, y),
            5,
            (255, 0, 255),
            -1
        )

        cv2.putText(
            overlay,
            str(int(corner_id)),
            (x + 5, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 0, 255),
            1
        )

    return overlay


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("input_image")

    parser.add_argument(
        "--output_dir",
        default="outputs/flatten_detect_mapback_one_frame"
    )

    parser.add_argument("--squares_x", type=int, default=7)
    parser.add_argument("--squares_y", type=int, default=7)

    parser.add_argument("--square_length", type=float, default=0.14285714285714285)
    parser.add_argument("--marker_length", type=float, default=0.10)

    parser.add_argument("--flat_width", type=int, default=1400)
    parser.add_argument("--flat_height", type=int, default=1400)

    parser.add_argument("--max_display_width", type=int, default=1200)

    args = parser.parse_args()

    image = cv2.imread(args.input_image)

    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.input_image}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_name = Path(args.input_image).stem

    aruco_dict = get_aruco_dictionary()

    board = create_charuco_board(
        args.squares_x,
        args.squares_y,
        args.square_length,
        args.marker_length,
        aruco_dict
    )

    clicked_original_points = select_four_points(
        image,
        args.max_display_width
    )

    flat_target_points = np.array([
        [0, 0],
        [args.flat_width - 1, 0],
        [args.flat_width - 1, args.flat_height - 1],
        [0, args.flat_height - 1]
    ], dtype=np.float32)

    H_original_to_flat = cv2.getPerspectiveTransform(
        clicked_original_points,
        flat_target_points
    )

    H_flat_to_original = np.linalg.inv(H_original_to_flat)

    flattened_raw = cv2.warpPerspective(
        image,
        H_original_to_flat,
        (args.flat_width, args.flat_height),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    flattened_enhanced = enhance_image(flattened_raw)

    raw_result = detect_charuco(
        flattened_raw,
        board,
        aruco_dict
    )

    enhanced_result = detect_charuco(
        flattened_enhanced,
        board,
        aruco_dict
    )

    print()
    print("Detection on flattened RAW image:")
    print(f"  ArUco markers: {raw_result['num_markers']}")
    print(f"  ChArUco corners: {raw_result['num_charuco']}")

    print()
    print("Detection on flattened ENHANCED image:")
    print(f"  ArUco markers: {enhanced_result['num_markers']}")
    print(f"  ChArUco corners: {enhanced_result['num_charuco']}")

    if enhanced_result["num_charuco"] > raw_result["num_charuco"]:
        chosen_name = "enhanced"
        chosen_image = flattened_enhanced
        chosen_result = enhanced_result
    else:
        chosen_name = "raw"
        chosen_image = flattened_raw
        chosen_result = raw_result

    print()
    print(f"Chosen detection image: {chosen_name}")
    print(f"Chosen ChArUco corners: {chosen_result['num_charuco']}")

    clicked_overlay = image.copy()

    cv2.polylines(
        clicked_overlay,
        [clicked_original_points.astype(np.int32)],
        isClosed=True,
        color=(0, 255, 0),
        thickness=3
    )

    for i, point in enumerate(clicked_original_points):
        x, y = int(point[0]), int(point[1])
        cv2.circle(clicked_overlay, (x, y), 9, (0, 0, 255), -1)
        cv2.putText(
            clicked_overlay,
            str(i + 1),
            (x + 12, y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 255),
            2
        )

    clicked_overlay_path = output_dir / f"{input_name}_clicked_board_corners.jpg"
    flat_raw_path = output_dir / f"{input_name}_flattened_raw.jpg"
    flat_enhanced_path = output_dir / f"{input_name}_flattened_enhanced.jpg"

    cv2.imwrite(str(clicked_overlay_path), clicked_overlay)
    cv2.imwrite(str(flat_raw_path), flattened_raw)
    cv2.imwrite(str(flat_enhanced_path), flattened_enhanced)

    if chosen_result["num_charuco"] == 0:
        print()
        print("No ChArUco corners detected on the flattened image.")
        print("Saved flattened images for inspection, but no mapped-back points were created.")
        return

    flat_charuco_corners = chosen_result["charuco_corners"].reshape(-1, 1, 2).astype(np.float32)
    charuco_ids = chosen_result["charuco_ids"]

    mapped_original_corners = cv2.perspectiveTransform(
        flat_charuco_corners,
        H_flat_to_original
    )

    flat_detection_overlay = draw_flat_detection_overlay(
        chosen_image,
        chosen_result
    )

    mapped_original_overlay = draw_mapped_points_on_original(
        image,
        mapped_original_corners,
        charuco_ids,
        clicked_original_points
    )

    flat_detection_overlay_path = output_dir / f"{input_name}_flat_detection_overlay.jpg"
    mapped_original_overlay_path = output_dir / f"{input_name}_mapped_back_original_overlay.jpg"

    cv2.imwrite(str(flat_detection_overlay_path), flat_detection_overlay)
    cv2.imwrite(str(mapped_original_overlay_path), mapped_original_overlay)

    npz_path = output_dir / f"{input_name}_mapped_back_charuco_points.npz"

    np.savez(
        npz_path,
        charuco_ids=charuco_ids,
        flat_charuco_corners=flat_charuco_corners,
        mapped_original_corners=mapped_original_corners,
        H_original_to_flat=H_original_to_flat,
        H_flat_to_original=H_flat_to_original,
        clicked_original_points=clicked_original_points,
        flat_width=args.flat_width,
        flat_height=args.flat_height
    )

    print()
    print("Saved clicked board corners:")
    print(clicked_overlay_path)

    print()
    print("Saved flattened raw image:")
    print(flat_raw_path)

    print()
    print("Saved flattened enhanced image:")
    print(flat_enhanced_path)

    print()
    print("Saved flattened detection overlay:")
    print(flat_detection_overlay_path)

    print()
    print("Saved mapped-back original overlay:")
    print(mapped_original_overlay_path)

    print()
    print("Saved mapped-back ChArUco points NPZ:")
    print(npz_path)


if __name__ == "__main__":
    main()