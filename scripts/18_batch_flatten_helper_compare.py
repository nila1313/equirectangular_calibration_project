import cv2
import numpy as np
import argparse
import csv
from pathlib import Path


IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png"]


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


def create_auto_flattened_image(
    image,
    marker_corners,
    marker_ids,
    marker_object_dict,
    square_length,
    squares_x,
    squares_y,
    square_px,
    margin,
    ransac_thresh
):
    if marker_ids is None or len(marker_ids) == 0:
        return None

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
            x_board = obj_pt[0] / square_length
            y_board = obj_pt[1] / square_length

            px = margin + x_board * square_px
            py = margin + y_board * square_px

            image_points.append(img_pt)
            board_points.append([px, py])

        used_marker_ids.append(detected_id)

    image_points = np.array(image_points, dtype=np.float32)
    board_points = np.array(board_points, dtype=np.float32)

    if len(image_points) < 4:
        return None

    H_original_to_flat, inlier_mask = cv2.findHomography(
        image_points,
        board_points,
        cv2.RANSAC,
        ransac_thresh
    )

    if H_original_to_flat is None:
        return None

    H_flat_to_original = np.linalg.inv(H_original_to_flat)

    inliers = int(inlier_mask.sum())
    total_points = len(inlier_mask)

    flat_width = squares_x * square_px + 2 * margin
    flat_height = squares_y * square_px + 2 * margin

    flattened_raw = cv2.warpPerspective(
        image,
        H_original_to_flat,
        (flat_width, flat_height),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    flattened_enhanced = enhance_image(flattened_raw)

    return {
        "flattened_raw": flattened_raw,
        "flattened_enhanced": flattened_enhanced,
        "H_original_to_flat": H_original_to_flat,
        "H_flat_to_original": H_flat_to_original,
        "used_marker_ids": used_marker_ids,
        "homography_inliers": inliers,
        "homography_total_points": total_points,
    }


def draw_detection_overlay(image, detection_result):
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
                    0.45,
                    (0, 255, 0),
                    1
                )

    return overlay


def draw_mapped_back_overlay(image, mapped_corners, charuco_ids):
    overlay = image.copy()

    if mapped_corners is None or charuco_ids is None:
        return overlay

    for point, corner_id in zip(mapped_corners.reshape(-1, 2), charuco_ids.flatten()):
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


def list_images(input_dir):
    input_dir = Path(input_dir)

    image_paths = []

    for ext in IMAGE_EXTENSIONS:
        image_paths.extend(input_dir.glob(f"*{ext}"))

    return sorted(image_paths)


def process_one_frame(
    image_path,
    output_dir,
    board,
    aruco_dict,
    marker_object_dict,
    args
):
    image = cv2.imread(str(image_path))

    if image is None:
        return {
            "frame": image_path.name,
            "status": "could_not_read"
        }

    direct_result = detect_charuco(
        image,
        board,
        aruco_dict
    )

    direct_markers = direct_result["num_markers"]
    direct_charuco = direct_result["num_charuco"]

    helper_data = create_auto_flattened_image(
        image=image,
        marker_corners=direct_result["marker_corners"],
        marker_ids=direct_result["marker_ids"],
        marker_object_dict=marker_object_dict,
        square_length=args.square_length,
        squares_x=args.squares_x,
        squares_y=args.squares_y,
        square_px=args.square_px,
        margin=args.margin,
        ransac_thresh=args.ransac_thresh
    )

    row = {
        "frame": image_path.name,
        "status": "ok",
        "direct_markers": direct_markers,
        "direct_charuco": direct_charuco,
        "helper_homography_inliers": 0,
        "helper_homography_total_points": 0,
        "flat_raw_markers": 0,
        "flat_raw_charuco": 0,
        "flat_enhanced_markers": 0,
        "flat_enhanced_charuco": 0,
        "helper_chosen_image": "none",
        "helper_chosen_charuco": 0,
        "improvement": 0,
        "saved_npz": "",
    }

    if helper_data is None:
        row["status"] = "no_helper_homography"
        return row

    flat_raw_result = detect_charuco(
        helper_data["flattened_raw"],
        board,
        aruco_dict
    )

    flat_enhanced_result = detect_charuco(
        helper_data["flattened_enhanced"],
        board,
        aruco_dict
    )

    if flat_enhanced_result["num_charuco"] > flat_raw_result["num_charuco"]:
        chosen_name = "enhanced"
        chosen_image = helper_data["flattened_enhanced"]
        chosen_result = flat_enhanced_result
    else:
        chosen_name = "raw"
        chosen_image = helper_data["flattened_raw"]
        chosen_result = flat_raw_result

    helper_charuco = chosen_result["num_charuco"]
    improvement = helper_charuco - direct_charuco

    row.update({
        "helper_homography_inliers": helper_data["homography_inliers"],
        "helper_homography_total_points": helper_data["homography_total_points"],
        "flat_raw_markers": flat_raw_result["num_markers"],
        "flat_raw_charuco": flat_raw_result["num_charuco"],
        "flat_enhanced_markers": flat_enhanced_result["num_markers"],
        "flat_enhanced_charuco": flat_enhanced_result["num_charuco"],
        "helper_chosen_image": chosen_name,
        "helper_chosen_charuco": helper_charuco,
        "improvement": improvement,
    })

    should_save = args.save_all_overlays or improvement > 0

    if chosen_result["num_charuco"] > 0:
        flat_charuco_corners = chosen_result["charuco_corners"].reshape(-1, 1, 2).astype(np.float32)
        charuco_ids = chosen_result["charuco_ids"]

        mapped_original_corners = cv2.perspectiveTransform(
            flat_charuco_corners,
            helper_data["H_flat_to_original"]
        )

        if should_save:
            frame_stem = image_path.stem
            frame_output_dir = output_dir / "saved_frames" / frame_stem
            frame_output_dir.mkdir(parents=True, exist_ok=True)

            flat_raw_path = frame_output_dir / f"{frame_stem}_flattened_raw.jpg"
            flat_enhanced_path = frame_output_dir / f"{frame_stem}_flattened_enhanced.jpg"
            flat_overlay_path = frame_output_dir / f"{frame_stem}_flat_detection_overlay.jpg"
            mapped_overlay_path = frame_output_dir / f"{frame_stem}_mapped_back_original_overlay.jpg"
            npz_path = frame_output_dir / f"{frame_stem}_mapped_back_points.npz"

            cv2.imwrite(str(flat_raw_path), helper_data["flattened_raw"])
            cv2.imwrite(str(flat_enhanced_path), helper_data["flattened_enhanced"])

            flat_overlay = draw_detection_overlay(
                chosen_image,
                chosen_result
            )

            mapped_overlay = draw_mapped_back_overlay(
                image,
                mapped_original_corners,
                charuco_ids
            )

            cv2.imwrite(str(flat_overlay_path), flat_overlay)
            cv2.imwrite(str(mapped_overlay_path), mapped_overlay)

            np.savez(
                npz_path,
                frame=image_path.name,
                charuco_ids=charuco_ids,
                flat_charuco_corners=flat_charuco_corners,
                mapped_original_corners=mapped_original_corners,
                H_original_to_flat=helper_data["H_original_to_flat"],
                H_flat_to_original=helper_data["H_flat_to_original"],
                direct_charuco=direct_charuco,
                helper_charuco=helper_charuco
            )

            row["saved_npz"] = str(npz_path)

    return row


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("input_dir")

    parser.add_argument(
        "--output_dir",
        default="outputs/batch_flatten_helper_compare"
    )

    parser.add_argument("--squares_x", type=int, default=7)
    parser.add_argument("--squares_y", type=int, default=7)

    parser.add_argument("--square_length", type=float, default=0.14285714285714285)
    parser.add_argument("--marker_length", type=float, default=0.10)

    parser.add_argument("--square_px", type=int, default=180)
    parser.add_argument("--margin", type=int, default=120)

    parser.add_argument("--ransac_thresh", type=float, default=8.0)

    parser.add_argument(
        "--save_all_overlays",
        action="store_true",
        help="Save overlays for every frame, not only improved frames."
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list_images(input_dir)

    if len(image_paths) == 0:
        raise FileNotFoundError(f"No images found in {input_dir}")

    print()
    print(f"Found {len(image_paths)} image frames.")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print()

    aruco_dict = get_aruco_dictionary()

    board = create_charuco_board(
        args.squares_x,
        args.squares_y,
        args.square_length,
        args.marker_length,
        aruco_dict
    )

    marker_object_dict = get_board_marker_object_points(board)

    rows = []

    for i, image_path in enumerate(image_paths, start=1):
        print(f"[{i}/{len(image_paths)}] Processing {image_path.name}")

        row = process_one_frame(
            image_path=image_path,
            output_dir=output_dir,
            board=board,
            aruco_dict=aruco_dict,
            marker_object_dict=marker_object_dict,
            args=args
        )

        rows.append(row)

        print(
            f"  direct={row.get('direct_charuco', 0)} "
            f"helper={row.get('helper_chosen_charuco', 0)} "
            f"improvement={row.get('improvement', 0)} "
            f"status={row.get('status', '')}"
        )

    csv_path = output_dir / "comparison_flatten_helper_vs_direct.csv"

    fieldnames = [
        "frame",
        "status",
        "direct_markers",
        "direct_charuco",
        "helper_homography_inliers",
        "helper_homography_total_points",
        "flat_raw_markers",
        "flat_raw_charuco",
        "flat_enhanced_markers",
        "flat_enhanced_charuco",
        "helper_chosen_image",
        "helper_chosen_charuco",
        "improvement",
        "saved_npz",
    ]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    improved = [r for r in rows if r.get("improvement", 0) > 0]
    same = [r for r in rows if r.get("improvement", 0) == 0]
    worse = [r for r in rows if r.get("improvement", 0) < 0]

    print()
    print("Finished batch comparison.")
    print()
    print(f"Total frames: {len(rows)}")
    print(f"Helper improved frames: {len(improved)}")
    print(f"Helper same frames: {len(same)}")
    print(f"Helper worse frames: {len(worse)}")
    print()
    print("Saved CSV:")
    print(csv_path)

    if len(improved) > 0:
        print()
        print("Improved frames:")
        for r in improved:
            print(
                f"  {r['frame']}: "
                f"direct={r['direct_charuco']} "
                f"helper={r['helper_chosen_charuco']} "
                f"improvement=+{r['improvement']}"
            )


if __name__ == "__main__":
    main()
    