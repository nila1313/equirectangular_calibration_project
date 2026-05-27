import cv2
import numpy as np
import os
import csv
import json
import argparse
from pathlib import Path


def load_calibration_data(data_npz):
    data = np.load(data_npz, allow_pickle=True)

    object_points_raw = data["object_points"]
    image_points_raw = data["image_points"]
    frame_names_raw = data["frame_names"]

    image_width = int(data["image_width"])
    image_height = int(data["image_height"])

    object_points = []
    image_points = []
    frame_names = []

    for obj, img, name in zip(object_points_raw, image_points_raw, frame_names_raw):
        obj = np.asarray(obj, dtype=np.float64).reshape(-1, 1, 3)
        img = np.asarray(img, dtype=np.float64).reshape(-1, 1, 2)

        object_points.append(obj)
        image_points.append(img)
        frame_names.append(str(name))

    return object_points, image_points, frame_names, image_width, image_height


def select_subset(image_points, min_corners):
    selected = []

    for i, pts in enumerate(image_points):
        if len(pts) >= min_corners:
            selected.append(i)

    return selected


def calibrate_fisheye(object_points_B, image_points_B, image_width, image_height):
    image_size = (image_width, image_height)

    K = np.array([
        [image_width / 2.0, 0.0, image_width / 2.0],
        [0.0, image_width / 2.0, image_height / 2.0],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)

    D = np.zeros((4, 1), dtype=np.float64)

    flags = (
        cv2.fisheye.CALIB_USE_INTRINSIC_GUESS
        + cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC
        + cv2.fisheye.CALIB_FIX_SKEW
    )

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        200,
        1e-7
    )

    rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
        object_points_B,
        image_points_B,
        image_size,
        K,
        D,
        None,
        None,
        flags,
        criteria
    )

    return rms, K, D, rvecs, tvecs


def estimate_pose_fisheye(obj, img, K, D):
    """
    Estimate pose for one frame using fisheye model.

    First try cv2.fisheye.solvePnP if available.
    If not available, undistort image points and use normal solvePnP
    in normalized coordinates.
    """

    if hasattr(cv2.fisheye, "solvePnP"):
        success, rvec, tvec = cv2.fisheye.solvePnP(
            obj,
            img,
            K,
            D,
            None,
            None,
            False,
            cv2.SOLVEPNP_ITERATIVE
        )

        return success, rvec, tvec

    undistorted = cv2.fisheye.undistortPoints(img, K, D)

    K_identity = np.eye(3, dtype=np.float64)
    dist_none = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        obj,
        undistorted,
        K_identity,
        dist_none,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    return success, rvec, tvec


def evaluate_all_frames(object_points, image_points, frame_names, selected_indices, K, D):
    selected_set = set(selected_indices)

    per_frame = []
    all_errors = []
    subset_errors = []
    eval_only_errors = []

    for i, frame_name in enumerate(frame_names):
        obj = object_points[i]
        img = image_points[i]
        in_subset = i in selected_set

        if len(obj) < 4:
            per_frame.append([
                frame_name,
                int(in_subset),
                len(obj),
                0,
                "",
                "",
                "",
                ""
            ])
            continue

        success, rvec, tvec = estimate_pose_fisheye(obj, img, K, D)

        if not success:
            per_frame.append([
                frame_name,
                int(in_subset),
                len(obj),
                0,
                "",
                "",
                "",
                ""
            ])
            continue

        projected, _ = cv2.fisheye.projectPoints(
            obj,
            rvec,
            tvec,
            K,
            D
        )

        projected = projected.reshape(-1, 2)
        detected = img.reshape(-1, 2)

        errors = np.linalg.norm(detected - projected, axis=1)

        mean_error = float(np.mean(errors))
        median_error = float(np.median(errors))
        rmse_error = float(np.sqrt(np.mean(errors ** 2)))
        max_error = float(np.max(errors))

        all_errors.extend(errors.tolist())

        if in_subset:
            subset_errors.extend(errors.tolist())
        else:
            eval_only_errors.extend(errors.tolist())

        per_frame.append([
            frame_name,
            int(in_subset),
            len(obj),
            1,
            mean_error,
            median_error,
            rmse_error,
            max_error
        ])

    def summarize(errors):
        if len(errors) == 0:
            return {
                "num_points": 0,
                "mean_error_px": None,
                "median_error_px": None,
                "rmse_error_px": None,
                "max_error_px": None
            }

        arr = np.asarray(errors, dtype=np.float64)

        return {
            "num_points": int(len(arr)),
            "mean_error_px": float(np.mean(arr)),
            "median_error_px": float(np.median(arr)),
            "rmse_error_px": float(np.sqrt(np.mean(arr ** 2))),
            "max_error_px": float(np.max(arr))
        }

    overall = {
        "all_valid_frames_A": summarize(all_errors),
        "calibration_subset_B": summarize(subset_errors),
        "evaluation_only_A_minus_B": summarize(eval_only_errors)
    }

    return per_frame, overall


def save_per_frame_csv(output_dir, per_frame):
    csv_path = os.path.join(output_dir, "per_frame_fisheye_evaluation_on_all_A.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "frame_name",
            "in_calibration_subset",
            "num_points",
            "pose_success",
            "mean_error_px",
            "median_error_px",
            "rmse_error_px",
            "max_error_px"
        ])

        writer.writerows(per_frame)

    return csv_path


def save_subset_csv(output_dir, frame_names, image_points, selected_indices):
    csv_path = os.path.join(output_dir, "fisheye_calibration_subset_B_frames.csv")

    selected_set = set(selected_indices)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "frame_name",
            "in_calibration_subset",
            "num_charuco_corners"
        ])

        for i, name in enumerate(frame_names):
            writer.writerow([
                name,
                int(i in selected_set),
                len(image_points[i])
            ])

    return csv_path


def save_result_json(output_dir, rms, K, D, overall, frame_names, selected_indices, image_width, image_height):
    json_path = os.path.join(output_dir, "fisheye_calibration_result.json")

    result = {
        "model": "opencv_fisheye_baseline",
        "important_note": (
            "This is a fisheye baseline. If the input frames are already true "
            "equirectangular projections, this may still not be the final correct model."
        ),
        "image_width": image_width,
        "image_height": image_height,
        "num_all_valid_frames_A": len(frame_names),
        "num_calibration_frames_B": len(selected_indices),
        "calibration_frames_B": [frame_names[i] for i in selected_indices],
        "opencv_fisheye_rms_on_B": float(rms),
        "K": K.tolist(),
        "D": D.reshape(-1).tolist(),
        "evaluation_errors": overall
    }

    with open(json_path, "w") as f:
        json.dump(result, f, indent=4)

    npz_path = os.path.join(output_dir, "fisheye_calibration_result.npz")

    np.savez(
        npz_path,
        model="opencv_fisheye_baseline",
        K=K,
        D=D,
        selected_indices=np.asarray(selected_indices, dtype=int),
        image_width=image_width,
        image_height=image_height
    )

    return json_path, npz_path


def draw_visualizations(frames_dir, output_vis_dir, object_points, image_points, frame_names, selected_indices, K, D):
    os.makedirs(output_vis_dir, exist_ok=True)

    selected_set = set(selected_indices)

    for i, frame_name in enumerate(frame_names):
        frame_path = os.path.join(frames_dir, frame_name)
        image = cv2.imread(frame_path)

        if image is None:
            print(f"Warning: could not read frame: {frame_path}")
            continue

        obj = object_points[i]
        img = image_points[i]

        success, rvec, tvec = estimate_pose_fisheye(obj, img, K, D)

        if not success:
            continue

        projected, _ = cv2.fisheye.projectPoints(obj, rvec, tvec, K, D)

        projected = projected.reshape(-1, 2)
        detected = img.reshape(-1, 2)

        errors = np.linalg.norm(detected - projected, axis=1)
        mean_error = float(np.mean(errors))

        vis = image.copy()

        for j in range(len(detected)):
            dx, dy = detected[j]
            px, py = projected[j]

            cv2.circle(vis, (int(round(dx)), int(round(dy))), 5, (0, 255, 0), 2)
            cv2.circle(vis, (int(round(px)), int(round(py))), 4, (0, 0, 255), -1)
            cv2.line(
                vis,
                (int(round(dx)), int(round(dy))),
                (int(round(px)), int(round(py))),
                (0, 255, 255),
                1
            )

        subset_text = "B fisheye calibration subset" if i in selected_set else "A evaluation only"

        cv2.putText(
            vis,
            f"{frame_name} | {subset_text}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2
        )

        cv2.putText(
            vis,
            f"Mean fisheye reprojection error: {mean_error:.2f} px",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2
        )

        cv2.putText(
            vis,
            "Green = detected | Red = fisheye reprojected | Yellow = error",
            (30, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

        output_path = os.path.join(
            output_vis_dir,
            Path(frame_name).stem + "_fisheye_eval.jpg"
        )

        cv2.imwrite(output_path, vis)


def main():
    parser = argparse.ArgumentParser(
        description="OpenCV fisheye calibration on subset B, evaluated on all valid frames A."
    )

    parser.add_argument(
        "--data_npz",
        default="outputs/direct_calibration_data/direct_calibration_data.npz"
    )

    parser.add_argument(
        "--frames_dir",
        default="frames/A_valid_direct_detection"
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/fisheye_calibration/B_min8_evaluate_all_A"
    )

    parser.add_argument(
        "--min_corners",
        type=int,
        default=8
    )

    parser.add_argument(
        "--make_visualizations",
        action="store_true"
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    object_points, image_points, frame_names, image_width, image_height = load_calibration_data(
        args.data_npz
    )

    selected_indices = select_subset(image_points, args.min_corners)

    if len(selected_indices) < 5:
        raise ValueError(
            f"Only {len(selected_indices)} frames selected. "
            "Try lowering --min_corners."
        )

    object_points_B = [object_points[i] for i in selected_indices]
    image_points_B = [image_points[i] for i in selected_indices]

    print("Fisheye calibration experiment")
    print("------------------------------")
    print(f"A = all valid direct detections: {len(frame_names)} frames")
    print(f"B = frames with at least {args.min_corners} corners: {len(selected_indices)} frames")
    print(f"Image size: {image_width} x {image_height}")
    print()

    rms, K, D, rvecs, tvecs = calibrate_fisheye(
        object_points_B,
        image_points_B,
        image_width,
        image_height
    )

    per_frame, overall = evaluate_all_frames(
        object_points,
        image_points,
        frame_names,
        selected_indices,
        K,
        D
    )

    per_frame_csv = save_per_frame_csv(args.output_dir, per_frame)
    subset_csv = save_subset_csv(args.output_dir, frame_names, image_points, selected_indices)
    result_json, result_npz = save_result_json(
        args.output_dir,
        rms,
        K,
        D,
        overall,
        frame_names,
        selected_indices,
        image_width,
        image_height
    )

    if args.make_visualizations:
        vis_dir = os.path.join(args.output_dir, "fisheye_evaluation_visualizations")

        draw_visualizations(
            args.frames_dir,
            vis_dir,
            object_points,
            image_points,
            frame_names,
            selected_indices,
            K,
            D
        )

    print("Done.")
    print()
    print("Fisheye calibration on B")
    print("------------------------")
    print(f"OpenCV fisheye RMS on B: {rms:.4f}")
    print()
    print("K:")
    print(K)
    print()
    print("D:")
    print(D.reshape(-1))
    print()
    print("Evaluation on all A:")
    print(overall["all_valid_frames_A"])
    print()
    print("Evaluation on B:")
    print(overall["calibration_subset_B"])
    print()
    print("Evaluation on A minus B:")
    print(overall["evaluation_only_A_minus_B"])
    print()
    print("Saved:")
    print(f"1. {result_json}")
    print(f"2. {result_npz}")
    print(f"3. {subset_csv}")
    print(f"4. {per_frame_csv}")

    if args.make_visualizations:
        print(f"5. {os.path.join(args.output_dir, 'fisheye_evaluation_visualizations')}")


if __name__ == "__main__":
    main()
    