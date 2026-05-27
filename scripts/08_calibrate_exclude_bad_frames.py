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
        object_points.append(np.asarray(obj, dtype=np.float32).reshape(-1, 3))
        image_points.append(np.asarray(img, dtype=np.float32).reshape(-1, 2))
        frame_names.append(str(name))

    return object_points, image_points, frame_names, image_width, image_height


def select_subset_excluding_frames(frame_names, exclude_frames):
    exclude_set = set(exclude_frames)
    selected_indices = []

    for i, name in enumerate(frame_names):
        if name not in exclude_set:
            selected_indices.append(i)

    return selected_indices


def calibrate_pinhole(object_points_subset, image_points_subset, image_width, image_height):
    image_size = (image_width, image_height)

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points_subset,
        image_points_subset,
        image_size,
        None,
        None
    )

    return rms, camera_matrix, dist_coeffs


def evaluate_all_frames_with_solvepnp(
    object_points_all,
    image_points_all,
    frame_names_all,
    calibration_indices,
    camera_matrix,
    dist_coeffs
):
    calibration_set = set(calibration_indices)

    per_frame_results = []
    all_errors = []
    subset_errors = []
    eval_only_errors = []

    for i, frame_name in enumerate(frame_names_all):
        obj = object_points_all[i].astype(np.float32)
        img = image_points_all[i].astype(np.float32)

        in_subset = i in calibration_set

        if len(obj) < 4:
            per_frame_results.append([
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

        success, rvec, tvec = cv2.solvePnP(
            obj,
            img,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            per_frame_results.append([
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

        projected, _ = cv2.projectPoints(
            obj,
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs
        )

        projected = projected.reshape(-1, 2)

        errors = np.linalg.norm(img - projected, axis=1)

        mean_error = float(np.mean(errors))
        median_error = float(np.median(errors))
        rmse_error = float(np.sqrt(np.mean(errors ** 2)))
        max_error = float(np.max(errors))

        all_errors.extend(errors.tolist())

        if in_subset:
            subset_errors.extend(errors.tolist())
        else:
            eval_only_errors.extend(errors.tolist())

        per_frame_results.append([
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

    return per_frame_results, overall


def save_per_frame_csv(output_dir, per_frame_results):
    csv_path = os.path.join(output_dir, "per_frame_evaluation_on_all_A.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "frame_name",
            "in_calibration_subset",
            "num_points",
            "solvepnp_success",
            "mean_error_px",
            "median_error_px",
            "rmse_error_px",
            "max_error_px"
        ])

        writer.writerows(per_frame_results)

    return csv_path


def save_subset_csv(output_dir, frame_names, image_points, selected_indices, exclude_frames):
    csv_path = os.path.join(output_dir, "calibration_subset_B_frames.csv")

    selected_set = set(selected_indices)
    exclude_set = set(exclude_frames)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "frame_name",
            "in_calibration_subset",
            "excluded",
            "num_charuco_corners"
        ])

        for i, name in enumerate(frame_names):
            writer.writerow([
                name,
                int(i in selected_set),
                int(name in exclude_set),
                len(image_points[i])
            ])

    return csv_path


def save_result_json(
    output_dir,
    rms,
    camera_matrix,
    dist_coeffs,
    frame_names,
    selected_indices,
    exclude_frames,
    overall_errors,
    image_width,
    image_height
):
    json_path = os.path.join(output_dir, "exclude_bad_frames_calibration_result.json")

    result = {
        "model": "pinhole_baseline_exclude_bad_frames",
        "important_note": (
            "This is a diagnostic pinhole baseline. It excludes selected high-error frames "
            "from calibration B, but still evaluates on all valid frames A."
        ),
        "image_width": image_width,
        "image_height": image_height,
        "num_all_valid_frames_A": len(frame_names),
        "num_calibration_frames_B": len(selected_indices),
        "excluded_frames": exclude_frames,
        "calibration_frames_B": [frame_names[i] for i in selected_indices],
        "opencv_calibration_rms_on_B": float(rms),
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
        "evaluation_errors": overall_errors
    }

    with open(json_path, "w") as f:
        json.dump(result, f, indent=4)

    return json_path


def draw_visualizations(
    frames_dir,
    output_vis_dir,
    object_points_all,
    image_points_all,
    frame_names_all,
    selected_indices,
    exclude_frames,
    camera_matrix,
    dist_coeffs
):
    os.makedirs(output_vis_dir, exist_ok=True)

    selected_set = set(selected_indices)
    exclude_set = set(exclude_frames)

    for i, frame_name in enumerate(frame_names_all):
        frame_path = os.path.join(frames_dir, frame_name)
        image = cv2.imread(frame_path)

        if image is None:
            print(f"Warning: could not read image: {frame_path}")
            continue

        obj = object_points_all[i].astype(np.float32)
        detected = image_points_all[i].astype(np.float32)

        success, rvec, tvec = cv2.solvePnP(
            obj,
            detected,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            continue

        projected, _ = cv2.projectPoints(
            obj,
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs
        )

        projected = projected.reshape(-1, 2)
        errors = np.linalg.norm(detected - projected, axis=1)
        mean_error = float(np.mean(errors))

        vis = image.copy()

        for j in range(len(detected)):
            dx, dy = detected[j]
            px, py = projected[j]

            # Green = detected
            cv2.circle(
                vis,
                (int(round(dx)), int(round(dy))),
                5,
                (0, 255, 0),
                2
            )

            # Red = reprojected
            cv2.circle(
                vis,
                (int(round(px)), int(round(py))),
                4,
                (0, 0, 255),
                -1
            )

            # Yellow = error line
            cv2.line(
                vis,
                (int(round(dx)), int(round(dy))),
                (int(round(px)), int(round(py))),
                (0, 255, 255),
                1
            )

        if frame_name in exclude_set:
            status = "EXCLUDED from B, evaluated only"
        elif i in selected_set:
            status = "USED in calibration B"
        else:
            status = "A evaluation only"

        cv2.putText(
            vis,
            f"{frame_name} | {status}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2
        )

        cv2.putText(
            vis,
            f"Mean reprojection error: {mean_error:.2f} px",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2
        )

        cv2.putText(
            vis,
            "Green = detected | Red = reprojected | Yellow = error",
            (30, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2
        )

        output_path = os.path.join(
            output_vis_dir,
            Path(frame_name).stem + "_eval.jpg"
        )

        cv2.imwrite(output_path, vis)


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate on B = A excluding selected bad frames, then evaluate on all A."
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
        default="outputs/subset_calibration/B_exclude_bad_evaluate_all_A"
    )

    parser.add_argument(
        "--exclude_frames",
        nargs="+",
        default=[
            "frame_00102.jpg",
            "frame_00058.jpg",
            "frame_00177.jpg",
            "frame_00176.jpg"
        ],
        help="Frame names to exclude from calibration subset B"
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

    selected_indices = select_subset_excluding_frames(
        frame_names,
        args.exclude_frames
    )

    if len(selected_indices) < 5:
        raise ValueError("Too few frames selected for calibration after exclusions.")

    object_points_B = [object_points[i] for i in selected_indices]
    image_points_B = [image_points[i] for i in selected_indices]

    print("Exclude-bad diagnostic calibration")
    print("----------------------------------")
    print(f"A = all valid frames: {len(frame_names)}")
    print(f"B = A minus excluded frames: {len(selected_indices)}")
    print("Excluded frames:")
    for f in args.exclude_frames:
        print(f"  - {f}")
    print()

    rms, camera_matrix, dist_coeffs = calibrate_pinhole(
        object_points_B,
        image_points_B,
        image_width,
        image_height
    )

    per_frame_results, overall_errors = evaluate_all_frames_with_solvepnp(
        object_points_all=object_points,
        image_points_all=image_points,
        frame_names_all=frame_names,
        calibration_indices=selected_indices,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs
    )

    subset_csv = save_subset_csv(
        args.output_dir,
        frame_names,
        image_points,
        selected_indices,
        args.exclude_frames
    )

    per_frame_csv = save_per_frame_csv(
        args.output_dir,
        per_frame_results
    )

    result_json = save_result_json(
        output_dir=args.output_dir,
        rms=rms,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        frame_names=frame_names,
        selected_indices=selected_indices,
        exclude_frames=args.exclude_frames,
        overall_errors=overall_errors,
        image_width=image_width,
        image_height=image_height
    )

    if args.make_visualizations:
        vis_dir = os.path.join(args.output_dir, "evaluation_visualizations")

        draw_visualizations(
            frames_dir=args.frames_dir,
            output_vis_dir=vis_dir,
            object_points_all=object_points,
            image_points_all=image_points,
            frame_names_all=frame_names,
            selected_indices=selected_indices,
            exclude_frames=args.exclude_frames,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs
        )

    print("Done.")
    print()
    print("Calibration on B = A minus excluded frames")
    print("------------------------------------------")
    print(f"OpenCV RMS on B: {rms:.4f}")
    print()
    print("Evaluation on all A:")
    print(overall_errors["all_valid_frames_A"])
    print()
    print("Evaluation on B:")
    print(overall_errors["calibration_subset_B"])
    print()
    print("Evaluation on excluded / A minus B:")
    print(overall_errors["evaluation_only_A_minus_B"])
    print()
    print("Saved:")
    print(f"1. {result_json}")
    print(f"2. {subset_csv}")
    print(f"3. {per_frame_csv}")

    if args.make_visualizations:
        print(f"4. {os.path.join(args.output_dir, 'evaluation_visualizations')}")


if __name__ == "__main__":
    main()