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
    charuco_ids_raw = data["charuco_ids"]
    frame_names_raw = data["frame_names"]

    image_width = int(data["image_width"])
    image_height = int(data["image_height"])

    object_points = []
    image_points = []
    charuco_ids = []
    frame_names = []

    for obj, img, ids, name in zip(
        object_points_raw,
        image_points_raw,
        charuco_ids_raw,
        frame_names_raw
    ):
        object_points.append(np.asarray(obj, dtype=np.float32).reshape(-1, 3))
        image_points.append(np.asarray(img, dtype=np.float32).reshape(-1, 2))
        charuco_ids.append(np.asarray(ids, dtype=int).reshape(-1))
        frame_names.append(str(name))

    return object_points, image_points, charuco_ids, frame_names, image_width, image_height


def select_calibration_subset(frame_names, image_points, mode, min_corners):
    selected_indices = []

    if mode == "all":
        selected_indices = list(range(len(frame_names)))

    elif mode == "min_corners":
        for i, points in enumerate(image_points):
            if len(points) >= min_corners:
                selected_indices.append(i)

    else:
        raise ValueError(f"Unknown subset mode: {mode}")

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

    return rms, camera_matrix, dist_coeffs, rvecs, tvecs


def evaluate_all_frames_with_solvepnp(
    object_points_all,
    image_points_all,
    frame_names_all,
    calibration_indices,
    camera_matrix,
    dist_coeffs
):
    calibration_index_set = set(calibration_indices)

    per_frame_results = []
    all_errors = []
    subset_errors = []
    eval_only_errors = []

    for i in range(len(frame_names_all)):
        obj = object_points_all[i].astype(np.float32)
        img = image_points_all[i].astype(np.float32)

        frame_name = frame_names_all[i]
        in_subset = i in calibration_index_set

        if len(obj) < 4:
            per_frame_results.append({
                "frame_name": frame_name,
                "in_calibration_subset": int(in_subset),
                "num_points": len(obj),
                "solvepnp_success": 0,
                "mean_error_px": "",
                "median_error_px": "",
                "rmse_error_px": "",
                "max_error_px": ""
            })
            continue

        success, rvec, tvec = cv2.solvePnP(
            obj,
            img,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            per_frame_results.append({
                "frame_name": frame_name,
                "in_calibration_subset": int(in_subset),
                "num_points": len(obj),
                "solvepnp_success": 0,
                "mean_error_px": "",
                "median_error_px": "",
                "rmse_error_px": "",
                "max_error_px": ""
            })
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

        per_frame_results.append({
            "frame_name": frame_name,
            "in_calibration_subset": int(in_subset),
            "num_points": len(obj),
            "solvepnp_success": 1,
            "mean_error_px": mean_error,
            "median_error_px": median_error,
            "rmse_error_px": rmse_error,
            "max_error_px": max_error
        })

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

        for row in per_frame_results:
            writer.writerow([
                row["frame_name"],
                row["in_calibration_subset"],
                row["num_points"],
                row["solvepnp_success"],
                row["mean_error_px"],
                row["median_error_px"],
                row["rmse_error_px"],
                row["max_error_px"]
            ])

    return csv_path


def save_subset_csv(output_dir, frame_names, image_points, selected_indices):
    csv_path = os.path.join(output_dir, "calibration_subset_B_frames.csv")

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


def save_result_json(
    output_dir,
    subset_name,
    subset_mode,
    min_corners,
    rms,
    camera_matrix,
    dist_coeffs,
    frame_names,
    selected_indices,
    overall_errors,
    image_width,
    image_height
):
    json_path = os.path.join(output_dir, "subset_calibration_result.json")

    selected_frame_names = [frame_names[i] for i in selected_indices]

    result = {
        "model": "pinhole_baseline_subset",
        "important_note": (
            "This is still a pinhole baseline. For true equirectangular or "
            "omnidirectional calibration, this may not be the final correct model."
        ),
        "subset_name": subset_name,
        "subset_mode": subset_mode,
        "min_corners": min_corners,
        "image_width": image_width,
        "image_height": image_height,
        "num_all_valid_frames_A": len(frame_names),
        "num_calibration_frames_B": len(selected_indices),
        "calibration_frames_B": selected_frame_names,
        "opencv_calibration_rms_on_B": float(rms),
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
        "evaluation_errors": overall_errors
    }

    with open(json_path, "w") as f:
        json.dump(result, f, indent=4)

    return json_path


def save_npz(output_dir, camera_matrix, dist_coeffs, selected_indices):
    npz_path = os.path.join(output_dir, "subset_calibration_result.npz")

    np.savez(
        npz_path,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        selected_indices=np.asarray(selected_indices, dtype=int)
    )

    return npz_path


def draw_evaluation_visualizations(
    frames_dir,
    output_vis_dir,
    object_points_all,
    image_points_all,
    frame_names_all,
    selected_indices,
    camera_matrix,
    dist_coeffs
):
    os.makedirs(output_vis_dir, exist_ok=True)

    selected_set = set(selected_indices)

    for i, frame_name in enumerate(frame_names_all):
        frame_path = os.path.join(frames_dir, frame_name)
        image = cv2.imread(frame_path)

        if image is None:
            print(f"Warning: could not read {frame_path}")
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

            # Green = detected point
            cv2.circle(
                vis,
                (int(round(dx)), int(round(dy))),
                5,
                (0, 255, 0),
                2
            )

            # Red = reprojected point
            cv2.circle(
                vis,
                (int(round(px)), int(round(py))),
                4,
                (0, 0, 255),
                -1
            )

            # Yellow line = error
            cv2.line(
                vis,
                (int(round(dx)), int(round(dy))),
                (int(round(px)), int(round(py))),
                (0, 255, 255),
                1
            )

        subset_text = "B calibration subset" if i in selected_set else "A evaluation only"

        cv2.putText(
            vis,
            f"{frame_name} | {subset_text}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        cv2.putText(
            vis,
            f"Mean reprojection error: {mean_error:.2f} px",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        cv2.putText(
            vis,
            "Green = detected | Red = reprojected | Yellow = error",
            (30, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        out_path = os.path.join(
            output_vis_dir,
            Path(frame_name).stem + "_eval.jpg"
        )

        cv2.imwrite(out_path, vis)


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate on subset B and evaluate reprojection error on all valid frames A."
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
        default="outputs/subset_calibration/B_min8_evaluate_all_A"
    )

    parser.add_argument(
        "--subset_name",
        default="B_min8"
    )

    parser.add_argument(
        "--subset_mode",
        default="min_corners",
        choices=["all", "min_corners"]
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

    object_points_all, image_points_all, charuco_ids_all, frame_names_all, image_width, image_height = load_calibration_data(
        args.data_npz
    )

    selected_indices = select_calibration_subset(
        frame_names=frame_names_all,
        image_points=image_points_all,
        mode=args.subset_mode,
        min_corners=args.min_corners
    )

    if len(selected_indices) < 5:
        raise ValueError(
            f"Only {len(selected_indices)} frames selected for calibration. "
            "This is probably too few. Try lowering --min_corners."
        )

    object_points_B = [object_points_all[i] for i in selected_indices]
    image_points_B = [image_points_all[i] for i in selected_indices]

    print("Subset calibration experiment")
    print("-----------------------------")
    print(f"A = all valid direct detections: {len(frame_names_all)} frames")
    print(f"B = calibration subset: {len(selected_indices)} frames")
    print(f"Subset mode: {args.subset_mode}")
    print(f"Minimum corners for B: {args.min_corners}")
    print()

    rms, camera_matrix, dist_coeffs, rvecs_B, tvecs_B = calibrate_pinhole(
        object_points_B,
        image_points_B,
        image_width,
        image_height
    )

    per_frame_results, overall_errors = evaluate_all_frames_with_solvepnp(
        object_points_all=object_points_all,
        image_points_all=image_points_all,
        frame_names_all=frame_names_all,
        calibration_indices=selected_indices,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs
    )

    subset_csv = save_subset_csv(
        args.output_dir,
        frame_names_all,
        image_points_all,
        selected_indices
    )

    per_frame_csv = save_per_frame_csv(
        args.output_dir,
        per_frame_results
    )

    result_json = save_result_json(
        output_dir=args.output_dir,
        subset_name=args.subset_name,
        subset_mode=args.subset_mode,
        min_corners=args.min_corners,
        rms=rms,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        frame_names=frame_names_all,
        selected_indices=selected_indices,
        overall_errors=overall_errors,
        image_width=image_width,
        image_height=image_height
    )

    result_npz = save_npz(
        args.output_dir,
        camera_matrix,
        dist_coeffs,
        selected_indices
    )

    if args.make_visualizations:
        vis_dir = os.path.join(args.output_dir, "evaluation_visualizations")

        draw_evaluation_visualizations(
            frames_dir=args.frames_dir,
            output_vis_dir=vis_dir,
            object_points_all=object_points_all,
            image_points_all=image_points_all,
            frame_names_all=frame_names_all,
            selected_indices=selected_indices,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs
        )

    print("Done.")
    print()
    print("Calibration on B")
    print("----------------")
    print(f"OpenCV RMS on B: {rms:.4f}")
    print()
    print("Evaluation on all A")
    print("-------------------")
    print("All valid frames A:")
    print(overall_errors["all_valid_frames_A"])
    print()
    print("Calibration subset B:")
    print(overall_errors["calibration_subset_B"])
    print()
    print("Evaluation-only A minus B:")
    print(overall_errors["evaluation_only_A_minus_B"])
    print()
    print("Saved:")
    print(f"1. {result_json}")
    print(f"2. {result_npz}")
    print(f"3. {subset_csv}")
    print(f"4. {per_frame_csv}")

    if args.make_visualizations:
        print(f"5. {os.path.join(args.output_dir, 'evaluation_visualizations')}")


if __name__ == "__main__":
    main()