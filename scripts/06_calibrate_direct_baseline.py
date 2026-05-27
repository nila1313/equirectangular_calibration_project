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
    frame_names = data["frame_names"]

    image_width = int(data["image_width"])
    image_height = int(data["image_height"])

    object_points = []
    image_points = []

    for obj, img in zip(object_points_raw, image_points_raw):
        obj = np.asarray(obj, dtype=np.float32).reshape(-1, 3)
        img = np.asarray(img, dtype=np.float32).reshape(-1, 2)

        object_points.append(obj)
        image_points.append(img)

    frame_names = [str(x) for x in frame_names]

    return object_points, image_points, frame_names, image_width, image_height


def calibrate_pinhole_baseline(object_points, image_points, image_width, image_height):
    """
    Baseline pinhole calibration.

    Important:
    This is a baseline model. For true equirectangular / omnidirectional cameras,
    this may not be the final correct camera model.
    """

    image_size = (image_width, image_height)

    camera_matrix_init = np.array([
        [image_width, 0, image_width / 2],
        [0, image_width, image_height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    dist_coeffs_init = np.zeros((5, 1), dtype=np.float64)

    flags = 0

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        camera_matrix_init,
        dist_coeffs_init,
        flags=flags
    )

    return rms, camera_matrix, dist_coeffs, rvecs, tvecs


def compute_reprojection_errors(
    object_points,
    image_points,
    frame_names,
    camera_matrix,
    dist_coeffs,
    rvecs,
    tvecs
):
    """
    Compute per-frame reprojection error.
    """

    per_frame_results = []

    all_errors = []

    for i in range(len(object_points)):
        obj = object_points[i]
        img = image_points[i]

        projected, _ = cv2.projectPoints(
            obj,
            rvecs[i],
            tvecs[i],
            camera_matrix,
            dist_coeffs
        )

        projected = projected.reshape(-1, 2)

        errors = np.linalg.norm(img - projected, axis=1)

        mean_error = float(np.mean(errors))
        median_error = float(np.median(errors))
        max_error = float(np.max(errors))
        rmse_error = float(np.sqrt(np.mean(errors ** 2)))

        all_errors.extend(errors.tolist())

        per_frame_results.append({
            "frame_name": frame_names[i],
            "num_points": len(img),
            "mean_error_px": mean_error,
            "median_error_px": median_error,
            "max_error_px": max_error,
            "rmse_error_px": rmse_error
        })

    all_errors = np.asarray(all_errors, dtype=np.float64)

    overall = {
        "num_frames": len(object_points),
        "num_total_points": int(len(all_errors)),
        "mean_error_px": float(np.mean(all_errors)),
        "median_error_px": float(np.median(all_errors)),
        "max_error_px": float(np.max(all_errors)),
        "rmse_error_px": float(np.sqrt(np.mean(all_errors ** 2)))
    }

    return per_frame_results, overall


def save_calibration_results(
    output_dir,
    rms,
    camera_matrix,
    dist_coeffs,
    overall_errors,
    image_width,
    image_height
):
    os.makedirs(output_dir, exist_ok=True)

    result_json_path = os.path.join(output_dir, "calibration_result.json")

    result = {
        "model": "pinhole_baseline",
        "note": "This is a baseline calibration. It may not be the final correct model for equirectangular/omnidirectional images.",
        "image_width": image_width,
        "image_height": image_height,
        "opencv_rms": float(rms),
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.reshape(-1).tolist(),
        "overall_reprojection_error": overall_errors
    }

    with open(result_json_path, "w") as f:
        json.dump(result, f, indent=4)

    npz_path = os.path.join(output_dir, "calibration_result.npz")

    np.savez(
        npz_path,
        model="pinhole_baseline",
        image_width=image_width,
        image_height=image_height,
        rms=float(rms),
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs
    )

    return result_json_path, npz_path


def save_per_frame_errors(output_dir, per_frame_results):
    csv_path = os.path.join(output_dir, "per_frame_reprojection_errors.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "frame_name",
            "num_points",
            "mean_error_px",
            "median_error_px",
            "max_error_px",
            "rmse_error_px"
        ])

        for row in per_frame_results:
            writer.writerow([
                row["frame_name"],
                row["num_points"],
                row["mean_error_px"],
                row["median_error_px"],
                row["max_error_px"],
                row["rmse_error_px"]
            ])

    return csv_path


def draw_reprojection_visualizations(
    frames_dir,
    output_vis_dir,
    object_points,
    image_points,
    frame_names,
    camera_matrix,
    dist_coeffs,
    rvecs,
    tvecs
):
    os.makedirs(output_vis_dir, exist_ok=True)

    for i, frame_name in enumerate(frame_names):
        frame_path = os.path.join(frames_dir, frame_name)

        image = cv2.imread(frame_path)

        if image is None:
            print(f"Warning: could not read frame for visualization: {frame_path}")
            continue

        obj = object_points[i]
        detected = image_points[i]

        projected, _ = cv2.projectPoints(
            obj,
            rvecs[i],
            tvecs[i],
            camera_matrix,
            dist_coeffs
        )

        projected = projected.reshape(-1, 2)

        vis = image.copy()

        for j in range(len(detected)):
            dx, dy = detected[j]
            px, py = projected[j]

            # Green = detected ChArUco corner
            cv2.circle(
                vis,
                (int(round(dx)), int(round(dy))),
                5,
                (0, 255, 0),
                2
            )

            # Red = reprojected point from calibration
            cv2.circle(
                vis,
                (int(round(px)), int(round(py))),
                4,
                (0, 0, 255),
                -1
            )

            # Yellow line = reprojection error
            cv2.line(
                vis,
                (int(round(dx)), int(round(dy))),
                (int(round(px)), int(round(py))),
                (0, 255, 255),
                1
            )

        errors = np.linalg.norm(detected - projected, axis=1)
        mean_error = float(np.mean(errors))

        cv2.putText(
            vis,
            "Green = detected | Red = reprojected",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        cv2.putText(
            vis,
            f"{frame_name} | mean reprojection error: {mean_error:.2f} px",
            (30, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        output_path = os.path.join(
            output_vis_dir,
            Path(frame_name).stem + "_reprojection.jpg"
        )

        cv2.imwrite(output_path, vis)


def main():
    parser = argparse.ArgumentParser(
        description="Run baseline pinhole calibration using direct ChArUco detections."
    )

    parser.add_argument(
        "--data_npz",
        default="outputs/direct_calibration_data/direct_calibration_data.npz",
        help="Prepared calibration data from step 05"
    )

    parser.add_argument(
        "--frames_dir",
        default="frames/A_valid_direct_detection",
        help="Folder containing valid original frames"
    )

    parser.add_argument(
        "--output_dir",
        default="outputs/direct_baseline_calibration",
        help="Output folder"
    )

    parser.add_argument(
        "--make_visualizations",
        action="store_true",
        help="Create reprojection visualization images"
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    object_points, image_points, frame_names, image_width, image_height = load_calibration_data(
        args.data_npz
    )

    print("Baseline calibration")
    print("--------------------")
    print(f"Input data: {args.data_npz}")
    print(f"Frames: {len(frame_names)}")
    print(f"Image size: {image_width} x {image_height}")
    print()

    rms, camera_matrix, dist_coeffs, rvecs, tvecs = calibrate_pinhole_baseline(
        object_points,
        image_points,
        image_width,
        image_height
    )

    per_frame_results, overall_errors = compute_reprojection_errors(
        object_points,
        image_points,
        frame_names,
        camera_matrix,
        dist_coeffs,
        rvecs,
        tvecs
    )

    result_json_path, result_npz_path = save_calibration_results(
        output_dir=args.output_dir,
        rms=rms,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        overall_errors=overall_errors,
        image_width=image_width,
        image_height=image_height
    )

    errors_csv_path = save_per_frame_errors(
        output_dir=args.output_dir,
        per_frame_results=per_frame_results
    )

    if args.make_visualizations:
        vis_dir = os.path.join(args.output_dir, "reprojection_visualizations")

        draw_reprojection_visualizations(
            frames_dir=args.frames_dir,
            output_vis_dir=vis_dir,
            object_points=object_points,
            image_points=image_points,
            frame_names=frame_names,
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            rvecs=rvecs,
            tvecs=tvecs
        )

    print("Done.")
    print()
    print("Calibration result")
    print("------------------")
    print(f"OpenCV RMS: {rms:.4f}")
    print()
    print("Camera matrix:")
    print(camera_matrix)
    print()
    print("Distortion coefficients:")
    print(dist_coeffs.reshape(-1))
    print()
    print("Overall reprojection error:")
    print(f"Mean:   {overall_errors['mean_error_px']:.4f} px")
    print(f"Median: {overall_errors['median_error_px']:.4f} px")
    print(f"RMSE:   {overall_errors['rmse_error_px']:.4f} px")
    print(f"Max:    {overall_errors['max_error_px']:.4f} px")
    print()
    print("Saved:")
    print(f"1. {result_json_path}")
    print(f"2. {result_npz_path}")
    print(f"3. {errors_csv_path}")

    if args.make_visualizations:
        print(f"4. {os.path.join(args.output_dir, 'reprojection_visualizations')}")


if __name__ == "__main__":
    main()