import cv2
import numpy as np
import argparse
from pathlib import Path


def find_npz_file(path):
    path = Path(path)

    if path.is_file() and path.suffix == ".npz":
        return path

    if path.is_dir():
        npz_files = list(path.rglob("*.npz"))
        if len(npz_files) == 0:
            raise FileNotFoundError(f"No .npz calibration file found inside: {path}")

        print("Found calibration NPZ files:")
        for f in npz_files:
            print(" ", f)

        return npz_files[0]

    raise FileNotFoundError(f"Calibration path does not exist: {path}")


def load_fisheye_calibration(calibration_path):
    npz_path = find_npz_file(calibration_path)

    print()
    print("Using calibration file:")
    print(npz_path)
    print()

    data = np.load(npz_path)

    print("Available keys in calibration file:")
    print(list(data.keys()))
    print()

    possible_K_names = [
        "K",
        "camera_matrix",
        "cameraMatrix",
        "mtx",
        "intrinsic_matrix"
    ]

    possible_D_names = [
        "D",
        "dist_coeffs",
        "distCoeffs",
        "distortion_coefficients",
        "dist"
    ]

    K = None
    D = None

    for name in possible_K_names:
        if name in data:
            K = data[name]
            print(f"Found camera matrix using key: {name}")
            break

    for name in possible_D_names:
        if name in data:
            D = data[name]
            print(f"Found distortion coefficients using key: {name}")
            break

    if K is None:
        raise KeyError("Could not find camera matrix K in the calibration file.")

    if D is None:
        raise KeyError("Could not find distortion coefficients D in the calibration file.")

    K = np.asarray(K, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64).reshape(-1, 1)

    if D.shape[0] > 4:
        print("D has more than 4 values. Taking first 4 values for OpenCV fisheye.")
        D = D[:4]

    print()
    print("Camera matrix K:")
    print(K)

    print()
    print("Fisheye distortion D:")
    print(D.ravel())
    print()

    return K, D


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


def crop_black_border(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = gray > 8

    coords = cv2.findNonZero(mask.astype(np.uint8))

    if coords is None:
        return image

    x, y, w, h = cv2.boundingRect(coords)

    return image[y:y+h, x:x+w]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("input_image")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output_dir", default="outputs/undistorted_one_frame")

    parser.add_argument(
        "--balance",
        type=float,
        default=0.0,
        help="0 = crop more but straighter/nicer, 1 = keep more image but more border"
    )

    parser.add_argument(
        "--fov_scale",
        type=float,
        default=1.0,
        help="Increase slightly if image is too zoomed, e.g. 1.1"
    )

    parser.add_argument(
        "--crop_black",
        action="store_true",
        help="Crop black border after undistortion"
    )

    args = parser.parse_args()

    image = cv2.imread(args.input_image)

    if image is None:
        raise FileNotFoundError(f"Could not read input image: {args.input_image}")

    h, w = image.shape[:2]
    image_size = (w, h)

    K, D = load_fisheye_calibration(args.calibration)

    new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        K,
        D,
        image_size,
        np.eye(3),
        balance=args.balance,
        fov_scale=args.fov_scale
    )

    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K,
        D,
        np.eye(3),
        new_K,
        image_size,
        cv2.CV_16SC2
    )

    undistorted = cv2.remap(
        image,
        map1,
        map2,
        interpolation=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT
    )

    if args.crop_black:
        undistorted = crop_black_border(undistorted)

    enhanced = enhance_image(undistorted)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_name = Path(args.input_image).stem

    raw_path = output_dir / f"{input_name}_fisheye_undistorted.jpg"
    enhanced_path = output_dir / f"{input_name}_fisheye_undistorted_enhanced.jpg"

    cv2.imwrite(str(raw_path), undistorted)
    cv2.imwrite(str(enhanced_path), enhanced)

    print()
    print("Saved undistorted frame:")
    print(raw_path)

    print()
    print("Saved enhanced undistorted frame:")
    print(enhanced_path)


if __name__ == "__main__":
    main()