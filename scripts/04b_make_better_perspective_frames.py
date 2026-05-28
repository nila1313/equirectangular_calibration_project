import cv2
import numpy as np
import argparse
from pathlib import Path


def equirectangular_to_perspective(
    image,
    fov=120,
    yaw=0,
    pitch=0,
    out_width=1200,
    out_height=800,
    input_hfov=180,
    input_vfov=180
):
    """
    Converts an equirectangular / omnidirectional image
    into a normal-looking perspective image.
    """

    h, w = image.shape[:2]

    if fov >= 180:
        raise ValueError("FOV must be smaller than 180 degrees.")

    fov_rad = np.deg2rad(fov)
    yaw_rad = np.deg2rad(yaw)
    pitch_rad = np.deg2rad(pitch)

    input_hfov_rad = np.deg2rad(input_hfov)
    input_vfov_rad = np.deg2rad(input_vfov)

    half_input_hfov = input_hfov_rad / 2.0
    half_input_vfov = input_vfov_rad / 2.0

    focal = out_width / (2.0 * np.tan(fov_rad / 2.0))

    x = np.arange(out_width) - (out_width - 1) / 2.0
    y = np.arange(out_height) - (out_height - 1) / 2.0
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

    valid = (
        (longitude >= -half_input_hfov) &
        (longitude <= half_input_hfov) &
        (latitude >= -half_input_vfov) &
        (latitude <= half_input_vfov)
    )

    map_x = ((longitude + half_input_hfov) / input_hfov_rad) * (w - 1)
    map_y = ((half_input_vfov - latitude) / input_vfov_rad) * (h - 1)

    map_x = map_x.astype(np.float32)
    map_y = map_y.astype(np.float32)

    perspective = cv2.remap(
        image,
        map_x,
        map_y,
        interpolation=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    perspective[~valid] = 0

    return perspective


def enhance_image(image):
    """
    Makes the output frame visually clearer.
    This does three small improvements:
    1. improves contrast
    2. sharpens edges slightly
    3. keeps marker borders clearer
    """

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
        1.35,
        blurred,
        -0.35,
        0
    )

    return sharpened


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("input_image")
    parser.add_argument("--output_dir", default="outputs/better_perspective_one_frame")

    parser.add_argument("--fov", type=float, default=120)
    parser.add_argument("--yaw", type=float, default=0)
    parser.add_argument("--pitch", type=float, default=0)

    parser.add_argument("--width", type=int, default=1200)
    parser.add_argument("--height", type=int, default=800)

    parser.add_argument("--input_hfov", type=float, default=180)
    parser.add_argument("--input_vfov", type=float, default=180)

    args = parser.parse_args()

    image = cv2.imread(args.input_image)

    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.input_image}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    perspective = equirectangular_to_perspective(
        image,
        fov=args.fov,
        yaw=args.yaw,
        pitch=args.pitch,
        out_width=args.width,
        out_height=args.height,
        input_hfov=args.input_hfov,
        input_vfov=args.input_vfov
    )

    enhanced = enhance_image(perspective)

    input_name = Path(args.input_image).stem

    raw_output_path = output_dir / f"{input_name}_perspective_raw.jpg"
    enhanced_output_path = output_dir / f"{input_name}_perspective_enhanced.jpg"

    cv2.imwrite(str(raw_output_path), perspective)
    cv2.imwrite(str(enhanced_output_path), enhanced)

    print("Saved raw perspective frame:")
    print(raw_output_path)

    print("Saved enhanced perspective frame:")
    print(enhanced_output_path)


if __name__ == "__main__":
    main()