import cv2
import numpy as np
import argparse
from pathlib import Path


clicked_points = []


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


def draw_points(display_image, points):
    image = display_image.copy()

    labels = ["top-left", "top-right", "bottom-right", "bottom-left"]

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

    return image


def mouse_callback(event, x, y, flags, param):
    global clicked_points

    if event == cv2.EVENT_LBUTTONDOWN:
        scale = param["scale"]

        original_x = x / scale
        original_y = y / scale

        clicked_points.append([original_x, original_y])

        print(f"Clicked point {len(clicked_points)}: ({original_x:.1f}, {original_y:.1f})")


def main():
    global clicked_points

    parser = argparse.ArgumentParser()

    parser.add_argument("input_image")
    parser.add_argument("--output_dir", default="outputs/manual_flattened_board")

    parser.add_argument("--output_width", type=int, default=1400)
    parser.add_argument("--output_height", type=int, default=1000)

    parser.add_argument(
        "--max_display_width",
        type=int,
        default=1200,
        help="Only for display window size. Does not change final image quality."
    )

    args = parser.parse_args()

    image = cv2.imread(args.input_image)

    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.input_image}")

    h, w = image.shape[:2]

    scale = min(1.0, args.max_display_width / w)

    display_width = int(w * scale)
    display_height = int(h * scale)

    display_image = cv2.resize(
        image,
        (display_width, display_height),
        interpolation=cv2.INTER_AREA
    )

    print()
    print("Click 4 board corners in this exact order:")
    print("1. top-left corner of the board")
    print("2. top-right corner of the board")
    print("3. bottom-right corner of the board")
    print("4. bottom-left corner of the board")
    print()
    print("After 4 clicks, press ENTER.")
    print("Press q if you want to quit.")
    print()

    window_name = "Click 4 board corners"

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    cv2.setMouseCallback(
        window_name,
        mouse_callback,
        {"scale": scale}
    )

    while True:
        shown = draw_points(display_image, np.array(clicked_points) * scale)

        cv2.imshow(window_name, shown)

        key = cv2.waitKey(20) & 0xFF

        if key == ord("q"):
            print("Quit without saving.")
            cv2.destroyAllWindows()
            return

        if key == 13 or key == 10:
            if len(clicked_points) == 4:
                break
            else:
                print("You need exactly 4 points before pressing ENTER.")

        if len(clicked_points) > 4:
            clicked_points = clicked_points[:4]
            break

    cv2.destroyAllWindows()

    src_points = np.array(clicked_points, dtype=np.float32)

    dst_points = np.array([
        [0, 0],
        [args.output_width - 1, 0],
        [args.output_width - 1, args.output_height - 1],
        [0, args.output_height - 1]
    ], dtype=np.float32)

    H = cv2.getPerspectiveTransform(src_points, dst_points)

    flattened = cv2.warpPerspective(
        image,
        H,
        (args.output_width, args.output_height),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    enhanced = enhance_image(flattened)

    overlay = image.copy()

    for i, point in enumerate(src_points):
        x, y = int(point[0]), int(point[1])
        cv2.circle(overlay, (x, y), 10, (0, 0, 255), -1)
        cv2.putText(
            overlay,
            str(i + 1),
            (x + 12, y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 0, 255),
            3
        )

    cv2.polylines(
        overlay,
        [src_points.astype(np.int32)],
        isClosed=True,
        color=(0, 255, 0),
        thickness=3
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    input_name = Path(args.input_image).stem

    overlay_path = output_dir / f"{input_name}_manual_clicked_corners.jpg"
    raw_path = output_dir / f"{input_name}_manual_flattened_raw.jpg"
    enhanced_path = output_dir / f"{input_name}_manual_flattened_enhanced.jpg"

    cv2.imwrite(str(overlay_path), overlay)
    cv2.imwrite(str(raw_path), flattened)
    cv2.imwrite(str(enhanced_path), enhanced)

    print()
    print("Saved clicked-corner overlay:")
    print(overlay_path)

    print()
    print("Saved manually flattened raw image:")
    print(raw_path)

    print()
    print("Saved manually flattened enhanced image:")
    print(enhanced_path)


if __name__ == "__main__":
    main()