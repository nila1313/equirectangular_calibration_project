import cv2
import os
import argparse
import csv


def extract_frames(
    video_path,
    output_dir,
    every_n=30,
    start_sec=0.0,
    end_sec=None,
    max_frames=None
):
    """
    Extract frames from a video.

    A_prime_equirectangular = all extracted frames before filtering.
    """

    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        raise ValueError("Could not read FPS from video.")

    duration_sec = total_video_frames / fps

    print("Video information")
    print("-----------------")
    print(f"Video path: {video_path}")
    print(f"FPS: {fps}")
    print(f"Total frames in video: {total_video_frames}")
    print(f"Duration: {duration_sec:.2f} seconds")
    print(f"Extracting every {every_n} frames")

    start_frame = int(start_sec * fps)

    if end_sec is not None:
        end_frame = int(end_sec * fps)
        end_frame = min(end_frame, total_video_frames)
    else:
        end_frame = total_video_frames

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    manifest_path = os.path.join(output_dir, "frames_manifest.csv")

    saved_count = 0
    current_frame_idx = start_frame

    with open(manifest_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)

        writer.writerow([
            "saved_filename",
            "video_frame_index",
            "timestamp_sec"
        ])

        while current_frame_idx < end_frame:
            ret, frame = cap.read()

            if not ret:
                break

            should_save = (current_frame_idx - start_frame) % every_n == 0

            if should_save:
                timestamp_sec = current_frame_idx / fps

                filename = f"frame_{saved_count:05d}.jpg"
                save_path = os.path.join(output_dir, filename)

                success = cv2.imwrite(save_path, frame)

                if success:
                    writer.writerow([
                        filename,
                        current_frame_idx,
                        timestamp_sec
                    ])

                    saved_count += 1

                    print(f"Saved {filename} from video frame {current_frame_idx}")

                if max_frames is not None and saved_count >= max_frames:
                    break

            current_frame_idx += 1

    cap.release()

    print()
    print("Done.")
    print(f"Saved frames: {saved_count}")
    print(f"Output folder: {output_dir}")
    print(f"Manifest saved: {manifest_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract frames from an equirectangular calibration video."
    )

    parser.add_argument(
        "video_path",
        help="Path to input video, for example: videos/calibration_video.mp4"
    )

    parser.add_argument(
        "--output_dir",
        default="frames/A_prime_equirectangular",
        help="Folder where extracted frames will be saved"
    )

    parser.add_argument(
        "--every_n",
        type=int,
        default=30,
        help="Extract one frame every N video frames"
    )

    parser.add_argument(
        "--start_sec",
        type=float,
        default=0.0,
        help="Start extraction from this time in seconds"
    )

    parser.add_argument(
        "--end_sec",
        type=float,
        default=None,
        help="End extraction at this time in seconds"
    )

    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Maximum number of frames to save"
    )

    args = parser.parse_args()

    extract_frames(
        video_path=args.video_path,
        output_dir=args.output_dir,
        every_n=args.every_n,
        start_sec=args.start_sec,
        end_sec=args.end_sec,
        max_frames=args.max_frames
    )


if __name__ == "__main__":
    main()