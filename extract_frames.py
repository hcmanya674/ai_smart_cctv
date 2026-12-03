
import csv
from pathlib import Path
import cv2

VIDEO_ROOT = Path("videos")
FRAME_ROOT = Path("extracted_frames")
METADATA_ROOT = Path("metadata")

FRAME_INTERVAL_SECONDS = 5
SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

FRAME_ROOT.mkdir(parents=True, exist_ok=True)
METADATA_ROOT.mkdir(parents=True, exist_ok=True)


def extract_frames(video_path, camera_name, writer):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open video: {video_path}")
        return 0

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or frame_count <= 0:
        print(f"Invalid video: {video_path}")
        cap.release()
        return 0

    duration = frame_count / fps
    frame_step = max(1, round(fps * FRAME_INTERVAL_SECONDS))

    output_dir = FRAME_ROOT / camera_name / video_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nCamera: {camera_name}")
    print(f"Video: {video_path.name}")
    print(f"Duration: {duration:.1f} seconds")

    saved = 0

    for frame_index in range(0, frame_count, frame_step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        success, frame = cap.read()

        if not success:
            continue

        timestamp = frame_index / fps
        image_path = output_dir / f"frame_{timestamp:09.2f}.jpg"

        if cv2.imwrite(str(image_path), frame):
            writer.writerow([
                camera_name,
                str(video_path),
                timestamp,
                str(image_path)
            ])
            saved += 1

    cap.release()
    print(f"Frames saved: {saved}")
    return saved


def main():
    video_files = sorted(
        path for path in VIDEO_ROOT.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not video_files:
        print("No videos found inside the videos folder.")
        print("Add an MP4, AVI, MOV, or MKV file and try again.")
        return

    metadata_file = METADATA_ROOT / "frames.csv"
    total_frames = 0

    with metadata_file.open(
        "w", newline="", encoding="utf-8"
    ) as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "camera_name",
            "video_path",
            "timestamp_seconds",
            "frame_path"
        ])

        for video_path in video_files:
            camera_name = video_path.parent.name
            total_frames += extract_frames(
                video_path, camera_name, writer
            )

    print("\nFrame extraction complete.")
    print(f"Total frames saved: {total_frames}")
    print(f"Metadata: {metadata_file}")


if __name__ == "__main__":
    main()