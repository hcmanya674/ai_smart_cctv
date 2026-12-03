
import pandas as pd
import math
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

INPUT_CSV = Path("metadata/movement_data.csv")
OUTPUT_CSV = Path("metadata/events.csv")

OUTPUT_CSV.parent.mkdir(exist_ok=True)

# Minimum observations required to analyze a track
MIN_OBSERVATIONS = 5

# Provisional stationary threshold (pixels per second)
STATIONARY_THRESHOLD = 5.0

# High-movement thresholds based on the 90th percentile
HIGH_MOVEMENT_THRESHOLDS = {
    "person": 161.31,
    "car": 131.19,
    "truck": 167.43,
    "handbag": 153.21
}

# Ignore ambiguous labels
VALID_CLASSES = ["person", "car", "truck", "handbag"]


# ==========================================
# LOAD MOVEMENT DATA
# ==========================================

print("\nLoading movement data...")

df = pd.read_csv(INPUT_CSV)

df = df[df["object_class"].isin(VALID_CLASSES)].copy()

events = []

# Each camera, video, object class and track
# is analyzed independently.

group_columns = [
    "camera_name",
    "video_name",
    "object_class",
    "track_id"
]

print("Analyzing object tracks...")


# ==========================================
# EVENT DETECTION
# ==========================================

for group_key, track in df.groupby(group_columns):

    camera_name, video_name, object_class, track_id = group_key

    track = track.sort_values("timestamp")

    # Ignore tracks with insufficient observations
    if len(track) < MIN_OBSERVATIONS:
        continue

    first = track.iloc[0]
    last = track.iloc[-1]

    start_time = float(first["timestamp"])
    end_time = float(last["timestamp"])

    duration = end_time - start_time

    if duration <= 0:
        continue

    # Starting and ending positions
    start_x = float(first["center_x"])
    start_y = float(first["center_y"])

    end_x = float(last["center_x"])
    end_y = float(last["center_y"])

    # Net displacement
    dx = end_x - start_x
    dy = end_y - start_y

    net_displacement = math.sqrt(dx**2 + dy**2)

    # Average net speed
    average_speed = net_displacement / duration

    # ======================================
    # DETERMINE MOVEMENT CATEGORY
    # ======================================

    if average_speed < STATIONARY_THRESHOLD:

        movement_status = "STATIONARY"

    elif average_speed >= HIGH_MOVEMENT_THRESHOLDS[object_class]:

        movement_status = "HIGH MOVEMENT"

    else:

        movement_status = "MOVING"

    # ======================================
    # DETERMINE MOVEMENT DIRECTION
    # ======================================

    if net_displacement < 10:

        direction = "NO SIGNIFICANT DIRECTION"

    elif abs(dx) >= abs(dy):

        direction = "RIGHT" if dx > 0 else "LEFT"

    else:

        direction = "DOWN" if dy > 0 else "UP"

    # ======================================
    # SAVE EVENT
    # ======================================

    event = {
        "camera_name": camera_name,
        "video_name": video_name,
        "object_class": object_class,
        "track_id": track_id,
        "start_time": round(start_time, 2),
        "end_time": round(end_time, 2),
        "duration_seconds": round(duration, 2),
        "observations": len(track),
        "start_x": round(start_x, 2),
        "start_y": round(start_y, 2),
        "end_x": round(end_x, 2),
        "end_y": round(end_y, 2),
        "net_displacement_pixels": round(net_displacement, 2),
        "average_speed_pixels_per_second": round(average_speed, 2),
        "movement_status": movement_status,
        "direction": direction
    }

    events.append(event)

    print(
        f"{object_class} ID:{track_id} | "
        f"Duration: {duration:.2f}s | "
        f"Speed: {average_speed:.2f}px/s | "
        f"Status: {movement_status} | "
        f"Direction: {direction}"
    )


# ==========================================
# EXPORT EVENTS
# ==========================================

events_df = pd.DataFrame(events)

if not events_df.empty:

    events_df.to_csv(OUTPUT_CSV, index=False)

    print("\n========== EVENT DETECTION SUMMARY ==========")

    print("Total events:", len(events_df))

    print("\nMovement categories:")
    print(events_df["movement_status"].value_counts().to_string())

    print("\nEvents by object:")
    print(events_df["object_class"].value_counts().to_string())

    print("\nSaved to:", OUTPUT_CSV)

else:

    print("\nNo eligible object tracks found.")


print("\n========== EVENT DETECTION COMPLETED ==========")
