import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Load Video
# -----------------------------
cap = cv2.VideoCapture(
    "car.mp4"
)

# Read first frame
ret, old_frame = cap.read()

if not ret:
    print("Unable to read video")
    exit()

# Convert to grayscale
old_gray = cv2.cvtColor(
    old_frame,
    cv2.COLOR_BGR2GRAY
)

# -----------------------------
# Select ROI (White Car)
# -----------------------------
roi = cv2.selectROI(
    "Select White Car",
    old_frame,
    False
)

x, y, w, h = roi
cv2.destroyAllWindows()

# -----------------------------
# Create ROI mask
# -----------------------------
mask_roi = np.zeros_like(
    old_gray
)

mask_roi[
    y:y+h,
    x:x+w
] = 255

# -----------------------------
# Shi-Tomasi Parameters
# -----------------------------
feature_params = dict(
    maxCorners=50,
    qualityLevel=0.3,
    minDistance=7,
    blockSize=7
)

# Detect strongest corners
p0 = cv2.goodFeaturesToTrack(
    old_gray,
    mask=mask_roi,
    **feature_params
)

if p0 is None:
    print("No features detected!")
    exit()

initial_features = len(p0)

print(
    "Initial Features Detected =",
    initial_features
)

# -----------------------------
# Lucas-Kanade Parameters
# -----------------------------
lk_params = dict(
    winSize=(15, 15),
    maxLevel=2,
    criteria=(
        cv2.TERM_CRITERIA_EPS |
        cv2.TERM_CRITERIA_COUNT,
        10,
        0.03
    )
)

# Mask for trajectories
trajectory_mask = np.zeros_like(
    old_frame
)

# Random colors
colors = np.random.randint(
    0,
    255,
    (50, 3)
)

frame_no = 0
retained_features = []

# -----------------------------
# Main Loop
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Video Finished")
        break

    frame_no += 1

    frame_gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Optical Flow
    p1, st, err = cv2.calcOpticalFlowPyrLK(
        old_gray,
        frame_gray,
        p0,
        None,
        **lk_params
    )

    if p1 is None:
        break

    good_new = p1[st == 1]
    good_old = p0[st == 1]

    retained = len(good_new)

    retained_features.append(
        [frame_no, retained]
    )

    # Draw feature tracking
    for i, (new, old) in enumerate(
            zip(good_new, good_old)):

        a, b = new.ravel()
        c, d = old.ravel()

        a, b = int(a), int(b)
        c, d = int(c), int(d)

        trajectory_mask = cv2.line(
            trajectory_mask,
            (a, b),
            (c, d),
            colors[i].tolist(),
            2
        )

        frame = cv2.circle(
            frame,
            (a, b),
            5,
            colors[i].tolist(),
            -1
        )

    output = cv2.add(
        frame,
        trajectory_mask
    )

    # Display feature count
    cv2.putText(
        output,
        f"Retained Features: {retained}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Task 3 - Feature Tracking",
        output
    )

    # Update previous frame
    old_gray = frame_gray.copy()

    p0 = good_new.reshape(
        -1,
        1,
        2
    )

    # ESC key
    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# -----------------------------
# Analysis
# -----------------------------
df = pd.DataFrame(
    retained_features,
    columns=[
        "Frame",
        "Features Retained"
    ]
)

df["Features Lost"] = (
    initial_features -
    df["Features Retained"]
)

print("\nFeature Tracking Summary")
print(df)

# Save CSV
df.to_csv(
    "FeatureTrackingReport.csv",
    index=False
)

# -----------------------------
# Plot Graph
# -----------------------------
plt.figure(figsize=(8, 5))

plt.plot(
    df["Frame"],
    df["Features Retained"],
    marker="o"
)

plt.xlabel("Frame Number")
plt.ylabel("Features Retained")
plt.title(
    "Feature Retention Across Frames"
)

plt.grid(True)
plt.show()