import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load Video
cap = cv2.VideoCapture("car.mp4")

# Check if video loaded
if not cap.isOpened():
    print("Error: Could not open video")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)

positions = []
frame_no = 0

while True:

    ret, frame = cap.read()

    if not ret:
        print("Video Finished")
        break

    frame_no += 1

    # Convert frame to HSV
    hsv = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2HSV
    )

    # -----------------------------
    # White Color Detection
    # -----------------------------
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 50, 255])

    mask = cv2.inRange(
        hsv,
        lower_white,
        upper_white
    )

    # Remove noise
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Find contours
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) > 0:

        largest = max(
            contours,
            key=cv2.contourArea
        )

        if cv2.contourArea(largest) > 500:

            x, y, w, h = cv2.boundingRect(
                largest
            )

            cx = int(x + w / 2)
            cy = int(y + h / 2)

            positions.append(
                [frame_no, cx, cy]
            )

            # Draw box
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            # Draw center point
            cv2.circle(
                frame,
                (cx, cy),
                5,
                (0, 0, 255),
                -1
            )

    # Show Tracking
    cv2.imshow(
        "White Car Tracking",
        frame
    )

    # ESC key to exit
    if cv2.waitKey(30) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()

# -----------------------------
# Motion Analysis
# -----------------------------
if len(positions) == 0:
    print("No white car detected!")
    exit()

df = pd.DataFrame(
    positions,
    columns=["Frame", "X", "Y"]
)

df["Time(sec)"] = (
    df["Frame"] / fps
)

x0 = df.iloc[0]["X"]
y0 = df.iloc[0]["Y"]

df["Displacement"] = np.sqrt(
    (df["X"] - x0)**2 +
    (df["Y"] - y0)**2
)

velocity = [0]

for i in range(1, len(df)):

    dx = df.loc[i, "X"] - df.loc[i-1, "X"]
    dy = df.loc[i, "Y"] - df.loc[i-1, "Y"]

    distance = np.sqrt(
        dx**2 + dy**2
    )

    dt = (
        df.loc[i, "Time(sec)"] -
        df.loc[i-1, "Time(sec)"]
    )

    velocity.append(
        distance / dt
    )

df["Velocity(px/sec)"] = velocity

print("\nPOSITION TABLE")
print(df[["Frame", "X", "Y"]])

print("\nVELOCITY TABLE")
print(df[["Frame", "Velocity(px/sec)"]])

# Graph
plt.figure(figsize=(8, 5))

plt.plot(
    df["Time(sec)"],
    df["Displacement"],
    marker="o"
)

plt.xlabel("Time (seconds)")
plt.ylabel("Displacement")
plt.title("Displacement vs Time")
plt.grid(True)

plt.show()