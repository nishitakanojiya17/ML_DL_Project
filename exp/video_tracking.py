import cv2
import numpy as np

# -----------------------------
# Load Video
# -----------------------------
cap = cv2.VideoCapture('car.mp4')

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

# Read first frame
ret, old_frame = cap.read()

if not ret:
    print("Error: Cannot read video")
    exit()

# Convert to grayscale
old_gray = cv2.cvtColor(
    old_frame,
    cv2.COLOR_BGR2GRAY
)

# -----------------------------
# Variables for mouse click
# -----------------------------
point_selected = False
point = ()
p0 = None


# Mouse click function
def select_point(event, x, y, flags, params):
    global point, point_selected, p0

    if event == cv2.EVENT_LBUTTONDOWN:
        point = (x, y)
        point_selected = True

        p0 = np.array(
            [[[x, y]]],
            dtype=np.float32
        )


# Window for selecting point
cv2.namedWindow("Select White Car")
cv2.setMouseCallback(
    "Select White Car",
    select_point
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

# Create mask for trajectory
mask = np.zeros_like(old_frame)

# -----------------------------
# Main Loop
# -----------------------------
while True:

    ret, frame = cap.read()

    if not ret:
        print("Video Ended")
        break

    frame_gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    # Start tracking only after click
    if point_selected:

        # Optical Flow
        p1, st, err = cv2.calcOpticalFlowPyrLK(
            old_gray,
            frame_gray,
            p0,
            None,
            **lk_params
        )

        if p1 is not None:

            good_new = p1[st == 1]
            good_old = p0[st == 1]

            for new, old in zip(
                    good_new,
                    good_old):

                a, b = new.ravel()
                c, d = old.ravel()

                a, b = int(a), int(b)
                c, d = int(c), int(d)

                # Draw trajectory line
                cv2.line(
                    mask,
                    (a, b),
                    (c, d),
                    (0, 255, 0),
                    2
                )

                # Draw tracking point
                cv2.circle(
                    frame,
                    (a, b),
                    6,
                    (0, 0, 255),
                    -1
                )

            # Merge frame and mask
            img = cv2.add(
                frame,
                mask
            )

            # Update tracking point
            old_gray = frame_gray.copy()
            p0 = good_new.reshape(
                -1,
                1,
                2
            )

        else:
            img = frame

    else:
        img = frame

        cv2.putText(
            img,
            "Click on WHITE CAR to Track",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

    # Show output
    cv2.imshow(
        "Select White Car",
        img
    )

    # ESC to exit
    key = cv2.waitKey(30) & 0xFF

    if key == 27:
        break

# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()