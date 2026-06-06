import cv2
import numpy as np

# -----------------------------
# Load Video
# -----------------------------
cap = cv2.VideoCapture("car.mp4")

# Check video loaded
if not cap.isOpened():
    print("ERROR: car.mp4 not found!")
    exit()

# Read first frame
ret, old_frame = cap.read()

if not ret:
    print("ERROR: Could not read first frame!")
    exit()

print("Video Loaded Successfully")

# Show first frame
cv2.imshow("First Frame", old_frame)
cv2.waitKey(2000)

# -----------------------------
# Select ROI
# -----------------------------
roi = cv2.selectROI(
    "Select White Car",
    old_frame,
    False
)

print("Selected ROI:", roi)

x, y, w, h = roi

# If no selection
if w == 0 or h == 0:
    print("No car selected!")
    exit()

cv2.destroyAllWindows()

print("Tracking Starting...")