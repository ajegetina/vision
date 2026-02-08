"""
Shows the IPM source region on the original camera view.
This helps you know where to place the checkerboard.
"""
import cv2
import numpy as np

FRAME_WIDTH, FRAME_HEIGHT = 1280, 800

# Current IPM parameters
src_margin = 0
roi_top = 90
bottom_crop = 260

# Open video and get a frame
cap = cv2.VideoCapture('dashboard-recording.mp4')
cap.set(cv2.CAP_PROP_POS_FRAMES, 100)
ret, frame = cap.read()
cap.release()

if not ret:
    print("Could not read video")
    exit()

frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
height, width = frame.shape[:2]

# Calculate the source region
effective_bottom = height - bottom_crop  # 800 - 260 = 540
top_y = (height // 2) + roi_top           # 400 + 90 = 490

# Draw the source region (where IPM samples from)
pts = np.array([
    [src_margin, top_y],
    [width - src_margin, top_y],
    [width - 50, effective_bottom],
    [50, effective_bottom],
], np.int32)

overlay = frame.copy()
cv2.fillPoly(overlay, [pts], (0, 255, 0))
frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
cv2.polylines(frame, [pts], True, (0, 255, 0), 3)

# Add labels
cv2.putText(frame, "GREEN = IPM Source Region", (10, 30),
           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
cv2.putText(frame, "Place checkerboard HERE", (10, 60),
           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
cv2.putText(frame, f"Region: y={top_y} to y={effective_bottom}", (10, 90),
           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

cv2.imshow("IPM Source Region", frame)
print("\nThe GREEN highlighted area is where the IPM samples from.")
print("Place your checkerboard in this region for scale calibration.")
print("\nPress any key to close...")
cv2.waitKey(0)
cv2.destroyAllWindows()
