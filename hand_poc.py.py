"""
POC: Real-time hand/fingertip tracking with SAFE/WARNING/DANGER states.
Requirements: Python 3, OpenCV (cv2), numpy
Run: python hand_boundary_poc.py
"""

import cv2
import numpy as np
import time
import math

# ---------- Parameters ----------
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
use_glove_color = False  # set True if subject uses a bright glove (more robust)

# HSV ranges (tweak if needed)
# Skin color (works decently in many indoor settings) - tune to your lighting
skin_lower = np.array([0, 30, 60])
skin_upper = np.array([25, 255, 255])

# Example glove color (bright green) - if using glove set use_glove_color = True
glove_lower = np.array([40, 80, 40])
glove_upper = np.array([90, 255, 255])

# Morphological kernel
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))

# Virtual object: rectangle boundary (x1,y1) top-left, (x2,y2) bottom-right
rect_tl = (int(FRAME_WIDTH*0.6), int(FRAME_HEIGHT*0.3))
rect_br = (int(FRAME_WIDTH*0.9), int(FRAME_HEIGHT*0.7))
rect_color = (200, 200, 200)  # drawn in gray

# Distance thresholds (pixels) - tune to camera/resolution
danger_thresh = 35
warning_thresh = 140

# Hysteresis / debouncing frames
state_history_len = 5

# ---------- Helpers ----------
def nearest_point_on_rect(pt, tl, br):
    """Return the nearest point on (or inside) rectangle to pt."""
    x, y = pt
    x_near = min(max(x, tl[0]), br[0])
    y_near = min(max(y, tl[1]), br[1])
    return (x_near, y_near)

def euclidean(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

# ---------- Capture ----------
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

state_history = []
fps_smooth = 0.0
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # resize for speed (keep ratio)
    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

    # blur to reduce noise
    blur = cv2.GaussianBlur(frame, (7,7), 0)

    # convert to HSV
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)

    # choose color range
    if use_glove_color:
        mask = cv2.inRange(hsv, glove_lower, glove_upper)
    else:
        mask = cv2.inRange(hsv, skin_lower, skin_upper)

    # morphological cleanup
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    fingertip = None
    hand_center = None
    if contours:
        # pick largest contour (likely hand)
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area > 2000:  # small-area filter
            # compute centroid
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"]/M["m00"])
                cy = int(M["m01"]/M["m00"])
                hand_center = (cx, cy)
            # convex hull
            hull = cv2.convexHull(c, returnPoints=True)
            # Choose fingertip estimate: hull point farthest from centroid (or top-most)
            if hand_center is not None and len(hull) > 0:
                max_d = -1
                best_pt = None
                for hp in hull.reshape(-1,2):
                    d = euclidean((hp[0], hp[1]), hand_center)
                    if d > max_d:
                        max_d = d
                        best_pt = (int(hp[0]), int(hp[1]))
                fingertip = best_pt

            # draw contour and hull for visualization
            cv2.drawContours(frame, [c], -1, (0, 180, 0), 1)
            cv2.drawContours(frame, [hull], -1, (0, 255, 255), 1)
            if hand_center:
                cv2.circle(frame, hand_center, 4, (255,0,0), -1)

    # draw virtual rectangle (object)
    cv2.rectangle(frame, rect_tl, rect_br, rect_color, 2)

    # compute distance
    current_state = "SAFE"
    distance = None
    if fingertip is not None:
        # show fingertip
        cv2.circle(frame, fingertip, 8, (0,0,255), -1)
        nearest = nearest_point_on_rect(fingertip, rect_tl, rect_br)
        distance = euclidean(fingertip, nearest)

        # draw line to rectangle
        cv2.line(frame, fingertip, nearest, (255, 0, 255), 1)
        # state decision with thresholds
        if distance <= danger_thresh:
            current_state = "DANGER"
        elif distance <= warning_thresh:
            current_state = "WARNING"
        else:
            current_state = "SAFE"

    else:
        current_state = "SAFE"

    # debouncing / hysteresis using last N frames
    state_history.append(current_state)
    if len(state_history) > state_history_len:
        state_history.pop(0)
    # majority vote
    state = max(set(state_history), key=state_history.count)

    # overlay visuals
    overlay = frame.copy()
    if state == "SAFE":
        text = "SAFE"
        color_text = (0, 200, 0)
    elif state == "WARNING":
        text = "WARNING"
        color_text = (0, 200, 255)
    else:
        text = "DANGER"
        color_text = (0, 0, 255)

    # show state and distance
    cv2.putText(overlay, f"State: {text}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color_text, 2)
    if distance is not None:
        cv2.putText(overlay, f"Distance: {int(distance)} px", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    # big DANGER DANGER warning if in DANGER
    if state == "DANGER":
        # big flashing block
        cv2.putText(overlay, "DANGER DANGER", (int(FRAME_WIDTH*0.05), int(FRAME_HEIGHT*0.15)), cv2.FONT_HERSHEY_DUPLEX, 2.0, (0,0,255), 4)
        # optionally fill rectangle red
        cv2.rectangle(overlay, rect_tl, rect_br, (0,0,255), -1)
        # blend overlay with frame for emphasis
        alpha = 0.35
        frame = cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0)
        # then re-draw the text strongly
        cv2.putText(frame, "DANGER DANGER", (int(FRAME_WIDTH*0.05), int(FRAME_HEIGHT*0.15)), cv2.FONT_HERSHEY_DUPLEX, 2.0, (255,255,255), 3)
    else:
        frame = overlay

    # FPS calc
    now = time.time()
    dt = now - prev_time
    prev_time = now
    fps_inst = 1.0 / dt if dt > 0 else 0.0
    fps_smooth = 0.9*fps_smooth + 0.1*fps_inst
    cv2.putText(frame, f"FPS: {fps_smooth:.1f}", (FRAME_WIDTH-150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.imshow("Hand Boundary POC", frame)
    cv2.imshow("Mask", mask)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    elif key == ord('g'):
        use_glove_color = not use_glove_color
        print("use_glove_color:", use_glove_color)

cap.release()
cv2.destroyAllWindows()
