"""
STAGE 1 - Gaze Ratio Verification
===================================
GOAL:
  Before moving any pointer, we must confirm that our gaze ratio numbers
  are STABLE and MEANINGFUL. If the ratio does not change when you look
  left vs right, nothing downstream will ever work.

WHY THIS MATTERS:
  Raw landmark x/y values change when you move your HEAD, not just your eyes.
  A gaze RATIO (iris position divided by eye width) cancels out head movement
  because both the iris and the eye corners move together when the head moves.

HOW GAZE RATIO IS CALCULATED:
  - Left eye corners : landmark 33 (outer-left) and 133 (inner-right)
  - Right eye corners: landmark 362 (inner-left) and 263 (outer-right)
  - Iris center      : landmark 468 (left), 473 (right)

  ratio = (iris_x - eye_left_x) / (eye_right_x - eye_left_x)

  ratio ~ 0.0  --> looking far left
  ratio ~ 0.5  --> looking center
  ratio ~ 1.0  --> looking far right

  NOTE: MediaPipe image coords have x=0 at the LEFT of the image.
        The webcam feed is usually MIRRORED, so "looking left on screen"
        may mean a higher x value. We handle that with (1 - ratio).
"""

import cv2
import mediapipe as mp
import numpy as np

# ── MediaPipe setup ──────────────────────────────────────────────────────────
mp_face_mesh = mp.solutions.face_mesh
mp_drawing   = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Landmark indices (MediaPipe Face Mesh 478-point model with iris)
# Eye corners
L_EYE_LEFT   = 33    # outer corner of left eye  (your left, camera's right)
L_EYE_RIGHT  = 133   # inner corner of left eye
R_EYE_LEFT   = 362   # inner corner of right eye
R_EYE_RIGHT  = 263   # outer corner of right eye

# Iris centers (only available when refine_landmarks=True)
L_IRIS_CENTER = 468
R_IRIS_CENTER = 473

# Vertical eye edges (for vertical gaze later)
L_EYE_TOP = 159
L_EYE_BOT = 145
R_EYE_TOP = 386
R_EYE_BOT = 374


def get_gaze_ratios(landmarks, img_w, img_h):
    """
    Calculate horizontal gaze ratio for both eyes.

    Returns:
        left_ratio  : float 0.0-1.0  (0=left, 1=right)
        right_ratio : float 0.0-1.0
        avg_ratio   : float  (average of both, more stable)
    """
    def landmark_px(idx):
        """Convert normalized landmark to pixel coordinates."""
        lm = landmarks.landmark[idx]
        return int(lm.x * img_w), int(lm.y * img_h)

    # ── Left eye ────────────────────────────────────────
    l_left_x,  _ = landmark_px(L_EYE_LEFT)
    l_right_x, _ = landmark_px(L_EYE_RIGHT)
    l_iris_x,  _ = landmark_px(L_IRIS_CENTER)

    l_eye_width = l_right_x - l_left_x
    if l_eye_width <= 0:
        left_ratio = 0.5  # fallback: eye not visible
    else:
        left_ratio = (l_iris_x - l_left_x) / l_eye_width

    # ── Right eye ────────────────────────────────────────
    r_left_x,  _ = landmark_px(R_EYE_LEFT)
    r_right_x, _ = landmark_px(R_EYE_RIGHT)
    r_iris_x,  _ = landmark_px(R_IRIS_CENTER)

    r_eye_width = r_right_x - r_left_x
    if r_eye_width <= 0:
        right_ratio = 0.5
    else:
        right_ratio = (r_iris_x - r_left_x) / r_eye_width

    # Average both eyes for stability
    avg_ratio = (left_ratio + right_ratio) / 2.0

    return left_ratio, right_ratio, avg_ratio


def draw_debug_overlay(frame, left_ratio, right_ratio, avg_ratio, landmarks, img_w, img_h):
    """Draw ratio values and key landmarks on frame for debugging."""
    h, w = frame.shape[:2]

    # ── Text panel (top-left) ──────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (320, 130), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    def put(text, row, color=(0, 255, 200)):
        cv2.putText(frame, text, (10, 20 + row * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    put(f"LEFT  eye ratio: {left_ratio:.3f}", 0)
    put(f"RIGHT eye ratio: {right_ratio:.3f}", 1)
    put(f"AVG   ratio    : {avg_ratio:.3f}", 2, color=(0, 255, 0))
    put("Look L/C/R and watch values", 3, color=(200, 200, 0))

    # ── Horizontal bar showing avg ratio ──────────────────────────────────
    bar_y   = h - 40
    bar_x0  = 20
    bar_x1  = w - 20
    bar_len = bar_x1 - bar_x0

    cv2.rectangle(frame, (bar_x0, bar_y - 10), (bar_x1, bar_y + 10), (50, 50, 50), -1)
    cv2.rectangle(frame, (bar_x0, bar_y - 10), (bar_x1, bar_y + 10), (100, 100, 100), 2)

    dot_x = int(bar_x0 + avg_ratio * bar_len)
    cv2.circle(frame, (dot_x, bar_y), 12, (0, 255, 0), -1)
    cv2.putText(frame, "GAZE BAR", (bar_x0, bar_y - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    # ── Draw iris and corner landmarks ────────────────────────────────────
    def draw_lm(idx, color, radius=4):
        lm = landmarks.landmark[idx]
        px = int(lm.x * img_w)
        py = int(lm.y * img_h)
        cv2.circle(frame, (px, py), radius, color, -1)

    # Eye corners in blue
    for idx in [L_EYE_LEFT, L_EYE_RIGHT, R_EYE_LEFT, R_EYE_RIGHT]:
        draw_lm(idx, (255, 100, 0))

    # Iris centers in green
    draw_lm(L_IRIS_CENTER, (0, 255, 0), 5)
    draw_lm(R_IRIS_CENTER, (0, 255, 0), 5)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,   # REQUIRED for iris landmarks 468-477
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        print("=== STAGE 1: Gaze Ratio Verification ===")
        print("Look LEFT  → avg ratio should approach 0.0 (or ~0.2-0.3)")
        print("Look CENTER → avg ratio should be near 0.5")
        print("Look RIGHT → avg ratio should approach 1.0 (or ~0.7-0.8)")
        print("Press Q to quit\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Camera read failed.")
                break

            # Flip so it looks like a mirror (natural for user)
            frame = cv2.flip(frame, 1)
            img_h, img_w = frame.shape[:2]

            # MediaPipe expects RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = face_mesh.process(rgb)
            rgb.flags.writeable = True

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0]

                left_r, right_r, avg_r = get_gaze_ratios(landmarks, img_w, img_h)
                draw_debug_overlay(frame, left_r, right_r, avg_r, landmarks, img_w, img_h)

                # Also print to console every ~30 frames for logging
                # (remove this once values look correct)
                # print(f"L={left_r:.3f}  R={right_r:.3f}  AVG={avg_r:.3f}")

            else:
                cv2.putText(frame, "NO FACE DETECTED", (180, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            cv2.imshow("Stage 1 - Gaze Ratio", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
