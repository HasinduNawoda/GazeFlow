"""
STAGE 3 - Fake Cursor on OpenCV Canvas
========================================
GOAL:
  Map calibrated gaze ratio to a visible dot that moves LEFT and RIGHT
  across an OpenCV window. No real mouse. No PyAutoGUI yet.
  This stage proves the math works before touching the OS pointer.

WHY A FAKE CURSOR FIRST:
  - PyAutoGUI moves the REAL mouse. If calibration is wrong, your real
    mouse will fly to a corner and you may lose control of your PC.
  - A fake cursor inside an OpenCV window is always safe to test.
  - You can see both the raw ratio AND the mapped position at the same
    time, making it easy to debug.

WHAT THIS STAGE ADDS:
  - Load calibration from Stage 2
  - Convert calibrated ratio → pixel X position on a canvas
  - Display a visible "cursor" dot on the canvas
  - Add amplification/sensitivity to stretch small movements

AMPLIFICATION EXPLAINED:
  Even with calibration, the pointer may barely move because the user's
  iris only shifts a small fraction of the eye width.

  Center-stretch amplification:
    delta  = ratio - 0.5          (distance from center, signed)
    scaled = delta * sensitivity  (scale up small movements)
    result = 0.5 + scaled         (re-center)
    result = clamp(result, 0, 1)

  sensitivity = 1.0 → no change
  sensitivity = 2.0 → double the movement
  sensitivity = 3.0 → triple (good starting point)

KEYS:
  UP/DOWN arrows → increase/decrease sensitivity
  Q → quit
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os


# ── Reused from previous stages ──────────────────────────────────────────────
L_EYE_LEFT    = 33;  L_EYE_RIGHT  = 133
R_EYE_LEFT    = 362; R_EYE_RIGHT  = 263
L_IRIS_CENTER = 468; R_IRIS_CENTER = 473
L_EYE_TOP = 159;     L_EYE_BOT = 145
R_EYE_TOP = 386;     R_EYE_BOT = 374

mp_face_mesh = mp.solutions.face_mesh


def get_gaze_ratios(landmarks, img_w, img_h):
    def lm_f(idx):
        lm = landmarks.landmark[idx]
        return lm.x * img_w, lm.y * img_h

    lx1, _ = lm_f(L_EYE_LEFT);   lx2, _ = lm_f(L_EYE_RIGHT)
    rx1, _ = lm_f(R_EYE_LEFT);   rx2, _ = lm_f(R_EYE_RIGHT)
    lix, liy = lm_f(L_IRIS_CENTER)
    rix, riy = lm_f(R_IRIS_CENTER)

    lw = lx2 - lx1;  rw = rx2 - rx1
    lh = (lix - lx1) / lw  if lw > 0 else 0.5
    rh = (rix - rx1) / rw  if rw > 0 else 0.5
    avg_h = (lh + rh) / 2.0

    _, lyt = lm_f(L_EYE_TOP);  _, lyb = lm_f(L_EYE_BOT)
    _, ryt = lm_f(R_EYE_TOP);  _, ryb = lm_f(R_EYE_BOT)
    leh = lyb - lyt;  reh = ryb - ryt
    lv  = (liy - lyt) / leh if leh > 0 else 0.5
    rv  = (riy - ryt) / reh if reh > 0 else 0.5
    avg_v = (lv + rv) / 2.0

    return avg_h, avg_v


# ── Calibration loader ────────────────────────────────────────────────────────
class CalibMapper:
    def __init__(self, path="calibration.json"):
        self.pts = None
        if os.path.exists(path):
            with open(path) as f:
                self.pts = json.load(f)
            print(f"Calibration loaded from {path}")
            for k, v in self.pts.items():
                print(f"  {k}: {v}")
        else:
            print(f"WARNING: {path} not found. Run Stage 2 first!")

    def map_h(self, avg_h):
        """Two-segment calibrated mapping → [0, 1]"""
        if self.pts is None:
            return avg_h
        lh = self.pts["LEFT"]["h"]
        ch = self.pts["CENTER"]["h"]
        rh = self.pts["RIGHT"]["h"]
        if avg_h <= ch:
            d = ch - lh
            return 0.5 * (avg_h - lh) / d if abs(d) > 1e-6 else 0.5
        else:
            d = rh - ch
            return 0.5 + 0.5 * (avg_h - ch) / d if abs(d) > 1e-6 else 0.5


# ── Smoothing (Exponential Moving Average) ────────────────────────────────────
class EMASmooth:
    """
    Exponential Moving Average smoother.

    new_value = alpha * raw + (1 - alpha) * previous

    alpha = 1.0 → no smoothing (instant)
    alpha = 0.1 → heavy smoothing (slow but stable)
    alpha = 0.3 → good balance for cursor control
    """
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.value = None

    def update(self, raw):
        if self.value is None:
            self.value = raw  # first frame: initialize
        else:
            self.value = self.alpha * raw + (1 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.value = None


# ── Amplification ─────────────────────────────────────────────────────────────
def amplify(ratio, sensitivity):
    """
    Center-stretch amplification.
    Expands movement away from 0.5 center point.

    Example with sensitivity=2.5:
      ratio=0.5  → 0.5  (center stays)
      ratio=0.6  → 0.75 (pushed toward right edge)
      ratio=0.4  → 0.25 (pushed toward left edge)
    """
    delta  = ratio - 0.5
    scaled = delta * sensitivity
    result = 0.5 + scaled
    return float(np.clip(result, 0.0, 1.0))


# ── Canvas renderer ────────────────────────────────────────────────────────────
CANVAS_W = 800
CANVAS_H = 200

def draw_cursor_canvas(mapped_ratio, raw_ratio, sensitivity, alpha, no_face=False):
    """
    Draw a standalone horizontal cursor track canvas.
    Two dots: grey=raw, green=mapped+amplified+smoothed.
    """
    canvas = np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 30)

    # Track line
    track_y  = CANVAS_H // 2
    track_x0 = 60
    track_x1 = CANVAS_W - 60
    cv2.line(canvas, (track_x0, track_y), (track_x1, track_y), (60, 60, 80), 2)

    # Zone markers (thirds)
    for frac, label in [(0.0, "LEFT"), (0.5, "CENTER"), (1.0, "RIGHT")]:
        mx = int(track_x0 + frac * (track_x1 - track_x0))
        cv2.line(canvas, (mx, track_y - 20), (mx, track_y + 20), (70, 70, 100), 1)
        cv2.putText(canvas, label, (mx - 20, track_y - 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 140), 1)

    if no_face:
        cv2.putText(canvas, "NO FACE", (CANVAS_W//2 - 40, track_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2)
        return canvas

    # Raw dot (grey)
    raw_x = int(track_x0 + raw_ratio * (track_x1 - track_x0))
    cv2.circle(canvas, (raw_x, track_y), 8, (120, 120, 120), -1)
    cv2.putText(canvas, f"raw={raw_ratio:.2f}", (raw_x - 20, track_y + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)

    # Mapped+smoothed dot (green)
    map_x = int(track_x0 + mapped_ratio * (track_x1 - track_x0))
    cv2.circle(canvas, (map_x, track_y), 14, (0, 240, 80), -1)
    cv2.circle(canvas, (map_x, track_y), 14, (255, 255, 255), 1)
    cv2.putText(canvas, f"mapped={mapped_ratio:.2f}", (map_x - 28, track_y - 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 240, 80), 1)

    # HUD
    cv2.putText(canvas, f"sensitivity={sensitivity:.1f}  alpha={alpha:.2f}",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
    cv2.putText(canvas, "UP/DOWN: sensitivity   LEFT/RIGHT: smoothing   Q: quit",
                (10, CANVAS_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (100, 100, 100), 1)

    return canvas


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    mapper  = CalibMapper("calibration.json")
    smoother = EMASmooth(alpha=0.3)

    sensitivity = 2.5   # Start at 2.5x — tune with UP/DOWN keys
    alpha       = 0.3   # Smoothing — tune with LEFT/RIGHT keys
    no_face     = False
    mapped      = 0.5
    raw_h       = 0.5

    with mp_face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as face_mesh:

        print("\n=== STAGE 3: Fake Cursor ===")
        print("Watch the GREEN dot move with your eyes.")
        print("UP/DOWN arrows   → sensitivity (currently 2.5)")
        print("LEFT/RIGHT arrows → smoothing alpha (currently 0.3)")
        print("Q → quit\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            img_h, img_w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = face_mesh.process(rgb)
            rgb.flags.writeable = True

            no_face = not bool(results.multi_face_landmarks)

            if not no_face:
                lm = results.multi_face_landmarks[0]
                avg_h, avg_v = get_gaze_ratios(lm, img_w, img_h)

                # Step 1: calibration map
                cal_h = mapper.map_h(avg_h)
                # Step 2: amplify
                amp_h = amplify(cal_h, sensitivity)
                # Step 3: smooth
                smoother.alpha = alpha
                mapped = smoother.update(amp_h)
                raw_h  = avg_h

                # Debug print every ~60 frames
                # print(f"raw={avg_h:.3f} cal={cal_h:.3f} amp={amp_h:.3f} smooth={mapped:.3f}")

            # ── Camera window ─────────────────────────────────────────────
            # Draw overlay on camera frame
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (img_w, 28), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
            cv2.putText(frame,
                        f"raw={raw_h:.3f}  mapped={mapped:.3f}  "
                        f"sens={sensitivity:.1f}  alpha={alpha:.2f}",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 180), 1)

            # ── Cursor canvas ──────────────────────────────────────────────
            canvas = draw_cursor_canvas(mapped, raw_h, sensitivity, alpha, no_face)

            cv2.imshow("Stage 3 - Camera", frame)
            cv2.imshow("Stage 3 - Fake Cursor", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == 82:   # UP arrow
                sensitivity = min(sensitivity + 0.1, 8.0)
            elif key == 84:   # DOWN arrow
                sensitivity = max(sensitivity - 0.1, 0.5)
            elif key == 81:   # LEFT arrow
                alpha = max(alpha - 0.05, 0.05)
            elif key == 83:   # RIGHT arrow
                alpha = min(alpha + 0.05, 1.0)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
