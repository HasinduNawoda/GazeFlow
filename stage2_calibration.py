"""
STAGE 2 - Calibration
======================
GOAL:
  Record what the user's gaze ratio looks like when looking at specific
  known screen positions. This removes the problem that every person's
  eyes sit differently, the camera is at a different distance, and
  "looking left" produces a different raw ratio for each person.

WHY CALIBRATION IS NECESSARY:
  Without calibration, you might observe:
    - Looking far left   → ratio = 0.32  (not 0.0)
    - Looking center     → ratio = 0.52
    - Looking far right  → ratio = 0.71  (not 1.0)

  The usable range is only 0.32–0.71, not 0.0–1.0.
  Calibration captures YOUR personal min/max so we can rescale correctly.

  Also, the webcam image is mirrored, and MediaPipe gives coordinates in
  image space. Calibration handles all of this implicitly because you
  just look at the actual target and we record whatever ratio you produce.

CALIBRATION POINTS (this stage - 3 horizontal points):
  LEFT   → saves left_ratio
  CENTER → saves center_ratio
  RIGHT  → saves right_ratio

  Later stages will expand to 9-point (3x3 grid) for vertical too.

KEYS:
  L → save LEFT gaze
  C → save CENTER gaze
  R → save RIGHT gaze
  S → show saved calibration values
  Q → quit
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os

# ── Reuse gaze ratio logic from Stage 1 ─────────────────────────────────────
L_EYE_LEFT    = 33
L_EYE_RIGHT   = 133
R_EYE_LEFT    = 362
R_EYE_RIGHT   = 263
L_IRIS_CENTER = 468
R_IRIS_CENTER = 473
L_EYE_TOP = 159
L_EYE_BOT = 145
R_EYE_TOP = 386
R_EYE_BOT = 374

mp_face_mesh = mp.solutions.face_mesh


def get_gaze_ratios(landmarks, img_w, img_h):
    """
    Returns (left_ratio, right_ratio, avg_h, avg_v)
    avg_h = horizontal gaze ratio (0=left, 1=right)
    avg_v = vertical gaze ratio   (0=up,   1=down)
    """
    def lm_px(idx):
        lm = landmarks.landmark[idx]
        return lm.x * img_w, lm.y * img_h

    lx1, _  = lm_px(L_EYE_LEFT)
    lx2, _  = lm_px(L_EYE_RIGHT)
    lix, liy = lm_px(L_IRIS_CENTER)
    rx1, _  = lm_px(R_EYE_LEFT)
    rx2, _  = lm_px(R_EYE_RIGHT)
    rix, riy = lm_px(R_IRIS_CENTER)

    # Horizontal
    l_w = lx2 - lx1
    r_w = rx2 - rx1
    left_h  = (lix - lx1) / l_w if l_w > 0 else 0.5
    right_h = (rix - rx1) / r_w if r_w > 0 else 0.5
    avg_h   = (left_h + right_h) / 2.0

    # Vertical
    _, lyt = lm_px(L_EYE_TOP);  _, lyb = lm_px(L_EYE_BOT)
    _, ryt = lm_px(R_EYE_TOP);  _, ryb = lm_px(R_EYE_BOT)
    l_eh = lyb - lyt
    r_eh = ryb - ryt
    l_v = (liy - lyt) / l_eh if l_eh > 0 else 0.5
    r_v = (riy - ryt) / r_eh if r_eh > 0 else 0.5
    avg_v = (l_v + r_v) / 2.0

    return left_h, right_h, avg_h, avg_v


# ── Calibration data class ────────────────────────────────────────────────────
class Calibration:
    """
    Stores calibration values and provides mapping.

    For now: 3 horizontal points (LEFT, CENTER, RIGHT).
    Each value is averaged over N_SAMPLES frames for stability.
    """
    N_SAMPLES = 30  # Collect this many frames per calibration point

    def __init__(self):
        self.points = {
            "LEFT":   None,
            "CENTER": None,
            "RIGHT":  None,
        }
        self._collecting = None
        self._buffer_h   = []
        self._buffer_v   = []

    def start_collect(self, key):
        """Begin collecting samples for a calibration point."""
        assert key in self.points
        self._collecting = key
        self._buffer_h   = []
        self._buffer_v   = []
        print(f"  Collecting '{key}' — hold still ({self.N_SAMPLES} frames)...")

    def feed(self, avg_h, avg_v):
        """
        Feed one frame's gaze values during collection.
        Returns True when done collecting.
        """
        if self._collecting is None:
            return False
        self._buffer_h.append(avg_h)
        self._buffer_v.append(avg_v)
        if len(self._buffer_h) >= self.N_SAMPLES:
            h = float(np.median(self._buffer_h))   # median is more robust than mean
            v = float(np.median(self._buffer_v))
            self.points[self._collecting] = {"h": h, "v": v}
            print(f"  Saved '{self._collecting}': h={h:.3f}  v={v:.3f}")
            self._collecting = None
            self._buffer_h   = []
            self._buffer_v   = []
            return True
        return False

    @property
    def is_collecting(self):
        return self._collecting is not None

    @property
    def collect_progress(self):
        return len(self._buffer_h) / self.N_SAMPLES if self._collecting else 0.0

    @property
    def collect_label(self):
        return self._collecting or ""

    def is_complete_h(self):
        """All 3 horizontal points saved."""
        return all(self.points[k] is not None for k in ["LEFT", "CENTER", "RIGHT"])

    def map_h(self, avg_h):
        """
        Map raw avg_h to [0, 1] using calibration.

        We use a two-segment linear map:
          LEFT.h  → 0.0
          CENTER.h → 0.5
          RIGHT.h → 1.0

        This handles non-linearity (people often have more range on one side).
        """
        if not self.is_complete_h():
            return avg_h  # no calibration yet, pass through

        lh = self.points["LEFT"]["h"]
        ch = self.points["CENTER"]["h"]
        rh = self.points["RIGHT"]["h"]

        if avg_h <= ch:
            # Interpolate between LEFT and CENTER
            denom = ch - lh
            if abs(denom) < 1e-6:
                return 0.5
            return 0.5 * (avg_h - lh) / denom
        else:
            # Interpolate between CENTER and RIGHT
            denom = rh - ch
            if abs(denom) < 1e-6:
                return 0.5
            return 0.5 + 0.5 * (avg_h - ch) / denom

    def save(self, path="calibration.json"):
        with open(path, "w") as f:
            json.dump(self.points, f, indent=2)
        print(f"  Calibration saved to {path}")

    def load(self, path="calibration.json"):
        if os.path.exists(path):
            with open(path) as f:
                self.points = json.load(f)
            print(f"  Calibration loaded from {path}")
            return True
        return False


def draw_calibration_ui(frame, calib, avg_h, avg_v):
    h, w = frame.shape[:2]

    # ── Status panel ──────────────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    def put(text, row, col=(200, 200, 200), x=10):
        cv2.putText(frame, text, (x, 22 + row * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)

    put(f"avg_h={avg_h:.3f}  avg_v={avg_v:.3f}", 0, (0, 255, 200))
    put("Keys:  L=left   C=center   R=right   S=show   Q=quit", 1, (180, 180, 0))

    # Show which points are saved
    statuses = []
    for k in ["LEFT", "CENTER", "RIGHT"]:
        v = calib.points[k]
        if v:
            statuses.append(f"{k}: {v['h']:.3f}")
        else:
            statuses.append(f"{k}: --")
    put("  |  ".join(statuses), 2, (0, 200, 255))

    # ── Collection progress bar ───────────────────────────────────────────
    if calib.is_collecting:
        prog = calib.collect_progress
        bar_w = int(w * prog)
        cv2.rectangle(frame, (0, h - 14), (bar_w, h), (0, 220, 80), -1)
        cv2.putText(frame, f"Recording {calib.collect_label}... {int(prog*100)}%",
                    (10, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # ── Gaze bar (bottom) ─────────────────────────────────────────────────
    bar_y  = h - 40
    bar_x0 = 20
    bar_x1 = w - 20
    cv2.rectangle(frame, (bar_x0, bar_y - 8), (bar_x1, bar_y + 8), (40, 40, 40), -1)
    cv2.rectangle(frame, (bar_x0, bar_y - 8), (bar_x1, bar_y + 8), (80, 80, 80), 1)

    # Raw dot (white)
    raw_x = int(bar_x0 + avg_h * (bar_x1 - bar_x0))
    cv2.circle(frame, (raw_x, bar_y), 8, (200, 200, 200), -1)

    # Calibrated dot (green) if available
    if calib.is_complete_h():
        cal_h = calib.map_h(avg_h)
        cal_x = int(bar_x0 + cal_h * (bar_x1 - bar_x0))
        cv2.circle(frame, (cal_x, bar_y), 8, (0, 255, 0), -1)
        cv2.putText(frame, f"cal={cal_h:.3f}", (cal_x - 20, bar_y - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    # Mark saved calibration points on the bar
    for k, color in [("LEFT", (0, 100, 255)), ("CENTER", (0, 200, 255)), ("RIGHT", (255, 100, 0))]:
        v = calib.points[k]
        if v:
            mx = int(bar_x0 + v["h"] * (bar_x1 - bar_x0))
            cv2.line(frame, (mx, bar_y - 12), (mx, bar_y + 12), color, 2)
            cv2.putText(frame, k[0], (mx - 4, bar_y - 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    calib = Calibration()

    # Try to load existing calibration
    if calib.load():
        print("  Existing calibration found. Press L/C/R to overwrite any point.")

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:

        print("\n=== STAGE 2: Calibration ===")
        print("1. Look at the LEFT side of your screen, press L")
        print("2. Look at the CENTER of your screen, press C")
        print("3. Look at the RIGHT side of your screen, press R")
        print("4. Press S to see saved values")
        print("5. Press Q to quit (calibration auto-saved)\n")

        avg_h, avg_v = 0.5, 0.5

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame  = cv2.flip(frame, 1)
            img_h, img_w = frame.shape[:2]
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = face_mesh.process(rgb)
            rgb.flags.writeable = True

            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0]
                _, _, avg_h, avg_v = get_gaze_ratios(lm, img_w, img_h)

                # If currently collecting, feed data
                if calib.is_collecting:
                    calib.feed(avg_h, avg_v)

            draw_calibration_ui(frame, calib, avg_h, avg_v)

            cv2.imshow("Stage 2 - Calibration", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('l') and not calib.is_collecting:
                calib.start_collect("LEFT")
            elif key == ord('c') and not calib.is_collecting:
                calib.start_collect("CENTER")
            elif key == ord('r') and not calib.is_collecting:
                calib.start_collect("RIGHT")
            elif key == ord('s'):
                print("\nCalibration points:")
                for k, v in calib.points.items():
                    print(f"  {k}: {v}")
                print()
            elif key == ord('q'):
                if calib.is_complete_h():
                    calib.save()
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
