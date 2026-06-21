"""
STAGE 4+5 - Real Mouse Pointer Control + Vertical + Dwell Click
================================================================
GOAL:
  Connect the working fake cursor pipeline to PyAutoGUI to move the
  real OS mouse pointer. Then add vertical gaze, then dwell clicking.

  Only run this after Stage 3 fake cursor works reliably.

PYAUTOGUI NOTES:
  - pyautogui.FAILSAFE = True  → moving mouse to top-left corner exits.
    KEEP THIS ON. It is your emergency exit.
  - pyautogui.moveTo(x, y, duration=0) → instant move. No tween.
  - Screen coordinates: (0,0) = top-left, (W,H) = bottom-right.

VERTICAL GAZE:
  - Works the same as horizontal.
  - We add TOP and BOTTOM calibration points too.
  - For a full system, do 9-point calibration (3×3 grid).
  - In this stage we add UP/CENTER-V/DOWN calibration.

DWELL CLICK:
  - If the gaze stays within a small radius for N milliseconds → click.
  - Avoids needing hand/blink input.
  - Parameters: dwell_radius (pixels), dwell_ms (milliseconds).

KEYS:
  L/C/R       → calibrate horizontal (left/center/right)
  U/M/D       → calibrate vertical   (up/mid/down)
  T           → toggle tracking on/off
  UP/DOWN     → sensitivity
  LEFT/RIGHT  → smoothing
  Q           → quit (also move mouse to top-left to trigger failsafe)
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os
import time
import pyautogui

# Safety: failsafe active, short pause between commands
pyautogui.FAILSAFE = True
pyautogui.PAUSE    = 0.0   # No delay between commands (we control timing)

# ── Landmark indices ──────────────────────────────────────────────────────────
L_EYE_LEFT    = 33;  L_EYE_RIGHT   = 133
R_EYE_LEFT    = 362; R_EYE_RIGHT   = 263
L_IRIS_CENTER = 468; R_IRIS_CENTER = 473
L_EYE_TOP = 159;     L_EYE_BOT = 145
R_EYE_TOP = 386;     R_EYE_BOT = 374

mp_face_mesh = mp.solutions.face_mesh
SCREEN_W, SCREEN_H = pyautogui.size()
print(f"Screen size: {SCREEN_W} x {SCREEN_H}")


# ── Gaze extraction ───────────────────────────────────────────────────────────
def get_gaze(landmarks, img_w, img_h):
    def f(idx):
        lm = landmarks.landmark[idx]
        return lm.x * img_w, lm.y * img_h

    lx1,_ = f(L_EYE_LEFT);   lx2,_ = f(L_EYE_RIGHT)
    rx1,_ = f(R_EYE_LEFT);   rx2,_ = f(R_EYE_RIGHT)
    lix, liy = f(L_IRIS_CENTER)
    rix, riy = f(R_IRIS_CENTER)

    lw = lx2 - lx1;  rw = rx2 - rx1
    lh = (lix-lx1)/lw if lw>0 else 0.5
    rh = (rix-rx1)/rw if rw>0 else 0.5
    avg_h = (lh + rh) / 2

    _,lyt=f(L_EYE_TOP); _,lyb=f(L_EYE_BOT)
    _,ryt=f(R_EYE_TOP); _,ryb=f(R_EYE_BOT)
    leh=lyb-lyt; reh=ryb-ryt
    lv=(liy-lyt)/leh if leh>0 else 0.5
    rv=(riy-ryt)/reh if reh>0 else 0.5
    avg_v = (lv + rv) / 2

    return avg_h, avg_v


# ── Full 5-point calibration (H: L/C/R, V: U/M/D with shared center) ─────────
class FullCalibration:
    """
    5 calibration points:
      Horizontal: LEFT, CENTER, RIGHT
      Vertical  : UP, MID (= CENTER), DOWN

    For a research system upgrade to 9 points (3×3 grid):
      TL, TC, TR, ML, MC, MR, BL, BC, BR
    """
    N = 30  # frames per point

    def __init__(self):
        self.pts = {
            "LEFT": None, "CENTER": None, "RIGHT": None,
            "UP":   None, "DOWN":   None,
        }
        self._key  = None
        self._bufh = []
        self._bufv = []

    def start(self, key):
        self._key  = key
        self._bufh = []
        self._bufv = []
        print(f"  Recording '{key}'...")

    def feed(self, h, v):
        if not self._key:
            return False
        self._bufh.append(h)
        self._bufv.append(v)
        if len(self._bufh) >= self.N:
            mh = float(np.median(self._bufh))
            mv = float(np.median(self._bufv))
            self.pts[self._key] = {"h": mh, "v": mv}
            print(f"  Saved '{self._key}': h={mh:.3f} v={mv:.3f}")
            self._key = None
            return True
        return False

    @property
    def collecting(self): return self._key is not None

    @property
    def progress(self): return len(self._bufh) / self.N if self._key else 0.0

    @property
    def label(self): return self._key or ""

    def map_h(self, h):
        """Two-segment horizontal mapping → [0,1]"""
        if not all(self.pts[k] for k in ["LEFT","CENTER","RIGHT"]):
            return h
        lh = self.pts["LEFT"]["h"]
        ch = self.pts["CENTER"]["h"]
        rh = self.pts["RIGHT"]["h"]
        if h <= ch:
            d = ch - lh
            return 0.5*(h-lh)/d if abs(d)>1e-6 else 0.5
        else:
            d = rh - ch
            return 0.5 + 0.5*(h-ch)/d if abs(d)>1e-6 else 0.5

    def map_v(self, v):
        """Two-segment vertical mapping → [0,1]"""
        mid_key = "CENTER"   # CENTER also serves as vertical mid
        up_key  = "UP"
        dn_key  = "DOWN"
        if not all(self.pts[k] for k in [up_key, mid_key, dn_key]):
            return v
        uv = self.pts[up_key]["v"]
        mv = self.pts[mid_key]["v"]
        dv = self.pts[dn_key]["v"]
        if v <= mv:
            d = mv - uv
            return 0.5*(v-uv)/d if abs(d)>1e-6 else 0.5
        else:
            d = dv - mv
            return 0.5 + 0.5*(v-mv)/d if abs(d)>1e-6 else 0.5

    def h_ready(self): return all(self.pts[k] for k in ["LEFT","CENTER","RIGHT"])
    def v_ready(self): return all(self.pts[k] for k in ["UP","CENTER","DOWN"])

    def save(self, path="calibration_full.json"):
        with open(path,"w") as f: json.dump(self.pts, f, indent=2)
        print(f"Saved → {path}")

    def load(self, path="calibration_full.json"):
        if os.path.exists(path):
            with open(path) as f: self.pts = json.load(f)
            print(f"Loaded ← {path}")
            return True
        # Try to import horizontal-only calibration from stage 2
        if os.path.exists("calibration.json"):
            with open("calibration.json") as f:
                old = json.load(f)
            for k in ["LEFT","CENTER","RIGHT"]:
                if k in old: self.pts[k] = old[k]
            print("Imported horizontal calibration from calibration.json")
            print("  Still need: U=up  D=down  (vertical calibration)")
        return False


# ── EMA Smoother ──────────────────────────────────────────────────────────────
class EMA:
    def __init__(self, alpha=0.25):
        self.alpha = alpha
        self.val   = None

    def update(self, x):
        self.val = x if self.val is None else self.alpha*x + (1-self.alpha)*self.val
        return self.val

    def reset(self): self.val = None


# ── Amplification ─────────────────────────────────────────────────────────────
def amplify(r, s):
    return float(np.clip(0.5 + (r - 0.5) * s, 0.0, 1.0))


# ── Dwell click detector ──────────────────────────────────────────────────────
class DwellClicker:
    """
    If the screen pointer stays within `radius` pixels for `dwell_ms`
    milliseconds → perform a click, then wait `cooldown_ms` before
    next click so rapid-fire clicks don't happen.
    """
    def __init__(self, radius=40, dwell_ms=1500, cooldown_ms=2000):
        self.radius      = radius
        self.dwell_ms    = dwell_ms
        self.cooldown_ms = cooldown_ms
        self._anchor_x   = None
        self._anchor_y   = None
        self._start_t    = None
        self._last_click = 0.0
        self.progress    = 0.0   # 0.0-1.0 for UI ring

    def update(self, x, y):
        """
        Call every frame with current pointer position.
        Returns True if a click should fire this frame.
        """
        now = time.time()

        # Still in cooldown?
        if now - self._last_click < self.cooldown_ms / 1000.0:
            self.progress = 0.0
            return False

        if self._anchor_x is None:
            # First frame: set anchor
            self._anchor_x = x
            self._anchor_y = y
            self._start_t  = now
            self.progress  = 0.0
            return False

        dist = np.hypot(x - self._anchor_x, y - self._anchor_y)

        if dist > self.radius:
            # Moved too far: reset anchor
            self._anchor_x = x
            self._anchor_y = y
            self._start_t  = now
            self.progress  = 0.0
            return False

        # Still within radius
        elapsed = (now - self._start_t) * 1000  # ms
        self.progress = min(elapsed / self.dwell_ms, 1.0)

        if elapsed >= self.dwell_ms:
            # CLICK!
            self._last_click = now
            self._anchor_x   = None
            self.progress    = 0.0
            return True

        return False


# ── HUD overlay ───────────────────────────────────────────────────────────────
def draw_hud(frame, state):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    def put(txt, row, col=(180,180,180)):
        cv2.putText(frame, txt, (8, 18+row*22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1)

    track_col = (0,255,0) if state["tracking"] else (0,0,220)
    put(f"TRACKING: {'ON ' if state['tracking'] else 'OFF'}   "
        f"H:{state['cal_h_ready']}  V:{state['cal_v_ready']}  "
        f"face:{state['face']}", 0, track_col)
    put(f"raw_h={state['raw_h']:.3f}  cal_h={state['cal_h']:.3f}  "
        f"amp_h={state['amp_h']:.3f}  sm_h={state['sm_h']:.3f}", 1)
    put(f"raw_v={state['raw_v']:.3f}  cal_v={state['cal_v']:.3f}  "
        f"amp_v={state['amp_v']:.3f}  sm_v={state['sm_v']:.3f}", 2, (180,180,255))
    put(f"sens={state['sens']:.1f}  alpha={state['alpha']:.2f}  "
        f"dwell={state['dwell_prog']*100:.0f}%  "
        f"screen=({state['sx']},{state['sy']})", 3, (200,200,0))
    put("L/C/R=H-calib  U/M/D=V-calib  T=toggle  UP/DN=sens  LT/RT=alpha  Q=quit", 4,
        (100,100,100))

    # Dwell ring (bottom-right of camera frame)
    if state["dwell_prog"] > 0:
        cx, cy = w - 50, h - 50
        angle = int(360 * state["dwell_prog"])
        cv2.ellipse(frame, (cx, cy), (30, 30), -90, 0, angle, (0, 255, 255), 3)
        cv2.putText(frame, "CLICK", (cx-18, cy+5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,255), 1)


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    calib    = FullCalibration()
    calib.load()

    ema_h    = EMA(alpha=0.25)
    ema_v    = EMA(alpha=0.25)
    dwell    = DwellClicker(radius=50, dwell_ms=1500, cooldown_ms=2000)

    sensitivity  = 2.5
    alpha        = 0.25
    tracking     = False   # Start with tracking OFF for safety
    sm_h = sm_v  = 0.5
    raw_h = raw_v = 0.5
    sx = SCREEN_W  // 2
    sy = SCREEN_H  // 2

    # Margin: don't let gaze push pointer into far corners
    # (avoids accidental failsafe trigger)
    MARGIN = 30

    print("\n=== STAGE 4+5: Real Mouse + Vertical + Dwell ===")
    print(f"  Screen: {SCREEN_W}x{SCREEN_H}")
    print("  T = toggle tracking ON/OFF  (starts OFF for safety)")
    print("  L/C/R = horizontal calibration")
    print("  U/M/D = vertical calibration  (M shares with C)")
    print("  Failsafe: move real mouse to TOP-LEFT corner to abort\n")

    with mp_face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as face_mesh:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            frame = cv2.flip(frame, 1)
            img_h, img_w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = face_mesh.process(rgb)
            rgb.flags.writeable = True

            face_detected = bool(results.multi_face_landmarks)
            amp_h = amp_v = cal_h = cal_v = 0.5

            if face_detected:
                lm = results.multi_face_landmarks[0]
                raw_h, raw_v = get_gaze(lm, img_w, img_h)

                # Feed calibration if collecting
                if calib.collecting:
                    calib.feed(raw_h, raw_v)

                if tracking:
                    # ── Horizontal pipeline ────────────────────────────────
                    cal_h = calib.map_h(raw_h)
                    amp_h = amplify(cal_h, sensitivity)
                    ema_h.alpha = alpha
                    sm_h  = ema_h.update(amp_h)

                    # ── Vertical pipeline ──────────────────────────────────
                    cal_v = calib.map_v(raw_v)
                    amp_v = amplify(cal_v, sensitivity)
                    ema_v.alpha = alpha
                    sm_v  = ema_v.update(amp_v)

                    # ── Map to screen ──────────────────────────────────────
                    sx = int(MARGIN + sm_h * (SCREEN_W - 2*MARGIN))
                    sy = int(MARGIN + sm_v * (SCREEN_H - 2*MARGIN))

                    # ── Move real mouse ────────────────────────────────────
                    try:
                        pyautogui.moveTo(sx, sy, duration=0)
                    except pyautogui.FailSafeException:
                        print("FAILSAFE TRIGGERED — tracking disabled")
                        tracking = False

                    # ── Dwell click ────────────────────────────────────────
                    if dwell.update(sx, sy):
                        try:
                            pyautogui.click()
                            print(f"  DWELL CLICK at ({sx},{sy})")
                        except pyautogui.FailSafeException:
                            tracking = False

            elif tracking:
                # No face: freeze pointer in place (don't snap to 0,0)
                ema_h.reset()
                ema_v.reset()

            # ── Draw HUD ───────────────────────────────────────────────────
            state = dict(
                tracking=tracking, face=face_detected,
                cal_h_ready=calib.h_ready(), cal_v_ready=calib.v_ready(),
                raw_h=raw_h, cal_h=cal_h, amp_h=amp_h, sm_h=sm_h,
                raw_v=raw_v, cal_v=cal_v, amp_v=amp_v, sm_v=sm_v,
                sens=sensitivity, alpha=alpha,
                dwell_prog=dwell.progress,
                sx=sx, sy=sy,
            )
            draw_hud(frame, state)

            # ── Calibration progress bar ───────────────────────────────────
            if calib.collecting:
                bw = int(img_w * calib.progress)
                cv2.rectangle(frame, (0, img_h-12), (bw, img_h), (0, 200, 80), -1)
                cv2.putText(frame, f"Recording {calib.label}",
                            (8, img_h-16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

            cv2.imshow("Stage 4+5 - Iris Mouse", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'): break
            elif key == ord('t'):
                tracking = not tracking
                if tracking:
                    ema_h.reset(); ema_v.reset()
                    print("  Tracking ON")
                else:
                    print("  Tracking OFF")
            elif key == ord('l') and not calib.collecting: calib.start("LEFT")
            elif key == ord('c') and not calib.collecting: calib.start("CENTER")
            elif key == ord('r') and not calib.collecting: calib.start("RIGHT")
            elif key == ord('u') and not calib.collecting: calib.start("UP")
            elif key == ord('m') and not calib.collecting: calib.start("CENTER")  # shared
            elif key == ord('d') and not calib.collecting: calib.start("DOWN")
            elif key == ord('s'):
                calib.save()
            elif key == 82:  # UP arrow
                sensitivity = min(sensitivity + 0.1, 8.0)
                print(f"  sensitivity={sensitivity:.1f}")
            elif key == 84:  # DOWN arrow
                sensitivity = max(sensitivity - 0.1, 0.5)
                print(f"  sensitivity={sensitivity:.1f}")
            elif key == 81:  # LEFT arrow
                alpha = max(alpha - 0.05, 0.05)
                print(f"  alpha={alpha:.2f}")
            elif key == 83:  # RIGHT arrow
                alpha = min(alpha + 0.05, 1.0)
                print(f"  alpha={alpha:.2f}")

    cap.release()
    cv2.destroyAllWindows()
    print("Done. Calibration NOT auto-saved. Press S before quitting to save.")


if __name__ == "__main__":
    main()
