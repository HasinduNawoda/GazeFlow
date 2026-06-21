"""
STAGE 6 - Safety Controls + 9-Point Calibration + Research Evaluation
=======================================================================

WHAT THIS FILE ADDS:
  1. NinePointCalibration — 9 screen targets (3×3 grid), proper bilinear
     interpolation for accurate mapping anywhere on screen.
  2. Safety wrapper class for clean enable/disable/quit lifecycle.
  3. Metrics collection for research evaluation.

──────────────────────────────────────────────────────────────────────
PART A: WHY 9-POINT CALIBRATION IS BETTER THAN 3-POINT
──────────────────────────────────────────────────────────────────────

3-point (L/C/R horizontal only) assumes:
  • The eye-to-screen mapping is linear
  • Vertical doesn't matter
  • Screen corners behave the same as the center

9-point captures:
  • Non-linearity (iris range is NOT symmetric around center)
  • Vertical mapping
  • Different sensitivity in different screen regions

Grid positions (screen fractions):
  (0.1,0.1) (0.5,0.1) (0.9,0.1)   ← TOP row
  (0.1,0.5) (0.5,0.5) (0.9,0.5)   ← MIDDLE row
  (0.1,0.9) (0.5,0.9) (0.9,0.9)   ← BOTTOM row

Interpolation method used here: Inverse Distance Weighting (IDW).
  For any raw (h,v) gaze point, the mapped screen position is a
  weighted average of all 9 calibration points, weighted by
  1/distance^2 in gaze space. This is simple, fast, and handles
  non-linear gaze distributions well.

──────────────────────────────────────────────────────────────────────
PART B: RESEARCH EVALUATION GUIDE
──────────────────────────────────────────────────────────────────────

If you are writing a research paper or project report, evaluate:

1. ACCURACY (Offset Error)
   - Show N targets at known positions (e.g., 5×5 grid)
   - Ask user to look at each for 1 second
   - Record mean gaze position vs. target position
   - Compute Euclidean distance in pixels / visual degrees
   - Target: < 2° visual angle (≈ 70px at 60cm distance, 24" monitor)

2. PRECISION (Standard Deviation)
   - While looking at a fixed target, record gaze for 3 seconds
   - Compute std dev of X and Y position
   - Target: < 1° visual angle
   - Called RMS (root mean square) noise in eye-tracking literature

3. LATENCY
   - Record: timestamp when frame grabbed, timestamp when moveTo() called
   - Typical: 30–80ms for webcam-based systems
   - Hardware eye trackers: < 5ms

4. DRIFT
   - Run for 5 minutes without re-calibration
   - Check if accuracy degrades over time
   - Head movement is the main cause

5. FITTS' LAW TEST (usability benchmark)
   - Show a button at a known distance and size
   - Measure time to successfully dwell-click it
   - Plot movement time vs. log2(2D/W) — should be linear
   - Calculate throughput in bits/second (higher = better)

6. USER STUDY METRICS
   - Task completion rate
   - Errors per task
   - NASA-TLX workload questionnaire
   - SUS (System Usability Scale) questionnaire

COMPARISON BASELINES TO MENTION IN YOUR PAPER:
  - Tobii Eye Tracker 5: ±0.4° accuracy, ~4ms latency
  - Webcam gaze (EyeGaze / GazePointer): ±1.5–3°, ~50ms
  - Your system: report your measured values
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os
import time
import csv
import pyautogui

pyautogui.FAILSAFE = True
pyautogui.PAUSE    = 0.0

# ── Landmark indices ─────────────────────────────────────────────────────────
L_EYE_LEFT=33; L_EYE_RIGHT=133; R_EYE_LEFT=362; R_EYE_RIGHT=263
L_IRIS_CENTER=468; R_IRIS_CENTER=473
L_EYE_TOP=159; L_EYE_BOT=145; R_EYE_TOP=386; R_EYE_BOT=374
mp_face_mesh = mp.solutions.face_mesh
SCREEN_W, SCREEN_H = pyautogui.size()


def get_gaze(landmarks, iw, ih):
    def f(i):
        lm = landmarks.landmark[i]; return lm.x*iw, lm.y*ih
    lx1,_=f(L_EYE_LEFT); lx2,_=f(L_EYE_RIGHT)
    rx1,_=f(R_EYE_LEFT); rx2,_=f(R_EYE_RIGHT)
    lix,liy=f(L_IRIS_CENTER); rix,riy=f(R_IRIS_CENTER)
    lw=lx2-lx1; rw=rx2-rx1
    avg_h=((lix-lx1)/lw if lw>0 else 0.5 + (rix-rx1)/rw if rw>0 else 0.5)/2
    _,lyt=f(L_EYE_TOP);_,lyb=f(L_EYE_BOT);_,ryt=f(R_EYE_TOP);_,ryb=f(R_EYE_BOT)
    leh=lyb-lyt; reh=ryb-ryt
    avg_v=((liy-lyt)/leh if leh>0 else 0.5 + (riy-ryt)/reh if reh>0 else 0.5)/2
    return avg_h, avg_v


# ═══════════════════════════════════════════════════════════════════════════════
#  9-Point Calibration with IDW Interpolation
# ═══════════════════════════════════════════════════════════════════════════════
NINE_GRID = [
    (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
    (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),
    (0.1, 0.9), (0.5, 0.9), (0.9, 0.9),
]

class NinePointCalibration:
    """
    9-point calibration.
    Each point stores: gaze (h,v) → screen (sx,sy).
    Mapping uses Inverse Distance Weighting (IDW).
    """
    N = 40  # frames per point (longer = more stable)

    def __init__(self):
        # List of dicts: {gaze_h, gaze_v, screen_x, screen_y}
        self.data     = []
        self._idx     = None  # current point index being collected
        self._bufh    = []
        self._bufv    = []

    def start_point(self, idx):
        assert 0 <= idx < 9
        self._idx  = idx
        self._bufh = []
        self._bufv = []
        sx = int(NINE_GRID[idx][0] * SCREEN_W)
        sy = int(NINE_GRID[idx][1] * SCREEN_H)
        print(f"  Point {idx+1}/9 → screen ({sx},{sy}) — look at the target")

    def feed(self, h, v):
        """Returns True when point collected."""
        if self._idx is None: return False
        self._bufh.append(h)
        self._bufv.append(v)
        if len(self._bufh) >= self.N:
            gh = float(np.median(self._bufh))
            gv = float(np.median(self._bufv))
            sx = NINE_GRID[self._idx][0] * SCREEN_W
            sy = NINE_GRID[self._idx][1] * SCREEN_H
            self.data.append({"gaze_h": gh, "gaze_v": gv,
                               "screen_x": sx, "screen_y": sy})
            print(f"  Saved: gaze=({gh:.3f},{gv:.3f}) → screen=({sx:.0f},{sy:.0f})")
            self._idx = None
            return True
        return False

    @property
    def collecting(self): return self._idx is not None
    @property
    def progress(self): return len(self._bufh)/self.N if self._idx is not None else 0.0
    @property
    def n_collected(self): return len(self.data)

    def ready(self): return len(self.data) >= 9

    def map(self, h, v, power=2.0):
        """
        IDW mapping from gaze (h,v) → screen (x,y).

        For each calibration point p_i:
          d_i = euclidean distance from (h,v) to p_i.gaze
          w_i = 1 / d_i^power

        screen_x = Σ(w_i * p_i.screen_x) / Σ(w_i)
        screen_y = Σ(w_i * p_i.screen_y) / Σ(w_i)
        """
        if not self.ready():
            # Fallback: simple linear if not enough points
            return h * SCREEN_W, v * SCREEN_H

        sum_w = 0.0; sum_x = 0.0; sum_y = 0.0
        for p in self.data:
            d = np.hypot(h - p["gaze_h"], v - p["gaze_v"])
            if d < 1e-9:
                # Exactly on a calibration point
                return p["screen_x"], p["screen_y"]
            w = 1.0 / (d ** power)
            sum_w += w
            sum_x += w * p["screen_x"]
            sum_y += w * p["screen_y"]

        return sum_x / sum_w, sum_y / sum_w

    def save(self, path="calibration_9pt.json"):
        with open(path, "w") as f: json.dump(self.data, f, indent=2)
        print(f"Saved → {path}")

    def load(self, path="calibration_9pt.json"):
        if os.path.exists(path):
            with open(path) as f: self.data = json.load(f)
            print(f"Loaded ← {path}  ({len(self.data)} points)")
            return True
        return False


# ═══════════════════════════════════════════════════════════════════════════════
#  Safety Controller
# ═══════════════════════════════════════════════════════════════════════════════
class SafetyController:
    """
    Manages enable/disable/quit with safe defaults.

    Rules:
    - Tracking starts OFF
    - If face lost for > lost_timeout seconds, freeze pointer (don't snap)
    - If mouse reaches screen corners, disable tracking
    - Quit key releases camera + destroys windows cleanly
    """
    def __init__(self, lost_timeout=2.0):
        self.enabled      = False
        self.lost_timeout = lost_timeout
        self._face_lost_t = None

    def toggle(self):
        self.enabled = not self.enabled
        status = "ENABLED" if self.enabled else "DISABLED"
        print(f"  Tracking {status}")
        return self.enabled

    def report_face(self, detected):
        """Call every frame. Returns True if we should use gaze data."""
        if not self.enabled:
            return False
        if detected:
            self._face_lost_t = None
            return True
        else:
            if self._face_lost_t is None:
                self._face_lost_t = time.time()
            if time.time() - self._face_lost_t > self.lost_timeout:
                # Face lost too long — freeze (don't move)
                return False
            return False  # Always freeze when no face


# ═══════════════════════════════════════════════════════════════════════════════
#  Metrics Collector (for research evaluation)
# ═══════════════════════════════════════════════════════════════════════════════
class MetricsCollector:
    """
    Records per-frame data for offline analysis.

    CSV columns:
      timestamp, raw_h, raw_v, screen_x, screen_y, target_x, target_y,
      error_px, face_detected
    """
    def __init__(self, path="gaze_metrics.csv"):
        self.path    = path
        self._rows   = []
        self.target  = None  # Set externally to current target position

    def record(self, raw_h, raw_v, sx, sy, face):
        tx, ty = self.target if self.target else (-1, -1)
        err = np.hypot(sx-tx, sy-ty) if self.target else -1
        self._rows.append({
            "timestamp": time.time(),
            "raw_h": round(raw_h, 4),
            "raw_v": round(raw_v, 4),
            "screen_x": int(sx),
            "screen_y": int(sy),
            "target_x": int(tx),
            "target_y": int(ty),
            "error_px": round(err, 1),
            "face": int(face),
        })

    def summary(self):
        if not self._rows: return
        errors = [r["error_px"] for r in self._rows if r["error_px"] >= 0]
        if errors:
            print(f"\n── Metrics Summary ({'n'}={len(errors)} frames) ──")
            print(f"  Mean error  : {np.mean(errors):.1f} px")
            print(f"  Median error: {np.median(errors):.1f} px")
            print(f"  Std dev     : {np.std(errors):.1f} px")
            print(f"  Max error   : {np.max(errors):.1f} px")

    def save(self):
        if not self._rows: return
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self._rows[0].keys())
            w.writeheader(); w.writerows(self._rows)
        print(f"Metrics saved → {self.path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  EMA + Amplify helpers (same as before)
# ═══════════════════════════════════════════════════════════════════════════════
class EMA:
    def __init__(self, a=0.25): self.a=a; self.v=None
    def update(self, x):
        self.v = x if self.v is None else self.a*x+(1-self.a)*self.v
        return self.v
    def reset(self): self.v=None

def amplify(r, s): return float(np.clip(0.5+(r-0.5)*s, 0.0, 1.0))


# ═══════════════════════════════════════════════════════════════════════════════
#  Dwell clicker
# ═══════════════════════════════════════════════════════════════════════════════
class DwellClicker:
    def __init__(self, radius=50, dwell_ms=1500, cooldown_ms=2000):
        self.radius=radius; self.dwell_ms=dwell_ms; self.cooldown_ms=cooldown_ms
        self._ax=None; self._ay=None; self._t=None; self._last=0.0; self.progress=0.0

    def update(self, x, y):
        now=time.time()
        if now-self._last < self.cooldown_ms/1000: self.progress=0.0; return False
        if self._ax is None: self._ax=x; self._ay=y; self._t=now; self.progress=0.0; return False
        if np.hypot(x-self._ax,y-self._ay) > self.radius:
            self._ax=x; self._ay=y; self._t=now; self.progress=0.0; return False
        elapsed=(now-self._t)*1000
        self.progress=min(elapsed/self.dwell_ms,1.0)
        if elapsed>=self.dwell_ms:
            self._last=now; self._ax=None; self.progress=0.0; return True
        return False


# ═══════════════════════════════════════════════════════════════════════════════
#  Main loop
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    calib    = NinePointCalibration()
    calib.load()

    safety   = SafetyController(lost_timeout=1.5)
    ema_h    = EMA(0.25); ema_v = EMA(0.25)
    dwell    = DwellClicker()
    metrics  = MetricsCollector()

    sensitivity = 1.0   # IDW handles amplification via calibration
    alpha       = 0.25
    sx = SCREEN_W//2;  sy = SCREEN_H//2
    calib_idx   = 0     # which 9-point target to collect next
    raw_h = raw_v = 0.5
    MARGIN = 30

    print("\n=== STAGE 6: Full System ===")
    print("  N = start 9-point calibration (then press SPACE for each point)")
    print("  T = toggle tracking")
    print("  E = start metrics evaluation session")
    print("  S = save calibration + metrics")
    print("  Q = quit\n")

    eval_mode   = False
    eval_targets = [(int(fx*SCREEN_W), int(fy*SCREEN_H))
                    for fx,fy in NINE_GRID]
    eval_idx    = 0

    with mp_face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as face_mesh:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            frame = cv2.flip(frame, 1)
            ih, iw = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = face_mesh.process(rgb)
            rgb.flags.writeable = True

            face = bool(results.multi_face_landmarks)

            if face:
                lm = results.multi_face_landmarks[0]
                raw_h, raw_v = get_gaze(lm, iw, ih)
                if calib.collecting:
                    calib.feed(raw_h, raw_v)

            if safety.report_face(face):
                ema_h.alpha = alpha; ema_v.alpha = alpha
                # IDW maps directly to screen coords
                mapped_x, mapped_y = calib.map(raw_h, raw_v)
                sm_x = ema_h.update(mapped_x)
                sm_y = ema_v.update(mapped_y)
                sx = int(np.clip(sm_x, MARGIN, SCREEN_W-MARGIN))
                sy = int(np.clip(sm_y, MARGIN, SCREEN_H-MARGIN))

                try:
                    pyautogui.moveTo(sx, sy, duration=0)
                except pyautogui.FailSafeException:
                    safety.enabled = False
                    print("  FAILSAFE — tracking OFF")

                if dwell.update(sx, sy):
                    try:
                        pyautogui.click()
                        print(f"  DWELL CLICK ({sx},{sy})")
                    except: pass

                if eval_mode:
                    metrics.target = eval_targets[eval_idx % len(eval_targets)]
                    metrics.record(raw_h, raw_v, sx, sy, face)

            elif not face:
                ema_h.reset(); ema_v.reset()

            # ── HUD ────────────────────────────────────────────────────────
            ol = frame.copy()
            cv2.rectangle(ol,(0,0),(iw,80),(0,0,0),-1)
            cv2.addWeighted(ol,0.5,frame,0.5,0,frame)
            def p(t,r,c=(180,180,180)):
                cv2.putText(frame,t,(8,18+r*20),cv2.FONT_HERSHEY_SIMPLEX,0.42,c,1)

            tk = safety.enabled
            p(f"TRACKING: {'ON' if tk else 'OFF'}  |  9pt: {calib.n_collected}/9  |  face:{face}",
              0, (0,255,0) if tk else (0,0,220))
            p(f"gaze=({raw_h:.3f},{raw_v:.3f})  screen=({sx},{sy})", 1, (0,220,255))
            p(f"N=9pt-calib  SPACE=next-point  T=toggle  E=eval  S=save  Q=quit", 2, (100,100,100))

            if calib.collecting:
                bw = int(iw*calib.progress)
                cv2.rectangle(frame,(0,ih-10),(bw,ih),(0,200,80),-1)

            if dwell.progress > 0:
                cx,cy = iw-50,ih-50
                cv2.ellipse(frame,(cx,cy),(25,25),-90,0,int(360*dwell.progress),(0,255,255),3)

            if eval_mode:
                tx,ty = eval_targets[eval_idx % len(eval_targets)]
                cv2.putText(frame,f"EVAL target {eval_idx%9+1}/9",
                            (8,ih-10),cv2.FONT_HERSHEY_SIMPLEX,0.4,(255,200,0),1)

            cv2.imshow("Stage 6 - Full System", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):   break
            elif key == ord('t'): safety.toggle(); ema_h.reset(); ema_v.reset()
            elif key == ord('n'):
                calib.data = []   # reset
                calib_idx  = 0
                calib.start_point(calib_idx)
            elif key == ord(' ') and not calib.collecting:
                calib_idx = (calib_idx + 1) % 9
                calib.start_point(calib_idx)
            elif key == ord('e'):
                eval_mode = not eval_mode
                print(f"  Eval mode: {'ON' if eval_mode else 'OFF'}")
            elif key == ord('s'):
                calib.save(); metrics.save(); metrics.summary()
            elif key == 82: alpha = min(alpha+0.05, 1.0)
            elif key == 84: alpha = max(alpha-0.05, 0.05)

    cap.release()
    cv2.destroyAllWindows()
    metrics.summary()


if __name__ == "__main__":
    main()
