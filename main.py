import cv2, time, sys, platform
import numpy as np
from collections import deque
from ultralytics import YOLO
from pose_utils import (
    as_xy_list, trunk_flexion_deg, neck_flexion_deg,
    knee_flexion_deg, sidebend_deg, Smoother, view_estimate
)
from risk_rules import RiskStats, score_angles
from config import (
    MODEL_WEIGHTS, CAMERA_INDEX, SMOOTH_WINDOW, ALERT_PERSIST_FRAMES,
    COOLDOWN_FRAMES, PRESETS, DEFAULT_PRESET
)

IS_MAC = platform.system() == "Darwin"

# visibility threshold for keypoints 
MIN_KP_CONF = 0.35

# runtime mode (upper-body friendly default)
MODE = "upper"  # "upper" or "pickup"
FONT_SCALE = 0.8
TEXT_THICK = 2

def kp_visible(kp_xy, kp_conf, idx):
    x, y = kp_xy[idx]
    conf = (kp_conf[idx] if kp_conf is not None and idx < len(kp_conf) else 1.0)
    return np.isfinite(x) and np.isfinite(y) and conf >= MIN_KP_CONF

# optional TTS
try:
    import pyttsx3
    TTS = pyttsx3.init()
except Exception:
    TTS = None

def speak(msg: str):
    if TTS:
        TTS.stop()
        TTS.say(msg)
        TTS.runAndWait()

def draw_label(img, text, x, y, color=(0,255,0)):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE, color, TEXT_THICK, cv2.LINE_AA)

def parse_source(argv):
    
    if len(argv) > 1:
        arg = argv[1]
        if arg.isdigit():
            return int(arg)
        return arg
    return CAMERA_INDEX

def open_capture(source):
    
    if isinstance(source, str) and not source.isdigit():
        return cv2.VideoCapture(source)
    idx = int(source) if isinstance(source, (int, str)) else CAMERA_INDEX
    if IS_MAC:
        return cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
    return cv2.VideoCapture(idx)

def main():
    global MODE

    preset_name = DEFAULT_PRESET
    thresholds = PRESETS[preset_name]["thresholds"]
    weights = PRESETS[preset_name]["weights"]

    print(f"[INFO] Preset: {preset_name}")
    print("[INFO] Loading pose model...")
    model = YOLO(MODEL_WEIGHTS)
    print("[INFO] Model loaded.")

    source = parse_source(sys.argv)
    print(f"[INFO] Opening source: {source} (macOS={IS_MAC})")
    cap = open_capture(source)

    if not cap.isOpened():
        if not (isinstance(source, str) and not source.isdigit()) and int(source) == 0:
            print("[WARN] Camera index 0 failed. Trying index 1...")
            cap.release()
            cap = open_capture(1)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        raise SystemExit(1)

    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    except Exception:
        pass

    sm_trunk = Smoother(SMOOTH_WINDOW)
    sm_neck  = Smoother(SMOOTH_WINDOW)
    sm_knee  = Smoother(SMOOTH_WINDOW)
    sm_side  = Smoother(SMOOTH_WINDOW)

    risk_history = deque(maxlen=ALERT_PERSIST_FRAMES)
    cooldown = 0

    print("[INFO] Streaming started. Press Q or Esc to quit. Press P for pickup mode, U for upper-body mode.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[WARN] Frame grab failed; stopping.")
            break

        res = model.predict(frame, verbose=False)[0]

        kp_xyc = None
        kp_conf = None
        if res.keypoints is not None and len(res.keypoints) > 0:
            try:
                confs_per_person = res.keypoints.conf.cpu().numpy()
                idx = int(np.argmax(confs_per_person.mean(axis=1)))
                kp_xyc = res.keypoints.xy[idx].cpu().numpy()
                kp_conf = confs_per_person[idx]
            except Exception:
                kp_xyc = None
                kp_conf = None

        label = "NO PERSON"
        color = (128,128,128)
        details_str = ""

        if kp_xyc is not None:
            pts = as_xy_list(kp_xyc)

            # estimate current view & dominant side (for side view)
            view, dom_side = view_estimate(pts, kp_conf, min_conf=MIN_KP_CONF)  # view: "front" or "side"

            if MODE == "pickup":
                # full body required for pickup mode
                REQ = [5, 6, 11, 12, 13, 14, 15, 16]
                visible_ok = all(kp_visible(pts, kp_conf, i) for i in REQ)
                knee_weight = weights.knee
            else:
                # upper-body mode: only shoulders + hips required
                REQ = [5, 6, 11, 12]
                visible_ok = all(kp_visible(pts, kp_conf, i) for i in REQ)
                knee_weight = 0.0

            orig_knee_w = weights.knee
            weights.knee = knee_weight

            if visible_ok:
                # view-aware trunk & knee
                trunk = sm_trunk.push(trunk_flexion_deg(pts, view=view, side=(dom_side or "L")))
                neck  = sm_neck.push(neck_flexion_deg(pts))
                if MODE == "pickup":
                    knee = sm_knee.push(knee_flexion_deg(pts, view=view, side=(dom_side or "auto")))
                    side = sm_side.push(sidebend_deg(pts))  # sidebend still useful in front view
                else:
                    knee = 0.0
                    side = sm_side.push(sidebend_deg(pts))

                composite, info = score_angles(
                    RiskStats(trunk=trunk, knee=knee, neck=neck, sidebend=side),
                    thresholds, weights
                )
                risk_history.append(info["class"])

                if len(risk_history) == risk_history.maxlen and cooldown == 0:
                    if all(c in ("HIGH", "CAUTION") for c in risk_history):
                        if info["class"] == "HIGH":
                            if MODE == "pickup" and knee < 30 and trunk > 45:
                                speak("High risk. Keep your back straight and bend your knees.") if TTS else None
                            else:
                                speak("High risk. Keep your back neutral.") if TTS else None
                        elif info["class"] == "CAUTION":
                            speak("Caution. Adjust posture.") if TTS else None
                        cooldown = COOLDOWN_FRAMES

                if cooldown > 0:
                    cooldown -= 1

                label = f"{info['class']}  score:{composite}  [{MODE}/{view}]"
                color = (0,255,0) if info["class"]=="OK" else ((0,255,255) if info["class"]=="CAUTION" else (0,0,255))
                if MODE == "pickup":
                    details_str = f"T:{trunk:.0f}  K:{knee:.0f}  N:{neck:.0f}  S:{side:.0f}"
                else:
                    details_str = f"T:{trunk:.0f}  N:{neck:.0f}  S:{side:.0f}"
            else:
                label = "NEEDS MORE BODY IN FRAME" if MODE=="pickup" else "MOVE A BIT BACK / CENTER"
                color = (200,200,200)
                details_str = "Tip: include hips, knees, ankles." if MODE=="pickup" else "Tip: shoulders & hips must be visible."
                risk_history.clear()
                cooldown = 0

            for (x,y) in pts:
                if np.isfinite(x) and np.isfinite(y):
                    cv2.circle(frame, (int(x), int(y)), 3, (255,255,255), -1)

            weights.knee = orig_knee_w

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (10,10), (w-10, 80), (0,0,0), -1)
        draw_label(frame, f"{label}", 20, 40, color)
        draw_label(frame, details_str, 20, 70, (255,255,255))

        cv2.imshow("Ergo Coach — press [Q] to quit", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key in (ord('p'), ord('P')):
            MODE = "pickup"
            risk_history.clear(); cooldown = 0
            print("[INFO] Switched to PICKUP mode.")
        elif key in (ord('u'), ord('U')):
            MODE = "upper"
            risk_history.clear(); cooldown = 0
            print("[INFO] Switched to UPPER-BODY mode.")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
