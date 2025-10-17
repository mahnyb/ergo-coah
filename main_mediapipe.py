import cv2, sys
import numpy as np
from collections import deque
import mediapipe as mp

from pose_utils import Smoother  
from risk_rules import RiskStats, score_angles
from config import (
    SMOOTH_WINDOW, ALERT_PERSIST_FRAMES, COOLDOWN_FRAMES,
    PRESETS, DEFAULT_PRESET
)

DEBUG = True  # starts ON; press D to toggle

def draw_panel(img, x, y, w, h, alpha=0.55):
    """Draw a translucent black panel."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x+w, y+h), (0,0,0), -1)
    return cv2.addWeighted(overlay, alpha, img, 1-alpha, 0)


mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# TTS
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

def angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cosang = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

# ergonomic angles 
def trunk_flexion_deg(lm):
    mid_hip = np.array([(lm[23][0]+lm[24][0])/2, (lm[23][1]+lm[24][1])/2])
    mid_sh  = np.array([(lm[11][0]+lm[12][0])/2, (lm[11][1]+lm[12][1])/2])
    vec = mid_sh - mid_hip
    v_up = np.array([0,-1])
    cosang = np.clip(np.dot(vec,v_up)/(np.linalg.norm(vec)*np.linalg.norm(v_up)+1e-6), -1, 1)
    return np.degrees(np.arccos(cosang))

def neck_flexion_deg(lm):
    mid_sh = np.array([(lm[11][0]+lm[12][0])/2, (lm[11][1]+lm[12][1])/2])
    head   = np.array([(lm[7][0]+lm[8][0])/2, (lm[7][1]+lm[8][1])/2])  # ears
    vec = head - mid_sh
    v_up = np.array([0,-1])
    cosang = np.clip(np.dot(vec,v_up)/(np.linalg.norm(vec)*np.linalg.norm(v_up)+1e-6), -1, 1)
    return np.degrees(np.arccos(cosang))

def knee_flexion_deg(lm):
    L = angle(lm[23], lm[25], lm[27])  # left hip-knee-ankle
    R = angle(lm[24], lm[26], lm[28])  # right hip-knee-ankle
    return max(L, R)

def sidebend_deg(lm):
    # shoulder height difference relative to torso length
    l_sh, r_sh = lm[11], lm[12]
    l_hip, r_hip = lm[23], lm[24]
    torso_h = abs(((l_hip[1]+r_hip[1])/2) - ((l_sh[1]+r_sh[1])/2)) + 1e-6
    dy = abs(l_sh[1] - r_sh[1])
    return np.degrees(np.arctan2(dy, torso_h))

# calibration storage 
baseline = {"trunk":0, "neck":0, "knee":0, "side":0}
calibrated = False


def main():
    global calibrated, baseline, DEBUG

    preset_name = DEFAULT_PRESET
    thresholds = PRESETS[preset_name]["thresholds"]
    weights = PRESETS[preset_name]["weights"]

    sm_trunk = Smoother(SMOOTH_WINDOW)
    sm_neck  = Smoother(SMOOTH_WINDOW)
    sm_knee  = Smoother(SMOOTH_WINDOW)
    sm_side  = Smoother(SMOOTH_WINDOW)

    risk_history = deque(maxlen=ALERT_PERSIST_FRAMES)
    cooldown = 0

    cap = cv2.VideoCapture(0) if len(sys.argv)==1 else cv2.VideoCapture(sys.argv[1])
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok: break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)

            label = "NO PERSON"
            color = (128,128,128)
            details_str = ""

            if res.pose_landmarks:
                h,w,_ = frame.shape
                lm = [(p.x*w, p.y*h) for p in res.pose_landmarks.landmark]

                # smoothed raw angles 
                t_raw = sm_trunk.push(trunk_flexion_deg(lm))
                n_raw = sm_neck.push(neck_flexion_deg(lm))
                k_raw = sm_knee.push(knee_flexion_deg(lm))
                s_raw = sm_side.push(sidebend_deg(lm))

                # adjusted angles for scoring (subtract baseline if calibrated) 
                trunk = t_raw - (baseline["trunk"] if calibrated else 0.0)
                neck  = n_raw - (baseline["neck"]  if calibrated else 0.0)
                knee  = k_raw - (baseline["knee"]  if calibrated else 0.0)
                side  = s_raw - (baseline["side"]  if calibrated else 0.0)

                composite, info = score_angles(
                    RiskStats(trunk=trunk, knee=knee, neck=neck, sidebend=side),
                    thresholds, weights
                )

                risk_history.append(info["class"])

                if len(risk_history) == risk_history.maxlen and cooldown == 0:
                    if all(c in ("HIGH","CAUTION") for c in risk_history):
                        if info["class"] == "HIGH":
                            speak("High risk. Keep your back straight and bend your knees.") if TTS else None
                        elif info["class"] == "CAUTION":
                            speak("Caution. Adjust posture.") if TTS else None
                        cooldown = COOLDOWN_FRAMES
                if cooldown>0: cooldown-=1

                label = f"{info['class']} score:{composite}"
                color = (0,255,0) if info["class"]=="OK" else ((0,255,255) if info["class"]=="CAUTION" else (0,0,255))
                bd = info["breakdown"]
                details_str = f"T:{trunk:.0f}  K:{knee:.0f}  N:{neck:.0f}  S:{side:.0f}"

                mp_drawing.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            cv2.rectangle(frame, (10,10), (w-10, 80), (0,0,0), -1)
            cv2.putText(frame, label, (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
            cv2.putText(frame, details_str, (20,70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2, cv2.LINE_AA)

            if DEBUG and res.pose_landmarks:
                # info["breakdown"] holds (deg, pts) per joint, but deg are our adjusted angles
                bd = info["breakdown"]
                # translucent panel on the left
                frame = draw_panel(frame, 10, 90, 360, 150, alpha=0.55)
                x0, y0 = 20, 110
                line = 22

                # row 1: RAW angles
                cv2.putText(frame, f"RAW  T:{t_raw:.1f}  K:{k_raw:.1f}  N:{n_raw:.1f}  S:{s_raw:.1f}",
                            (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1, cv2.LINE_AA)

                # row 2: BASELINE
                cv2.putText(frame, f"BASE T:{baseline['trunk']:.1f}  K:{baseline['knee']:.1f}  N:{baseline['neck']:.1f}  S:{baseline['side']:.1f}",
                            (x0, y0+line), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1, cv2.LINE_AA)

                # row 3: ADJ(=RAW-BASE) used for scoring
                cv2.putText(frame, f"ADJ  T:{trunk:.1f}  K:{knee:.1f}  N:{neck:.1f}  S:{side:.1f}",
                            (x0, y0+2*line), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

                # row 4: Points per joint and total
                t_pts = bd['trunk'][1]; k_pts = bd['knee'][1]; n_pts = bd['neck'][1]; s_pts = bd['sidebend'][1]
                cv2.putText(frame, f"PTS  T:{t_pts}  K:{k_pts}  N:{n_pts}  S:{s_pts}   TOTAL:{composite}",
                            (x0, y0+3*line), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 1, cv2.LINE_AA)


            cv2.imshow("ErgoCoach — press Q=quit, C=calibrate", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'),27):
                break
            elif key in (ord('c'), ord('C')):
                baseline = {"trunk": trunk, "neck": neck, "knee": knee, "side": side}
                calibrated = True
                print(f"[INFO] Baseline set: {baseline}")
            elif key in (ord('d'), ord('D')):
                DEBUG = not DEBUG
                print(f"[INFO] Debug overlay: {'ON' if DEBUG else 'OFF'}")


    cap.release()
    cv2.destroyAllWindows()

if __name__=="__main__":
    main()
