import streamlit as st
import cv2, numpy as np
from ultralytics import YOLO
from pose_utils import as_xy_list, trunk_flexion_deg, neck_flexion_deg, knee_flexion_deg, sidebend_deg, Smoother
from risk_rules import RiskStats, score_angles
from config import MODEL_WEIGHTS, PRESETS

st.set_page_config(page_title="Ergo Coach", layout="wide")

preset_name = st.sidebar.selectbox("Preset", list(PRESETS.keys()), index=0)
thr = PRESETS[preset_name]["thresholds"]
wts = PRESETS[preset_name]["weights"]

st.sidebar.subheader("Thresholds (°)")
thr.trunk_low  = st.sidebar.slider("Trunk low", 0, 60, thr.trunk_low)
thr.trunk_high = st.sidebar.slider("Trunk high", 20, 120, thr.trunk_high)
thr.neck_low   = st.sidebar.slider("Neck low", 0, 30, thr.neck_low)
thr.neck_high  = st.sidebar.slider("Neck high", 10, 45, thr.neck_high)
thr.knee_low   = st.sidebar.slider("Knee low", 0, 60, thr.knee_low)
thr.knee_high  = st.sidebar.slider("Knee high", 30, 120, thr.knee_high)
thr.sidebend_warn = st.sidebar.slider("Side-bend warn", 0, 30, thr.sidebend_warn)
thr.sidebend_high = st.sidebar.slider("Side-bend high", 5, 45, thr.sidebend_high)

st.sidebar.subheader("Weights")
wts.trunk = st.sidebar.slider("Weight: trunk", 0.0, 2.0, wts.trunk, 0.1)
wts.knee  = st.sidebar.slider("Weight: knee", 0.0, 2.0, wts.knee, 0.1)
wts.neck  = st.sidebar.slider("Weight: neck", 0.0, 2.0, wts.neck, 0.1)
wts.sidebend = st.sidebar.slider("Weight: sidebend", 0.0, 2.0, wts.sidebend, 0.1)

st.title("Ergo Coach (desktop)")

source = st.sidebar.selectbox("Source", ["Webcam 0"])
cap = cv2.VideoCapture(0)

model = YOLO(MODEL_WEIGHTS)
sm_t = Smoother(10); sm_n = Smoother(10); sm_k = Smoother(10); sm_s = Smoother(10)

frame_slot = st.empty()
info_slot = st.empty()

while True:
    ok, frame = cap.read()
    if not ok: break
    res = model.predict(frame, verbose=False)[0]
    text = "NO PERSON"
    color = (128,128,128)

    if res.keypoints is not None and len(res.keypoints)>0:
        idx = int(np.argmax(res.keypoints.conf.cpu().numpy().mean(axis=1)))
        kp_xyc = res.keypoints.xy[idx].cpu().numpy()
        pts = as_xy_list(kp_xyc)
        trunk = sm_t.push(trunk_flexion_deg(pts))
        neck  = sm_n.push(neck_flexion_deg(pts))
        knee  = sm_k.push(knee_flexion_deg(pts))
        side  = sm_s.push(sidebend_deg(pts))
        comp, info = score_angles(RiskStats(trunk=trunk, knee=knee, neck=neck, sidebend=side), thr, wts)
        text = f"{info['class']}  score:{comp}  T:{trunk:.0f}° K:{knee:.0f}° N:{neck:.0f}° S:{side:.0f}°"
        color = (0,255,0) if info['class']=="OK" else ((0,255,255) if info['class']=="CAUTION" else (0,0,255))

        for (x,y) in pts:
            if np.isfinite(x) and np.isfinite(y):
                cv2.circle(frame, (int(x),int(y)), 3, (255,255,255), -1)

    cv2.putText(frame, text, (12,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_slot.image(frame, channels="RGB")
