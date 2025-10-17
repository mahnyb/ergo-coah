import numpy as np
from collections import deque

# COCO-17 keypoint indices (Ultralytics order)
NOSE=0; L_EYE=1; R_EYE=2; L_EAR=3; R_EAR=4
L_SH=5; R_SH=6; L_EL=7; R_EL=8; L_WR=9; R_WR=10
L_HIP=11; R_HIP=12; L_KNE=13; R_KNE=14; L_ANK=15; R_ANK=16

def angle(a, b, c):
    """Angle ABC (at b) in degrees; a,b,c are (x,y)."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cosang = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def line_tilt_deg(p_left, p_right):
    """Tilt of a line vs horizontal (positive when right is higher)."""
    dx, dy = p_right[0]-p_left[0], p_right[1]-p_left[1]
    return float(np.degrees(np.arctan2(-dy, dx)))  # image y grows downwards

def safe_mid(a, b):
    return ((a[0]+b[0])/2.0, (a[1]+b[1])/2.0)

def as_xy_list(kps_xy):
    """
    Convert Ultralytics keypoints (shape [17,2] or [17,3]) to [(x,y), ...].
    Fills non-finite with (nan, nan).
    """
    arr = np.asarray(kps_xy)
    if arr.shape[1] >= 2:
        xs = arr[:, 0]
        ys = arr[:, 1]
    else:
        raise ValueError("Keypoints array must have at least 2 columns (x,y).")
    pts = []
    for x, y in zip(xs, ys):
        if np.isfinite(x) and np.isfinite(y):
            pts.append((float(x), float(y)))
        else:
            pts.append((np.nan, np.nan))
    return pts

# smoothing
class Smoother:
    """Moving average for scalar features and risks."""
    def __init__(self, maxlen=10, alpha=None):
        self.values = deque(maxlen=maxlen)
        self.alpha = alpha  # if set, EMA; otherwise simple mean
        self.ema = None
    def push(self, x: float):
        x = float(x)
        self.values.append(x)
        if self.alpha is not None:
            self.ema = x if self.ema is None else (self.alpha*x + (1-self.alpha)*self.ema)
            return self.ema
        return self.mean
    @property
    def mean(self):
        if not self.values: return 0.0
        return sum(self.values)/len(self.values)

# view detection & view-aware angles

def _dist(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))

def view_estimate(pts, kp_conf=None, min_conf=0.35):
    """
    Heuristic: if the projected shoulder width is small compared to torso length,
    we assume a SIDE view; otherwise FRONT.
    Returns: ("front"|"side", "L"|"R"|None)  # side: dominant side with higher confidences
    """
    LSH, RSH, LHIP, RHIP = L_SH, R_SH, L_HIP, R_HIP
    # if any is NaN, default to front
    for i in (LSH, RSH, LHIP, RHIP):
        if not (np.isfinite(pts[i][0]) and np.isfinite(pts[i][1])):
            return "front", None

    shoulder_width = abs(pts[LSH][0] - pts[RSH][0])
    torso_len = _dist(safe_mid(pts[LHIP], pts[RHIP]), safe_mid(pts[LSH], pts[RSH])) + 1e-6
    ratio = shoulder_width / torso_len

    if ratio < 0.35:
        # SIDE view; pick side with higher visibility (L-chain vs R-chain)
        L_chain = [L_SH, L_EL, L_WR, L_HIP, L_KNE, L_ANK]
        R_chain = [R_SH, R_EL, R_WR, R_HIP, R_KNE, R_ANK]
        def side_score(chain):
            s = 0.0
            for j in chain:
                good = np.isfinite(pts[j][0]) and np.isfinite(pts[j][1])
                conf = (kp_conf[j] if kp_conf is not None and j < len(kp_conf) else 1.0)
                s += conf if good else 0.0
            return s
        dom = "L" if side_score(L_chain) >= side_score(R_chain) else "R"
        return "side", dom
    else:
        return "front", None

def trunk_flexion_front(kp):
    """Angle between vector (mid-hip -> mid-shoulder) and vertical (front/oblique views)."""
    mid_hip = safe_mid(kp[L_HIP], kp[R_HIP])
    mid_sh  = safe_mid(kp[L_SH], kp[R_SH])
    u = np.array([mid_sh[0]-mid_hip[0], mid_sh[1]-mid_hip[1]])
    v = np.array([0, -1])  # vertical up
    denom = (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)
    cosang = np.clip(np.dot(u, v) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def trunk_flexion_side(kp, side="L"):
    """Use one side only (hip->shoulder vs vertical) for side view."""
    sh = L_SH if side == "L" else R_SH
    hp = L_HIP if side == "L" else R_HIP
    u = np.array([kp[sh][0]-kp[hp][0], kp[sh][1]-kp[hp][1]])
    v = np.array([0, -1])
    denom = (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)
    cosang = np.clip(np.dot(u, v) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def neck_flexion_deg(kp):
    neck = safe_mid(kp[L_SH], kp[R_SH])
    # use ears midpoint if available; else nose
    head = kp[NOSE]
    if np.isfinite(kp[L_EAR][0]) and np.isfinite(kp[R_EAR][0]):
        head = safe_mid(kp[L_EAR], kp[R_EAR])
    u = np.array([head[0]-neck[0], head[1]-neck[1]])
    v = np.array([0, -1])
    denom = (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)
    cosang = np.clip(np.dot(u, v) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosang)))

def knee_flexion_best(kp, side="auto"):
    """
    Knee flexion for the leg we trust more:
    - side="L"/"R": use that leg only
    - side="auto": take max of left/right (safer when one is occluded)
    """
    left  = angle(kp[L_HIP], kp[L_KNE], kp[L_ANK])
    right = angle(kp[R_HIP], kp[R_KNE], kp[R_ANK])
    if side == "L":
        return left
    elif side == "R":
        return right
    return max(left, right)

def sidebend_deg(kp):
    """Torso lateral tilt using shoulder line vs horizontal (front/oblique)."""
    return abs(line_tilt_deg(kp[L_SH], kp[R_SH]))

# convenience wrappers for backward compatibility 
def trunk_flexion_deg(kp, view="front", side="L"):
    return trunk_flexion_front(kp) if view != "side" else trunk_flexion_side(kp, side=side)
def knee_flexion_deg(kp, view="front", side="auto"):
    return knee_flexion_best(kp, side=side if view == "side" else "auto")
