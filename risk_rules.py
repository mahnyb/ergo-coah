from dataclasses import dataclass
from typing import Dict, Tuple

@dataclass
class RiskStats:
    trunk: float
    knee: float
    neck: float
    sidebend: float

def score_angles(stats: RiskStats, thresholds, weights) -> Tuple[int, Dict]:
    """
    Map angles -> risk points using RULA/REBA-lite thresholds.
    Returns (composite_score, info_dict)
      - composite_score: int (rounded weighted sum)
      - info_dict: {"class": "OK|CAUTION|HIGH", "breakdown": {"trunk": (deg, pts), ...}}
    """
    pts_total = 0.0
    breakdown = {}

    # trunk
    t = stats.trunk
    t_pts = 0 if t < thresholds.trunk_low else (1 if t < thresholds.trunk_high else 2)
    pts_total += t_pts * weights.trunk
    breakdown["trunk"] = (t, t_pts)

    # knee  (encourage knee bend for pick-up; conservative default)
    k = stats.knee
    k_pts = 0 if k < thresholds.knee_low else (1 if k < thresholds.knee_high else 2)
    pts_total += k_pts * weights.knee
    breakdown["knee"] = (k, k_pts)

    # neck
    n = stats.neck
    n_pts = 0 if n < thresholds.neck_low else (1 if n < thresholds.neck_high else 2)
    pts_total += n_pts * weights.neck
    breakdown["neck"] = (n, n_pts)

    # side-bend
    s = stats.sidebend
    s_pts = 0 if s < thresholds.sidebend_warn else (1 if s < thresholds.sidebend_high else 2)
    pts_total += s_pts * weights.sidebend
    breakdown["sidebend"] = (s, s_pts)

    composite = int(round(pts_total))
    if composite >= 4:
        klass = "HIGH"
    elif composite >= 2:
        klass = "CAUTION"
    else:
        klass = "OK"

    return composite, {"class": klass, "breakdown": breakdown}
