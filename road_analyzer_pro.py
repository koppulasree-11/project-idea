import cv2
import numpy as np
import os
import time
from datetime import datetime
from collections import deque

# ============================================================
#  ROAD ANALYZER PRO — Retro-Reflectivity Replacement System
#  Handles: Rain | Sun | Night | Dark | Overcast
#  Detects: Lanes, Studs, Signs ONLY (no sky/buildings)
#  Reports: Damage %, Lifespan, Priority Action
# ============================================================

# ─── GLOBAL STATE ───────────────────────────────────────────
ri_history      = deque(maxlen=20)
damage_history  = deque(maxlen=30)
ALPHA           = 0.3
max_damage_frame  = None
max_damage_score  = 0
frame_count       = 0
session_start     = time.time()

# ─── ENVIRONMENT DETECTION ──────────────────────────────────
def detect_environment(frame):
    """
    Classify lighting & weather: NIGHT / DARK / RAIN / SUNNY / OVERCAST
    Returns: env_type (str), brightness (float), is_wet (bool)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    brightness    = np.mean(gray)
    saturation    = np.mean(hsv[:, :, 1])
    blue_channel  = np.mean(frame[:, :, 0])
    green_channel = np.mean(frame[:, :, 1])

    # Wet road: low saturation, high blue, reflective highlights
    bright_px = np.sum(gray > 200) / gray.size
    is_wet    = (blue_channel > green_channel * 1.05 and bright_px > 0.02
                 and saturation < 60)

    if brightness < 40:
        env = "NIGHT"
    elif brightness < 80:
        env = "DARK"
    elif is_wet and saturation < 50:
        env = "RAIN"
    elif saturation < 40 and brightness > 140:
        env = "OVERCAST"
    elif brightness > 160:
        env = "SUNNY"
    else:
        env = "NORMAL"

    return env, brightness, is_wet

# ─── ADAPTIVE PREPROCESSING ─────────────────────────────────
def adaptive_preprocess(frame, env, brightness):
    """
    Normalize the frame to 'normal daylight' equivalent so all
    downstream detectors work without environment-specific branches.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if env in ("NIGHT", "DARK"):
        # CLAHE — contrast-limited adaptive histogram equalization
        clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
        gray  = clahe.apply(gray)
        # Gamma correction  γ < 1 → brighten
        gamma  = 0.45 if env == "NIGHT" else 0.60
        lut    = np.array([((i / 255.0) ** gamma) * 255
                           for i in range(256)], dtype=np.uint8)
        gray   = cv2.LUT(gray, lut)
        frame  = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    elif env == "SUNNY":
        # Reduce glare — gamma > 1 → darken
        gamma  = 1.6
        lut    = np.array([((i / 255.0) ** gamma) * 255
                           for i in range(256)], dtype=np.uint8)
        gray   = cv2.LUT(gray, lut)
        # CLAHE to recover local contrast lost by darkening
        clahe  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray   = clahe.apply(gray)
        frame  = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    elif env == "RAIN":
        # De-haze / sharpen to cut through wet blur
        kernel = np.array([[-1, -1, -1],
                           [-1,  9, -1],
                           [-1, -1, -1]])
        frame  = cv2.filter2D(frame, -1, kernel)
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe  = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(6, 6))
        gray   = clahe.apply(gray)
        frame  = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    elif env == "OVERCAST":
        clahe  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray   = clahe.apply(gray)
        frame  = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    else:
        clahe  = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        gray   = clahe.apply(gray)

    return frame, gray

# ─── STRICT ROAD ROI (NO SKY / BUILDINGS) ───────────────────
def create_road_mask(frame, env):
    """
    Bottom-half trapezoid only.  Sky, buildings, and roadside are
    fully excluded.  ROI tightens further for rain/night to reduce
    specular reflection noise.
    """
    h, w = frame.shape[:2]
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Adaptive color range for road surface
    if env in ("NIGHT", "DARK"):
        lower = np.array([0,  0,  20])
        upper = np.array([180, 80, 160])
    elif env == "RAIN":
        lower = np.array([0,  0,  40])
        upper = np.array([180, 70, 200])
    elif env == "SUNNY":
        lower = np.array([0,  0,  80])
        upper = np.array([180, 55, 220])
    else:
        lower = np.array([0,  0,  50])
        upper = np.array([180, 60, 190])

    road_color = cv2.inRange(hsv, lower, upper)

    # Strict trapezoid: ONLY the road surface, well below the horizon
    top_y   = int(h * 0.52)   # Never go above 52 % from top
    bot_y   = int(h * 0.97)
    left_t  = int(w * 0.12)
    right_t = int(w * 0.88)
    left_b  = int(w * 0.05)
    right_b = int(w * 0.95)

    roi_pts  = np.array([[
        (left_b,  bot_y),
        (right_b, bot_y),
        (right_t, top_y),
        (left_t,  top_y)
    ]], dtype=np.int32)

    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roi_mask, roi_pts, 255)

    # Also hard-block top 50 % (sky / buildings)
    sky_block = np.zeros((h, w), dtype=np.uint8)
    sky_block[int(h * 0.50):, :] = 255
    roi_mask = cv2.bitwise_and(roi_mask, sky_block)

    road_mask = cv2.bitwise_and(road_color, roi_mask)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, k)
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, k)

    return road_mask

# ─── LANE DETECTION ─────────────────────────────────────────
def detect_lanes(gray, road_mask, env):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive Canny thresholds per environment
    if env in ("NIGHT", "DARK"):
        lo, hi = 30, 90
    elif env == "RAIN":
        lo, hi = 40, 100
    elif env == "SUNNY":
        lo, hi = 60, 150
    else:
        lo, hi = 50, 120

    edges = cv2.Canny(blur, lo, hi)
    edges = cv2.bitwise_and(edges, edges, mask=road_mask)

    lines     = cv2.HoughLinesP(edges, 1, np.pi / 180, 35,
                                minLineLength=25, maxLineGap=30)
    lane_mask = np.zeros_like(gray)

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            slope = abs((y2 - y1) / (x2 - x1 + 1e-6))
            # Accept diagonal lane lines (0.2–2.5 slope range)
            if 0.2 < slope < 2.5:
                cv2.line(lane_mask, (x1, y1), (x2, y2), 255, 4)

    return lane_mask

# ─── ROAD STUD DETECTION ────────────────────────────────────
def detect_studs(gray, road_mask, env, is_wet):
    masked = cv2.bitwise_and(gray, gray, mask=road_mask)

    # Night/dark: studs are brighter relative to road
    if env in ("NIGHT", "DARK"):
        thresh = 160
    elif env == "SUNNY":
        thresh = 210
    elif is_wet:
        thresh = 180   # Wet studs reflect more
    else:
        thresh = 200

    _, bright = cv2.threshold(masked, thresh, 255, cv2.THRESH_BINARY)
    k          = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bright     = cv2.morphologyEx(bright, cv2.MORPH_OPEN, k)

    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    stud_mask   = np.zeros_like(gray)
    stud_count  = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 30 < area < 1000:   # Stud-sized blobs only
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / (bh + 1e-6)
            if 0.4 < aspect < 2.5:   # Roughly square/round
                cv2.drawContours(stud_mask, [cnt], -1, 255, -1)
                stud_count += 1

    return stud_mask, stud_count

# ─── ROAD SIGN DETECTION (STRICT — NO BUILDINGS) ────────────
def detect_signboards(frame, road_mask):
    """
    Signs are above the road but below 55 % of height.
    Rectangular or triangular shapes only.
    Excludes anything touching the road mask (those are road features).
    """
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w  = frame.shape[:2]
    edges = cv2.Canny(gray, 50, 160)

    # Block region below road mask (road surface) and above 55 %
    sign_roi = np.zeros((h, w), dtype=np.uint8)
    sign_roi[int(h * 0.10):int(h * 0.55), int(w * 0.05):int(w * 0.95)] = 255
    edges = cv2.bitwise_and(edges, sign_roi)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    sign_mask   = np.zeros_like(gray)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 800 < area < 20000:
            peri  = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
            if 3 <= len(approx) <= 6:   # Triangle, rectangle, hexagon
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    cy = int(M["m01"] / M["m00"])
                    # Must be in upper-mid region (not on road)
                    if int(h * 0.10) < cy < int(h * 0.50):
                        cv2.drawContours(sign_mask, [cnt], -1, 255, -1)

    return sign_mask

# ─── COMBINED FEATURE MAP ────────────────────────────────────
def get_all_road_features(frame, gray, env, is_wet):
    road_mask           = create_road_mask(frame, env)
    lanes               = detect_lanes(gray, road_mask, env)
    studs, stud_count   = detect_studs(gray, road_mask, env, is_wet)
    signs               = detect_signboards(frame, road_mask)

    all_features = cv2.bitwise_or(lanes, studs)
    all_features = cv2.bitwise_or(all_features, signs)

    if np.sum(all_features) < 100:
        all_features = (road_mask.astype(np.float32) * 0.3).astype(np.uint8)

    return road_mask, all_features.astype(np.uint8), lanes, studs, signs, stud_count

# ─── DAMAGE DETECTION ────────────────────────────────────────
def detect_damaged_areas(gray, road_mask, env):
    masked  = cv2.bitwise_and(gray, gray, mask=road_mask)

    # Laplacian variance → texture roughness
    lap      = cv2.Laplacian(masked, cv2.CV_64F).var()

    if env in ("NIGHT", "DARK"):
        edge_lo, edge_hi, dark_thresh = 40, 100, 60
    elif env == "RAIN":
        edge_lo, edge_hi, dark_thresh = 45, 110, 70
    elif env == "SUNNY":
        edge_lo, edge_hi, dark_thresh = 70, 160, 100
    else:
        edge_lo, edge_hi, dark_thresh = 60, 140, 85

    edges = cv2.Canny(masked, edge_lo, edge_hi)
    edge_density = np.sum(edges) / (edges.size * 255 + 1e-6)

    _, dark = cv2.threshold(masked, dark_thresh, 255, cv2.THRESH_BINARY_INV)
    # Remove dark pixels outside road
    dark    = cv2.bitwise_and(dark, road_mask)
    dark_density = np.sum(dark) / (dark.size * 255 + 1e-6)

    # Weighted composite score
    damage_score = (lap * 0.25
                    + edge_density * 2500 * 0.40
                    + dark_density * 2500 * 0.35)

    damage_vis = np.zeros_like(gray)
    if damage_score > 6:
        k       = np.ones((5, 5), np.uint8)
        cracks  = cv2.dilate(edges, k, iterations=2)
        potholes = cv2.dilate(dark, k, iterations=1)
        damage_vis = cv2.bitwise_or(cracks, potholes)

    return damage_vis, round(damage_score, 2)

# ─── REFLECTION INDEX ────────────────────────────────────────
def calculate_reflection_index(gray, feature_mask, env, is_wet):
    masked = cv2.bitwise_and(gray, gray, mask=feature_mask)

    # Wet roads reflect more → adjust threshold so we don't over-report
    thresh = 130 if is_wet else 145
    if env in ("NIGHT", "DARK"):
        thresh = 110

    _, bright     = cv2.threshold(masked, thresh, 255, cv2.THRESH_BINARY)
    bright_pixels = masked[bright == 255]

    if len(bright_pixels) < 30:
        return 12.0

    mean_val = float(np.mean(bright_pixels))
    std_val  = float(np.std(bright_pixels))

    # Night adjustment: headlamps create artificial brightness
    night_factor = 0.75 if env in ("NIGHT", "DARK") else 1.0
    ri = (mean_val / 255 * 0.65 + std_val / 255 * 0.35) * 100 * night_factor

    return round(min(ri, 100), 1)

def smooth_ri(value):
    ri_history.append(value)
    if len(ri_history) == 1:
        return value
    smoothed = ri_history[0]
    for v in list(ri_history)[1:]:
        smoothed = ALPHA * v + (1 - ALPHA) * smoothed
    return round(smoothed, 1)

# ─── DAMAGE ASSESSMENT ENGINE ────────────────────────────────
def assess_damage(ri, damage_score, env, is_wet):
    """
    Returns:
        damage_pct   – estimated % of road surface damaged
        condition    – EXCELLENT / GOOD / FAIR / POOR / CRITICAL
        lifespan_yr  – estimated remaining lifespan in years
        lifespan_mo  – remaining lifespan in months
        priority     – 0 (none) to 3 (immediate)
        action       – recommended action string
    """
    # Base assessment from RI
    if ri >= 62:
        damage_pct, condition, base_life_yr = 8,  "EXCELLENT", 8.0
    elif ri >= 48:
        damage_pct, condition, base_life_yr = 22, "GOOD",      5.0
    elif ri >= 32:
        damage_pct, condition, base_life_yr = 48, "FAIR",      2.5
    elif ri >= 18:
        damage_pct, condition, base_life_yr = 72, "POOR",      0.8
    else:
        damage_pct, condition, base_life_yr = 92, "CRITICAL",  0.1

    # Damage score penalty
    score_penalty = min(damage_score / 80.0, 0.5)
    base_life_yr  = base_life_yr * (1.0 - score_penalty)

    # Weather degradation factor
    if is_wet:
        base_life_yr *= 0.85   # Water accelerates wear
    if env == "SUNNY":
        base_life_yr *= 0.92   # UV degradation

    lifespan_yr = round(max(base_life_yr, 0.01), 2)
    lifespan_mo = round(lifespan_yr * 12, 1)

    # Priority
    if lifespan_yr < 0.25 or condition == "CRITICAL":
        priority = 3
        action   = "⚠ IMMEDIATE ACTION — Close / repair within 7 days"
    elif lifespan_yr < 1.0 or condition == "POOR":
        priority = 2
        action   = "🔧 URGENT — Schedule repair within 1 month"
    elif lifespan_yr < 3.0 or condition == "FAIR":
        priority = 1
        action   = "📋 MONITOR — Maintenance within 6 months"
    else:
        priority = 0
        action   = "✅ ROUTINE — Annual inspection sufficient"

    return damage_pct, condition, lifespan_yr, lifespan_mo, priority, action

# ─── CONFIDENCE SCORE ────────────────────────────────────────
def get_confidence(road_mask, features, damage, env):
    road_pct = np.sum(road_mask == 255) / road_mask.size * 100
    feat_pct = np.sum(features == 255) / features.size * 100
    dmg_pct  = np.sum(damage  == 255) / damage.size  * 100 * 0.5
    base     = min(95, road_pct * 0.5 + feat_pct * 0.3 + dmg_pct)

    # Night/rain lower raw confidence
    if env in ("NIGHT", "DARK"):
        base = base * 0.88
    elif env == "RAIN":
        base = base * 0.92

    return int(base)

# ─── SAFE COLORED OVERLAY ────────────────────────────────────
def apply_colored_overlay(base_img, mask, color, alpha=0.4):
    overlay = base_img.copy()
    overlay[mask == 255] = color
    output  = base_img.copy()
    cv2.addWeighted(base_img, 1.0 - alpha, overlay, alpha, 0, output)
    return output

# ─── PRIORITY COLOR ──────────────────────────────────────────
PRIORITY_COLOR = {
    0: (0, 220, 0),       # Green
    1: (0, 200, 255),     # Yellow (BGR)
    2: (0, 140, 255),     # Orange
    3: (0, 0, 255),       # Red
}

# ─── DASHBOARD OVERLAY ───────────────────────────────────────
def draw_dashboard(result, ri, env, is_wet, brightness,
                   damage_pct, condition, lifespan_yr, lifespan_mo,
                   priority, action, conf,
                   lane_cnt, stud_count, damage_score, frame_cnt):

    h, w = result.shape[:2]
    pc   = PRIORITY_COLOR[priority]
    white  = (255, 255, 255)
    yellow = (0, 220, 255)
    cyan   = (255, 220, 0)
    gray_c = (180, 180, 180)

    # ── Left panel background ───
    panel = result.copy()
    cv2.rectangle(panel, (0, 0), (310, h), (10, 10, 10), -1)
    cv2.addWeighted(result, 0.35, panel, 0.65, 0, result)

    # ── Environment badge ───
    env_colors = {
        "NIGHT":    (30, 30, 120),
        "DARK":     (60, 40, 100),
        "RAIN":     (100, 80, 30),
        "SUNNY":    (30, 120, 160),
        "OVERCAST": (80, 80, 80),
        "NORMAL":   (30, 90, 30),
    }
    env_icons = {
        "NIGHT": "🌙", "DARK": "🔦", "RAIN": "🌧",
        "SUNNY": "☀", "OVERCAST": "☁", "NORMAL": "🛣"
    }
    badge_col = env_colors.get(env, (50, 50, 50))
    cv2.rectangle(result, (8, 8), (302, 38), badge_col, -1)
    env_txt = f"{env_icons.get(env,'?')} {env}{'  WET' if is_wet else ''}"
    cv2.putText(result, env_txt, (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, white, 2)

    # ── RI meter ───
    ri_int = int(ri)
    ri_bar_full = 280
    ri_bar_fill = int(ri_bar_full * ri_int / 100)
    ri_col = (0, int(ri_int * 2.55), int(255 - ri_int * 2.55))
    cv2.rectangle(result, (12, 48), (12 + ri_bar_full, 64), (50, 50, 50), -1)
    cv2.rectangle(result, (12, 48), (12 + ri_bar_fill, 64), ri_col, -1)
    cv2.putText(result, f"Reflectivity Index: {ri}/100",
                (12, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.58, white, 1)

    # ── Condition ───
    cv2.putText(result, f"Condition: {condition}",
                (12, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.70, pc, 2)

    # ── Damage % ───
    cv2.putText(result, f"Surface Damage: {damage_pct}%",
                (12, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.65, yellow, 2)
    dmg_bar_fill = int(ri_bar_full * damage_pct / 100)
    cv2.rectangle(result, (12, 142), (12 + ri_bar_full, 154), (50, 50, 50), -1)
    cv2.rectangle(result, (12, 142), (12 + dmg_bar_fill, 154), pc, -1)

    # ── Lifespan ───
    if lifespan_yr >= 1.0:
        life_str = f"Est. Lifespan: {lifespan_yr:.1f} yrs"
    else:
        life_str = f"Est. Lifespan: {lifespan_mo:.0f} months"
    cv2.putText(result, life_str,
                (12, 176), cv2.FONT_HERSHEY_SIMPLEX, 0.62, cyan, 2)

    # ── Priority ───
    p_labels = ["ROUTINE", "MONITOR", "URGENT", "IMMEDIATE"]
    p_str    = f"Priority: {p_labels[priority]}"
    cv2.putText(result, p_str,
                (12, 204), cv2.FONT_HERSHEY_SIMPLEX, 0.68, pc, 2)

    # ── Action ───
    # Wrap long action text
    words  = action.split()
    lines  = []
    line   = ""
    for w_ in words:
        if len(line) + len(w_) + 1 < 33:
            line += (" " if line else "") + w_
        else:
            lines.append(line)
            line = w_
    lines.append(line)
    for i, ln in enumerate(lines[:3]):
        cv2.putText(result, ln, (12, 230 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, pc, 1)

    # ── Stats ───
    y0 = 310
    cv2.putText(result, f"Lanes detected: {lane_cnt}",
                (12, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.52, gray_c, 1)
    cv2.putText(result, f"Road studs: {stud_count}",
                (12, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, gray_c, 1)
    cv2.putText(result, f"Damage score: {damage_score:.1f}",
                (12, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.52, gray_c, 1)
    cv2.putText(result, f"Confidence: {conf}%",
                (12, y0 + 66), cv2.FONT_HERSHEY_SIMPLEX, 0.52, gray_c, 1)
    cv2.putText(result, f"Brightness: {brightness:.0f}/255",
                (12, y0 + 88), cv2.FONT_HERSHEY_SIMPLEX, 0.52, gray_c, 1)
    cv2.putText(result, f"Frame: {frame_cnt}",
                (12, y0 + 110), cv2.FONT_HERSHEY_SIMPLEX, 0.52, gray_c, 1)

    # ── Color legend ───
    legend_y = h - 90
    cv2.rectangle(result, (12, legend_y), (22, legend_y + 10), (50, 10, 10), -1)
    cv2.putText(result, "Road zone", (28, legend_y + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, gray_c, 1)
    cv2.rectangle(result, (12, legend_y + 16), (22, legend_y + 26), (100, 20, 20), -1)
    cv2.putText(result, "Lane/Stud/Sign", (28, legend_y + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, gray_c, 1)
    cv2.rectangle(result, (12, legend_y + 32), (22, legend_y + 42), (0, 0, 255), -1)
    cv2.putText(result, "Damage", (28, legend_y + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, gray_c, 1)

    # ── Footer ───
    cv2.putText(result, "ESC: Exit  |  S: Save snapshot",
                (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, gray_c, 1)

    # ── Timestamp ───
    ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.putText(result, ts, (w - 230, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, gray_c, 1)

    return result

# ─── MAIN FRAME PROCESSOR ────────────────────────────────────
def process_frame(frame):
    global max_damage_frame, max_damage_score, frame_count
    frame_count += 1

    frame = cv2.resize(frame, (1280, 720))

    # Step 1: Environment
    env, brightness, is_wet = detect_environment(frame)

    # Step 2: Adaptive normalisation
    frame_proc, gray = adaptive_preprocess(frame, env, brightness)

    # Step 3: Features (road-only)
    (road_mask, features,
     lanes, studs, signs,
     stud_count) = get_all_road_features(frame_proc, gray, env, is_wet)

    # Step 4: Damage
    damage_mask, damage_score = detect_damaged_areas(gray, road_mask, env)

    # Step 5: Metrics
    ri_raw     = calculate_reflection_index(gray, features, env, is_wet)
    ri         = smooth_ri(ri_raw)
    (damage_pct, condition,
     lifespan_yr, lifespan_mo,
     priority, action) = assess_damage(ri, damage_score, env, is_wet)
    conf       = get_confidence(road_mask, features, damage_mask, env)

    # Track worst-damage frame
    weighted_score = np.sum(damage_mask) + damage_score * 100
    if weighted_score > max_damage_score:
        max_damage_score = weighted_score
        max_damage_frame = frame.copy()

    # Step 6: Visualise
    result = frame.copy()
    result = apply_colored_overlay(result, road_mask,  [50,  10,  10], alpha=0.25)
    result = apply_colored_overlay(result, features,   [100, 20,  20], alpha=0.55)
    result = apply_colored_overlay(result, damage_mask,[0,   0,  255], alpha=0.80)

    # Lane count from pixel density
    lane_cnt = max(1, np.sum(lanes == 255) // 60)

    result = draw_dashboard(
        result, ri, env, is_wet, brightness,
        damage_pct, condition, lifespan_yr, lifespan_mo,
        priority, action, conf,
        lane_cnt, stud_count, damage_score, frame_count
    )

    return result, priority

# ─── SAVE SNAPSHOT ───────────────────────────────────────────
def save_snapshot(frame, tag="manual"):
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"road_snapshot_{tag}_{ts}.jpg"
    cv2.imwrite(filename, frame)
    print(f"📸 Saved: {filename}")
    return filename

# ─── ENTRY POINT ─────────────────────────────────────────────
def main():
    global max_damage_frame, max_damage_score

    print("=" * 60)
    print("  ROAD ANALYZER PRO — Retro-Reflectivity Replacement")
    print("=" * 60)
    path = input("\nEnter image/video path or 'webcam': ").strip()

    # ── Image mode ──
    if path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif')):
        img = cv2.imread(path)
        if img is None:
            print("❌  Cannot load image.")
            return
        result, priority = process_frame(img)
        cv2.imshow("ROAD ANALYZER PRO", result)
        key = cv2.waitKey(0)
        if key == ord('s'):
            save_snapshot(result, "image")
        cv2.destroyAllWindows()
        return

    # ── Video / webcam mode ──
    cap = cv2.VideoCapture(0 if path.lower() == 'webcam' else path)
    if not cap.isOpened():
        print("❌  Cannot open source.")
        return

    fps_target = 30
    print("\n🎥 Analyzing... (ESC = exit | S = save snapshot)\n")

    last_result = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result, priority = process_frame(frame)
        last_result = result

        cv2.imshow("ROAD ANALYZER PRO", result)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:          # ESC
            break
        elif key == ord('s'):  # Manual save
            save_snapshot(result, "manual")
        elif key == ord('w'):  # Save worst
            if max_damage_frame is not None:
                save_snapshot(max_damage_frame, "worst_damage")

    cap.release()
    cv2.destroyAllWindows()

    # Auto-save worst damage frame
    if max_damage_frame is not None and max_damage_score > 1000:
        save_snapshot(max_damage_frame, f"worst_dmg_score{int(max_damage_score)}")

    elapsed = time.time() - session_start
    print(f"\n📊 Session: {frame_count} frames in {elapsed:.1f}s "
          f"({frame_count/max(elapsed,1):.1f} fps avg)")

if __name__ == "__main__":
    main()
