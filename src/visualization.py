import cv2
import numpy as np
from .config import SAFE_ZONES, AIM_MODES


def draw_authentication_overlay(frame, auth, pin_mode):
    """Render face-authentication state in the existing HUD visual language."""
    height, width = frame.shape[:2]
    panel_x, panel_y = 10, 10
    panel_w, panel_h = 305, 286
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 0, 0), -1)
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 255, 0), 1)
    lines = [
        ("AUTHENTICATION CORE", (0, 255, 0)),
        ("CAMERA     : ACTIVE", (0, 255, 255)),
        (f"FACE MATCH : {auth.face_match_label}", (0, 255, 0) if auth.identity_verified else (0, 255, 255)),
        (f"LIVENESS   : {auth.liveness_status}", (0, 255, 0) if auth.liveness_passed else (0, 255, 255)),
        (f"FACIAL     : {auth.facial_status}", (0, 255, 255)),
        (f"EXPRESSION : {auth.expression_state}", (0, 255, 255)),
        (f"SIGNALS    : {auth.facial_metrics}", (200, 200, 200)),
        (f"QUALITY    : {auth.face_quality:.0%}", (0, 255, 0) if auth.face_quality >= 0.60 else (0, 255, 255)),
        (f"HAND       : {auth.hand_status}", (0, 255, 0) if auth.hand_status != "NO HAND" else (200, 200, 200)),
        (f"AUTH MODE  : {auth.auth_mode}", (0, 255, 255)),
        (f"PIN        : {'INPUT ' + '*' * len(auth.pin_buffer) if pin_mode else ('VERIFIED' if auth.pin_result else ('READY' if auth.registration_enrolled else 'LOCKED'))}"
         if auth.pin_required else f"PIN        : FACE {('VERIFIED' if auth.pin_result else 'SCAN READY')}",
         (0, 255, 0) if auth.pin_result else (200, 200, 200)),
        (f"ID CARD    : {'GENERATED' if auth.id_card else 'PENDING'}", (0, 255, 0) if auth.id_card else (200, 200, 200)),
        (f"FACILITY   : {auth.database_status}", (0, 255, 0) if 'SYNCED' in auth.database_status else (200, 200, 200)),
        (f"ACCESS     : {auth.access_status}", (0, 255, 0) if auth.access_granted else (0, 255, 255)),
    ]
    text_y = panel_y + 20
    for text, color in lines:
        cv2.putText(frame, text, (panel_x + 10, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        text_y += 19

    if auth.show_card and auth.access_granted:
        card = auth.id_card or auth.profile["id_card"]
        card_x, card_y, card_w, card_h = 10, height - 155, 360, 145
        cv2.rectangle(frame, (card_x, card_y), (card_x + card_w, card_y + card_h), (0, 0, 0), -1)
        cv2.rectangle(frame, (card_x, card_y), (card_x + card_w, card_y + card_h), (0, 255, 255), 1)
        permissions = card.get("permissions", {})
        enabled = sum(bool(value) for value in permissions.values())
        card_lines = [
            "DIGITAL ID CARD",
            auth.profile["display_name"],
            card.get("card_id", "CARD--"),
            card.get("clearance", "LEVEL 1"),
            f"ZONES {len(card.get('access_zones', []))} / PERM {enabled}",
        ]
        for index, text in enumerate(card_lines):
            cv2.putText(frame, text, (card_x + 12, card_y + 22 + index * 21), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1)
        if auth.card_portrait is not None:
            portrait = cv2.resize(auth.card_portrait, (74, 84))
            frame[card_y + 12:card_y + 96, card_x + card_w - 86:card_x + card_w - 12] = portrait
            cv2.rectangle(frame, (card_x + card_w - 86, card_y + 12),
                          (card_x + card_w - 12, card_y + 96), (0, 255, 255), 1)
        cv2.putText(frame, "FACILITY PROFILE // ACTIVE", (card_x + 12, card_y + 137), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)


def draw_permission_comparison_overlay(frame, auth):
    """Show an optional read-only permission matrix without changing the HUD layout."""
    if not auth.show_permission_diff:
        return
    height, width = frame.shape[:2]
    panel_x, panel_y, panel_w = 325, 10, 355
    rows = auth.permission_diff[:7]
    panel_h = 58 + max(1, len(rows)) * 22
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 0, 0), -1)
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 255, 255), 1)
    cv2.putText(frame, "PERMISSION MATRIX", (panel_x + 12, panel_y + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
    cv2.putText(frame, "ACTIVE PROFILE        SOURCE PROFILE", (panel_x + 12, panel_y + 43),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 180, 180), 1)
    for index, row in enumerate(rows):
        label = row["name"].replace("_", " ").upper()[:17]
        state = row["state"]
        color = (0, 255, 0) if state == "MATCH" else (0, 255, 255)
        marker = "ON" if row["current"] else "OFF"
        source_marker = "ON" if row["source"] else "OFF"
        y = panel_y + 66 + index * 22
        cv2.putText(frame, f"{label:<17} {marker:>3} -> {source_marker:<3} {state}",
                    (panel_x + 12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, color, 1)


def draw_provisioning_overlay(frame, auth):
    """Display the local fictional profile creation progress in existing HUD colors."""
    if not auth.provisioning_active:
        return
    height, width = frame.shape[:2]
    panel_w, panel_h = 430, 115
    panel_x, panel_y = width // 2 - panel_w // 2, height - 150
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 0, 0), -1)
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 255, 0), 1)
    cv2.putText(frame, "LOCAL PROFILE PROVISIONING", (panel_x + 14, panel_y + 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 1)
    cv2.putText(frame, auth.provisioning_status, (panel_x + 14, panel_y + 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 255, 255), 1)
    bar_x, bar_y, bar_w = panel_x + 14, panel_y + 76, panel_w - 28
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 14), (70, 70, 70), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * auth.provisioning_progress), bar_y + 14),
                  (0, 255, 0), -1)
    cv2.putText(frame, f"STEP {auth.provisioning_step + 1}/{len(auth.provision_steps)}",
                (panel_x + 14, panel_y + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)


def draw_face_scan_overlay(frame, auth):
    """Draw the real Face Landmarker detection result in the current HUD style."""
    if auth.face_box is None:
        return
    x1, y1, x2, y2 = auth.face_box
    if auth.identity_verified and auth.liveness_passed:
        color, state = (0, 255, 0), "VERIFIED"
    elif auth.verifier.state == "UNKNOWN":
        color, state = (0, 0, 255), "NO ACCESS"
    else:
        color, state = (0, 255, 255), "SCAN"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"{auth.face_match_label} / {state}"
    cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)


def draw_hand_mesh(frame, hand_landmarks_list):
    """Draw MediaPipe's 21-point hand mesh in the existing scan-overlay style."""
    height, width = frame.shape[:2]
    connections = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                   (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
                   (15, 16), (0, 17), (17, 18), (18, 19), (19, 20))
    for landmarks in hand_landmarks_list:
        points = [(int(landmark.x * width), int(landmark.y * height)) for landmark in landmarks]
        for start, end in connections:
            cv2.line(frame, points[start], points[end], (0, 255, 255), 1)
        for point in points:
            cv2.circle(frame, point, 2, (0, 255, 0), -1)

def draw_hud(frame, turret, targets, primary, aim_mode_idx, manager):
    H, W = frame.shape[:2]
    cx, cy = W // 2, H // 2
    
    # --- 1. Safe Zones (Visualized) ---
    for zone in SAFE_ZONES:
        x1 = int(zone[0] * W)
        y1 = int(zone[1] * H)
        x2 = int(zone[2] * W)
        y2 = int(zone[3] * H)
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 50), -1) 
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 1)
        cv2.putText(frame, "SAFE ZONE", (x1+10, y1+25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    # --- 2. Turret Crosshair (Dynamic Sci-Fi) ---
    import math
    import time
    
    # Get simulate aim point
    aim_x, aim_y = turret.get_current_aim_point(cx, cy)
    
    # --- CROSSHAIR SNAP LOGIC ---
    # User Request: Visually force crosshair to stick to target to fix "offset/drift" feeling
    # The true turret aim (calculated above) might be slightly off due to calibration.
    # We visually override it when locked to provide "Target Acquired" feedback.
    if primary is not None:
         # Snap to the visual aim point of the target
         aim_x, aim_y = primary['aim_point']
    
    # 2a. Draw Camera Center (Reference - Servo Arm Pivot)
    cv2.circle(frame, (cx, cy), 4, (100, 100, 100), -1)
    # Servo Arm Line (Grey Line)
    cv2.line(frame, (cx, cy), (aim_x, aim_y), (50, 50, 50), 1)
    
    # 2b. Helper for Sci-Fi Elements
    def draw_bracket(img, cx, cy, w, h, color, thickness=1):
        # Draw corners
        l = w // 4 # Corner length
        # Top Left
        cv2.line(img, (cx-w, cy-h), (cx-w+l, cy-h), color, thickness)
        cv2.line(img, (cx-w, cy-h), (cx-w, cy-h+l), color, thickness)
        # Top Right
        cv2.line(img, (cx+w, cy-h), (cx+w-l, cy-h), color, thickness)
        cv2.line(img, (cx+w, cy-h), (cx+w, cy-h+l), color, thickness)
        # Bottom Left
        cv2.line(img, (cx-w, cy+h), (cx-w+l, cy+h), color, thickness)
        cv2.line(img, (cx-w, cy+h), (cx-w, cy+h-l), color, thickness)
        # Bottom Right
        cv2.line(img, (cx+w, cy+h), (cx+w-l, cy+h), color, thickness)
        cv2.line(img, (cx+w, cy+h), (cx+w, cy+h-l), color, thickness)

    # 2c. Determine Status & Color
    if primary:
        cross_color = (0, 0, 255) # Red (Locked)
        state_radius = 25 # Tighten when locked
    else:
        cross_color = (0, 255, 255) # Cyan/Yellow (Scanning)
        state_radius = 40 # Expanded when scanning

    # 2d. Rotating Inner Ring
    t = time.time()
    angle_offset = (t * 180) % 360 # 180 deg/sec rotation
    radius = 18
    
    # Draw 3 segments
    for i in range(3):
        start_angle = angle_offset + (i * 120)
        end_angle = start_angle + 60
        # cv2.ellipse needs integer center
        cv2.ellipse(frame, (aim_x, aim_y), (radius, radius), 0, start_angle, end_angle, cross_color, 1)

    # 2e. Center Dot
    cv2.circle(frame, (aim_x, aim_y), 2, (255, 255, 255), -1)
    
    # 2f. Outer Brackets (Dynamic Size)
    draw_bracket(frame, aim_x, aim_y, state_radius, state_radius, cross_color, 2 if primary else 1)
    
    # 2g. Guide Lines
    if primary:
        # Draw lines to the actual target center to show lock vector
        tx, ty = primary['aim_point']
        cv2.line(frame, (aim_x, aim_y), (tx, ty), (0, 255, 0), 1) # Green Lock Line

    # --- 3. Targets (ALL) ---
    for t in targets:
        x1, y1, x2, y2 = t['box']
        
        # Custom Logic for visualization based on Status
        is_safe = t.get('safe', False)
        
        if is_safe:
            color = (0, 165, 255) # Orange for Safe Zone
            thick = 2
            # Add Confidence
            conf = t.get('conf', 0.0)
            label = f"ID:{t['id']} [SAFE] {conf:.2f}"
            cv2.putText(frame, "SAFE", (x1, y1-25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        elif t['locked'] and t == primary:
            color = (0, 0, 255) # Red for Engaged
            thick = 3
            conf = t.get('conf', 0.0)
            label = f"ID:{t['id']} [ENGAGED] {conf:.2f}"
            # Line to Aim Point
            cv2.line(frame, (cx, cy), t['aim_point'], color, 2)
        else:
            color = (0, 255, 255) # Yellow for Others
            thick = 1
            conf = t.get('conf', 0.0)
            label = f"ID:{t['id']} {conf:.2f}"
            
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        cv2.putText(frame, label, (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        
        # Visualize Aim Point for EVERYONE
        ax, ay = t['aim_point']
        cv2.circle(frame, (ax, ay), 4, (0, 0, 255), -1)

        # DEBUG: Visualize Safe Check Point
        if 'safe_check_point' in t:
             scx, scy = t['safe_check_point']
             cv2.circle(frame, (scx, scy), 4, (255, 0, 0), -1) # Blue Dot
             
    # --- 4. System Info Panel ---
    panel_w, panel_h = 240, 280 # Increased height
    panel_x = W - panel_w - 10
    panel_y = 10
    
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 0, 0), -1)
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (0, 255, 0), 1)
    
    sx = panel_x + 10
    sy = panel_y + 25
    line_h = 20
    
    cv2.putText(frame, "FACE TRACK CONTROL", (sx, sy), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.6, (0, 255, 0), 1)
    sy += 10
    cv2.line(frame, (sx, sy), (sx+200, sy), (50, 50, 50), 1)
    sy += 20
    
    cv2.putText(frame, f"PAN ANGLE : {turret.pan_angle:+.1f}", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    sy += line_h
    cv2.putText(frame, f"TILT ANGLE: {turret.tilt_angle:+.1f}", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    sy += line_h
    
    mode_str = AIM_MODES.get(aim_mode_idx, "UNKNOWN")
    cv2.putText(frame, f"AIM MODE  : {mode_str}", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)
    sy += line_h

    # Track Mode (Auto/Manual)
    trk_mode = "MANUAL LOCK" if manager.manual_mode else "AUTO (CLOSEST)"
    color_trk = (0, 0, 255) if manager.manual_mode else (0, 255, 0)
    cv2.putText(frame, f"TRK LOGIC : {trk_mode}", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_trk, 1)
    sy += line_h

    # Status Logic
    if primary:
        status = "ENGAGED"
        color_st = (0, 0, 255)
    elif any(t.get('safe') for t in targets):
        status = "SAFE ZONE ACTV"
        color_st = (0, 165, 255)
    else:
        status = "SCANNING"
        color_st = (0, 255, 0)
        
    cv2.putText(frame, f"STATUS    : {status}", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_st, 1)
    sy += line_h
    
    # Legend
    cv2.putText(frame, "[LEGEND] Blue Dot: Safety Check", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    sy += line_h
    
    cv2.line(frame, (sx, sy), (sx+200, sy), (50, 50, 50), 1)
    sy += 15
    cv2.putText(frame, "ENGAGEMENT PANEL", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    sy += 15
    
    # List IDs
    # Sort targets by ID for stable list
    sorted_targets = sorted(targets, key=lambda x: x['id'])
    for i, t in enumerate(sorted_targets):
        if i > 4: # Limit lines
            break
            
        tid = t['id']
        dist = int(t['dist_to_center'])
        is_sel = (t == primary)
        params = ""
        
        if t.get('safe'):
            color_t = (0, 165, 255)
            params = "[SAFE]"
        elif is_sel:
            color_t = (0, 255, 0) 
            params = "[LOCK]"
        else:
            color_t = (150, 150, 150)
        
        prefix = ">" if is_sel else " "
        text = f"{prefix} {tid} {params} D:{dist}"
        cv2.putText(frame, text, (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color_t, 1)
        sy += line_h
             
    # --- 5. Controls Panel (New) ---
    panel_y = H - 140
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + 130), (0, 0, 0), -1)
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_w, panel_y + 130), (0, 255, 0), 1)
    
    sx = panel_x + 10
    sy = panel_y + 25
    cv2.putText(frame, "CONTROLS", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    sy += 20
    cv2.putText(frame, "[1/2/3] Aim: Head/Body/Leg", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    sy += 15
    cv2.putText(frame, "[M] Toggle Manual Mode", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    sy += 15
    cv2.putText(frame, "[TAB] Cycle Targets (Man)", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    sy += 15
    cv2.putText(frame, "[Q] Quit", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    sy += 15
    cv2.putText(frame, "[R] Register Face", (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

def draw_skeleton(frame, keypoints):
    """
    Draw Pose Skeleton from YOLO keypoints.
    keypoints: (17, 2) or (17, 3) numpy array
    """
    from .skeleton_constants import SKELETON_CONNECTIONS
    
    # Draw Connections
    for p1_idx, p2_idx in SKELETON_CONNECTIONS:
        if p1_idx < len(keypoints) and p2_idx < len(keypoints):
            x1, y1 = keypoints[p1_idx][:2]
            x2, y2 = keypoints[p2_idx][:2]
            
            # Check confidence if available (usually 3rd val or checks > 0)
            if x1 > 0 and x2 > 0 and y1 > 0 and y2 > 0:
                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 1)

    # Draw Joints
    for i, kp in enumerate(keypoints):
        x, y = kp[:2]
        if x > 0 and y > 0:
            color = (0, 255, 255) if i < 5 else (0, 0, 255) # Head parts yellow, body red
            cv2.circle(frame, (int(x), int(y)), 3, color, -1)

def draw_face_landmarks(frame, landmarks):
    """
    Draw 68-point face landmarks (dlib style).
    landmarks: list of (x,y) tuples or dictionary from face_recognition
    """
    # If using face_recognition dict structure
    if isinstance(landmarks, dict):
        for feature, points in landmarks.items():
            # Draw lines connecting feature points
            pts = np.array(points, np.int32)
            pts = pts.reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], False, (255, 255, 255), 1)
            
            # Draw dots
            for (x, y) in points:
                cv2.circle(frame, (x, y), 1, (100, 255, 100), -1)

def draw_mediapipe_mesh(frame, face_landmarks_list):
    """
    Draw 468-point Face Mesh using Manual OpenCV (Robust to missing mp.solutions).
    face_landmarks_list: List of list of NormalizedLandmark objects
    """
    H, W = frame.shape[:2]
    
    for landmarks in face_landmarks_list:
        # Draw all points
        for lm in landmarks:
            cx, cy = int(lm.x * W), int(lm.y * H)
            cv2.circle(frame, (cx, cy), 1, (255, 255, 255), -1, cv2.LINE_AA)
            
        # Draw specific Contours (Approximation since we don't have connection map)
        # Lips: 61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291
        # Left Eye: 33, 7, 163, 144, 145, 153, 154, 155, 133
        # Right Eye: 263, 249, 390, 373, 374, 380, 381, 382, 362
        
        # Simple highlight of eyes (rough indices for iris center)
        # Left Iris: 468, Right Iris: 473 (if refined)
        if len(landmarks) > 468:
            l_iris = landmarks[468]
            r_iris = landmarks[473]
            cv2.circle(frame, (int(l_iris.x * W), int(l_iris.y * H)), 3, (0, 0, 255), -1)
            cv2.circle(frame, (int(r_iris.x * W), int(r_iris.y * H)), 3, (0, 0, 255), -1)

def draw_registration_ui(frame, progress, instruction="ALIGN FACE", status="WAITING",
                         quality=0.0):
    """
    Overlay for Registration Mode.
    progress: 0.0 to 1.0
    """
    H, W = frame.shape[:2]
    
    # Darken background slightly
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (W, H), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
    
    cx, cy = W // 2, H // 2
    
    # Draw Scanning Box (Center)
    box_s = 300
    x1, y1 = cx - box_s//2, cy - box_s//2
    x2, y2 = cx + box_s//2, cy + box_s//2
    
    color = (255, 255, 255)
    if progress >= 1.0:
        color = (0, 255, 0)
        
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    # Progress Bar
    bar_w = 400
    bar_h = 20
    bx, by = cx - bar_w//2, y2 + 40
    
    cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (100, 100, 100), -1)
    fill_w = int(bar_w * progress)
    cv2.rectangle(frame, (bx, by), (bx + fill_w, by + bar_h), (0, 255, 255), -1)
    
    # Text
    if progress < 1.0:
        text = f"REGISTER FACE... {int(progress*100)}%"
        sub = f"ACTION: {instruction} | {status} | QUALITY {quality:.0%}"
    else:
        text = "POSE SEQUENCE COMPLETE"
        sub = status
        
    cv2.putText(frame, text, (bx, by - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, sub, (bx, by + bar_h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
