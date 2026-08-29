import hashlib
import json
import math
import time
from pathlib import Path

import cv2


class AuthenticationManager:
    """Local simulation state for the single fictional primary user."""

    def __init__(self, profile_path="data/primary_user.json", log_path="data/access_logs.json",
                 card_path="data/primary_user_id_card.json", session_label="default-session",
                 source_profile_path="data/employee_profile_template.json",
                 facility_db_path="data/facility_database.json"):
        self.profile_path = Path(profile_path)
        self.log_path = Path(log_path)
        self.card_path = Path(card_path)
        self.session_label = session_label
        self.source_profile_path = Path(source_profile_path)
        self.facility_db_path = Path(facility_db_path)
        self.profile = self._load_json(self.profile_path)
        self._ensure_log_store()

        self.pin_buffer = ""
        self.pin_result = None
        self.show_card = False
        self.face_detected = False
        self.face_box = None
        self.liveness_passed = False
        self.liveness_status = "AWAITING FACE"
        self.facial_status = "OBSERVING"
        self.facial_metrics = "SMILE 0% / BROW 0%"
        self.hand_status = "NO HAND"
        self.hand_raised = False
        self.registration_steps = (
            ("FACE FORWARD", lambda yaw, pitch: abs(yaw) < 0.08 and abs(pitch) < 0.10),
            ("TURN LEFT", lambda yaw, pitch: yaw < -0.12),
            ("TURN RIGHT", lambda yaw, pitch: yaw > 0.12),
            ("LOOK UP", lambda yaw, pitch: pitch < -0.12),
            ("LOOK DOWN", lambda yaw, pitch: pitch > 0.12),
        )
        self.registration_step = 0
        self.registration_status = "READY"
        self.registration_complete = False
        self.registration_enrolled = self._profile_has_enrollment()
        self._head_pose = None
        self._last_registration_sample = 0.0
        self._pose_hold_started = None
        self.access_status = "LOCAL SIMULATION READY"
        self._last_nose = None
        self._last_tilt = None
        self._blink_seen = False
        self._motion_seen = False
        self._tilt_seen = False
        self._landmark_seen = False
        self._last_logged_status = None
        self._latest_portrait = None
        self.id_card = self._load_json(self.card_path) if self.card_path.exists() else None
        self.card_portrait = self._load_card_portrait()
        self.provision_steps = (
            "IDENTITY CAPTURE COMPLETE",
            "IDENTITY VERIFIED",
            "USER AUTHENTICATION COMPLETE",
            "SOURCE PROFILE LOADED",
            "PERMISSION TRANSFER RUNNING",
            "DIGITAL ID CARD CREATED",
            "IMPORTING TO FACILITY DATABASE",
            "ACCESS PROFILE UPDATED",
        )
        self.provisioning_active = False
        self.provisioning_step = 0
        self.provisioning_started_at = 0.0
        self.provisioning_status = "AWAITING LOCAL ENROLLMENT"
        self.source_profile = None

    @staticmethod
    def _load_json(path):
        with path.open("r", encoding="utf-8") as profile_file:
            return json.load(profile_file)

    def _profile_has_enrollment(self):
        identity = self.profile.get("identity", {})
        return identity.get("capture_source") == "LOCAL_CAMERA" and identity.get("liveness_status") == "VERIFIED"

    def _save_profile(self):
        self.profile_path.write_text(json.dumps(self.profile, indent=2) + "\n", encoding="utf-8")

    def _ensure_log_store(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            self.log_path.write_text("[]\n", encoding="utf-8")

    def _load_card_portrait(self):
        if not self.id_card or not self.id_card.get("photo_file"):
            return None
        portrait = cv2.imread(self.id_card["photo_file"])
        return portrait if portrait is not None else None

    def update_landmarks(self, faces, frame_width, frame_height):
        self.face_detected = len(faces) == 1
        self.face_box = None
        if len(faces) != 1:
            self.liveness_passed = False
            self.liveness_status = "SINGLE FACE REQUIRED" if faces else "AWAITING FACE"
            if self.pin_result is True:
                self._evaluate_access()
            return

        landmarks = faces[0]
        self.face_box = self._landmark_box(landmarks, frame_width, frame_height)
        self._head_pose = self._estimate_head_pose(landmarks)
        nose = landmarks[1]
        left_outer, right_outer = landmarks[33], landmarks[263]
        tilt = math.degrees(math.atan2(
            (right_outer.y - left_outer.y) * frame_height,
            (right_outer.x - left_outer.x) * frame_width,
        ))
        movement = 0.0
        if self._last_nose is not None:
            movement = math.hypot(
                (nose.x - self._last_nose[0]) * frame_width,
                (nose.y - self._last_nose[1]) * frame_height,
            )
            self._motion_seen |= movement > 2.0
            self._landmark_seen |= movement > 0.8
        if self._last_tilt is not None:
            self._tilt_seen |= abs(tilt - self._last_tilt) > 3.0

        # Eye aspect ratios from real Face Landmarker points; a low ratio is a blink.
        left_ratio = self._eye_ratio(landmarks, 33, 133, 159, 145)
        right_ratio = self._eye_ratio(landmarks, 362, 263, 386, 374)
        self._blink_seen |= min(left_ratio, right_ratio) < 0.18
        self._last_nose = (nose.x, nose.y)
        self._last_tilt = tilt

        checks = sum((self._motion_seen, self._tilt_seen, self._landmark_seen, self._blink_seen))
        self.liveness_passed = checks >= 2
        if self.liveness_passed:
            self.liveness_status = "VERIFIED"
        elif self._blink_seen:
            self.liveness_status = "CHECK HEAD MOVEMENT"
        else:
            self.liveness_status = "BLINK OR TURN HEAD"
        if self.pin_result is True:
            self._evaluate_access()

    def update_blendshapes(self, face_blendshapes):
        """Expose observed facial actions without inferring mood or intent."""
        if not self.face_detected or not face_blendshapes:
            self.facial_status = "OBSERVING"
            self.facial_metrics = "SMILE 0% / BROW 0%"
            return

        scores = {
            category.category_name: category.score
            for category in face_blendshapes[0]
        }
        actions = []
        if max(scores.get("eyeBlinkLeft", 0.0), scores.get("eyeBlinkRight", 0.0)) > 0.45:
            actions.append("BLINK")
        if scores.get("jawOpen", 0.0) > 0.35:
            actions.append("MOUTH OPEN")
        if max(scores.get("mouthSmileLeft", 0.0), scores.get("mouthSmileRight", 0.0)) > 0.45:
            actions.append("SMILE")
        if max(scores.get("browDownLeft", 0.0), scores.get("browDownRight", 0.0)) > 0.45:
            actions.append("BROW CHANGE")
        self.facial_status = " / ".join(actions) if actions else "NEUTRAL MOTION"
        smile = max(scores.get("mouthSmileLeft", 0.0), scores.get("mouthSmileRight", 0.0))
        brow = max(scores.get("browDownLeft", 0.0), scores.get("browDownRight", 0.0))
        self.facial_metrics = f"SMILE {smile:.0%} / BROW {brow:.0%}"

    def update_pose_gesture(self, primary):
        """Detect a raised hand from YOLO shoulder and wrist keypoints."""
        self.hand_raised = False
        if primary is None or primary.get("keypoints") is None:
            return
        keypoints = primary["keypoints"]
        for shoulder_index, wrist_index in ((5, 9), (6, 10)):
            shoulder = keypoints[shoulder_index]
            wrist = keypoints[wrist_index]
            if min(shoulder[0], shoulder[1], wrist[0], wrist[1]) > 0 and wrist[1] < shoulder[1] - 20:
                self.hand_raised = True
                break

    def update_hand_gestures(self, gesture_result):
        """Read MediaPipe's recognized local hand gesture, if one is visible."""
        gestures = gesture_result.gestures
        if not gestures:
            self.hand_status = "HAND RAISED" if self.hand_raised else "NO HAND"
            return
        detected = []
        for hand_gestures in gestures:
            if hand_gestures:
                detected.append(hand_gestures[0].category_name.replace("_", " ").upper())
        if self.hand_raised:
            detected.append("HAND RAISED")
        self.hand_status = " / ".join(dict.fromkeys(detected)) if detected else "HAND DETECTED"

    @staticmethod
    def _landmark_box(landmarks, frame_width, frame_height):
        x_values = [landmark.x for landmark in landmarks]
        y_values = [landmark.y for landmark in landmarks]
        padding = 0.04
        return (
            max(0, int((min(x_values) - padding) * frame_width)),
            max(0, int((min(y_values) - padding) * frame_height)),
            min(frame_width - 1, int((max(x_values) + padding) * frame_width)),
            min(frame_height - 1, int((max(y_values) + padding) * frame_height)),
        )

    @staticmethod
    def _estimate_head_pose(landmarks):
        """Estimate relative turn and nod offsets from stable face landmarks."""
        left_eye, right_eye, nose = landmarks[33], landmarks[263], landmarks[1]
        eye_mid_x = (left_eye.x + right_eye.x) / 2
        eye_mid_y = (left_eye.y + right_eye.y) / 2
        eye_width = max(abs(right_eye.x - left_eye.x), 0.001)
        face_height = max(abs(landmarks[152].y - landmarks[10].y), 0.001)
        yaw = (nose.x - eye_mid_x) / eye_width
        pitch = ((nose.y - eye_mid_y) / face_height) - 0.16
        return yaw, pitch

    def start_registration(self):
        self.registration_step = 0
        self.registration_complete = False
        self.registration_status = "ALIGN FACE"
        self._last_registration_sample = 0.0
        self._pose_hold_started = None

    def complete_registration(self):
        """Mark the single local profile ready for the simulated PIN step."""
        self.registration_enrolled = True
        identity = self.profile.setdefault("identity", {})
        identity["capture_source"] = "LOCAL_CAMERA"
        identity["liveness_status"] = "VERIFIED"
        identity["last_scan_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._save_profile()
        self.access_status = "PROFILE READY - ENTER PIN"
        self.show_card = False
        print("[SIM] primary_user enrollment complete. Press P for local PIN verification.")

    def registration_sample_due(self, frame_width, frame_height):
        """Advance one pose only after a current, centered live face meets it."""
        if self.registration_complete:
            return False
        if not self.face_detected or self._head_pose is None or self._latest_portrait is None:
            self.registration_status = "FACE NOT READY"
            return False
        if self.registration_step >= len(self.registration_steps):
            self.registration_complete = True
            return False

        yaw, pitch = self._head_pose
        instruction, pose_matches = self.registration_steps[self.registration_step]
        x1, y1, x2, y2 = self.face_box
        face_width = x2 - x1
        face_center_x = (x1 + x2) / 2
        face_center_y = (y1 + y2) / 2
        if face_width < max(90, frame_width * 0.12):
            self.registration_status = "MOVE CLOSER"
            self._pose_hold_started = None
            return False
        if (abs(face_center_x - frame_width / 2) > frame_width * 0.18
                or abs(face_center_y - frame_height / 2) > frame_height * 0.20):
            self.registration_status = "CENTER FACE"
            self._pose_hold_started = None
            return False
        if not pose_matches(yaw, pitch):
            self.registration_status = instruction
            self._pose_hold_started = None
            return False
        now = time.time()
        if self._pose_hold_started is None:
            self._pose_hold_started = now
        if now - self._pose_hold_started < 1.2:
            self.registration_status = f"HOLD {instruction}"
            return False
        self._last_registration_sample = now
        self._pose_hold_started = None
        self.registration_step += 1
        self.registration_status = "POSE CAPTURED"
        if self.registration_step == len(self.registration_steps):
            self.registration_complete = True
        return True

    @property
    def registration_progress(self):
        return self.registration_step / len(self.registration_steps)

    @property
    def registration_instruction(self):
        if self.registration_complete:
            return "FINALIZING PROFILE"
        return self.registration_steps[self.registration_step][0]

    def capture_portrait(self, frame):
        """Keep the current face crop in memory until local approval creates the card."""
        if self.face_box is None:
            return
        x1, y1, x2, y2 = self.face_box
        if x2 > x1 and y2 > y1:
            self._latest_portrait = frame[y1:y2, x1:x2].copy()

    @staticmethod
    def _eye_ratio(landmarks, outer_a, outer_b, upper, lower):
        horizontal = math.hypot(
            landmarks[outer_a].x - landmarks[outer_b].x,
            landmarks[outer_a].y - landmarks[outer_b].y,
        )
        vertical = math.hypot(
            landmarks[upper].x - landmarks[lower].x,
            landmarks[upper].y - landmarks[lower].y,
        )
        return vertical / horizontal if horizontal else 1.0

    def enter_pin_digit(self, digit):
        if len(self.pin_buffer) < 8:
            self.pin_buffer += digit
        self.pin_result = None

    def delete_pin_digit(self):
        self.pin_buffer = self.pin_buffer[:-1]
        self.pin_result = None

    def verify_pin(self):
        supplied_hash = hashlib.sha256(self.pin_buffer.encode("utf-8")).hexdigest()
        self.pin_result = supplied_hash == self.profile["pin_sha256"]
        self.pin_buffer = ""
        if not self.pin_result:
            self.access_status = "PIN REJECTED"
            self._append_log(False)
            return
        if not self.registration_enrolled:
            self.access_status = "REGISTER FACE FIRST"
            return
        if not self.face_detected or not self.liveness_passed:
            self.access_status = "FACE / LIVENESS REQUIRED"
            return
        self.start_provisioning()

    def start_provisioning(self):
        """Start the visible, local-only ID-card creation simulation."""
        self.provisioning_active = True
        self.provisioning_step = 0
        self.provisioning_started_at = time.time()
        self.provisioning_status = self.provision_steps[0]
        self.access_status = "LOCAL PROFILE PROVISIONING"
        self.show_card = False
        print("[SIM] Starting local ID-card provisioning for primary_user.")

    def update_provisioning(self):
        """Advance the fictional workflow in paced, visible stages."""
        if not self.provisioning_active:
            return
        next_step_at = (self.provisioning_step + 1) * 1.15
        if time.time() - self.provisioning_started_at < next_step_at:
            return
        self.provisioning_step += 1
        if self.provisioning_step >= len(self.provision_steps):
            self.provisioning_active = False
            self.provisioning_status = self.provision_steps[-1]
            self.access_status = "ACCESS PROFILE UPDATED"
            self.show_card = True
            self._append_log(True)
            return
        self.provisioning_status = self.provision_steps[self.provisioning_step]
        if self.provisioning_step == 3:
            self.source_profile = self._load_json(self.source_profile_path)
        elif self.provisioning_step == 5:
            self._generate_id_card()
        elif self.provisioning_step == 6:
            self._import_to_facility_database()

    @property
    def provisioning_progress(self):
        return min(1.0, self.provisioning_step / (len(self.provision_steps) - 1))

    def _evaluate_access(self):
        if self.provisioning_active:
            return
        card_template_present = bool(self.profile.get("id_card"))
        granted = (self.registration_enrolled and self.face_detected
                   and self.liveness_passed and self.pin_result is True
                   and card_template_present)
        self.access_status = "AUTHENTICATION PENDING" if not granted else "READY TO PROVISION"
        if self._last_logged_status != self.access_status:
            self._append_log(granted)
            self._last_logged_status = self.access_status

    def _generate_id_card(self):
        if self._latest_portrait is None:
            return
        self.card_path.parent.mkdir(parents=True, exist_ok=True)
        portrait_path = self.card_path.parent / "primary_user_portrait.jpg"
        if not cv2.imwrite(str(portrait_path), self._latest_portrait):
            print("[AUTH] Could not store the local ID-card portrait.")
            return
        self.id_card = {
            **self.profile["id_card"],
            **(self.source_profile or {}),
            "user_id": self.profile["user_id"],
            "display_name": self.profile["display_name"],
            "issued_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "photo_file": str(portrait_path).replace("\\", "/"),
            "source": "local fictional employee template with locally captured portrait",
            "profile_marker": "SIMULATED ACCESS PROFILE",
        }
        self.card_path.write_text(json.dumps(self.id_card, indent=2) + "\n", encoding="utf-8")
        self.card_portrait = self._latest_portrait.copy()
        self.show_card = True
        print(f"[AUTH] Generated local fictional ID card: {self.card_path}")

    def _import_to_facility_database(self):
        """Write only to the bundled JSON store; no network or facility exists."""
        if self.id_card is None:
            return
        try:
            self.facility_db_path.parent.mkdir(parents=True, exist_ok=True)
            records = self._load_json(self.facility_db_path) if self.facility_db_path.exists() else []
            records = [record for record in records if record.get("user_id") != "primary_user"]
            records.append({
                "user_id": "primary_user",
                "profile_marker": "SIMULATED ACCESS PROFILE",
                "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "card": self.id_card,
            })
            self.facility_db_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        except (OSError, json.JSONDecodeError) as error:
            print(f"[SIM] Could not update local facility database: {error}")

    def _append_log(self, granted):
        try:
            logs = self._load_json(self.log_path)
            logs.append({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "session_label": self.session_label,
                "user": self.profile["user_id"],
                "event": "simulated_access_check",
                "result": "granted" if granted else "pending",
            })
            self.log_path.write_text(json.dumps(logs[-100:], indent=2) + "\n", encoding="utf-8")
        except (OSError, json.JSONDecodeError) as error:
            print(f"[AUTH] Could not write local access log: {error}")