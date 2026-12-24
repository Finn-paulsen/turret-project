import hashlib
import json
import math
import time
from pathlib import Path

import cv2

from .face_gallery import CHECKING, MATCH, FaceGallery, FaceVerifier, consistent_samples
from .local_database import FacilityDatabase, ensure_from_example

MIN_PIN_LENGTH = 4
MIN_FACE_SAMPLES = 3
FACE_LOST_SECONDS = 1.5  # shorter detection gaps keep the current face session
NOTICE_SECONDS = 2.5
BOX_PADDING = 0.04
MAX_COMPARE_TURN = 0.20
BLINK_RATIO = 0.6  # eye opening relative to this person's open eyes


def profile_paths(name, data_dir="data"):
    """File locations for one local profile."""
    data_dir = Path(data_dir)
    return {
        "user_id": name,
        "profile_path": data_dir / f"{name}.json",
        "card_path": data_dir / f"{name}_id_card.json",
    }


class AuthenticationManager:
    """Local simulation state for the active profile."""

    def __init__(self, profile_path="data/primary_user.json", log_path="data/access_logs.json",
                 card_path="data/primary_user_id_card.json", session_label="default-session",
                 source_profile_path="data/employee_profile_template.json",
                 facility_db_path="data/facility_database.json", auth_mode="FACE",
                 user_id="primary_user", gallery_path="data/face_gallery.json",
                 face_tolerance=0.5, clock=time.time):
        self.clock = clock
        self.profile_path = Path(profile_path)
        self.log_path = Path(log_path)
        self.card_path = Path(card_path)
        self.session_label = session_label
        self.source_profile_path = Path(source_profile_path)
        self.facility_db_path = Path(facility_db_path)
        self.database = FacilityDatabase(self.facility_db_path)
        self.auth_mode = "PIN" if str(auth_mode).upper() == "PIN" else "FACE"
        self._ensure_profile(user_id)
        self.profile = self._load_json(self.profile_path)
        self.user_id = self.profile["user_id"]
        self.gallery = FaceGallery(gallery_path)
        self.verifier = FaceVerifier(self.gallery, face_tolerance)
        self._face_location = None
        self._last_face_seen = None
        self._last_face_box = None
        self._notice_until = 0.0
        self.access_granted = False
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
        self.expression_state = "NEUTRAL"
        self.expression_scores = {"smile": 0.0, "brow": 0.0, "jaw": 0.0, "eyes": 0.0}
        self.face_quality = 0.0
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
        self.registration_sample_count = 0
        self.registration_quality = 0.0
        self.registration_enrolled = self._profile_has_enrollment()
        self._head_pose = None
        self._last_registration_sample = 0.0
        self._pose_hold_started = None
        self.access_status = "SYSTEM READY"
        self._last_nose = None
        self._last_tilt = None
        self._open_eye_ratio = 0.0
        self._blink_seen = False
        self._motion_seen = False
        self._tilt_seen = False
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
        self.provisioning_status = "AWAITING FACE REGISTRATION"
        self.source_profile = None
        self.permission_diff = []
        self.show_permission_diff = False
        self.database_status = "FACILITY LINK READY"
        self.last_import_record = None

    @staticmethod
    def _load_json(path):
        with path.open("r", encoding="utf-8") as profile_file:
            return json.load(profile_file)

    def _ensure_profile(self, user_id):
        """Create a new profile from the neutral template."""
        if self.profile_path.exists():
            return
        ensure_from_example(self.profile_path)
        if self.profile_path.exists():
            return
        template = self._load_json(self.profile_path.with_name("primary_user.example.json"))
        label = user_id.replace("_", " ").upper()
        template["user_id"] = user_id
        template["display_name"] = label
        template["identity"]["full_name"] = label
        template["id_card"]["card_id"] = f"SIM-{user_id.upper()}-001"
        self.profile_path.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
        print(f"[AUTH] Created profile {self.profile_path}")

    def _profile_has_enrollment(self):
        # Only stored face samples count; a flag in the profile proves nothing.
        return self.gallery.has(self.user_id)

    @property
    def identity_verified(self):
        """The live face belongs to the active profile."""
        return self.verifier.state == MATCH and self.verifier.name == self.user_id

    @property
    def face_match_label(self):
        if not self.face_detected:
            return "NO FACE"
        if not self.gallery.samples:
            return "NOT REGISTERED"
        if self.verifier.state == CHECKING:
            return "CHECKING"
        if self.verifier.state == MATCH:
            return self.verifier.name.replace("_", " ").upper()
        return "UNKNOWN"

    def _reset_face_session(self):
        """A different or returning face has to prove everything again."""
        self.verifier.reset()
        self.liveness_passed = False
        self._last_nose = None
        self._last_tilt = None
        self._open_eye_ratio = 0.0
        self._blink_seen = False
        self._motion_seen = False
        self._tilt_seen = False
        self.pin_result = None
        self.pin_buffer = ""

    def _track_face_session(self, box, now):
        """Reset when the face was gone for a while or jumped across the frame."""
        if box is None:
            if self._last_face_seen is not None and now - self._last_face_seen > FACE_LOST_SECONDS:
                self._reset_face_session()
                self._last_face_seen = None
                self._last_face_box = None
            return
        if self._last_face_box is not None:
            old = self._last_face_box
            distance = math.hypot((box[0] + box[2] - old[0] - old[2]) / 2,
                                  (box[1] + box[3] - old[1] - old[3]) / 2)
            if distance > max(1, old[2] - old[0]):
                self._reset_face_session()
        self._last_face_seen = now
        self._last_face_box = box

    def update_identity(self):
        """Compare the current face with the gallery; call once per frame."""
        # Turned heads compare badly. Skipping them keeps the last result until
        # it expires instead of locking the owner out for looking sideways.
        frontal = (self.face_detected and self._head_pose is not None
                   and max(abs(value) for value in self._head_pose) < MAX_COMPARE_TURN)
        crop = self._latest_portrait if frontal else None
        self.verifier.update(crop, self._face_location, self.clock())
        if self.verifier.state != CHECKING and not self.identity_verified:
            self._drop_trust()
        self._evaluate_access()

    def _drop_trust(self):
        """Somebody else is in front of the camera."""
        self.pin_result = None
        if self.provisioning_active:
            self.provisioning_active = False
            self.provisioning_status = "CANCELLED - DIFFERENT FACE"
            self.notify("PROVISIONING CANCELLED")

    def notify(self, text):
        """Show a short message before the regular access state returns."""
        self.access_status = text
        self._notice_until = self.clock() + NOTICE_SECONDS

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
            self._track_face_session(None, self.clock())
            self.liveness_passed = False
            self.face_quality = 0.0
            self.liveness_status = "SINGLE FACE REQUIRED" if faces else "AWAITING FACE"
            return

        landmarks = faces[0]
        self.face_box = self._landmark_box(landmarks, frame_width, frame_height)
        self._track_face_session(self.face_box, self.clock())
        self._face_location = self._location_in_crop(landmarks, frame_width, frame_height)
        self._head_pose = self._estimate_head_pose(landmarks)
        face_width = max(1, self.face_box[2] - self.face_box[0])
        face_height = max(1, self.face_box[3] - self.face_box[1])
        size_score = min(1.0, min(face_width / 180.0, face_height / 220.0))
        center_dx = abs((self.face_box[0] + self.face_box[2]) / 2 - frame_width / 2) / max(1, frame_width / 2)
        center_dy = abs((self.face_box[1] + self.face_box[3]) / 2 - frame_height / 2) / max(1, frame_height / 2)
        center_score = max(0.0, 1.0 - (center_dx + center_dy) / 0.9)
        self.face_quality = round(max(0.0, min(1.0, 0.65 * size_score + 0.35 * center_score)), 2)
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
        if self._last_tilt is not None:
            self._tilt_seen |= abs(tilt - self._last_tilt) > 3.0

        # A blink is a clear drop below this person's own open-eye ratio.
        left_ratio = self._eye_ratio(landmarks, 33, 133, 159, 145)
        right_ratio = self._eye_ratio(landmarks, 362, 263, 386, 374)
        eye_ratio = (left_ratio + right_ratio) / 2
        self._open_eye_ratio = max(self._open_eye_ratio, eye_ratio)
        self._blink_seen |= eye_ratio < self._open_eye_ratio * BLINK_RATIO
        self._last_nose = (nose.x, nose.y)
        self._last_tilt = tilt

        # Movement alone is not enough: a photo can be waved, but it cannot blink.
        self.liveness_passed = self._blink_seen and (self._motion_seen or self._tilt_seen)
        if self.liveness_passed:
            self.liveness_status = "VERIFIED"
        elif self._blink_seen:
            self.liveness_status = "MOVE HEAD SLIGHTLY"
        else:
            self.liveness_status = "BLINK SLOWLY"

    def update_blendshapes(self, face_blendshapes):
        """Expose observed facial actions without inferring mood or intent."""
        if not self.face_detected or not face_blendshapes:
            self.facial_status = "OBSERVING"
            self.facial_metrics = "SMILE 0% / BROW 0%"
            self.expression_state = "NEUTRAL"
            self.expression_scores = {"smile": 0.0, "brow": 0.0, "jaw": 0.0, "eyes": 0.0}
            return

        scores = {
            category.category_name: category.score
            for category in face_blendshapes[0]
        }
        actions = []
        smile = max(scores.get("mouthSmileLeft", 0.0), scores.get("mouthSmileRight", 0.0))
        brow = max(scores.get("browDownLeft", 0.0), scores.get("browDownRight", 0.0))
        jaw = scores.get("jawOpen", 0.0)
        eyes = max(scores.get("eyeWideLeft", 0.0), scores.get("eyeWideRight", 0.0))
        self.expression_scores = {"smile": smile, "brow": brow, "jaw": jaw, "eyes": eyes}
        if smile > 0.45:
            self.expression_state = "POSITIVE"
        elif jaw > 0.45 and eyes > 0.35:
            self.expression_state = "SURPRISED"
        elif brow > 0.45 or eyes > 0.45:
            self.expression_state = "ALERT"
        else:
            self.expression_state = "NEUTRAL"
        if max(scores.get("eyeBlinkLeft", 0.0), scores.get("eyeBlinkRight", 0.0)) > 0.45:
            actions.append("BLINK")
        if scores.get("jawOpen", 0.0) > 0.35:
            actions.append("MOUTH OPEN")
        if max(scores.get("mouthSmileLeft", 0.0), scores.get("mouthSmileRight", 0.0)) > 0.45:
            actions.append("SMILE")
        if max(scores.get("browDownLeft", 0.0), scores.get("browDownRight", 0.0)) > 0.45:
            actions.append("BROW CHANGE")
        self.facial_status = " / ".join(actions) if actions else "NEUTRAL MOTION"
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

    def _location_in_crop(self, landmarks, frame_width, frame_height):
        """Face box as (top, right, bottom, left) inside the padded portrait."""
        x1, y1, x2, y2 = self.face_box
        left = min(point.x for point in landmarks) * frame_width - x1
        right = max(point.x for point in landmarks) * frame_width - x1
        top = min(point.y for point in landmarks) * frame_height - y1
        bottom = max(point.y for point in landmarks) * frame_height - y1
        return (max(0, int(top)), min(x2 - x1, int(right)),
                min(y2 - y1, int(bottom)), max(0, int(left)))

    @staticmethod
    def _landmark_box(landmarks, frame_width, frame_height):
        x_values = [landmark.x for landmark in landmarks]
        y_values = [landmark.y for landmark in landmarks]
        padding = BOX_PADDING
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

    @property
    def pin_required(self):
        return self.auth_mode == "PIN"

    def reset_enrollment(self):
        """Remove the stored face of this profile so it can be registered again."""
        self.gallery.remove(self.user_id)
        self.registration_enrolled = False
        self._reset_face_session()

    def start_registration(self):
        """Begin a scan. An existing profile can only be extended by its owner."""
        if self.registration_enrolled and not self.identity_verified:
            self.notify("REGISTRATION LOCKED")
            print("[AUTH] This profile already has a registered face. "
                  "Start with --reset-face to replace it.")
            return False
        self.registration_step = 0
        self.registration_complete = False
        self.registration_sample_count = 0
        self.registration_quality = 0.0
        self.registration_status = "ALIGN FACE"
        self._last_registration_sample = 0.0
        self._pose_hold_started = None
        return True

    def complete_registration(self, encodings):
        """Store the face samples; refuse too few or mixed ones."""
        if len(encodings) < MIN_FACE_SAMPLES:
            self.registration_status = "TOO FEW SAMPLES - TRY AGAIN"
            self.notify("REGISTRATION FAILED")
            return False
        # Turned heads vary more than a frontal match, hence the wider limit.
        mixed = not consistent_samples(encodings, self.verifier.tolerance + 0.10)
        if self.gallery.has(self.user_id):
            name, distance = self.gallery.nearest(encodings[0])
            mixed = mixed or name != self.user_id or distance > self.verifier.tolerance
        if mixed:
            self.registration_status = "FACE CHANGED - TRY AGAIN"
            self.notify("REGISTRATION FAILED")
            return False
        self.gallery.add(self.user_id, encodings)
        self.registration_enrolled = True
        self.verifier.confirm(self.user_id, self.clock())
        identity = self.profile.setdefault("identity", {})
        identity["capture_source"] = "LOCAL_CAMERA"
        identity["face_vector"] = "LOCAL_REGISTERED_VECTOR"
        identity["liveness_status"] = "VERIFIED"
        identity["last_scan_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        identity["registration_samples"] = self.registration_sample_count
        identity["registration_quality"] = self.registration_quality
        self._save_profile()
        self.show_card = False
        if self.pin_required:
            self.notify("PROFILE READY - ENTER PIN")
            print(f"[AUTH] {self.user_id} enrollment complete. PIN verification available.")
        else:
            self.start_provisioning()
            print(f"[AUTH] {self.user_id} enrollment complete. Face-only provisioning started.")
        return True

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
        if self.face_quality < 0.45:
            self.registration_status = "IMPROVE FRAMING"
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
        hold_duration = 0.85 if self.face_quality >= 0.75 else 1.10
        if now - self._pose_hold_started < hold_duration:
            self.registration_status = f"HOLD {instruction}"
            return False
        self._last_registration_sample = now
        self._pose_hold_started = None
        self.registration_sample_count += 1
        self.registration_quality = round(max(self.registration_quality, self.face_quality), 2)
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
        if not self.pin_required:
            return
        if not self.profile.get("pin_sha256") and not self._set_initial_pin():
            return
        supplied_hash = hashlib.sha256(self.pin_buffer.encode("utf-8")).hexdigest()
        self.pin_result = supplied_hash == self.profile["pin_sha256"]
        self.pin_buffer = ""
        if not self.pin_result:
            self.notify("PIN REJECTED")
            self._append_log(False)
            return
        self._notice_until = 0.0
        self._evaluate_access()

    def _set_initial_pin(self):
        """The first PIN entered on a fresh profile becomes the local PIN."""
        if self.registration_enrolled and not self.identity_verified:
            self.pin_buffer = ""
            self.pin_result = None
            self.notify("FACE REQUIRED TO SET PIN")
            return False
        if len(self.pin_buffer) < MIN_PIN_LENGTH:
            self.pin_buffer = ""
            self.pin_result = False
            self.notify(f"PIN NEEDS {MIN_PIN_LENGTH}+ DIGITS")
            return False
        self.profile["pin_sha256"] = hashlib.sha256(self.pin_buffer.encode("utf-8")).hexdigest()
        self._save_profile()
        print("[AUTH] Local PIN set.")
        return True

    def start_provisioning(self):
        """Start the visible in-game ID-card and facility-profile workflow."""
        self.provisioning_active = True
        self.provisioning_step = 0
        self.provisioning_started_at = time.time()
        self.provisioning_status = self.provision_steps[0]
        self.access_status = "PROFILE PROVISIONING"
        self.database_status = "FACILITY LINK READY"
        self.show_card = False
        self.permission_diff = []
        print(f"[AUTH] Starting ID-card provisioning for {self.user_id}.")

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
            self.database_status = "DATABASE SYNCED"
            self.show_card = True
            self.notify("ACCESS PROFILE UPDATED")
            return
        self.provisioning_status = self.provision_steps[self.provisioning_step]
        if self.provisioning_step == 3:
            self.source_profile = self._load_json(self.source_profile_path)
            self.permission_diff = self.database.compare_permissions(
                self.profile.get("access_profile", {}), self.source_profile
            )
        elif self.provisioning_step == 4:
            self._sync_permissions()
        elif self.provisioning_step == 5:
            self._generate_id_card()
        elif self.provisioning_step == 6:
            self._import_to_facility_database()

    @property
    def provisioning_progress(self):
        return min(1.0, self.provisioning_step / (len(self.provision_steps) - 1))

    def _access_state(self):
        """First unmet requirement, or ACCESS GRANTED."""
        if not self.registration_enrolled:
            return "REGISTER FACE FIRST"
        if not self.face_detected:
            return "AWAITING FACE"
        if self.verifier.state == CHECKING:
            return "VERIFYING FACE"
        if not self.identity_verified:
            return "ACCESS DENIED"
        if not self.liveness_passed:
            return "LIVENESS REQUIRED"
        if self.pin_required and self.pin_result is not True:
            return "ENTER PIN"
        return "ACCESS GRANTED"

    def _evaluate_access(self):
        state = self._access_state()
        self.access_granted = state == "ACCESS GRANTED"
        if not self.pin_required:
            self.pin_result = True if self.access_granted else None
        if state in ("ACCESS GRANTED", "ACCESS DENIED") and state != self._last_logged_status:
            self._append_log(self.access_granted)
        self._last_logged_status = state
        if self.provisioning_active:
            return
        if self.access_granted and self.id_card is None:
            self.start_provisioning()
            return
        if self.clock() >= self._notice_until:
            self.access_status = state

    def _generate_id_card(self):
        if self._latest_portrait is None:
            return
        self.card_path.parent.mkdir(parents=True, exist_ok=True)
        portrait_path = self.card_path.parent / f"{self.user_id}_portrait.jpg"
        if not cv2.imwrite(str(portrait_path), self._latest_portrait):
            print("[AUTH] Could not store the face portrait.")
            return
        access = self.profile.get("access_profile", {})
        source = self.source_profile or {}
        self.id_card = {
            **self.profile["id_card"],
            **source,
            "user_id": self.profile["user_id"],
            "employee_id": self.profile["user_id"],
            "display_name": self.profile["display_name"],
            "clearance": access.get("clearance_level", source.get("clearance_level", "LEVEL 1")),
            "access_zones": list(access.get("access_zones", source.get("access_zones", []))),
            "permissions": dict(access.get("permissions", source.get("permissions", {}))),
            "issued_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "photo_file": str(portrait_path).replace("\\", "/"),
            "source": "REGISTERED FACE + LINKED FACILITY PROFILE",
            "profile_marker": "ACTIVE ACCESS PROFILE",
        }
        self.card_path.write_text(json.dumps(self.id_card, indent=2) + "\n", encoding="utf-8")
        self.profile["id_card"] = dict(self.id_card)
        self.card_portrait = self._latest_portrait.copy()
        self.show_card = True
        self.profile.setdefault("upgrade_pipeline", {})["card_generation"] = "COMPLETE"
        self._save_profile()
        print(f"[AUTH] Generated ID card: {self.card_path}")

    def _sync_permissions(self):
        """Align the local profile with the selected employee template."""
        if not self.source_profile:
            self.source_profile = self._load_json(self.source_profile_path)
        source = self.source_profile
        access = self.profile.setdefault("access_profile", {})
        access["clearance_level"] = source.get("clearance_level", access.get("clearance_level", "LEVEL 1"))
        access["access_zones"] = list(source.get("access_zones", access.get("access_zones", [])))
        access["permissions"] = dict(source.get("permissions", access.get("permissions", {})))
        pipeline = self.profile.setdefault("upgrade_pipeline", {})
        pipeline["source_profile_loaded"] = True
        pipeline["permission_transfer"] = "COMPLETE"
        # Keep the pre-transfer matrix visible; it documents what changed.
        self._save_profile()
        print("[AUTH] Permission profile aligned with source employee profile.")

    def compare_permissions(self):
        """Refresh the display state without mutating the active profile."""
        if self.source_profile is None and self.source_profile_path.exists():
            self.source_profile = self._load_json(self.source_profile_path)
        self.permission_diff = self.database.compare_permissions(
            self.profile.get("access_profile", {}), self.source_profile or {}
        )
        return self.permission_diff

    def _import_to_facility_database(self):
        """Import the owned card into the configured local facility store."""
        if self.id_card is None:
            self.database_status = "CARD REQUIRED"
            return
        try:
            self.last_import_record = self.database.import_card(
                self.id_card,
                self.profile.get("access_profile", {}),
                self.source_profile or {},
                self.profile["user_id"],
            )
            self.database_status = "DATABASE IMPORTED"
            self.profile.setdefault("upgrade_pipeline", {})["database_import"] = "COMPLETE"
            self._save_profile()
            print(f"[AUTH] ID card imported into {self.facility_db_path}.")
        except (OSError, TypeError, ValueError) as error:
            self.database_status = "DATABASE ERROR"
            print(f"[AUTH] Could not update facility database: {error}")

    def reimport_card(self):
        """Re-import the current card, useful after changing the host data path."""
        if not self.access_granted:
            self.notify("ACCESS REQUIRED")
            return False
        if self.id_card is None and self.card_path.exists():
            self.id_card = self._load_json(self.card_path)
        if self.id_card is None:
            self.database_status = "CARD REQUIRED"
            return False
        self._import_to_facility_database()
        self.notify("ACCESS PROFILE UPDATED" if self.last_import_record else "DATABASE ERROR")
        return self.last_import_record is not None

    def _append_log(self, granted):
        try:
            logs = self._load_json(self.log_path)
            logs.append({
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "session_label": self.session_label,
                "user": self.profile["user_id"],
                "event": "simulated_access_check",
                "result": "granted" if granted else "denied",
            })
            self.log_path.write_text(json.dumps(logs[-100:], indent=2) + "\n", encoding="utf-8")
        except (OSError, json.JSONDecodeError) as error:
            print(f"[AUTH] Could not write local access log: {error}")