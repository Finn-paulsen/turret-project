import cv2
import time
from concurrent.futures import ThreadPoolExecutor

try:
    import face_recognition
except ImportError:  # Optional native dependency; the rest of the HUD can still start.
    face_recognition = None


class IdentityManager:
    """Asynchronous local face identity resolution for the game module."""

    def __init__(self, match_tolerance=0.6, trusted_tolerance=0.5):
        self.match_tolerance = match_tolerance
        self.trusted_tolerance = trusted_tolerance

        # Database: {"PID-1": {"encodings": [...], "last_seen": ts}}
        self.known_entities = {}
        # Trusted identities take precedence over the transient session gallery.
        self.trusted_identities = {}
        self.next_pid_counter = 1
        self.yolo_to_pid = {}
        self.last_check_time = {}
        self.check_interval = 1.0
        self.confirm_threshold = 3
        self.confirm_counts = {}
        self.confirmed_ids = set()

        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending_tasks = set()
        self.max_inflight = 4

        print(f"[SYSTEM] AsyncIdentityManager Initialized (Tol={self.match_tolerance})")
        print("[SYSTEM] Deep Metric Learning Model: ResNet-34 (dlib) "
              f"{'Active' if face_recognition else 'Unavailable'}")

    def encode_async(self, bgr_crop, face_location=None):
        """Encode a clean face crop without blocking the display loop."""
        return self.executor.submit(self._encode_crop_bg, bgr_crop, face_location)

    def _encode_crop_bg(self, bgr_crop, face_location=None):
        if face_recognition is None:
            return None
        try:
            _, width = bgr_crop.shape[:2]
            scale = 1.0
            if width > 200:
                scale = 200 / width
                bgr_crop = cv2.resize(bgr_crop, (0, 0), fx=scale, fy=scale)
            rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb)
            if not encodings and face_location is not None:
                # dlib's own detector misses turned heads; use the landmark box.
                location = tuple(int(value * scale) for value in face_location)
                encodings = face_recognition.face_encodings(rgb, [location])
            return encodings[0] if encodings else None
        except Exception as error:
            print(f"[ERROR] encode_async: {error}")
            return None

    def load_trusted_identities(self, samples):
        """Replace the trusted identities with the stored local gallery."""
        self.trusted_identities = {name: list(items) for name, items in samples.items()}
        self.confirmed_ids.clear()
        self.confirm_counts.clear()
        self.last_check_time.clear()
        print(f"[IDENTITY] Trusted profiles loaded: {len(self.trusted_identities)}")

    def get_pid(self, frame, box, yolo_id):
        """Return a cached PID or schedule non-blocking recognition work."""
        if yolo_id in self.yolo_to_pid:
            if yolo_id in self.confirmed_ids:
                return self.yolo_to_pid[yolo_id]
            last_time = self.last_check_time.get(yolo_id, 0)
            if time.time() - last_time < self.check_interval:
                return self.yolo_to_pid[yolo_id]

        if yolo_id in self.pending_tasks:
            return self.yolo_to_pid.get(yolo_id, "Scanning...")

        x1, y1, x2, y2 = map(int, box)
        height, width = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            return self.yolo_to_pid.get(yolo_id, f"Trk-{yolo_id}")
        if len(self.pending_tasks) >= self.max_inflight:
            return self.yolo_to_pid.get(yolo_id, f"Trk-{yolo_id}")

        box_height = y2 - y1
        face_y2 = min(y2, y1 + max(int(box_height * 0.4), 60))
        if (x2 - x1) < 80 or (face_y2 - y1) < 60:
            return self.yolo_to_pid.get(yolo_id, f"Trk-{yolo_id}")
        crop = frame[y1:face_y2, x1:x2].copy()
        self.pending_tasks.add(yolo_id)
        self.executor.submit(self._process_face_bg, crop, yolo_id)
        return self.yolo_to_pid.get(yolo_id, "Scanning...")

    def _process_face_bg(self, crop, yolo_id):
        """Background worker for the non-blocking face match."""
        if face_recognition is None:
            self.pending_tasks.discard(yolo_id)
            self.last_check_time[yolo_id] = time.time()
            return
        try:
            _, width = crop.shape[:2]
            if width > 200:
                scale = 200 / width
                crop = cv2.resize(crop, (0, 0), fx=scale, fy=scale)
            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(rgb_crop)
            if not encodings:
                self.yolo_to_pid[yolo_id] = f"Trk-{yolo_id}"
                return

            current_encoding = encodings[0]
            found_pid, distance = self._match_encoding(current_encoding)
            if not found_pid:
                found_pid = f"ID-{self.next_pid_counter:02d}"
                self.next_pid_counter += 1
                self.known_entities[found_pid] = {
                    "encodings": [current_encoding],
                    "created_at": time.time(),
                    "last_seen": time.time(),
                }
                print(f"[IDENTITY] New Persistent ID: {found_pid}")
            elif found_pid in self.known_entities:
                self.known_entities[found_pid]["last_seen"] = time.time()
                gallery = self.known_entities[found_pid]["encodings"]
                if len(gallery) < 5:
                    gallery.append(current_encoding)

            prior = self.yolo_to_pid.get(yolo_id)
            self.yolo_to_pid[yolo_id] = found_pid
            if prior == found_pid:
                self.confirm_counts[yolo_id] = self.confirm_counts.get(yolo_id, 1) + 1
                if self.confirm_counts[yolo_id] >= self.confirm_threshold:
                    self.confirmed_ids.add(yolo_id)
            else:
                self.confirm_counts[yolo_id] = 1
            if distance is not None:
                print(f"[IDENTITY] Matched {found_pid} (Dist: {distance:.3f})")
        except Exception as error:
            print(f"[ERROR] bg_process: {error}")
        finally:
            self.pending_tasks.discard(yolo_id)
            self.last_check_time[yolo_id] = time.time()

    def _match_encoding(self, encoding):
        """Compare an encoding against trusted and session galleries."""
        if face_recognition is None:
            return None, None
        best_dist = 1.0
        found_pid = None

        for name, encodings in self.trusted_identities.items():
            distances = face_recognition.face_distance(encodings, encoding)
            min_dist = min(distances) if len(distances) else 1.0
            if min_dist < self.trusted_tolerance and min_dist < best_dist:
                best_dist, found_pid = min_dist, name
        if found_pid:
            return found_pid, best_dist

        for pid, data in list(self.known_entities.items()):
            distances = face_recognition.face_distance(data["encodings"], encoding)
            min_dist = min(distances) if len(distances) else 1.0
            if min_dist < self.match_tolerance and min_dist < best_dist:
                best_dist, found_pid = min_dist, pid
        return found_pid, best_dist

    def close(self):
        """Stop the worker cleanly when the camera session ends."""
        self.executor.shutdown(wait=False, cancel_futures=True)
