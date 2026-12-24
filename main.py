import argparse
import os
import re
import cv2
import time
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

from src.turret_controller import TurretController
from src.target_manager import TargetManager
from src.authentication import AuthenticationManager, profile_paths
from src.visualization import (draw_authentication_overlay, draw_face_scan_overlay, draw_hud, draw_registration_ui,
                               draw_hand_mesh, draw_permission_comparison_overlay, draw_provisioning_overlay,
                               draw_skeleton, draw_mediapipe_mesh)


def _prompt_value(label, default, converter=str, interactive=True):
    """Read one launch setting; blank or invalid input keeps the default."""
    if not interactive:
        return default
    try:
        response = input(f"{label} [{default}]: ").strip()
    except EOFError:
        return default
    if not response:
        return default
    try:
        return converter(response)
    except ValueError:
        print(f"[CONFIG] Invalid value; using default: {default}")
        return default


def _profile_name(value):
    """Profile names become file names, so keep them simple."""
    reserved = {"access_logs", "face_gallery", "facility_database", "employee_profile_template"}
    if not re.fullmatch(r"[a-z0-9_]{2,24}", value) or value in reserved:
        raise argparse.ArgumentTypeError("use 2-24 characters: a-z, 0-9, _")
    return value


def parse_args():
    parser = argparse.ArgumentParser(
        description="Facility face-recognition game module"
    )
    parser.add_argument("--camera", dest="camera_index", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--yolo-size", type=int, default=None)
    parser.add_argument("--session", dest="session_label", default=None)
    parser.add_argument("--auth-mode", type=str.upper, choices=("FACE", "PIN"), default=None)
    parser.add_argument("--database", dest="database_path", default=None)
    parser.add_argument("--profile", type=_profile_name, default="primary_user",
                        help="local profile to use; a new name creates a new profile")
    parser.add_argument("--reset-face", action="store_true",
                        help="delete the stored face samples of the profile and register again")
    parser.add_argument("--match-tolerance", type=float, default=None)
    parser.add_argument("--trusted-tolerance", type=float, default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-prompt", action="store_true",
                        help="Use defaults/CLI values without interactive terminal prompts")
    return parser.parse_args()


def prompt_startup_config(cli):
    """Collect local game-module settings before activating the camera."""
    interactive = not cli.no_prompt
    print("[CONFIG] Face recognition startup. Press Enter to accept each default.")
    value = lambda supplied, fallback: fallback if supplied is None else supplied
    return {
        "camera_index": _prompt_value("Camera index", value(cli.camera_index, 0), int, interactive),
        "width": _prompt_value("Camera width", value(cli.width, 1920), int, interactive),
        "height": _prompt_value("Camera height", value(cli.height, 1080), int, interactive),
        "yolo_size": _prompt_value("YOLO inference size", value(cli.yolo_size, 640), int, interactive),
        "session_label": _prompt_value("Session label", value(cli.session_label, "default-session"), str, interactive),
        "auth_mode": _prompt_value(
            "Authentication mode (FACE/PIN)", value(cli.auth_mode, "FACE"),
            lambda item: "PIN" if item.strip().upper() == "PIN" else "FACE", interactive,
        ),
        "profile": cli.profile,
        "reset_face": cli.reset_face,
        "database_path": _prompt_value(
            "Facility database path", value(cli.database_path, "data/facility_database.json"), str, interactive
        ),
        "match_tolerance": _prompt_value("Face match tolerance (0.35-0.70)", value(cli.match_tolerance, 0.60), float, interactive),
        "trusted_tolerance": _prompt_value("Trusted match tolerance (0.30-0.60)", value(cli.trusted_tolerance, 0.50), float, interactive),
        "debug": _prompt_value("Debug output (y/N)", cli.debug, lambda item: item.lower() in ("y", "yes", "true", "1"), interactive),
    }


def main():
    print("[SYSTEM] Initializing Facility Face Recognition...")
    startup = prompt_startup_config(parse_args())
    if YOLO is None:
        print("[ERROR] 'ultralytics' library not found. Install requirements.txt first.")
        return
    print(f"[CONFIG] Session={startup['session_label']} Camera={startup['camera_index']} "
          f"Capture={startup['width']}x{startup['height']} YOLO={startup['yolo_size']} "
          f"Auth={startup['auth_mode']} DB={startup['database_path']}")
    
    # Load POSE Model for precise keypoint targeting
    try:
        model = YOLO("yolo11n-pose.pt") 
    except Exception as e:
        print(f"[ERROR] Model load failed: {e}")
        return

    cap = cv2.VideoCapture(startup["camera_index"])
    if not cap.isOpened():
        print("[ERROR] Camera not found.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, startup["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, startup["height"])
    
    # Wait for the first frame to ensure we have dimensions
    time.sleep(2) # Allow camera to warm up
    ret, test_frame = cap.read()
    if not ret:
        print("[ERROR] Could not read from camera.")
        return

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Init Subsystems
    turret = TurretController(kp=0.1, ki=0.01, kd=0.05)
    manager = TargetManager(
        W,
        H,
        match_tolerance=max(0.35, min(0.70, startup["match_tolerance"])),
        trusted_tolerance=max(0.30, min(0.60, startup["trusted_tolerance"])),
    )
    auth = AuthenticationManager(
        session_label=startup["session_label"],
        auth_mode=startup["auth_mode"],
        facility_db_path=startup["database_path"],
        face_tolerance=manager.id_manager.trusted_tolerance,
        **profile_paths(startup["profile"]),
    )
    if startup["reset_face"]:
        auth.reset_enrollment()
    auth.verifier.encode = manager.id_manager.encode_async
    manager.id_manager.load_trusted_identities(auth.gallery.samples)
    
    # Initialize MediaPipe Tasks API (New Face Landmarker)
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    
    # Paths to the local MediaPipe models.
    model_path = 'face_landmarker.task'
    gesture_model_path = 'gesture_recognizer.task'
    
    if not os.path.isfile(model_path):
        print(f"[ERROR] Face Landmarker model missing: {model_path}")
        print("Download it using the command documented in README.md, then restart.")
        cap.release()
        return

    # Create options
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True, # Optional: For detailed expressions
        output_facial_transformation_matrixes=True,
        num_faces=1, # The local simulation supports only primary_user.
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.VIDEO)
    
    # Create Landmarker
    try:
        landmarker = vision.FaceLandmarker.create_from_options(options)
    except Exception as error:
        print(f"[ERROR] Face Landmarker could not start: {error}")
        cap.release()
        return

    if not os.path.isfile(gesture_model_path):
        print(f"[ERROR] Gesture Recognizer model missing: {gesture_model_path}")
        cap.release()
        return
    try:
        gesture_options = vision.GestureRecognizerOptions(
            base_options=python.BaseOptions(model_asset_path=gesture_model_path),
            num_hands=2,
            running_mode=vision.RunningMode.VIDEO,
        )
        gesture_recognizer = vision.GestureRecognizer.create_from_options(gesture_options)
    except Exception as error:
        print(f"[ERROR] Gesture Recognizer could not start: {error}")
        landmarker.close()
        cap.release()
        return
    
    aim_mode = 2 # Default: UPPER_BODY
    
    print(f"[SYSTEM] Cam: {W}x{H}")
    print("[SYSTEM] Mode: FACE RECOGNITION + MP TASKS API")
    print("[CONTROL] Keys: '1'=Head, '2'=Upper Body, '3'=Non-Lethal")
    print("[CONTROL] Keys: 'm'=Toggle Manual/Auto, 'TAB'=Cycle Targets")
    print("[CONTROL] Keys: 'r'=Register Face, 'c'=Compare Permissions, 'u'=Import ID Card")

    # Timestamp for MP (monotonic in ms)
    # import time (Removed: Global import used)
    start_time_s = time.time()
    
    # Registration State
    reg_start_time = None
    registration_active = False
    registration_feedback_until = 0.0
    key = -1 
    
    # Multi-Sample State
    accumulated_encodings = []
    pending_encoding_futures = []
    registration_done = False  # latched True after a successful register
                               # within one R-hold; reset on release
    pin_mode = False
    
    # Snapshot State
    session_snapshots = set()
    snapshot_dir = os.path.join("runs", "pose", f"track_{int(time.time())}")
    os.makedirs(snapshot_dir, exist_ok=True)
    snapshot_counter = [0]  # mutable so the inner block can increment

    try:
        while True:
            ret, frame = cap.read()
            if not ret: 
                print("[ERROR] Camera frame dropped.")
                break
            
            # Frame ownership: YOLO + IdentityManager run BEFORE any HUD
            # drawing, so they can read `frame` directly. IdentityManager
            # crops + copies internally before handing data to its thread.
            ts_ms = int((time.time() - start_time_s) * 1000)

            try:
                results = model.track(frame, persist=True, tracker="bytetrack.yaml",
                                    verbose=False, classes=[0], imgsz=startup["yolo_size"])
            except Exception as e:
                print(f"[ERROR] YOLO Track Failed: {e}")
                results = None

            targets = []
            primary = None

            if results:
                targets = manager.select_targets(results[0], frame, aim_mode)
                primary = manager.primary_target
            auth.update_pose_gesture(primary)

            # Snapshot crops BEFORE any HUD drawing so AI consumers
            # (registration encoding, MediaPipe mesh) see a clean image.
            # primary_crop targets the TOP 40% of the bbox so face_recognition's
            # HOG detector gets a face-centric crop instead of a small face
            # inside a tall body crop — improves encoding quality during
            # registration and identity scans.
            primary_crop = None
            if primary is not None:
                px1, py1, px2, py2 = primary['box']
                px1, py1 = max(0, px1), max(0, py1)
                px2, py2 = min(W, px2), min(H, py2)
                if px2 > px1 and py2 > py1:
                    bh = py2 - py1
                    face_y2 = py1 + max(int(bh * 0.4), 60)
                    face_y2 = min(face_y2, py2)
                    primary_crop = frame[py1:face_y2, px1:px2].copy()

            # Face authentication is intentionally independent of the pose
            # tracker so a close face remains detectable without a full body.
            mp_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=mp_rgb)
            detection_result = landmarker.detect_for_video(mp_image, ts_ms)
            auth.update_landmarks(detection_result.face_landmarks, W, H)
            auth.update_blendshapes(detection_result.face_blendshapes)
            auth.capture_portrait(frame)
            auth.update_identity()
            auth.update_provisioning()
                
            # --- TURRET PID UPDATE ---
            # Reset PID memory whenever the locked track changes (or we
            # lose the lock) so the integral/derivative don't reference a
            # prior target's error history.
            if manager.target_lost:
                turret.reset_state()

            if primary:
                target_x, target_y = primary['aim_point']
                error_x = target_x - (W // 2)
                error_y = target_y - (H // 2)
                turret.update(error_x, error_y)
            
            # --- INPUT LOGIC (Applied to CURRENT frame) ---
            # Note: 'key' comes from the PREVIOUS iteration's waitKey
            if key == ord('q'):
                break
            elif key == 27 and registration_active:  # ESC
                registration_active = False
                reg_start_time = None
                pending_encoding_futures = []
                accumulated_encodings = []
                auth.registration_status = "REGISTRATION CANCELLED"
            elif pin_mode and ord('0') <= key <= ord('9'):
                auth.enter_pin_digit(chr(key))
            elif pin_mode and key in (8, 127):
                auth.delete_pin_digit()
            elif pin_mode and key in (10, 13):
                auth.verify_pin()
                pin_mode = False
            elif key == ord('p') and auth.pin_required:
                pin_mode = not pin_mode
                if not pin_mode:
                    auth.pin_buffer = ""
            elif key == ord('c'):
                auth.compare_permissions()
                auth.show_permission_diff = not auth.show_permission_diff
            elif key == ord('u'):
                auth.reimport_card()
            elif key == ord('i'):
                auth.show_card = not auth.show_card
            elif not pin_mode and key == ord('1'):
                aim_mode = 1
            elif not pin_mode and key == ord('2'):
                aim_mode = 2
            elif not pin_mode and key == ord('3'):
                aim_mode = 3
            elif key == ord('m'):
                manager.manual_mode = not manager.manual_mode
                print(f"[SYSTEM] Manual Mode: {manager.manual_mode}")
                if manager.manual_mode and manager.primary_target:
                    manager.selected_yolo_id = manager.primary_target['yolo_id']
                elif not manager.manual_mode:
                    manager.selected_yolo_id = None
            elif key == 9:  # TAB
                if manager.manual_mode and len(targets) > 0:
                    yolo_ids = sorted(t['yolo_id'] for t in targets)
                    if manager.selected_yolo_id in yolo_ids:
                        idx = yolo_ids.index(manager.selected_yolo_id)
                        manager.selected_yolo_id = yolo_ids[(idx + 1) % len(yolo_ids)]
                    else:
                        manager.selected_yolo_id = yolo_ids[0]
                    print(f"[SYSTEM] Switched Target -> yolo_id={manager.selected_yolo_id} "
                          f"(Available: {yolo_ids})")
    
            # --- REGISTRATION LOGIC (Robust & Multi-Sample) ---
            if key == ord('r') and not registration_active and reg_start_time is None:
                if auth.start_registration():
                    registration_active = True
                    reg_start_time = time.time()
                    accumulated_encodings = []
                    pending_encoding_futures = []

            # A single R press starts a persistent local scan. It remains
            # visible while pose samples encode and briefly after success.
            is_registering = (registration_active or pending_encoding_futures
                              or time.time() < registration_feedback_until)

            if is_registering and reg_start_time is not None:
                progress = auth.registration_progress
                draw_registration_ui(frame, progress, auth.registration_instruction,
                                     auth.registration_status, auth.face_quality)

                # Drain finished encoding futures (non-blocking).
                still_pending = []
                for fut in pending_encoding_futures:
                    if fut.done():
                        enc = fut.result()
                        if enc is not None:
                            accumulated_encodings.append(enc)
                    else:
                        still_pending.append(fut)
                pending_encoding_futures = still_pending

                # A sample is accepted only when the current requested head
                # pose is visible; encoding still runs off the display thread.
                if auth.registration_sample_due(W, H) and auth._latest_portrait is not None:
                    pending_encoding_futures.append(
                        manager.id_manager.encode_async(auth._latest_portrait, auth._face_location)
                    )

                if auth.registration_complete:
                    # Wait briefly for any in-flight encodings to land before
                    # deciding success/failure. Encoding takes ~50-100ms each
                    # and the executor is single-worker, so a 2s window can
                    # leave several futures still pending at progress==1.0.
                    if pending_encoding_futures:
                        cv2.putText(frame, "FINALIZING...",
                                    (W // 2 - 80, H // 2 + 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    elif registration_done:
                        # Already registered this hold — show success until
                        # the user releases R.
                        cv2.putText(frame, "REGISTERED",
                                    (W // 2 - 90, H // 2 + 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    elif not registration_active:
                        cv2.putText(frame, "NOT REGISTERED",
                                    (W // 2 - 130, H // 2 + 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    else:
                        registration_done = auth.complete_registration(accumulated_encodings)
                        if registration_done:
                            manager.id_manager.load_trusted_identities(auth.gallery.samples)
                            print(f"[SYSTEM] Registered {auth.user_id} with "
                                  f"{len(accumulated_encodings)} local face samples.")
                        else:
                            print(f"[SYSTEM] Registration failed: {auth.registration_status}")
                        registration_active = False
                        registration_feedback_until = time.time() + 2.0
            else:
                reg_start_time = None
                accumulated_encodings = []
                pending_encoding_futures = []
                registration_done = False
    
            # --- RENDER LAYERS ---
            draw_hud(frame, turret, targets, primary, aim_mode, manager)

            # Manual-mode lock-lost banner: user TAB'd onto a track that
            # is no longer visible (occluded, off-screen, ID-switched).
            if manager.manual_mode and manager.selected_yolo_id is not None and primary is None:
                cv2.putText(frame, "TARGET LOST - TAB to reacquire",
                            (W // 2 - 260, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    
            # --- TECH DEMO VISUALS ---
            # 1. Pose Skeleton (For ALL tracked persons)
            if results and results[0].keypoints is not None:
                 for i, kps in enumerate(results[0].keypoints):
                     kp_xy = kps.xy[0].cpu().numpy()
                     draw_skeleton(frame, kp_xy)

            # 2. MediaPipe Face Landmarker results were evaluated before the
            # registration state machine; draw the same current results here.
            # mp_rgb was captured BEFORE any HUD drawing so labels/boxes
            # don't bleed into the mesh.
            if detection_result.face_landmarks:
                draw_mediapipe_mesh(frame, detection_result.face_landmarks)

            hand_result = gesture_recognizer.recognize_for_video(mp_image, ts_ms)
            auth.update_hand_gestures(hand_result)
            if hand_result.hand_landmarks:
                draw_hand_mesh(frame, hand_result.hand_landmarks)

            if startup["debug"]:
                print(f"[DEBUG] face={auth.face_detected} liveness={auth.liveness_status} "
                      f"hand={auth.hand_status}", end="\r")

            draw_face_scan_overlay(frame, auth)
            draw_authentication_overlay(frame, auth, pin_mode)
            draw_permission_comparison_overlay(frame, auth)
            draw_provisioning_overlay(frame, auth)

            # --- 4. AUTO-SNAPSHOT (After Rendering) ---
            # Only snapshot stable PIDs (ID-NN or trusted names like COMMANDER).
            # Transient "Trk-N" / "Scanning..." would otherwise cause double
            # snapshots once identity resolves.
            if results and snapshot_dir:
                new_ids_this_frame = []
                for t in targets:
                    tid = t['id']
                    if not isinstance(tid, str):
                        continue
                    if tid.startswith("Trk-") or tid.startswith("Scanning"):
                        continue
                    conf = t.get('conf', 0.0)
                    if tid not in session_snapshots and conf > 0.6:
                        new_ids_this_frame.append(tid)
                        session_snapshots.add(tid)

                if new_ids_this_frame:
                    filename = f"image{snapshot_counter[0]}.jpg"
                    snapshot_counter[0] += 1
                    path = os.path.join(snapshot_dir, filename)
                    cv2.imwrite(path, frame)
                    print(f"[SYSTEM] Snapshot Saved: {path} (Trigger: {new_ids_this_frame})")
    
            # --- DISPLAY ---
            cv2.imshow("Safe Turret Sim", frame)
            
            # --- UPDATE KEY ---
            key = cv2.waitKey(1)
            
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Main loop crashed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        landmarker.close()
        gesture_recognizer.close()
        manager.id_manager.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
