"""Access rules, tested without camera, models or real faces."""

import shutil
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.authentication import AuthenticationManager, profile_paths
from src.face_gallery import CHECKING, UNKNOWN, FaceGallery
from src.visualization import (draw_authentication_overlay, draw_face_scan_overlay,
                               draw_registration_ui)

ROOT = Path(__file__).resolve().parents[1]
W, H = 1280, 720
FRAME = np.full((H, W, 3), 90, np.uint8)


def person(seed):
    vector = np.random.default_rng(seed).normal(size=128)
    return vector / np.linalg.norm(vector) * 0.6


def samples(who, count=5):
    rng = np.random.default_rng(99)
    return [who + rng.normal(scale=0.01, size=128) for _ in range(count)]


ALICE, BOB = person(1), person(2)


def face(cx=0.5, cy=0.5, size=0.2, blink=False):
    points = [SimpleNamespace(x=cx, y=cy) for _ in range(478)]

    def put(index, dx, dy):
        points[index] = SimpleNamespace(x=cx + dx * size, y=cy + dy * size)

    put(10, 0, -0.8), put(152, 0, 0.8), put(234, -0.5, 0), put(454, 0.5, 0)
    put(33, -0.3, -0.25), put(133, -0.1, -0.25), put(362, 0.1, -0.25), put(263, 0.3, -0.25)
    put(1, 0, 0.0)
    gap = 0.0 if blink else 0.08
    for upper, lower in ((159, 145), (386, 374)):
        dx = -0.2 if upper == 159 else 0.2
        put(upper, dx, -0.25 - gap / 2), put(lower, dx, -0.25 + gap / 2)
    return points


class Rig:
    """Feeds frames and a chosen person into the authentication manager."""

    def __init__(self, data, name="primary_user", mode="FACE"):
        self.now = 1000.0
        self.who = None
        self.auth = AuthenticationManager(
            **profile_paths(name, data), auth_mode=mode, log_path=data / "access_logs.json",
            source_profile_path=data / "employee_profile_template.json",
            facility_db_path=data / "facility_database.json",
            gallery_path=data / "face_gallery.json", clock=lambda: self.now)
        self.auth.verifier.encode = self.encode

    def encode(self, crop, location):
        future = Future()
        future.set_result(self.who)
        return future

    def show(self, who, seconds=4.0, cx=0.5, alive=True, wave=False):
        self.who = who
        for index in range(int(seconds / 0.1)):
            self.now += 0.1
            wiggle = 0.004 * (index % 2) if alive or wave else 0.0
            faces = [] if who is None else [face(cx + wiggle, blink=alive and index % 10 == 5)]
            self.auth.update_landmarks(faces, W, H)
            self.auth.capture_portrait(FRAME)
            self.auth.update_identity()
        return self.auth

    def pin(self, digits):
        for digit in digits:
            self.auth.enter_pin_digit(digit)
        self.auth.verify_pin()


@pytest.fixture
def data(tmp_path):
    for name in ("primary_user.example.json", "facility_database.example.json",
                 "employee_profile_template.json"):
        shutil.copy(ROOT / "data" / name, tmp_path / name)
    return tmp_path


def enroll(rig, who):
    rig.show(who, 1.0)
    assert rig.auth.start_registration()
    return rig.auth.complete_registration(samples(who))


def test_unregistered_face_gets_no_access(data):
    auth = Rig(data).show(ALICE)
    assert auth.face_match_label == "NOT REGISTERED"
    assert not auth.access_granted and auth.id_card is None


def test_owner_is_recognised_after_restart(data):
    assert enroll(Rig(data), ALICE)
    auth = Rig(data).show(ALICE)
    assert auth.access_granted and auth.face_match_label == "PRIMARY USER"


def test_stranger_is_denied_even_when_alive(data):
    enroll(Rig(data), ALICE)
    auth = Rig(data).show(BOB)
    assert auth.liveness_passed
    assert auth.verifier.state == UNKNOWN and auth.access_status == "ACCESS DENIED"
    assert not auth.access_granted and not auth.provisioning_active and auth.id_card is None


def test_photo_is_not_enough_even_when_waved(data):
    enroll(Rig(data), ALICE)
    auth = Rig(data).show(ALICE, alive=False)
    assert auth.identity_verified and not auth.access_granted
    auth = Rig(data).show(ALICE, alive=False, wave=True)
    assert auth.identity_verified and not auth.access_granted


def test_swapping_places_revokes_access(data):
    enroll(Rig(data), ALICE)
    rig = Rig(data)
    assert rig.show(ALICE).access_granted
    assert not rig.show(BOB).access_granted


def test_new_face_starts_with_fresh_liveness(data):
    enroll(Rig(data), ALICE)
    rig = Rig(data)
    rig.show(ALICE)
    rig.show(None, 2.0)
    auth = rig.show(ALICE, 0.3, alive=False)
    assert not auth.liveness_passed and auth.verifier.state == CHECKING


def test_short_detection_gap_keeps_access(data):
    enroll(Rig(data), ALICE)
    rig = Rig(data)
    rig.show(ALICE)
    rig.show(None, 0.5)
    assert rig.show(ALICE, 0.1).access_granted


def test_stranger_cannot_reregister(data):
    enroll(Rig(data), ALICE)
    rig = Rig(data)
    rig.show(BOB)
    assert not rig.auth.start_registration()
    assert len(rig.auth.gallery.samples["primary_user"]) == 5


def test_registration_rejects_mixed_or_missing_samples(data):
    rig = Rig(data)
    rig.show(ALICE, 1.0)
    assert not rig.auth.complete_registration([])
    assert not rig.auth.complete_registration(samples(ALICE, 3) + samples(BOB, 2))
    assert not rig.auth.registration_enrolled and not (data / "face_gallery.json").exists()


def test_different_face_cancels_provisioning(data):
    rig = Rig(data)
    enroll(rig, ALICE)
    assert rig.auth.provisioning_active
    rig.show(BOB)
    assert not rig.auth.provisioning_active and rig.auth.id_card is None


def test_pin_and_face_are_both_required(data):
    rig = Rig(data, mode="PIN")
    enroll(rig, ALICE)
    rig.pin("2468")
    assert rig.show(ALICE).access_granted

    rig = Rig(data, mode="PIN")
    assert not rig.show(ALICE).access_granted and rig.auth.access_status == "ENTER PIN"
    rig.pin("1111")
    assert rig.auth.access_status == "PIN REJECTED" and not rig.auth.access_granted
    rig.pin("2468")
    assert rig.auth.access_granted

    rig = Rig(data, mode="PIN")
    rig.show(BOB)
    rig.pin("2468")
    assert not rig.show(BOB).access_granted


def test_stranger_cannot_set_the_first_pin(data):
    enroll(Rig(data, mode="PIN"), ALICE)
    rig = Rig(data, mode="PIN")
    rig.show(BOB)
    rig.pin("9999")
    assert rig.auth.profile["pin_sha256"] is None


def test_profiles_are_separate(data):
    enroll(Rig(data), ALICE)
    rig = Rig(data, "bob")
    enroll(rig, BOB)
    assert rig.auth.profile["id_card"]["card_id"] == "SIM-BOB-001"
    auth = Rig(data, "bob").show(ALICE)
    assert auth.face_match_label == "PRIMARY USER" and not auth.access_granted
    assert Rig(data, "bob").show(BOB).access_granted


def test_reset_face_allows_new_registration(data):
    enroll(Rig(data), ALICE)
    rig = Rig(data)
    rig.auth.reset_enrollment()
    assert enroll(rig, BOB)
    assert Rig(data).show(BOB).access_granted


def test_broken_gallery_locks_instead_of_opening(tmp_path):
    path = tmp_path / "face_gallery.json"
    path.write_text('{"primary_user": [[1, 2]]}', encoding="utf-8")
    assert not FaceGallery(path).samples
    assert (tmp_path / "face_gallery.broken.json").exists()


def test_missing_face_model_never_grants_access(data):
    enroll(Rig(data), ALICE)
    rig = Rig(data)
    no_result = Future()
    no_result.set_result(None)
    rig.auth.verifier.encode = lambda crop, location: no_result
    assert not rig.show(ALICE).access_granted


@pytest.mark.parametrize("who", [None, ALICE, BOB])
def test_overlays_draw_in_every_state(data, who):
    enroll(Rig(data), ALICE)
    auth = Rig(data).show(who)
    frame = FRAME.copy()
    draw_registration_ui(frame, 0.4, "TURN LEFT", "HOLD", auth.face_quality)
    draw_face_scan_overlay(frame, auth)
    draw_authentication_overlay(frame, auth, False)
    assert (frame != FRAME).any()
