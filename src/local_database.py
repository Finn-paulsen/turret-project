"""File-backed facility database for the fictional game module.

The adapter deliberately keeps the storage contract small: the game can use the
bundled JSON file today, while a host game can replace this class with its own
repository later without changing the authentication HUD or state machine.
"""

from copy import deepcopy
import json
from pathlib import Path
import time


def ensure_from_example(path):
    """Create a local data file from its tracked `*.example.json` template."""
    path = Path(path)
    example = path.with_name(f"{path.stem}.example{path.suffix}")
    if not path.exists() and example.exists():
        path.write_text(example.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"[SYSTEM] Created {path} from {example.name}")


class FacilityDatabase:
    """Read/write a local facility record store used by the simulation."""

    def __init__(self, path="data/facility_database.json"):
        self.path = Path(path)
        ensure_from_example(self.path)

    def _load(self):
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _save(self, records):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    def status(self, user_id="primary_user"):
        records = self._load()
        current = next((r for r in records if r.get("user_id") == user_id
                        or r.get("employee_id") == user_id), None)
        return {
            "path": str(self.path).replace("\\", "/"),
            "online": self.path.exists(),
            "record_count": len(records),
            "linked": current is not None,
            "record_id": (current or {}).get("record_id", "--"),
        }

    @staticmethod
    def compare_permissions(current_profile, source_profile):
        """Return a stable, display-friendly permission comparison."""
        current = (current_profile or {}).get("permissions", {})
        source = (source_profile or {}).get("permissions", {})
        names = sorted(set(current) | set(source))
        comparison = []
        for name in names:
            current_value = bool(current.get(name, False))
            source_value = bool(source.get(name, False))
            if current_value == source_value:
                state = "MATCH"
            elif source_value and not current_value:
                state = "GRANT"
            else:
                state = "RETAIN"
            comparison.append({
                "name": name,
                "current": current_value,
                "source": source_value,
                "state": state,
            })
        return comparison

    def import_card(self, card, access_profile=None, source_profile=None,
                    user_id="primary_user"):
        """Import an owned digital card into the local facility record store."""
        if not card:
            return None
        access_profile = access_profile or {}
        source_profile = source_profile or {}
        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        card_keys = {user_id, card.get("user_id"), card.get("employee_id"), card.get("card_id")}
        display_name = card.get("display_name")
        legacy_origins = {"CLONED_FROM_TEMPLATE", "LOCAL ID CARD IMPORT"}
        records = [
            record for record in self._load()
            if not (
                {record.get("user_id"), record.get("employee_id"), record.get("record_id")} & card_keys
                or (
                    display_name
                    and record.get("full_name") == display_name
                    and record.get("profile_origin") in legacy_origins
                )
            )
        ]
        permissions = deepcopy(access_profile.get("permissions", {}))
        zones = list(access_profile.get("access_zones", card.get("access_zones", [])))
        record = {
            "record_id": card.get("record_id", f"FAC-{user_id.upper()}"),
            "user_id": user_id,
            "employee_id": card.get("employee_id", card.get("card_id", user_id)),
            "full_name": card.get("display_name", source_profile.get("full_name", user_id)),
            "role": card.get("role", "ACCESS PROFILE"),
            "department": card.get("department", "FACILITY ACCESS"),
            "clearance_level": access_profile.get(
                "clearance_level", card.get("clearance", "LEVEL 1")
            ),
            "access_zones": zones,
            "permissions": permissions,
            "id_card_status": "ACTIVE",
            "profile_origin": "LOCAL ID CARD IMPORT",
            "facility_assignment": card.get("facility_assignment", "FACILITY NODE"),
            "biometric_template": {
                "face_vector": "LOCAL_REGISTERED_VECTOR",
                "liveness_requirements": "ENHANCED",
                "last_verification": now,
            },
            "audit_log": [
                {"event": "ID_CARD_IMPORTED", "timestamp": now},
                {"event": "PERMISSION_PROFILE_LINKED", "timestamp": now},
            ],
        }
        records.append(record)
        self._save(records)
        return record

    def get_record(self, user_id="primary_user"):
        for record in self._load():
            if record.get("user_id") == user_id:
                return record
        return None
