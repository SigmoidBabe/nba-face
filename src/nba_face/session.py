"""Session thresholds, snapshots and periodic/appearance event delivery."""
import math
import time
from datetime import datetime, timezone
from uuid import uuid4


def similarity_threshold(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("similarity_threshold must be a number in [0, 1]")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("similarity_threshold must be a number in [0, 1]")
    return float(value)


def drawing_boxes(faces):
    return [{"box": face["box"], **({"label": str(face["identity_id"])}
                                   if face["identity_id"] is not None else {})}
            for face in faces]


class FaceSession:
    def __init__(self, session, threshold):
        if session["capability"] != "face.recognition":
            raise ValueError("Only face.recognition is supported")
        if session.get("zones"):
            raise ValueError("Face recognition supports full-frame sessions; omit zones")
        self.threshold = similarity_threshold(session.get("config", {}).get("similarity_threshold", threshold))
        timeout = session.get("config", {}).get("person_event_timeout", 5)
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout) or timeout < 0):
            raise ValueError("config.person_event_timeout must be finite and non-negative")
        self.person_event_timeout = float(timeout)
        output = session.get("output", {})
        self.nonevent_metadata = output.get("nonevent_metadata", False)
        if not isinstance(self.nonevent_metadata, bool):
            raise ValueError("output.nonevent_metadata must be a boolean")
        self.mode = output.get("mode", "periodic")
        if self.mode not in ("event", "periodic"):
            raise ValueError("output.mode must be event or periodic")
        interval = output.get("interval", 0)
        if (isinstance(interval, bool) or not isinstance(interval, (int, float))
                or not math.isfinite(interval) or interval < 0):
            raise ValueError("output.interval must be finite and non-negative")
        self.interval = float(interval)
        self.last_emit = float("-inf")
        self.episodes = {}

    def process(self, candidates):
        faces = []
        for candidate in candidates:
            face = dict(candidate)
            similarity = face["similarity"]
            if similarity is None or not math.isfinite(similarity) or similarity < self.threshold:
                continue
            faces.append(face)
        result = {"events": [], "frame_boxes": drawing_boxes(
            faces if self.mode == "periodic" else [face for face in faces if face["employee_id"] is not None])}
        if self.nonevent_metadata:
            result["snapshot"] = {"faces_count": len(faces), "faces": faces}
        now = time.monotonic()
        if self.mode == "periodic":
            emit = now - self.last_emit >= self.interval
            if emit:
                self.last_emit = now
                result["events"] = [{"data": {"faces_count": len(faces), "faces": faces},
                                     "boxes": drawing_boxes(faces)}]
            return result

        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        event_faces = []
        for employee_id, episode in list(self.episodes.items()):
            if now - episode["last_seen"] >= self.person_event_timeout:
                face = {**episode["face"], "event_type": "event_timeout",
                        "episode_id": episode["episode_id"],
                        "first_recognition": episode["first_recognition"],
                        "last_recognition": episode["last_recognition"]}
                event_faces.append(face)
                del self.episodes[employee_id]
        for employee_id in dict.fromkeys(f["employee_id"] for f in faces if f["employee_id"] is not None):
            face = next(f for f in faces if f["employee_id"] == employee_id)
            episode = self.episodes.get(employee_id)
            if episode is None:
                episode = {"episode_id": str(uuid4()), "first_recognition": timestamp}
                self.episodes[employee_id] = episode
                episode.update(last_seen=now, last_recognition=timestamp, face=face)
                event_face = {**face, "event_type": "start", "episode_id": episode["episode_id"],
                              "first_recognition": timestamp, "last_recognition": timestamp}
                event_faces.append(event_face)
            else:
                episode.update(last_seen=now, last_recognition=timestamp, face=face)
        events = ([{"data": {"faces_count": len(event_faces), "faces": event_faces},
                    "boxes": drawing_boxes([face for face in event_faces if face["event_type"] == "start"])}]
                  if event_faces else [])
        result["events"] = events
        return result
