# Face recognition event payload

For the `face.recognition` capability, use the event envelope below. Only
`event_payload` differs from the supplied template; all other example values
are preserved.

```json
{
  "event_payload": {
    "faces_count": 1,
    "faces": [
      {
        "event_type": "start",
        "episode_id": "a107c6cf-c134-4f8e-9284-b53c4a360b45",
        "first_recognition": "2026-11-13T08:27:19.503Z",
        "last_recognition": "2026-11-13T08:27:19.503Z",
        "box": [100, 80, 220, 240],
        "confidence": 0.95,
        "face_area": 19200.0,
        "face_area_ratio": 0.0625,
        "estimated_distance_cm": 61.188234,
        "identity_id": 123,
        "employee_id": 42,
        "similarity": 0.82,
        "pose": "front"
      }
    ]
  },
  "event_id": "7c110961-131d-4ea1-9107-21987aa78530",
  "frame_timestamp": "2026-11-13T08:27:19.503Z",
  "frame_timestamp_ns": "1794558439503367555",
  "timestamp": "2026-11-13T08:27:19.503Z",
  "frame_sequence": 1,
  "session_id": "11",
  "type": "inference_event",
  "camera_id": "CAM-002"
}
```

The host supplies the envelope metadata and uses the runtime event's `data`
data as `event_payload`. Periodic event data is a snapshot; event-mode data contains affected episode entries.

| Payload field | Meaning |
| --- | --- |
| `faces_count` | Number of entries in `faces`. |
| `faces` | Current recognized faces in periodic mode; affected episode entries in event mode. |
| `faces[].event_type` | `start` or `event_timeout` in event mode. |
| `faces[].episode_id` | Unique ID shared by an episode’s start and timeout entries. |
| `faces[].first_recognition`, `faces[].last_recognition` | UTC processing timestamps for the first and latest recognition in the episode. |
| `faces[].box` | Integer source-frame coordinates `[x1, y1, x2, y2]`. |
| `faces[].confidence` | Face detector confidence, independent of recognition similarity. |
| `faces[].face_area` | Box area in square pixels, computed before coordinates are converted to integers. |
| `faces[].face_area_ratio` | Box area divided by source-frame area. |
| `faces[].estimated_distance_cm` | Area-based estimate: `60 * sqrt(0.065 / face_area_ratio)`, or `null` for a nonpositive ratio. This is not a calibrated depth measurement. |
| `faces[].identity_id` | Matched registration row ID, or `null`. |
| `faces[].employee_id` | Matched employee ID, or `null`. |
| `faces[].image_url` | Matched enrollment image reference, or `null`. Package registrations store a filesystem path. |
| `faces[].similarity` | Nearest cosine similarity, at or above the session threshold. |
| `faces[].pose` | Matched registration's stored `type`, or `null`. Package registration stores `front`; inference does not estimate pose. |

Faces with missing, nonfinite, or below-threshold similarity are omitted. An empty scene can emit in periodic mode. Event mode tracks episodes by employee ID and emits starts and timeouts; timeout entries use the last recognized face data. Multiple registrations for an employee share an episode, and faces without an employee ID do not start one. Face recognition uses the full frame and does not include people counts or zones.

See [Recognition sessions and events](session_event.md) for session configuration
and emission behavior.
