# Recognition sessions and events

The `nba.face` runtime implements full-frame `face.recognition` sessions. The
host owns camera ingestion, scheduling, and event delivery; the package returns
a snapshot and an optional event for each eligible session on a processed frame.

## Start a session

Submit a session through the host's `RuntimeControl.StartRuntime` API. This
example uses appearance events:

```json
{
  "session_id": "nba-face-camera-1",
  "status": true,
  "source": {
    "camera": {
      "camera_id": "camera-1",
      "stream_address": "rtsp://localhost:8554/example"
    }
  },
  "runtime": {"id": "nba.face", "capability": "face.recognition"},
  "inference": {
    "inference_primitive_usecase": "face recognition",
    "config": {"fps": 2, "similarity_threshold": 0.6, "person_event_timeout": 5}
  },
  "output": {"mode": "event"}
}
```

For periodic delivery, use `"output": {"mode": "periodic", "interval": 2}`,
as in [session.example.json](../session.example.json). The host adapts this
request into the runtime session dictionary: `session_id`, `capability`,
`config`, `output`, and optional `zones`. The runtime reads the threshold from
that dictionary's `config.similarity_threshold` and `config.person_event_timeout`;
the public request places them under `inference.config`. The host must pass these
settings through to the package.

| Runtime session setting | Default | Behavior |
| --- | --- | --- |
| `capability` | Required | Must be `face.recognition`. |
| `config.similarity_threshold` | Runtime threshold, initially `0.6` | Finite number in `[0, 1]`; booleans are rejected. |
| `config.person_event_timeout` | `5` | Finite, non-negative seconds since the last recognition before timeout; booleans are rejected. |
| `output.mode` | `periodic` | Either `periodic` or `event`. |
| `output.interval` | `0` | Finite, non-negative number of seconds; booleans are rejected. Used only in periodic mode. |
| `zones` | Omitted | Nonempty zones are rejected; recognition uses the full frame. |

Camera source settings and `fps` are handled by the host. This package does not
open streams or schedule inference itself.

## Recognition and snapshots

For each detected face with a valid embedding, the runtime searches active,
active Zvec embeddings for the nearest cosine match. Higher similarity
is better. Each session applies its own threshold to the shared search result.
A similarity equal to the threshold is accepted.

Faces with missing, nonfinite, or below-threshold similarity are omitted from snapshots and events. An empty gallery therefore produces no recognized faces. Database failures propagate as errors.

Every processed session returns a snapshot, even when no event is due:

```json
{
  "snapshot": {
    "faces_count": 1,
    "faces": [
      {
        "box": [100, 80, 220, 240],
        "confidence": 0.95,
        "face_area": 19200.0,
        "face_area_ratio": 0.0625,
        "estimated_distance_cm": 61.188234,
        "identity_id": 123,
        "employee_id": 42,
        "image_url": "/var/lib/cv-demo/nba-face/images/example.jpg",
        "similarity": 0.82,
        "pose": "front"
      }
    ]
  },
  "events": []
}
```

| Snapshot field | Meaning |
| --- | --- |
| `faces_count` | Number of face entries meeting the threshold. |
| `faces[].box` | Integer `[x1, y1, x2, y2]` coordinates in the source frame. |
| `confidence` | Detector confidence, independent of recognition similarity. |
| `face_area` | Detected box area in square pixels, computed before box coordinates are converted to integers. |
| `face_area_ratio` | Detected box area divided by source-frame area. |
| `estimated_distance_cm` | Area heuristic: `60 * sqrt(0.065 / face_area_ratio)`, or `null` for a nonpositive ratio. This is not a calibrated depth measurement. |
| `identity_id` | Matched registration document ID, or `null`. |
| `employee_id` | Matched employee ID, or `null`. Multiple registrations can share an employee. |
| `image_url` | Matched enrollment image reference, or `null`; package registrations store a filesystem path. |
| `similarity` | Nearest cosine similarity, at or above the threshold. |
| `pose` | Matched document's stored `type`, or `null`. Package registration writes `front`; inference does not estimate pose. |

An empty scene returns `{"faces_count": 0, "faces": []}` as its snapshot.

## Periodic mode

The first processed frame emits an event, including an empty scene. Later
events emit on processed frames when at least `output.interval` seconds have
elapsed since the previous emission. An interval of zero emits on every
processed frame.

Timing uses the process's monotonic clock, not camera timestamps. There is no
background timer: if no frame is processed, no event is emitted. Processing a
batch quickly does not replay periodic events according to frame capture times.

## Event mode

Each recognized `employee_id` starts an episode and emits a `start` event. Further recognitions update `last_recognition` without emitting. Once `person_event_timeout` seconds have elapsed since the last recognition, the next processed frame emits an `event_timeout` event. Recognition on that frame starts a new episode, so both events can appear in the same payload. Both events for an episode share an `episode_id`.

Timeouts use a monotonic clock and are evaluated only on processed frames; there is no background timer. Recognition timestamps are UTC ISO 8601 processing times. A zero timeout expires an episode on the next processed frame. Episodes are keyed by employee ID, so different registrations for the same employee share one episode. Multiple faces matched to the same employee count as one recognition per frame; the first matching face supplies the stored face data. Faces without an employee ID do not start episodes. `output.interval` does not throttle event mode.

## Event payload and runtime integration

For the host event envelope with a face recognition `event_payload`, see
[Face recognition event payload](face_recognition.md).

Periodic events contain the current snapshot as `data`. Event mode emits one event per processed frame when episodes start or time out. Its `data.faces` contains only the affected faces, each with `event_type` (`start` or `event_timeout`), `episode_id`, `first_recognition`, and `last_recognition`. `faces_count` counts these entries. A timeout entry uses the face data from its last recognition, even if that person is absent from the current snapshot. Host transport metadata and envelopes are outside this package's result contract.

`FaceRuntime.process_frame(frame, session_ids)` returns a mapping from each
eligible session ID to its `{snapshot, events}` result. The frame's `image`
must be an HWC BGR `uint8` CUDA array on the configured device. CPU frames are
rejected. `process_batch(frames, session_ids_by_frame)` returns one such mapping
per input frame in order. Inference and search are shared across sessions on a
frame; thresholds, timers, and episodes are maintained per session.

Pass frames chronologically within each session. Frames with no eligible
sessions skip inference and do not advance session state. Unknown session IDs
raise `KeyError`. Creating a session with an existing ID replaces its state;
closing it removes its state. Recreating it starts with no previous identities
and no prior emission time.

For enrollment and soft deletion, see [Face registration](registration.md).
