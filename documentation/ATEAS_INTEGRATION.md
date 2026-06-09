# ATEAS Integration Report for BirdLog

## Executive Summary

ATEAS Security is a **Windows-based Video Management System (VMS)** developed by Czech company ATEAS CZ s.r.o. with 15+ years of development. It manages IP cameras via ONVIF/RTSP, provides AI analytics, and exposes several integration mechanisms. The most actionable path for BirdLog is a **two-stage integration**: pull the camera's RTSP stream directly for CV processing, then push detected bird events back into ATEAS via its **TCP Event API on port 8505** — causing ATEAS to log, record, and alert on those events natively within the software the brother already uses.

---

## 1. What ATEAS Is

ATEAS Security is a closed-source, proprietary Windows desktop application. It:
- Manages IP cameras from any ONVIF-compatible manufacturer
- Records continuously or on-trigger, with configurable schedules
- Runs AI neural network models: face/person/vehicle detection and recognition, license plate reading — **no bird/animal detection natively**
- Displays live/recorded footage to operators on one or more monitors
- Supports multi-server deployments and mobile clients (Android/iOS)

**Editions relevant to this context:**

| Edition | Cameras | SDK/API access |
|---|---|---|
| HOME | ≤9 | Basic (likely limited) |
| PROFESSIONAL LIGHT | 32/48 | Full |
| PROFESSIONAL | 64 | Full + External AI Metadata |
| UNLIMITED | Unlimited | Full + all features |

External AI Metadata integration and JSON data integration require **PROFESSIONAL or UNLIMITED**.

---

## 2. Integration Mechanisms

### 2.1 RTSP Video Access (Read camera stream)

ATEAS manages ONVIF cameras. The underlying cameras speak standard RTSP, accessible **completely independently of ATEAS**. The typical URL format is:
```
rtsp://<username>:<password>@<camera-ip>:554/<stream-path>
```
The stream path varies by camera manufacturer (e.g. for Axis: `/axis-media/media.amp`; for Hikvision: `/Streaming/Channels/101`). Since ATEAS has an **RTSP Server** service (required for 2N intercom integration per the 2N interoperability manual), it likely also exposes a re-streaming endpoint, probable format:
```
rtsp://<ateas-server-ip>:<port>/<camera-channel-id>
```
This is the video input BirdLog should consume. The brother just needs to share the RTSP URL — either the raw camera URL or the ATEAS re-stream URL.

**BirdLog already handles this**: `cv2.VideoCapture(rtsp_url)` in the existing `_frame_generator` covers both file and live stream with no code changes.

### 2.2 TCP Event API — Push Events INTO ATEAS (Primary integration target)

**This is the key mechanism.** ATEAS exposes a plain-text TCP server that accepts events from external systems:

| Server | Port |
|---|---|
| Camera server | **8505** |
| Administrative server | **8504** |
| Serial (legacy) | COM1 / COM2 |

**Message format:**
```
[ATEAS EVENT START {channel} {event_type}]
[ATEAS EVENT STOP {channel} {event_type}]
```

Where:
- `{channel}` = integer camera/channel number (e.g. `1`, `2`)
- `{event_type}` = free-form string identifier; can include trailing payload data (e.g. `CARWEIGHT 1500kg`)
- Encoding: ASCII (default), UTF-8, Windows-1250, UNICODE also accepted
- Up to **50 simultaneous TCP connections** accepted
- Multiple commands can be sent within a single TCP connection

**Confirmed working examples from documentation:**
```
[ATEAS EVENT START 2 TAMPER]
[ATEAS EVENT STOP 2 TAMPER]
[ATEAS EVENT START 2 AUDIO]
[ATEAS EVENT START 1 CARWEIGHT 1500kg]
```

**What happens when ATEAS receives these events?** ATEAS has configurable "Event Scenarios" / action rules. When an event matches a rule, ATEAS can:
- Start/stop recording on one or more cameras
- Increase recording frame rate
- Switch operator monitors to a predefined camera view
- Pan/tilt a PTZ camera to a preset
- Trigger alarm outputs (relays)
- Send email/push notifications to mobile clients
- Play an audio alert

**For BirdLog, the event messages would be:**
```
[ATEAS EVENT START 1 BIRD_ENTRY]
[ATEAS EVENT STOP 1 BIRD_ENTRY]
[ATEAS EVENT START 1 BIRD_EXIT]
```

### 2.3 External AI Metadata Integration (Professional+)

ATEAS 5.1.2+ has a feature to receive and display **AI metadata overlays** from external systems — bounding boxes, object labels, confidence scores — rendered on top of live and recorded video in the ATEAS client. This is how third-party AI systems (not just ATEAS's own neural networks) can feed object detection results into ATEAS's display.

The exact JSON format is **not publicly documented** and would require either:
- Requesting ATEAS's technical partner documentation (gated behind the partner portal at `ateas.net/en/partner-section/`)
- Reverse-engineering from a packet capture of ATEAS communicating with its own neural network module

**What it enables for BirdLog**: Rather than just triggering recording events, BirdLog could push bounding boxes and labels ("bird", "entry", "exit", confidence score) that appear as visual overlays on the ATEAS live feed, exactly like ATEAS's own detections look.

### 2.4 .NET SDK

A Windows .NET SDK available at `docs.ateas.net/net-sdk/`. Provides:
- **`Connect` class**: `Connect()`, `Close()`, `GetServerData()`, `SetSyncObject()`, server lifecycle events (`AdminConnected`, `ServerConnected/Disconnected`)
- **`Viewer` class**: `OpenLiveMedia()`, `OpenRecordedMedia()`, PTZ controls, `Snapshot()`
- **Events**: `MediaClock` (fires per frame in live mode), `ReplayClock` (replay), `SnapshotData`

Use case for BirdLog: a Windows C# helper that connects to ATEAS, receives `MediaClock` events for precise wall-clock timestamp alignment, and correlates them with BirdLog's detections. Alternatively, trigger playback/snapshots from detection events. This is **secondary** to the TCP API approach and only relevant if a Windows integration is needed.

### 2.5 JavaScript SDK

A browser-oriented SDK at `docs.ateas.net/js-sdk/`. Provides:
- **`Connect`** class: same connection lifecycle as .NET
- **`Viewer`** class: `OpenLiveMedia()`, `OpenRecordedMedia()`, **`AddMetaCallback()`**
- `AddMetaCallback()` registers a JavaScript callback that fires when the ATEAS server pushes metadata events

Use case for BirdLog: building a web dashboard (Phase 4 Streamlit equivalent) that embeds an ATEAS video player and receives real-time metadata events to overlay on the video, or to react to in-browser. This is **read-only** from ATEAS — it receives events from ATEAS, it does not push them in.

### 2.6 Other Protocols

- **SNMP**: ATEAS can expose server health metrics (disk usage, camera status) via SNMP. Not useful for bird logging.
- **Syslog**: ATEAS can emit operational events via Syslog. Useful for receiving ATEAS-generated events in a log aggregator — **not** for sending bird events to ATEAS.
- **Active Directory**: User authentication only.
- **SIA protocols**: Physical security alarm integration (DSC, Honeywell panels). Not relevant here.

---

## 3. Recommended Integration Architecture

```
[Falcon Nest IP Camera]
         │
         │  rtsp://<ip>/stream   (direct RTSP, bypasses ATEAS)
         │
 ┌───────▼──────────────────────────────────┐
 │           BirdLog Pipeline (Python)       │
 │   cv2.VideoCapture(rtsp_url)              │
 │   → YOLOv8s detection                    │
 │   → ByteTrack tracking                   │
 │   → ROI entry/exit state machine         │
 │   → event confirmed (debounce 5 frames)  │
 └──────┬──────────────────────┬────────────┘
        │                      │
   ┌────▼────────┐      ┌──────▼──────────────────────────────┐
   │  CSV log    │      │  ATEASNotifier (new module)          │
   │  + MP4 clip │      │  socket.connect(ateas_host, 8505)    │
   │  (existing) │      │  send "[ATEAS EVENT START 1          │
   └─────────────┘      │          BIRD_ENTRY]\r\n"           │
                        └──────────────────────────────────────┘
                                         │
                        ┌────────────────▼────────────────────┐
                        │         ATEAS Camera Server          │
                        │  Event Rule (configured by user):    │
                        │  • Trigger: BIRD_ENTRY on ch.1       │
                        │  • Actions:                          │
                        │    – Start recording (ch.1)          │
                        │    – Switch monitor view to ch.1     │
                        │    – Push notification to mobile     │
                        │    – Save pre/post clip in ATEAS DB  │
                        └─────────────────────────────────────┘
```

---

## 4. Implementation Plan for `ATEASNotifier`

New module: `birdlog/ateas_notifier.py`

```python
import socket
import logging
from typing import Optional

_log = logging.getLogger(__name__)

class ATEASNotifier:
    """Pushes bird events into ATEAS Security via TCP Event API (port 8505)."""

    def __init__(self, host: str, port: int = 8505, channel: int = 1, enabled: bool = True):
        self.host = host
        self.port = port
        self.channel = channel
        self.enabled = enabled

    def _send(self, message: str) -> None:
        if not self.enabled:
            return
        try:
            with socket.create_connection((self.host, self.port), timeout=3) as sock:
                sock.sendall((message + "\r\n").encode("ascii"))
            _log.info("ATEAS: sent %r", message)
        except OSError as exc:
            _log.warning("ATEAS notify failed: %s", exc)

    def notify_entry(self, sex: Optional[str] = None) -> None:
        suffix = f"_{sex.upper()}" if sex else ""
        self._send(f"[ATEAS EVENT START {self.channel} BIRD_ENTRY{suffix}]")

    def notify_exit(self, sex: Optional[str] = None) -> None:
        suffix = f"_{sex.upper()}" if sex else ""
        self._send(f"[ATEAS EVENT START {self.channel} BIRD_EXIT{suffix}]")

    def notify_stop(self, event_type: str) -> None:
        self._send(f"[ATEAS EVENT STOP {self.channel} {event_type}]")
```

Wire it into `pipeline.py` after `EventLogger.log()` fires, calling `notify_entry()` or `notify_exit()`.

**New config section in `config/default.yaml`:**
```yaml
ateas:
  enabled: false          # set to true to activate
  host: "192.168.1.100"   # ATEAS server LAN IP
  port: 8505
  channel: 1              # camera channel number in ATEAS
```

**ATEAS-side configuration** (brother does this in the ATEAS UI):
1. Go to Administration → Event Scenarios
2. Create a new rule: Trigger = Event type `BIRD_ENTRY` on channel 1
3. Actions: Start recording, send push notification to mobile app, switch monitor view to nest cam

---

## 5. Getting the RTSP URL

Three ways to get the camera URL, in order of preference:

1. **Directly from the camera's web interface** — open `http://<camera-ip>/` and find the RTSP URL in the video/streaming settings. Works regardless of ATEAS.
2. **ATEAS RTSP re-stream** — ATEAS runs an RTSP Server service. The URL likely follows a pattern like `rtsp://<ateas-server-ip>:554/<channel>`. The brother can check Administration → Services → Streaming in ATEAS for the exact URL.
3. **ONVIF Discovery** — run `python-onvif-zeep` against the camera IP to enumerate RTSP profile URIs automatically.

---

## 6. Phase 3 Extension: AI Metadata Overlay in ATEAS

For Phase 2+ (sex identification running), BirdLog could push full detection boxes to ATEAS as AI metadata (Professional+ required), so the brother sees:
- Bounding boxes around birds in real time in the ATEAS client
- Labels like "Kestrel male — ENTRY (conf 0.92)" overlaid on live video
- Same overlay persists on replay of recorded footage

The **External AI Metadata** format is not publicly documented and requires partner-level access from ATEAS CZ. A likely JSON structure (inferred from ATEAS's own neural network module behavior):
```json
{
  "channel": 1,
  "frame_ts": 1718123456.789,
  "objects": [
    {
      "id": 42,
      "class": "bird",
      "label": "entry",
      "confidence": 0.92,
      "bbox": {"x": 120, "y": 80, "w": 60, "h": 45}
    }
  ]
}
```
The exact spec requires requesting technical documentation from ATEAS CZ directly via `info@ateas.net` or the partner portal at `ateas.net/en/partner-section/`.

---

## 7. What ATEAS Cannot Do (Limitations)

| Limitation | Impact |
|---|---|
| No native bird/animal detection | BirdLog must handle all CV — ATEAS won't auto-detect birds |
| No REST/HTTP API or webhooks | Cannot call ATEAS via HTTP; TCP text protocol only |
| No Python SDK | Only .NET and JS SDKs; TCP socket is the Python path |
| Partner portal gating | AI metadata format spec and SDK binaries require ATEAS partner account |
| Windows-only server | ATEAS runs on Windows; BirdLog (Python) runs anywhere but must reach ATEAS on the LAN |
| Event type naming | Custom event types like `BIRD_ENTRY` must be pre-configured in ATEAS as recognizable triggers |

---

## 8. Action Items

| # | Action | Who | Effort |
|---|---|---|---|
| 1 | Get RTSP URL for the falcon nest camera | Brother (from camera web UI or ATEAS) | 5 min |
| 2 | Test `cv2.VideoCapture(rtsp_url)` on the live stream | Dev | 10 min |
| 3 | Implement `birdlog/ateas_notifier.py` | Dev | 1 hour |
| 4 | Add `ateas:` section to `config/default.yaml` | Dev | 10 min |
| 5 | Wire notifier into `pipeline.py` after event confirmation | Dev | 30 min |
| 6 | In ATEAS UI: create event rules for `BIRD_ENTRY` / `BIRD_EXIT` on correct channel | Brother | 15 min |
| 7 | End-to-end test: run pipeline on live RTSP, verify ATEAS logs the event | Dev + brother | 30 min |
| 8 | *(Optional, Phase 3)* Request AI metadata format from ATEAS via `info@ateas.net` | Brother | — |

---

## Sources

- [ATEAS Documentation Hub](https://docs.ateas.net/)
- [ATEAS .NET SDK](https://docs.ateas.net/net-sdk/index.php)
- [ATEAS JS SDK](https://docs.ateas.net/js-sdk/index.php)
- [ATEAS Edition Comparison](https://www.ateas.net/en/editions/editions-comparison/)
- [ATEAS Neural Network Models](https://www.ateas.net/en/neural-network-models/)
- [2N ATEAS Interoperability Manual](https://wiki.2n.com/hip/inte/latest/en/8-vms/ateas-security) — confirms RTSP Server service and event capture
- ATEAS Security Documentation v4.3.5 (via search excerpts) — source of TCP port 8505/8504, event message format `[ATEAS EVENT START/STOP]`, and protocol details
