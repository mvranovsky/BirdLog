# Phase 4 Agent Log

## Changes made

### `birdlog/pipeline.py`

1. **Added `import logging`** at the top of the file and created a module-level logger (`logging.getLogger(__name__)`). All reconnect messages go through the standard logging system so the caller can control verbosity via `logging.basicConfig`.

2. **`__init__` — read live config** (lines 56–58):
   - Read `config["live"]["reconnect_attempts"]` (default `5`) into `self._reconnect_attempts`.
   - Read `config["live"]["reconnect_delay_sec"]` (default `3`) into `self._reconnect_delay_sec`.
   - Uses `config.get("live", {})` so the constructor does not crash if the `live` key is absent from a minimal config dict.

3. **`_source_is_rtsp` static method** (lines 60–64):
   - Centralises the RTSP detection test. Returns `True` for both `rtsp://` and `rtsps://` prefixes (case-insensitive). Previously the code only checked `rtsp://` in two separate places; this single helper is now used everywhere.

4. **`_frame_generator` — reconnect logic** (lines 66–156):
   - Added a `consecutive_failures` counter, initialised to `0`.
   - The `cap.read()` call is wrapped in a bare `except Exception` to turn unexpected OpenCV errors into a `ret=False` so they are handled the same way as a normal read failure.
   - On `ret=False` for a **file source**: existing behaviour preserved — `break` ends the generator.
   - On `ret=False` for an **RTSP source**:
     - Increment `consecutive_failures` and log a `WARNING`.
     - If `consecutive_failures >= self._reconnect_attempts`: release the current `VideoCapture`, sleep `self._reconnect_delay_sec` seconds, open a fresh `cv2.VideoCapture(source)`, log whether it opened successfully, and reset `consecutive_failures` to `0`.
     - `continue` (skip yielding) so the outer loop immediately tries another `cap.read()`.
   - On `ret=True`: reset `consecutive_failures = 0`, yield the frame, advance `frame_id` as before.

5. **`run` — consistent RTSP check** (line 162):
   - Changed `source.lower().startswith("rtsp://")` to `self._source_is_rtsp(source)` so `rtsps://` is handled the same way in the run-loop as it is in the frame generator.

No other files were changed.

---

## Reconnect logic design notes

- **Why count, not timer?** A consecutive-failure count is straightforward to test without mocking time, matches the config parameter name (`reconnect_attempts`), and is consistent with how most live-stream clients handle transient packet loss vs genuine disconnects.
- **Counter reset after threshold regardless of reconnect success.** If the newly opened `VideoCapture` immediately returns bad frames, the counter will again accumulate to the threshold and trigger another reconnect attempt. This creates a natural retry loop without a separate outer loop.
- **`time.sleep` only at the reconnect boundary.** Individual failed reads do not sleep, so minor glitches (one or two bad frames) are recovered as fast as the camera can supply the next good frame.
- **`frame_id` continues across reconnects.** The run-loop uses `frame_id / fps` only for file-mode timestamps; RTSP mode already uses `datetime.now()`. Keeping `frame_id` monotonically increasing avoids any `frame_id=0` confusion in the event CSV.
- **`cap.release()` before `sleep`.** The old socket/handle is torn down before the delay so the camera's server-side connection slot is freed promptly.

---

## Edge cases handled

| Edge case | Behaviour |
|---|---|
| Single-frame glitch (fewer than `reconnect_attempts` bad reads) | Counter increments and resets on the next good frame — no reconnect triggered |
| Network outage outlasting one reconnect cycle | Counter reaches threshold again after the fresh `VideoCapture` is opened and still failing; another sleep+reconnect is issued |
| Reconnect opens but camera immediately sends bad frames | Handled by the same loop — another round of failures will trigger another reconnect |
| `cap.read()` raises an unexpected exception (e.g. OpenCV internal error) | Caught, logged, treated as `ret=False`; reconnect logic applies normally |
| Source is a file path | `is_rtsp=False`; reconnect block is never entered; generator stops at end-of-file as before |
| `rtsps://` (TLS-encrypted RTSP) | `_source_is_rtsp` now returns `True` for both schemes |
| `live` section absent from config | `config.get("live", {})` returns an empty dict; defaults (5 attempts, 3 s delay) are used |

---

## Blockers / open questions

- The RTSP URL for the nest camera is not yet known (see PLAN.md open questions). The reconnect logic cannot be tested against the real stream until the URL is available.
- There is currently no upper bound on total reconnect cycles — the generator will retry indefinitely. If a "give up after N minutes" behaviour is wanted in the future, a wall-clock deadline could be added to `_frame_generator`.
- ByteTrack state is held in `ROIStateTracker`. After a reconnect the tracker keeps its existing per-track state, but those tracks will never see new detections (new track IDs are issued by ByteTrack after the reconnect). Stale state is harmless in practice because the debounce counter will simply never reach its threshold for the orphaned IDs, but a future improvement could flush `ROIStateTracker` on reconnect.
