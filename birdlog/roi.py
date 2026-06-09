from __future__ import annotations
from collections import deque
from typing import Literal

EventType = Literal["entry", "exit", "hover", None]


class ROIStateTracker:
    """
    Per-track state machine that fires entry/exit events when a bird's
    centroid crosses the nest entrance polygon boundary.

    State transitions are debounced: the bird must be consistently inside
    or outside the ROI for `debounce_frames` consecutive frames before an
    event is emitted. This prevents false triggers from hovering or jitter.
    """

    def __init__(self, polygon_coords: list[list[int]], debounce_frames: int = 5) -> None:
        if not polygon_coords:
            raise ValueError(
                "ROI polygon is empty. Run scripts/setup_roi.py first to define "
                "the nest entrance area."
            )
        try:
            from shapely.geometry import Polygon
        except ImportError as e:
            raise ImportError("shapely is required: pip install shapely") from e

        self._polygon = Polygon([(p[0], p[1]) for p in polygon_coords])
        self._debounce = debounce_frames

        # track_id -> deque of booleans (True = inside ROI)
        self._history: dict[int, deque[bool]] = {}
        # track_id -> last confirmed state (True = inside, False = outside, None = unknown)
        self._confirmed: dict[int, bool | None] = {}
        # track_id -> count of frames that oscillated at boundary (for hover detection)
        self._oscillation: dict[int, int] = {}

    def update(self, track_id: int, centroid: tuple[float, float]) -> EventType:
        """
        Feed the current centroid for a tracked bird.
        Returns "entry", "exit", "hover", or None.
        """
        from shapely.geometry import Point

        is_inside = self._polygon.contains(Point(centroid))

        if track_id not in self._history:
            self._history[track_id] = deque(maxlen=self._debounce)
            self._confirmed[track_id] = None
            self._oscillation[track_id] = 0

        history = self._history[track_id]
        history.append(is_inside)

        if len(history) < self._debounce:
            return None

        # All frames agree on the same state → confirmed transition candidate
        all_inside = all(history)
        all_outside = not any(history)

        if not all_inside and not all_outside:
            # Oscillating at the boundary
            self._oscillation[track_id] += 1
            fps_estimate = 30
            # ~2 seconds of oscillation without committing → hover
            if self._oscillation[track_id] >= fps_estimate * 2 // self._debounce:
                self._oscillation[track_id] = 0
                return "hover"
            return None

        self._oscillation[track_id] = 0
        new_state = all_inside
        prev_state = self._confirmed[track_id]

        if prev_state is None:
            # First confirmed state — initialise without emitting an event
            self._confirmed[track_id] = new_state
            return None

        if new_state == prev_state:
            return None

        # State changed
        self._confirmed[track_id] = new_state
        return "entry" if new_state else "exit"

    def remove_track(self, track_id: int) -> None:
        self._history.pop(track_id, None)
        self._confirmed.pop(track_id, None)
        self._oscillation.pop(track_id, None)
