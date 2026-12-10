"""Pure-logic directional bottle counting module (Stage 4).

This module has ZERO OpenCV (`cv2`) imports and operates strictly on typed
`Track` records, timestamps, and `ProcessedGeometry`.

Algorithm Summary
-----------------
1. Project each track's belt contact point onto the oriented normal of the
   finite counting-line segment: `d = (p - line_start) · line_normal`, and
   compute segment parameter `t in [0, 1]` along `line_start -> line_end`.
2. Require `min_upstream_observed` observed frames strictly upstream
   (`d < -dead_zone_px`) followed by `min_downstream_observed` observed frames
   strictly downstream (`d > +dead_zone_px`), with segment intersection
   `t_cross in [0, 1]` inside `belt_polygon`. Predicted-only frames never
   confirm a crossing.
3. Reject tracks first observed downstream (`born_downstream`) permanently so
   they cannot count even after backing up upstream; record reverse crossings
   externally with `CountStatus.REVERSE` (`direction_sign=-1`).
4. Preserve identity across short gaps (`<= max_gap_frames` and `<= max_gap_seconds`)
   and apply conservative 1-to-1 ID-switch reconciliation using predicted
   position, timing, and bounding-box size consistency.
5. Flag sudden merged/split area anomalies near the counting line as
   `CountStatus.UNCERTAIN` instead of estimating bottle counts from box area.
6. Maintain bounded in-memory state (`max_track_history` active tracks and
   `max(64, max_track_history * 4)` counted identity keys). Active counted tracks
   are retained preferentially ahead of inactive expired keys; as an unavoidable
   bounded-memory trade-off, an expired ID returning only after more than that
   capacity of subsequent counted bottles could be treated as new if a tracker
   reuses old IDs within the same session.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import math
from typing import Sequence

from config import CounterConfig
from models import (
    BoundingBox,
    CountEvent,
    CountStatus,
    Point2D,
    ProcessedGeometry,
    Track,
    TrackStatus,
)


def _point_in_polygon(point: Point2D, polygon: Sequence[Point2D]) -> bool:
    """Ray-casting point-in-polygon check (pure Python, no OpenCV)."""
    x, y = point
    n = len(polygon)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        # Include boundary edge points cleanly.
        if ((yi > y) != (yj > y)) and (
            x <= (xj - xi) * (y - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def _bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 1e-9 else 0.0


@dataclass
class _TrackState:
    identity_key: tuple[str, int]
    track_id: int
    session_id: str
    first_seen_ts: float
    last_seen_ts: float
    last_observed_ts: float
    last_observed_frame: int
    last_point: Point2D
    last_bbox: BoundingBox
    recent_areas: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    velocity: Point2D = (0.0, 0.0)
    upstream_observed_count: int = 0
    downstream_observed_count: int = 0
    confirmed_upstream: bool = False
    born_downstream: bool = False
    counted: bool = False
    reverse_logged: bool = False
    merged_flagged: bool = False
    uncertainty_logged: bool = False
    reconciled_away: bool = False
    last_neg_point: Point2D | None = None
    first_pos_point: Point2D | None = None
    first_pos_d: float | None = None

    @property
    def median_area(self) -> float:
        if not self.recent_areas:
            return self.last_bbox.area
        vals = sorted(self.recent_areas)
        mid = len(vals) // 2
        if len(vals) % 2 == 1:
            return vals[mid]
        return 0.5 * (vals[mid - 1] + vals[mid])


class LineCounter:
    """Stateful directional bottle counter operating purely on typed `Track` inputs."""

    def __init__(self, config: CounterConfig, geometry: ProcessedGeometry) -> None:
        self.config = config
        self.geometry = geometry
        self._line_vec = (
            geometry.line_end[0] - geometry.line_start[0],
            geometry.line_end[1] - geometry.line_start[1],
        )
        self._line_len_sq = self._line_vec[0] ** 2 + self._line_vec[1] ** 2
        if self._line_len_sq <= 1e-9:
            raise ValueError("Counting line must have non-zero length.")

        self._active_tracks: OrderedDict[tuple[str, int], _TrackState] = OrderedDict()
        self._expired_candidates: deque[_TrackState] = deque(maxlen=128)
        self._counted_identities: OrderedDict[tuple[str, int], float] = OrderedDict()

        self._confirmed_count: int = 0
        self._uncertain_count: int = 0
        self._reverse_count: int = 0
        self._event_seq: int = 0
        self._step_index: int = 0
        self._last_timestamp: float | None = None

        max_events = max(64, config.max_track_history * 4)
        self._confirmed_events: deque[CountEvent] = deque(maxlen=max_events)
        self._uncertain_events: deque[CountEvent] = deque(maxlen=max_events)
        self._reverse_events: deque[CountEvent] = deque(maxlen=max_events)

    @property
    def confirmed_count(self) -> int:
        return self._confirmed_count

    @property
    def uncertain_count(self) -> int:
        return self._uncertain_count

    @property
    def reverse_count(self) -> int:
        return self._reverse_count

    @property
    def confirmed_events(self) -> list[CountEvent]:
        return list(self._confirmed_events)

    @property
    def uncertain_events(self) -> list[CountEvent]:
        return list(self._uncertain_events)

    @property
    def reverse_events(self) -> list[CountEvent]:
        return list(self._reverse_events)

    @property
    def counted_track_keys(self) -> set[tuple[str, int]]:
        return set(self._counted_identities.keys())

    @property
    def active_track_count(self) -> int:
        return len(self._active_tracks)

    def update_geometry(self, geometry: ProcessedGeometry) -> None:
        """Update geometry (e.g., on resolution change) and clear pending track states."""
        self.geometry = geometry
        self._line_vec = (
            geometry.line_end[0] - geometry.line_start[0],
            geometry.line_end[1] - geometry.line_start[1],
        )
        self._line_len_sq = self._line_vec[0] ** 2 + self._line_vec[1] ** 2
        self._active_tracks.clear()
        self._expired_candidates.clear()

    def reset(self, preserve_totals: bool = False) -> None:
        """Reset tracking state; set `preserve_totals=True` across stream reconnects."""
        self._active_tracks.clear()
        self._expired_candidates.clear()
        self._last_timestamp = None
        if not preserve_totals:
            self._counted_identities.clear()
            self._confirmed_count = 0
            self._uncertain_count = 0
            self._reverse_count = 0
            self._event_seq = 0
            self._step_index = 0
            self._confirmed_events.clear()
            self._uncertain_events.clear()
            self._reverse_events.clear()

    def _signed_distance(self, pt: Point2D) -> float:
        ax, ay = self.geometry.line_start
        nx, ny = self.geometry.line_normal
        return (pt[0] - ax) * nx + (pt[1] - ay) * ny

    def _segment_param(self, pt: Point2D) -> float:
        ax, ay = self.geometry.line_start
        ux, uy = self._line_vec
        return ((pt[0] - ax) * ux + (pt[1] - ay) * uy) / self._line_len_sq

    def _crossing_intersection(
        self, p_up: Point2D, p_down: Point2D
    ) -> tuple[Point2D, float] | None:
        d1 = self._signed_distance(p_up)
        d2 = self._signed_distance(p_down)
        denom = d2 - d1
        if abs(denom) <= 1e-9:
            mid = ((p_up[0] + p_down[0]) * 0.5, (p_up[1] + p_down[1]) * 0.5)
            return mid, self._segment_param(mid)
        alpha = max(0.0, min(1.0, -d1 / denom))
        cx = p_up[0] + alpha * (p_down[0] - p_up[0])
        cy = p_up[1] + alpha * (p_down[1] - p_up[1])
        cross_pt = (cx, cy)
        return cross_pt, self._segment_param(cross_pt)

    def _next_event_id(self) -> str:
        self._event_seq += 1
        return f"evt-{self._event_seq:05d}"

    def _record_counted_identity(self, key: tuple[str, int], timestamp: float) -> None:
        self._counted_identities[key] = timestamp
        self._counted_identities.move_to_end(key)
        cap = max(64, self.config.max_track_history * 4)
        if len(self._counted_identities) <= cap:
            return

        # Evict oldest inactive keys first so currently active tracks remain protected.
        active_keys = set(self._active_tracks.keys())
        inactive_keys = [k for k in self._counted_identities if k not in active_keys]
        for old_key in inactive_keys:
            if len(self._counted_identities) <= cap:
                break
            self._counted_identities.pop(old_key, None)

        while len(self._counted_identities) > cap:
            self._counted_identities.popitem(last=False)

    def _emit_confirmed(
        self, state: _TrackState, timestamp: float, cross_pt: Point2D
    ) -> CountEvent:
        state.counted = True
        self._confirmed_count += 1
        self._record_counted_identity(state.identity_key, timestamp)
        evt = CountEvent(
            event_id=self._next_event_id(),
            track_id=state.track_id,
            timestamp=timestamp,
            status=CountStatus.CONFIRMED,
            reason="confirmed_forward_crossing",
            session_id=state.session_id,
            crossing_point=cross_pt,
            direction_sign=1,
        )
        self._confirmed_events.append(evt)
        return evt

    def _emit_uncertain(
        self,
        track_id: int,
        session_id: str,
        timestamp: float,
        reason: str,
        point: Point2D | None = None,
    ) -> CountEvent:
        self._uncertain_count += 1
        evt = CountEvent(
            event_id=self._next_event_id(),
            track_id=track_id,
            timestamp=timestamp,
            status=CountStatus.UNCERTAIN,
            reason=reason,
            session_id=session_id,
            crossing_point=point,
            direction_sign=0,
        )
        self._uncertain_events.append(evt)
        return evt

    def _emit_reverse(
        self, state: _TrackState, timestamp: float, cross_pt: Point2D | None
    ) -> CountEvent:
        state.reverse_logged = True
        self._reverse_count += 1
        evt = CountEvent(
            event_id=self._next_event_id(),
            track_id=state.track_id,
            timestamp=timestamp,
            status=CountStatus.REVERSE,
            reason="reverse_crossing_ignored",
            session_id=state.session_id,
            crossing_point=cross_pt,
            direction_sign=-1,
        )
        self._reverse_events.append(evt)
        return evt

    def _near_line(self, d: float) -> bool:
        band = max(self.geometry.dead_zone_px * 3.0, 40.0)
        return abs(d) <= band

    def _detect_merge_collapse(
        self,
        new_tracks: list[Track],
        missing_active: list[_TrackState],
        timestamp: float,
    ) -> set[tuple[str, int]]:
        """Detect when >=2 recently upstream/line tracks collapse into 1 merged box."""
        if len(missing_active) < 2 or not new_tracks:
            return set()
        flagged: set[tuple[str, int]] = set()
        for trk in new_tracks:
            if trk.status != TrackStatus.OBSERVED:
                continue
            pt = trk.effective_contact_point()
            if not self._near_line(self._signed_distance(pt)):
                continue
            overlapping_prev = 0
            for prev in missing_active:
                dt = timestamp - prev.last_observed_ts
                if dt <= 0.0 or dt > self.config.max_gap_seconds:
                    continue
                if _bbox_iou(trk.bbox, prev.last_bbox) > 0.05:
                    overlapping_prev += 1
                    continue
                px, py = prev.last_point
                if math.hypot(pt[0] - px, pt[1] - py) <= max(
                    self.config.id_reconciliation_max_dist_px,
                    0.75 * trk.bbox.width,
                ):
                    overlapping_prev += 1
            if overlapping_prev >= 2:
                flagged.add((trk.session_id, trk.track_id))
        return flagged

    def _reconcile_id_switches(
        self,
        unseen_observed: list[Track],
        missing_pool: list[_TrackState],
        timestamp: float,
        merge_flagged_keys: set[tuple[str, int]],
    ) -> dict[tuple[str, int], _TrackState]:
        """Conservative 1-to-1 matching of newly appearing tracks to recently lost tracks."""
        if not unseen_observed or not missing_pool:
            return {}

        pairs: list[tuple[float, int, int]] = []
        max_dist = self.config.id_reconciliation_max_dist_px
        max_gap = self.config.id_reconciliation_max_gap_sec

        for t_idx, trk in enumerate(unseen_observed):
            t_key = (trk.session_id, trk.track_id)
            if t_key in merge_flagged_keys or trk.is_merged_candidate:
                continue
            t_pt = trk.effective_contact_point()
            t_area = trk.bbox.area
            t_h = max(1.0, trk.bbox.height)
            t_w = max(1.0, trk.bbox.width)

            for p_idx, prev in enumerate(missing_pool):
                if prev.reconciled_away or prev.session_id != trk.session_id:
                    continue
                dt = timestamp - prev.last_observed_ts
                if dt <= 0.0 or dt > max_gap:
                    continue

                # Box scale consistency prevents merging/splitting distinct-size bottles.
                p_area = max(1.0, prev.median_area)
                area_ratio = max(t_area, p_area) / min(t_area, p_area)
                if area_ratio > 1.5:
                    continue
                p_h = max(1.0, prev.last_bbox.height)
                p_w = max(1.0, prev.last_bbox.width)
                if max(t_h, p_h) / min(t_h, p_h) > 1.4:
                    continue
                if max(t_w, p_w) / min(t_w, p_w) > 1.5:
                    continue

                pred_x = prev.last_point[0] + prev.velocity[0] * dt
                pred_y = prev.last_point[1] + prev.velocity[1] * dt
                dist_pred = math.hypot(t_pt[0] - pred_x, t_pt[1] - pred_y)
                dist_raw = math.hypot(t_pt[0] - prev.last_point[0], t_pt[1] - prev.last_point[1])
                effective_dist = min(dist_pred, dist_raw)
                if effective_dist > max_dist:
                    continue

                # For very short gaps, require either close center/contact or box overlap.
                if (timestamp - prev.last_observed_ts) <= 0.1 and _bbox_iou(trk.bbox, prev.last_bbox) < 0.05:
                    if effective_dist > max_dist * 0.75:
                        continue

                pairs.append((effective_dist, t_idx, p_idx))

        pairs.sort(key=lambda item: item[0])
        used_tracks: set[int] = set()
        used_prevs: set[int] = set()
        matched: dict[tuple[str, int], _TrackState] = {}

        for _, t_idx, p_idx in pairs:
            if t_idx in used_tracks or p_idx in used_prevs:
                continue
            used_tracks.add(t_idx)
            used_prevs.add(p_idx)
            trk = unseen_observed[t_idx]
            prev = missing_pool[p_idx]
            prev.reconciled_away = True
            matched[(trk.session_id, trk.track_id)] = prev

        return matched

    def _evict_stale(self, timestamp: float, current_keys: set[tuple[str, int]]) -> None:
        to_remove: list[tuple[str, int]] = []
        for key, state in self._active_tracks.items():
            if key in current_keys:
                continue
            if (timestamp - state.last_observed_ts) > self.config.track_ttl_seconds:
                to_remove.append(key)
        for key in to_remove:
            state = self._active_tracks.pop(key)
            if not state.reconciled_away:
                self._expired_candidates.append(state)

        while len(self._active_tracks) > self.config.max_track_history:
            _, evicted = self._active_tracks.popitem(last=False)
            if not evicted.reconciled_away:
                self._expired_candidates.append(evicted)

    def update(
        self,
        tracks: list[Track],
        timestamp: float,
        frame_index: int | None = None,
        discontinuity: bool = False,
    ) -> list[CountEvent]:
        """Process one frame's `Track` list and return newly emitted `CountEvent`s."""
        if not math.isfinite(timestamp):
            raise ValueError(f"Non-finite timestamp passed to LineCounter: {timestamp}")
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError(
                f"Non-monotonic timestamp in LineCounter: {timestamp} < {self._last_timestamp}"
            )

        self._step_index = frame_index if frame_index is not None else (self._step_index + 1)

        if discontinuity:
            # Preserve confirmed/uncertain totals across stream drops/reconnects,
            # while discarding stale pre-outage track states.
            self.reset(preserve_totals=True)

        self._last_timestamp = timestamp
        # Expire tracks that timed out during idle intervals before processing new frame.
        self._evict_stale(timestamp, current_keys=set())
        emitted: list[CountEvent] = []
        current_keys = {(t.session_id, t.track_id) for t in tracks}

        # Identify tracks not observed on this frame (candidates for merge collapse or ID switch).
        missing_active = [
            st
            for k, st in self._active_tracks.items()
            if k not in current_keys and not st.reconciled_away
        ]
        unseen_observed = [
            t
            for t in tracks
            if t.status == TrackStatus.OBSERVED and (t.session_id, t.track_id) not in self._active_tracks
        ]

        merge_flagged_keys = self._detect_merge_collapse(unseen_observed, missing_active, timestamp)
        missing_pool = missing_active + [
            st
            for st in self._expired_candidates
            if not st.reconciled_away and (timestamp - st.last_observed_ts) <= self.config.id_reconciliation_max_gap_sec
        ]
        reconciled = self._reconcile_id_switches(
            unseen_observed, missing_pool, timestamp, merge_flagged_keys
        )

        # Remove reconciled active tracks from old keys so they transfer cleanly to new IDs.
        for old_state in reconciled.values():
            self._active_tracks.pop(old_state.identity_key, None)

        dz = self.geometry.dead_zone_px

        for trk in tracks:
            key = (trk.session_id, trk.track_id)
            pt = trk.effective_contact_point()
            d = self._signed_distance(pt)

            if key not in self._active_tracks:
                if trk.status != TrackStatus.OBSERVED:
                    # Predicted/lost unseen tracks cannot start a valid identity.
                    continue

                prior = reconciled.get(key)
                if prior is not None:
                    state = _TrackState(
                        identity_key=key,
                        track_id=trk.track_id,
                        session_id=trk.session_id,
                        first_seen_ts=prior.first_seen_ts,
                        last_seen_ts=timestamp,
                        last_observed_ts=timestamp,
                        last_observed_frame=self._step_index,
                        last_point=pt,
                        last_bbox=trk.bbox,
                        recent_areas=deque(prior.recent_areas, maxlen=10),
                        velocity=prior.velocity,
                        upstream_observed_count=prior.upstream_observed_count,
                        downstream_observed_count=prior.downstream_observed_count,
                        confirmed_upstream=prior.confirmed_upstream,
                        born_downstream=prior.born_downstream,
                        counted=prior.counted or (key in self._counted_identities),
                        reverse_logged=prior.reverse_logged,
                        merged_flagged=prior.merged_flagged,
                        uncertainty_logged=prior.uncertainty_logged,
                        last_neg_point=prior.last_neg_point,
                        first_pos_point=prior.first_pos_point,
                        first_pos_d=prior.first_pos_d,
                    )
                    if state.counted:
                        self._record_counted_identity(key, timestamp)
                else:
                    already_counted = key in self._counted_identities
                    born_down = d > dz
                    state = _TrackState(
                        identity_key=key,
                        track_id=trk.track_id,
                        session_id=trk.session_id,
                        first_seen_ts=timestamp,
                        last_seen_ts=timestamp,
                        last_observed_ts=timestamp,
                        last_observed_frame=self._step_index,
                        last_point=pt,
                        last_bbox=trk.bbox,
                        born_downstream=born_down,
                        counted=already_counted,
                        merged_flagged=trk.is_merged_candidate or (key in merge_flagged_keys),
                    )
                self._active_tracks[key] = state
            else:
                state = self._active_tracks[key]
                self._active_tracks.move_to_end(key)

            # Predicted-only or lost positions cannot advance confirmation or count.
            if trk.status != TrackStatus.OBSERVED:
                state.last_seen_ts = timestamp
                continue

            frame_gap = self._step_index - state.last_observed_frame
            time_gap = timestamp - state.last_observed_ts
            is_first_obs = (
                state.upstream_observed_count == 0
                and state.downstream_observed_count == 0
                and state.last_observed_ts == timestamp
                and not state.born_downstream
                and not state.confirmed_upstream
            )

            # Check gap validity for returning observed tracks.
            if not is_first_obs and (
                frame_gap > self.config.max_gap_frames + 1
                or time_gap > self.config.max_gap_seconds
            ):
                # Long gap: cannot preserve pre-gap crossing continuity safely.
                if not state.counted:
                    state.confirmed_upstream = False
                    state.upstream_observed_count = 0
                    state.downstream_observed_count = 0
                    state.last_neg_point = None
                    state.first_pos_point = None
                    state.first_pos_d = None
                    if d > dz:
                        state.born_downstream = True

            # Detect sudden area spike (merged detection candidate) near the counting line.
            if len(state.recent_areas) >= 2 and self._near_line(d):
                med_area = state.median_area
                if med_area > 1e-6 and (trk.bbox.area / med_area) >= self.config.merged_area_ratio_threshold:
                    state.merged_flagged = True
            if trk.is_merged_candidate or (key in merge_flagged_keys):
                state.merged_flagged = True

            # Update smoothed velocity using actual elapsed observed time.
            if time_gap > 1e-6:
                vx = (pt[0] - state.last_point[0]) / time_gap
                vy = (pt[1] - state.last_point[1]) / time_gap
                state.velocity = (
                    0.5 * vx + 0.5 * state.velocity[0],
                    0.5 * vy + 0.5 * state.velocity[1],
                )

            state.last_seen_ts = timestamp
            state.last_observed_ts = timestamp
            state.last_observed_frame = self._step_index
            state.last_point = pt
            state.last_bbox = trk.bbox
            if not state.merged_flagged:
                state.recent_areas.append(trk.bbox.area)

            # Update signed-distance side tracking.
            if d < -dz:
                if state.born_downstream and not state.reverse_logged:
                    cross_info = (
                        self._crossing_intersection(state.first_pos_point, pt)
                        if state.first_pos_point is not None
                        else (pt, self._segment_param(pt))
                    )
                    cross_pt = cross_info[0] if cross_info else pt
                    emitted.append(self._emit_reverse(state, timestamp, cross_pt))
                elif state.counted and not state.reverse_logged:
                    emitted.append(self._emit_reverse(state, timestamp, pt))

                # Tracks first observed downstream remain ineligible for forward confirmation
                # even if they later reverse upstream and move forward again.
                if not state.counted and not state.born_downstream:
                    state.upstream_observed_count += 1
                    state.downstream_observed_count = 0
                    state.first_pos_point = None
                    state.first_pos_d = None
                    state.last_neg_point = pt
                    if state.upstream_observed_count >= self.config.min_upstream_observed:
                        state.confirmed_upstream = True

            elif -dz <= d <= dz:
                # Inside dead zone: preserve already-confirmed upstream state,
                # but reset partial counts so side confirmation requires consecutive samples.
                if not state.confirmed_upstream:
                    state.upstream_observed_count = 0
                if not state.counted:
                    state.downstream_observed_count = 0
                    state.first_pos_point = None
                    state.first_pos_d = None
                if d <= 0.0 and state.confirmed_upstream:
                    state.last_neg_point = pt
                elif d > 0.0 and state.born_downstream and state.first_pos_point is None:
                    state.first_pos_point = pt

            else:  # d > dz (downstream)
                if state.born_downstream and state.first_pos_point is None:
                    state.first_pos_point = pt

                if state.confirmed_upstream and not state.counted:
                    if state.first_pos_point is None:
                        state.first_pos_point = pt
                        state.first_pos_d = d
                    state.downstream_observed_count += 1

                    if state.downstream_observed_count >= self.config.min_downstream_observed:
                        p_up = state.last_neg_point or state.last_point
                        p_down = state.first_pos_point or pt
                        inter = self._crossing_intersection(p_up, p_down)
                        if inter is not None:
                            cross_pt, t_seg = inter
                            in_seg = 0.0 <= t_seg <= 1.0
                            in_roi = _point_in_polygon(cross_pt, self.geometry.belt_polygon)
                            if in_seg and in_roi:
                                if state.merged_flagged:
                                    if not state.uncertainty_logged:
                                        state.uncertainty_logged = True
                                        emitted.append(
                                            self._emit_uncertain(
                                                state.track_id,
                                                state.session_id,
                                                timestamp,
                                                "ambiguous_merged_detection_near_line",
                                                cross_pt,
                                            )
                                        )
                                else:
                                    emitted.append(
                                        self._emit_confirmed(state, timestamp, cross_pt)
                                    )
                            else:
                                # Crossed outside finite line segment or belt polygon.
                                state.confirmed_upstream = False

                elif state.merged_flagged and not state.counted and not state.uncertainty_logged:
                    # Merged blob appeared from upstream collapse and reached downstream.
                    state.uncertainty_logged = True
                    emitted.append(
                        self._emit_uncertain(
                            state.track_id,
                            state.session_id,
                            timestamp,
                            "unresolved_merged_crossing",
                            pt,
                        )
                    )

        self._evict_stale(timestamp, current_keys)
        return emitted
