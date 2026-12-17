"""Lightweight IoU tracker: stable track_ids across frames for smoothing/analytics."""
from __future__ import annotations

from typing import List, Tuple


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class Tracker:
    """Greedy IoU matching. Tracks absent for `max_missed` frames are dropped."""

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 15):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._tracks: dict[int, dict] = {}  # id -> {bbox, missed}
        self._next = 1

    def update(self, boxes: List[Tuple[int, int, int, int]]) -> List[int]:
        assigned: dict[int, int] = {}   # box index -> track id
        used_tracks: set[int] = set()
        # Greedy best-IoU first.
        pairs = sorted(
            ((_iou(box, t["bbox"]), i, tid)
             for i, box in enumerate(boxes) for tid, t in self._tracks.items()),
            reverse=True)
        for iou, i, tid in pairs:
            if iou < self.iou_threshold or i in assigned or tid in used_tracks:
                continue
            assigned[i] = tid
            used_tracks.add(tid)
        result: List[int] = []
        for i, box in enumerate(boxes):
            tid = assigned.get(i)
            if tid is None:
                tid = self._next
                self._next += 1
                self._tracks[tid] = {"bbox": box, "missed": 0}
            else:
                self._tracks[tid].update(bbox=box, missed=0)
            result.append(tid)
        for tid in list(self._tracks):
            if tid not in used_tracks and tid not in assigned.values():
                self._tracks[tid]["missed"] += 1
                if self._tracks[tid]["missed"] > self.max_missed:
                    del self._tracks[tid]
        return result

    def reset(self) -> None:
        self._tracks.clear()
        self._next = 1
