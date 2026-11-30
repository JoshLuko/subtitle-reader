"""Static logo, watermark, and channel-badge suppressor.

Text remaining in the same spot for >STATIC_S seconds gets locked out so it
never spams the transcript or dictionary. Locks release automatically if the
spot goes empty for LOCK_RELEASE_S, or immediately if high-confidence different
subtitle text occupies that spot.
"""

from __future__ import annotations

from dataclasses import dataclass

from .rules import edit_distance, fold_twins, line_key


STATIC_S = 8.0
STATIC_PX = 12.0
STATIC_SIMILAR = 0.22
LOCK_INSIDE = 0.65
LOCK_RELEASE_S = 5.0
TRACK_GRACE_S = 1.5


@dataclass
class OcrBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    score: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) * 0.5

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) * 0.5


@dataclass
class _Track:
    x0: float
    y0: float
    x1: float
    y1: float
    key: str
    first_seen: float
    last_seen: float


@dataclass
class _Lock:
    x0: float
    y0: float
    x1: float
    y1: float
    key: str
    last_occupied: float


class StaticFilter:
    """Tracks and suppresses persistent non-subtitle graphics in screen space."""

    def __init__(self):
        self._tracks: list[_Track] = []
        self._locks: list[_Lock] = []

    def reset(self) -> None:
        self._tracks.clear()
        self._locks.clear()

    @staticmethod
    def _overlap_ratio(box: OcrBox, lock: _Lock) -> float:
        iw = min(box.x1, lock.x1) - max(box.x0, lock.x0)
        ih = min(box.y1, lock.y1) - max(box.y0, lock.y0)
        if iw <= 0 or ih <= 0:
            return 0.0
        area = max(1.0, box.width * box.height)
        return (iw * ih) / area

    def filter(
        self, boxes: list[OcrBox], offset_x: int, offset_y: int, now: float
    ) -> tuple[list[OcrBox], list[tuple[int, int, int, int]]]:
        """Filter static items; coordinates are tracked in screen space.

        Returns `(kept_boxes_in_crop_coords, locked_rects_in_screen_coords)`.
        """
        kept: list[OcrBox] = []
        used: set[int] = set()

        for box in boxes:
            sx0, sy0 = box.x0 + offset_x, box.y0 + offset_y
            sx1, sy1 = box.x1 + offset_x, box.y1 + offset_y
            sbox = OcrBox(sx0, sy0, sx1, sy1, box.text, box.score)
            fk = fold_twins(line_key(box.text))

            lock = next(
                (lk for lk in self._locks if self._overlap_ratio(sbox, lk) >= LOCK_INSIDE),
                None,
            )
            if lock is not None:
                cap = max(2, len(lock.key) // 2)
                if box.score >= 0.90 and fk and edit_distance(fk, lock.key, cap) > cap:
                    self._locks.remove(lock)
                else:
                    lock.last_occupied = now
                    continue

            matched_idx = None
            for i, tr in enumerate(self._tracks):
                if i in used:
                    continue
                if (
                    abs(tr.x0 - sx0) > STATIC_PX
                    or abs(tr.y0 - sy0) > STATIC_PX
                    or abs(tr.x1 - sx1) > STATIC_PX
                    or abs(tr.y1 - sy1) > STATIC_PX
                ):
                    continue
                cap = max(2, int(STATIC_SIMILAR * max(len(tr.key), len(fk))))
                if fk and tr.key and (fk == tr.key or edit_distance(fk, tr.key, cap) <= cap):
                    matched_idx = i
                    break

            if matched_idx is None:
                self._tracks.append(_Track(sx0, sy0, sx1, sy1, fk, now, now))
                used.add(len(self._tracks) - 1)
                kept.append(box)
                continue

            used.add(matched_idx)
            tr = self._tracks[matched_idx]
            tr.x0, tr.y0, tr.x1, tr.y1 = sx0, sy0, sx1, sy1
            tr.key = fk
            tr.last_seen = now
            if (now - tr.first_seen) >= STATIC_S:
                p = STATIC_PX
                self._locks.append(_Lock(sx0 - p, sy0 - p, sx1 + p, sy1 + p, fk, now))
            else:
                kept.append(box)

        self._tracks = [
            tr
            for i, tr in enumerate(self._tracks)
            if i in used or (now - tr.last_seen) <= TRACK_GRACE_S
        ]
        self._locks = [
            lk for lk in self._locks if (now - lk.last_occupied) <= LOCK_RELEASE_S
        ]
        locked_screen = [
            (int(lk.x0), int(lk.y0), int(lk.x1 - lk.x0), int(lk.y1 - lk.y0))
            for lk in self._locks
        ]
        return kept, locked_screen
