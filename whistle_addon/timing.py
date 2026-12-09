"""Where to cut a recording into windows for Whistle, and where its words fall.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations


def _quietest(samples, start: int, end: int, rate: int) -> int:
    """The middle of the quietest tenth of a second in samples[start:end]."""
    frame = rate // 10
    best, best_at = None, (start + end) // 2
    view = memoryview(samples)
    for at in range(start, max(start + 1, end - frame), frame):
        chunk = view[at:at + frame]
        energy = sum(x * x for x in chunk[::4])
        if best is None or energy < best:
            best, best_at = energy, at + frame // 2
    return best_at


def windows(samples, spans: list[tuple[int, int]], rate: int, max_sec: float,
            min_sec: float) -> list[tuple[int, int]]:
    """The whole recording, cut into windows of at most `max_sec`.

    VAD's pauses (`spans` are its stretches of speech) only
    decide where a window ends, as late as one falls between `min_sec` and
    `max_sec`; where it found none, the quietest moment there.
    """
    total = len(samples)
    gaps = [(a_end, b_start) for (_a, a_end), (b_start, _b) in zip(spans, spans[1:])]
    if spans:
        gaps = [(0, spans[0][0])] + gaps + [(spans[-1][1], total)]
    else:
        gaps = []
    out: list[tuple[int, int]] = []
    start = 0
    longest, shortest = int(max_sec * rate), int(min_sec * rate)
    while start < total:
        if total - start <= longest:
            out.append((start, total))
            break
        low, high = start + shortest, start + longest
        inside = [(max(a, low), min(b, high)) for a, b in gaps if b > low and a < high]
        if inside:
            # The latest pause: cut in its middle, or as near as the range allows.
            a, b = max((g for g in gaps if g[1] > low and g[0] < high), key=lambda g: g[1])
            cut = min(max((a + b) // 2, low), high)
        else:
            cut = _quietest(samples, low + (high - low) // 2, high, rate)
        out.append((start, cut))
        start = cut
    return out


def silent(samples, start: int, end: int, floor: float = 1e-3) -> bool:
    """True when samples[start:end] is all but digital silence (under -60 dBFS)."""
    view = memoryview(samples)[start:end:8]
    return not any(abs(x) > floor for x in view)


def place(words: list[str], spans: list[tuple[int, int]], begin: int, end: int, rate: int) -> list[tuple[float, float]]:
    """(start, end) in seconds, from the start of the recording, for each of
    `words`, the text of the window samples[begin:end].

    audio.cpp's Whistle gives a window's text without times, so they are
    estimated: the words are laid over the window's stretches of speech
    (Silero VAD's `spans`, clipped to the window; the whole window when VAD
    heard none in it), each taking a share of that time in proportion to its
    length in characters, one more for the space after it.
    """
    inside = [(max(a, begin), min(b, end)) for a, b in spans if b > begin and a < end]
    if not inside:
        inside = [(begin, end)]
    speech = sum(b - a for a, b in inside)
    weights = [len(word) + 1 for word in words]
    total = sum(weights) or 1
    out: list[tuple[float, float]] = []
    at = 0.0  # speech samples used so far

    def clock(used: float) -> float:
        """The recording's time at `used` samples into the speech."""
        for a, b in inside:
            if used <= b - a:
                return (a + used) / rate
            used -= b - a
        return inside[-1][1] / rate

    for weight in weights:
        share = speech * weight / total
        # The word ends before the space that follows it.
        out.append((clock(at), clock(at + share * (weight - 1) / weight)))
        at += share
    return out



def speech_in(spans: list[tuple[int, int]], begin: int, end: int) -> int:
    """How many samples of samples[begin:end] Silero VAD heard as speech."""
    return sum(max(0, min(end, b) - max(begin, a)) for a, b in spans)
