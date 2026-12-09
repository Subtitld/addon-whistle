"""Windows cut at pauses, and words grouped into cues.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from array import array

from whistle_addon import timing
from whistle_addon.phrases import words_to_segments


def test_one_cue_per_sentence_or_shorter_ones():
    words = [{'word': w, 'start': i * 0.6, 'end': i * 0.6 + 0.5}
             for i, w in enumerate('And so, my fellow Americans: ask not what your country can do for you. '
                                   'Ask what you can do.'.split())]
    rows = words_to_segments(words, 0.0)
    assert [r['text'] for r in rows] == ['And so, my fellow Americans: ask not what your country can do for you.',
                                         'Ask what you can do.']
    assert rows[1]['start'] == rows[1]['words'][0]['start']
    short = words_to_segments(words, 0.0, by_sentence=False)
    assert len(short) > 2 and all(r['end'] - r['start'] <= 7.0 for r in short)


def test_a_long_pause_closes_a_cue():
    words = [{'word': 'Hello', 'start': 0.0, 'end': 0.4}, {'word': 'there', 'start': 3.0, 'end': 3.4}]
    assert len(words_to_segments(words, 0.0, pause_sec=1.5)) == 2


def test_windows_cover_everything_and_end_in_pauses():
    rate = 100
    samples = array('f', [0.5]) * (65 * rate)
    spans = [(0, 900), (1400, 2500), (2700, 6500)]
    cuts = timing.windows(samples, spans, rate, 20.0, 10.0)
    assert cuts[0] == (0, 1150)                     # the pause at 9–14 s, from 10 s on
    assert cuts[0][1] == cuts[1][0] and cuts[-1][1] == len(samples)
    assert all(b - a <= 20 * rate for a, b in cuts)


def test_without_pauses_a_window_ends_where_it_is_quietest():
    rate = 100
    samples = array('f', [0.5]) * (30 * rate)
    samples[17 * rate] = 0.0
    for i in range(17 * rate - 10, 17 * rate + 10):
        samples[i] = 0.0
    cuts = timing.windows(samples, [], rate, 20.0, 10.0)
    assert abs(cuts[0][1] - 17 * rate) <= 10


def test_silence():
    samples = array('f', [0.0]) * 1000
    assert timing.silent(samples, 0, 1000)
    for i in range(500, 520):
        samples[i] = 0.5
    assert not timing.silent(samples, 0, 1000)


def test_words_are_laid_over_the_speech():
    rate = 100
    placed = timing.place(['Hello', 'world.', 'Again'], [(100, 200), (400, 500)], 0, 600, rate)
    assert placed[0][0] == 1.0 and placed[-1][1] <= 5.0
    assert all(a[1] <= b[0] for a, b in zip(placed, placed[1:]))
    assert all(1.0 <= start < end <= 5.0 for start, end in placed)


def test_without_speech_the_whole_window_is_used():
    placed = timing.place(['one', 'two'], [], 100, 300, 100)
    assert placed[0][0] == 1.0 and 2.5 < placed[-1][1] <= 3.0


def test_only_the_speech_inside_the_window_counts():
    placed = timing.place(['a'], [(0, 150), (250, 400)], 100, 300, 100)
    assert placed[0][0] == 1.0 and placed[0][1] <= 3.0


def test_speech_in_a_window():
    assert timing.speech_in([(0, 100), (300, 400)], 50, 350) == 100
    assert timing.speech_in([], 0, 100) == 0
