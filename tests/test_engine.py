"""audio.cpp as built by tools/build_native.py: loaded, typed, and running the models.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Needs build/assets/ (run tools/build_native.py first). The tests marked
`weights` also need the models' weights, already in $SUBTITLD_MODELS_DIR (or
the folders $WHISTLE_<MODEL>_DIR name).
"""

from __future__ import annotations

import wave
from array import array
from pathlib import Path

import pytest

from whistle_addon import engine, spec

JFK = Path(__file__).resolve().parent / 'data' / 'jfk.wav'


def _jfk() -> array:
    with wave.open(str(JFK)) as w:
        pcm = array('h')
        pcm.frombytes(w.readframes(w.getnframes()))
    return array('f', (x / 32768 for x in pcm))


def needs(weights):
    return pytest.mark.skipif(not engine.weights_present(weights), reason=f'no {weights.name} in {engine.model_dir(weights)}')


def test_the_library_has_the_families():
    assert engine.runtime_version().startswith('audio.cpp 0.9.5 (C ABI 0.')
    assert {spec.ASR_FAMILY, spec.VAD_FAMILY} <= set(engine.families())


def test_a_missing_library_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, '_lib', None)
    monkeypatch.setenv(f'{spec.ENV_PREFIX}_AUDIOCPP_DIR', str(tmp_path))
    with pytest.raises(engine.EngineError, match='missing'):
        engine.load_library()


def test_a_model_that_is_not_there_fails_cleanly(tmp_path):
    with pytest.raises(engine.EngineError):
        engine.load(tmp_path / 'nothing.gguf', spec.ASR_FAMILY, 'asr', threads=1)


def test_threads():
    assert engine.default_threads() >= 1
    cpus = engine.performance_cpus()
    assert cpus == sorted(cpus)


def test_silero_vad_finds_the_speech():
    vad = engine.load(engine.vad_path(), spec.VAD_FAMILY, 'vad', 2)
    try:
        spans = engine.speech(vad, _jfk())
    finally:
        engine.close(vad)
    assert spans and spans[0][0] < 16000 and spans[-1][1] > 10 * 16000
    assert spans == sorted(spans)


@pytest.mark.weights
@needs(spec.WHISTLE)
def test_transcribes_english_and_detects_it():
    asr = engine.load(engine.model_path(spec.WHISTLE), spec.ASR_FAMILY, 'asr', 4)
    try:
        text, language = engine.transcribe(asr, _jfk())
        forced, forced_language = engine.transcribe(asr, _jfk(), 'en')
    finally:
        engine.close(asr)
    assert 'ask not what your country can do for you' in text.lower().replace(',', '').replace('.', '')
    assert language == 'en' and forced_language == 'en'
    assert 'country' in forced.lower()
