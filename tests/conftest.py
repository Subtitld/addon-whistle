"""Shared fixtures: test media made by ffmpeg, and a stand-in for the models.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whistle_addon import __main__ as addon  # noqa: E402
from whistle_addon import engine, spec  # noqa: E402

FFMPEG = shutil.which('ffmpeg')
JFK = Path(__file__).resolve().parent / 'data' / 'jfk.wav'


def make_media(path: Path, seconds: float, video: bool = True) -> Path:
    """A video (or a sound file) of a tone over noise, made by ffmpeg."""
    inputs = ['-f', 'lavfi', '-i', f'sine=frequency=330:duration={seconds}',
              '-f', 'lavfi', '-i', f'anoisesrc=color=pink:amplitude=0.05:duration={seconds}']
    graph = ['-filter_complex', '[0:a][1:a]amix=inputs=2:normalize=0,aformat=channel_layouts=stereo[a]',
             '-map', '[a]']
    if video:
        inputs += ['-f', 'lavfi', '-i', f'color=c=black:s=64x64:r=10:d={seconds}']
        graph += ['-map', '2:v', '-c:v', 'mpeg4']
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', *inputs, *graph, '-ar', '48000', str(path)],
                   check=True)
    return path


class FakeModels:
    """Stands in for audio.cpp: VAD hears speech in the first and last third
    of the sound, and Whistle writes `text` for each window it is given, in
    `language`."""

    def __init__(self):
        self.loads: list[str] = []
        self.closed: list[str] = []
        self.text = 'Hello there. How are you?'
        self.windows: list[int] = []
        self.languages: list = []
        self.language = 'en'
        self.on_window = None

    def load(self, path, family, task, threads=0, session_options=None, what=''):
        self.loads.append(what or family)
        return engine.Loaded(lib=None, family=family, registry=what or family, model=None, session=None,
                             threads=threads or 4)

    def close(self, loaded):
        if loaded is not None:
            self.closed.append(loaded.registry)

    def speech(self, loaded, samples):
        third = len(samples) // 3
        return [(0, third), (2 * third, len(samples))]

    def transcribe(self, loaded, samples, language=None):
        self.windows.append(len(samples))
        self.languages.append(language)
        if self.on_window is not None:
            self.on_window(len(self.windows))
        return self.text, language or self.language


@pytest.fixture
def fake(monkeypatch, tmp_path):
    models = FakeModels()
    for name in ('load', 'close', 'speech', 'transcribe'):
        monkeypatch.setattr(engine, name, getattr(models, name))
    monkeypatch.setattr(engine, 'weights_present', lambda weights: True)
    monkeypatch.setattr(addon, '_vad', None)
    monkeypatch.setattr(addon, '_recognizer', None)
    monkeypatch.setattr(addon, '_loaded_threads', -1)
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path / 'models'))
    monkeypatch.setenv('SUBTITLD_TEMP_DIR', str(tmp_path))
    for key in ('THREADS', 'SLICE_BY_PHRASES'):
        monkeypatch.delenv(f'{spec.ENV_PREFIX}_{key}', raising=False)
    return models


@pytest.fixture
def run(fake, monkeypatch):
    """run(task, params) -> frames: one request through its handler."""
    frames: list[dict] = []
    monkeypatch.setattr(addon, '_emit', frames.append)

    def _run(task: str, params: dict, state=None):
        state = state or addon._Request('req-1')
        frames.clear()
        assert task == 'asr.transcribe'
        addon._handle_transcribe(state, params)
        return list(frames)
    return _run


needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason='ffmpeg is not on PATH')


def pytest_configure(config):
    # Also declared in pyproject.toml, which tools/test_archive.sh does not mount.
    config.addinivalue_line('markers', "weights: needs the models' weights and audio.cpp")
