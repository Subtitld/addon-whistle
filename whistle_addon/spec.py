"""What this add-on runs: Cactus Compute's Whistle, through audio.cpp.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass

ENV_PREFIX = 'WHISTLE'               # options arrive as WHISTLE_<KEY>

# audio.cpp: its targets in CMakeLists (AUDIOCPP_MODELS). Silero VAD is always
# compiled in.
CMAKE_MODEL = 'whistle_asr'
ASR_FAMILY = 'whistle_asr'
VAD_FAMILY = 'silero_vad'

RATE = 16000

# Silero VAD's weights travel in the archive (tools/build_native.py copies them
# from the audio.cpp tree): (folder under assets/, file).
BUNDLED_WEIGHTS = ('framework/models/silero_vad', 'silero_vad_16k.safetensors')
BUNDLED_SHA256 = 'c59271c284ae9c8335d795d60e0bfdb71aaaceec578d9bd9ffc1b8153c319ea1'


@dataclass(frozen=True)
class Weights:
    """A model's files: downloaded on first use into the host's model cache,
    from `repo` at a pinned revision, each checked by sha256."""
    key: str
    name: str                        # for messages
    repo: str
    revision: str
    dirname: str                     # its folder in the model cache
    files: tuple                     # (path in the repository, bytes, sha256)
    load: str                        # what audio.cpp loads, in that folder: a file, or '' for the folder
    licence: str                     # in THIRD_PARTY_LICENSES/models/
    session_options: tuple = ()      # (key, value) for its audio.cpp session

    @property
    def bytes(self) -> int:
        return sum(size for _name, size, _sha in self.files)


GGUF_REPO = 'audio-cpp/audio.cpp-gguf'
GGUF_REVISION = '260c7cdefe0c7508190235869deae079782dd5e4'

# audio.cpp's conversion of Cactus Compute's Whistle (Cactus-Compute/whistle at
# b358dda): the published FP32 checkpoint, the tokenizer, mel filterbank and
# Hadamard permutations of its whistle.cact, in one GGUF. Larger than the
# 16.9 MB .cact that Cactus' own engine reads, whose quantised weights audio.cpp
# doesn't run.
WHISTLE = Weights(
    key='whistle', name='Whistle', repo=GGUF_REPO, revision=GGUF_REVISION,
    dirname='Whistle-GGUF',
    files=(('Whistle-GGUF/whistle-f32.gguf', 220833184,
            '7e63a44b77d5e4a347f3b15a6d098037cc91f4225fe48b4ed820e072e04d3ff3'),),
    load='whistle-f32.gguf', licence='Whistle-Apache-2.0.txt')

LANGUAGES = ('en', 'de', 'fr', 'es', 'it', 'nl', 'pl')

# The recording goes through the model in windows of WINDOW_MIN_SEC to
# WINDOW_MAX_SEC, cut where Silero VAD hears a pause (timing.windows): progress,
# a cancel between two, and memory that stays the same for a two-hour film.
# audio.cpp's Whistle takes up to 30 s at a time, and gives the text of each
# window without word times, so windows stay short: a row's times are
# measured from its window's stretches of speech (timing.place).
WINDOW_MAX_SEC = 12.0
WINDOW_MIN_SEC = 3.0
# A window goes to Whistle only when Silero VAD heard at least this much speech
# in it: on Tears of Steel, precision 71% instead of 45% (it wrote "Thank you."
# into the music), recall 67% instead of 74%.
MIN_SPEECH_SEC = 0.3
MIN_SILENCE_MS = 300
SPEECH_PAD_MS = 100

# Memory, for the messages.
RAM_GB = 1.5
