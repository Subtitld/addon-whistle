"""Speech-to-text add-on for Subtitld — JSON-line protocol entry point.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License"); you may not
use this file except in compliance with the License. You may obtain a copy of
the License at http://www.apache.org/licenses/LICENSE-2.0. Unless required by
applicable law or agreed to in writing, software distributed under the License
is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
KIND, either express or implied.

What this add-on is
-------------------
- `asr.transcribe`: subtitles from a recording in English, German, French,
  Spanish, Italian, Dutch or Polish, with Cactus Compute's Whistle
  (Apache-2.0). Whistle on audio.cpp writes text without times; the times of
  the words are estimated from Silero VAD's stretches of speech
  (timing.place).

All of it runs on the CPU, through audio.cpp (engine.py). Nothing leaves the
machine; the models are downloaded once, the first time they are needed.

Wire format
-----------
One JSON object per line on stdin/stdout. Stderr is free-form logging, which
the host prefixes with `[addon:<id>]` and surfaces.

    host -> us  {"id","type":"asr.transcribe","params":{audio_path,language,options}}
    us -> host  progress {value, message}; partial {segment}, one per finished cue;
                result {segments, duration_sec, language, model}

A segment is {start, end, text, words: [{text, start, end}]}, in seconds.

Options
-------
slice_by_phrases, threads: from the request's `options` or, as the
host sets them from Configure, WHISTLE_<KEY>.

Limits
------
One request at a time; a second waits for the first. A cancel stops a
request between two windows of the sound, or stops a download, which resumes
on the next request.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from array import array
from pathlib import Path

from whistle_addon import ADDON_ID, PROTOCOL_VERSION, __version__
from whistle_addon import engine, spec, timing, tls
from whistle_addon.phrases import PAUSE_SEC, words_to_segments

ADDON_VERSION = __version__
TASK_TRANSCRIBE = 'asr.transcribe'
ENV_PREFIX = spec.ENV_PREFIX + '_'
SAMPLE_RATE = spec.RATE

ERR_MODEL_MISSING = 'model_missing'
ERR_BAD_PARAMS = 'bad_params'
ERR_UNSUPPORTED_LANGUAGE = 'unsupported_language'
ERR_INTERNAL = 'internal'
ERR_CANCELLED = 'cancelled'
ERR_OOM = 'oom'
ERR_DISK_FULL = 'disk_full'
ERR_NETWORK = 'network_unavailable'
_DISK_FULL_ERRNOS = {errno.ENOSPC, getattr(errno, 'EDQUOT', 122)}

# Shorter than this is no speech to transcribe.
_MIN_SAMPLES = SAMPLE_RATE // 10
_READ_CHUNK_BYTES = 1 << 20

log = logging.getLogger(f'{ADDON_ID}_addon')

_Cancelled = engine.Cancelled


# ---------------------------------------------------------------------------
# stdio ownership + protocol frames
# ---------------------------------------------------------------------------
_PROTO_IN = None   # binary reader for host frames
_PROTO_OUT = None  # binary writer for our frames
_proto_lock = threading.Lock()


def _claim_protocol_stdio() -> None:
    """Give the protocol exclusive use of the real stdin/stdout.

    fd-level, not just `sys.stdout = sys.stderr`: native code (audio.cpp,
    ggml) may write to fd 1 directly. Falls back to the
    Python-level swap if the fd dance fails.
    """
    global _PROTO_IN, _PROTO_OUT
    try:
        sys.stdout.flush()
        in_fd = os.dup(0)
        out_fd = os.dup(1)
        devnull = os.open(os.devnull, os.O_RDONLY)
        try:
            os.dup2(devnull, 0)
        finally:
            os.close(devnull)
        os.dup2(2, 1)
        _PROTO_IN = os.fdopen(in_fd, 'rb')
        _PROTO_OUT = os.fdopen(out_fd, 'wb')
    except (OSError, ValueError, AttributeError):
        _PROTO_IN = sys.stdin.buffer
        _PROTO_OUT = sys.stdout.buffer
    sys.stdin = open(os.devnull, encoding='utf-8')  # stray input() -> EOFError
    sys.stdout = sys.stderr                        # stray print() -> the log


def _emit(frame: dict) -> None:
    data = (json.dumps(frame, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
    out = _PROTO_OUT if _PROTO_OUT is not None else sys.stdout.buffer
    with _proto_lock:
        try:
            out.write(data)
            out.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # host went away; the frame loop exits on the next empty read


def _emit_progress(req_id: str, value: float, message: str = '') -> None:
    _emit({'id': req_id, 'type': 'progress',
           'value': max(0.0, min(1.0, float(value))), 'message': message})


def _emit_partial(req_id: str, segment: dict) -> None:
    _emit({'id': req_id, 'type': 'partial', 'data': {'segment': segment}})


def _emit_result(req_id: str, data: dict) -> None:
    _emit({'id': req_id, 'type': 'result', 'data': data})


def _emit_error(req_id: str, code: str, message: str, retryable: bool = False) -> None:
    _emit({'id': req_id, 'type': 'error', 'code': code,
           'message': message, 'retryable': retryable})


class _AddonError(Exception):
    """An expected failure that already knows its protocol code."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
def _env(*names: str) -> str:
    """First non-empty value among `names`, stripped. '' when none are set."""
    for name in names:
        value = (os.environ.get(name) or '').strip()
        if value:
            return value
    return ''


def _raw(options: dict, key: str) -> str:
    """The request's value for `key`, else the environment's, as a stripped string."""
    value = options.get(key) if isinstance(options, dict) else None
    if value is None or value == '':
        return _env(ENV_PREFIX + key.upper())
    return str(value).strip()


def _opt_bool(options: dict, key: str, default: bool) -> bool:
    """Request option, env, then default. An explicit False stays False."""
    if isinstance(options, dict) and isinstance(options.get(key), bool):
        return options[key]
    raw = _raw(options, key).lower()
    if not raw:
        return default
    return raw not in ('0', 'false', 'no', 'off')


def _threads(options: dict) -> int:
    raw = _raw(options, 'threads') or '0'
    try:
        return max(0, min(256, int(float(raw))))
    except (TypeError, ValueError):
        log.warning('threads=%r is not a number; picking the cores', raw)
        return 0


def _options(sent) -> dict:
    sent = sent if isinstance(sent, dict) else {}
    return {
        'slice_by_phrases': _opt_bool(sent, 'slice_by_phrases', True),
        'threads': _threads(sent),
    }


def _language_code(tag) -> str:
    """'pt-BR' -> 'pt'; '', 'auto' and 'und' -> ''."""
    primary = str(tag or '').strip().replace('_', '-').split('-')[0].lower()
    if primary in ('', 'auto', 'und', 'mul'):
        return ''
    return {'zh': 'zh', 'cmn': 'zh', 'tl': 'fil', 'iw': 'he', 'in': 'id'}.get(primary, primary)


# ---------------------------------------------------------------------------
# ffmpeg (from the Whistle add-on)
# ---------------------------------------------------------------------------
def _find_ffmpeg() -> str | None:
    for candidate in (_env('SUBTITLD_FFMPEG_EXECUTABLE'), _env('FFMPEG_EXECUTABLE')):
        if candidate and (os.path.isfile(candidate) or shutil.which(candidate)):
            return candidate
    return shutil.which('ffmpeg')


def _no_window_startupinfo():
    """Keep ffmpeg from flashing a console window on Windows GUI hosts."""
    if sys.platform != 'win32':
        return None
    si = subprocess.STARTUPINFO()  # type: ignore[attr-defined]
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW  # type: ignore[attr-defined]
    si.wShowWindow = subprocess.SW_HIDE  # type: ignore[attr-defined]
    return si


def _child_env() -> dict | None:
    """Environment for ffmpeg, or None to inherit ours unchanged.

    The frozen Linux bootloader prepends the bundle's `_internal/` to
    LD_LIBRARY_PATH, and a system ffmpeg that inherits it loads the bundle's
    libraries instead of its own. PyInstaller saves the host value in
    LD_LIBRARY_PATH_ORIG, so restore it for the child.
    """
    if not (getattr(sys, 'frozen', False) and sys.platform.startswith('linux')):
        return None
    env = dict(os.environ)
    original = env.get('LD_LIBRARY_PATH_ORIG')
    if original is not None:
        env['LD_LIBRARY_PATH'] = original
    else:
        env.pop('LD_LIBRARY_PATH', None)
    return env


# Haiku's fork() fails with "Out of memory" once the models have run (it
# reserves room to copy what they wrote), and its posix_spawn forks too as
# soon as it has file actions to carry out. So on Haiku a shell is spawned
# with none, sets up ffmpeg's files itself and becomes ffmpeg, which writes
# its samples to a temporary file instead of a pipe.
HAIKU = sys.platform.startswith('haiku')
_HAIKU_SCRIPT = 'err=$1; shift; exec "$@" </dev/null >/dev/null 2>"$err"'


def _run_ffmpeg_haiku(cmd: list[str], err: str, cancel: threading.Event) -> int:
    """Run ffmpeg to the end (Haiku), its messages in `err`; its exit code."""
    pid = os.posix_spawn('/bin/sh', ['sh', '-c', _HAIKU_SCRIPT, 'sh', err, *cmd], os.environ)
    try:
        while True:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                return os.waitstatus_to_exitcode(status)
            if cancel.is_set():
                raise _Cancelled()
            time.sleep(0.1)
    except BaseException:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        raise


def _decode_failed(returncode: int, errors: bytes) -> _AddonError:
    tail = ' / '.join(errors.decode('utf-8', 'replace').strip().splitlines()[-5:])
    if 'No space left' in tail:
        return _AddonError(ERR_DISK_FULL, f'Out of disk space while decoding the audio: {tail}')
    return _AddonError(ERR_INTERNAL,
                       f'Could not decode the audio with ffmpeg '
                       f'(exit {returncode}): {tail or "no output"}')


def _decode(ffmpeg: str, src: str, cancel: threading.Event) -> array:
    """Decode anything ffmpeg reads into 16 kHz mono float samples in [-1, 1].

    ffmpeg writes float32 straight into a pipe, read in chunks into one
    array('f'): no temporary audio file (but on Haiku, above), no PCM copy.
    stderr goes to a temporary file, so a chatty ffmpeg cannot fill a pipe
    and stall.
    """
    cmd = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error',
           '-i', src, '-vn', '-sn', '-dn',
           '-ac', '1', '-ar', str(SAMPLE_RATE), '-c:a', 'pcm_f32le', '-f', 'f32le']
    samples = array('f')
    if HAIKU:
        with tempfile.TemporaryDirectory() as folder:
            out, err = os.path.join(folder, 'audio.f32'), os.path.join(folder, 'errors.txt')
            returncode = _run_ffmpeg_haiku([shutil.which(ffmpeg) or ffmpeg, *cmd[1:], out], err, cancel)
            if os.path.exists(out):
                with open(out, 'rb') as f:
                    data = f.read()
                samples.frombytes(memoryview(data)[:len(data) // 4 * 4])
            if returncode != 0 or not len(samples):
                errors = Path(err).read_bytes() if os.path.exists(err) else b''
                raise _decode_failed(returncode, errors)
        return samples
    with tempfile.TemporaryFile() as errors:
        proc = subprocess.Popen([*cmd, 'pipe:1'], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=errors, env=_child_env(),
                                startupinfo=_no_window_startupinfo())
        pending = b''
        try:
            while True:
                if cancel.is_set():
                    raise _Cancelled()
                chunk = proc.stdout.read(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                data = pending + chunk
                usable = len(data) // 4 * 4
                samples.frombytes(memoryview(data)[:usable])
                pending = data[usable:]
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        proc.stdout.close()
        returncode = proc.wait()
        if returncode != 0 or not len(samples):
            errors.seek(0)
            raise _decode_failed(returncode, errors.read())
    if sys.byteorder != 'little':
        samples.byteswap()  # ffmpeg wrote little-endian floats
    return samples


# ---------------------------------------------------------------------------
# Models: downloaded once, loaded once, shared by every request
# ---------------------------------------------------------------------------
_model_lock = threading.Lock()   # held for a whole request: one at a time
_vad: engine.Loaded | None = None
_recognizer: engine.Loaded | None = None
_loaded_threads = -1


def _download(state: '_Request', weights: spec.Weights, low: float, high: float) -> None:
    """Fetch `weights` if they are not there yet, reporting progress from low to high."""
    if engine.weights_present(weights):
        return
    last = [0.0]

    def progress(done: int, total: int) -> None:
        now = time.monotonic()
        if now - last[0] < 1.0 and done < total:
            return
        last[0] = now
        share = done / total if total else 1.0
        _emit_progress(state.req_id, low + (high - low) * share,
                       f'Downloading {weights.name}, once: {done / 1e6:.0f} of {total / 1e6:.0f} MB')

    folder = engine.model_dir(weights)
    log.info('%s missing in %s; downloading', weights.name, folder)
    try:
        engine.ensure_weights(weights, progress, state.cancel.is_set)
    except engine.Cancelled:
        raise
    except engine.DownloadError as exc:
        raise _AddonError(ERR_NETWORK, f'Could not download {weights.name}: {exc}', retryable=True) from exc
    except OSError as exc:
        if getattr(exc, 'errno', None) in _DISK_FULL_ERRNOS:
            raise _AddonError(ERR_DISK_FULL, f'Out of disk space downloading {weights.name} to {folder} '
                                             f'(it needs {weights.bytes / 1e6:.0f} MB).') from exc
        raise


def _close_all() -> None:
    global _vad, _recognizer
    for loaded in (_vad, _recognizer):
        engine.close(loaded)
    _vad = _recognizer = None


def _load(weights: spec.Weights | None, family: str, task: str, threads: int) -> engine.Loaded:
    path = engine.vad_path() if weights is None else engine.model_path(weights)
    what = 'Silero VAD' if weights is None else weights.name
    options = dict(weights.session_options) if weights is not None else {
        # Silero's options go without the family's name in front.
        'min_silence_duration_ms': str(spec.MIN_SILENCE_MS),
        'speech_pad_ms': str(spec.SPEECH_PAD_MS),
    }
    started = time.monotonic()
    try:
        loaded = engine.load(path, family, task, threads, options, what)
    except engine.EngineError as exc:
        raise _AddonError(ERR_INTERNAL, f'{what} could not be loaded: {exc}') from exc
    log.info('%s loaded in %.1fs, %d threads%s', what, time.monotonic() - started, loaded.threads,
             f' on CPUs {loaded.cpus[0]}-{loaded.cpus[-1]} (the performance cores)' if loaded.cpus else '')
    return loaded


def _models(state: '_Request', threads: int) -> None:
    """Make sure Whistle and Silero VAD are downloaded and loaded. The caller holds _model_lock."""
    global _vad, _recognizer, _loaded_threads
    if threads != _loaded_threads:
        _close_all()
        _loaded_threads = threads
    _download(state, spec.WHISTLE, 0.0, 0.15)
    if state.cancel.is_set():
        raise _Cancelled()
    if _recognizer is None:
        _emit_progress(state.req_id, 0.16, f'Loading {spec.WHISTLE.name}...')
        _recognizer = _load(spec.WHISTLE, spec.ASR_FAMILY, 'asr', threads)
    if _vad is None:
        _vad = _load(None, spec.VAD_FAMILY, 'vad', threads)


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------
class _Request:
    def __init__(self, req_id: str):
        self.req_id = req_id
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None


_active: dict[str, _Request] = {}
_active_lock = threading.Lock()


def _outcome_of(exc: BaseException, req_id: str, what: str, ram_gb: float = 4.0) -> tuple:
    """The error frame for an exception that ended a request."""
    if isinstance(exc, _Cancelled):
        log.info('%s %s: cancelled', what, req_id)
        return ('error', ERR_CANCELLED, 'cancelled', False)
    if isinstance(exc, _AddonError):
        log.warning('%s %s failed: [%s] %s', what, req_id, exc.code, exc.message)
        return ('error', exc.code, exc.message, exc.retryable)
    if isinstance(exc, MemoryError):
        return ('error', ERR_OOM, f'Out of memory. This needs about {ram_gb:g} GB free; close other programs '
                                  f'and try again.', False)
    if isinstance(exc, engine.EngineError):
        log.warning('%s %s failed in audio.cpp: %s', what, req_id, exc)
        if 'out of memory' in str(exc).lower():
            return ('error', ERR_OOM, f'Out of memory: {exc}', False)
        return ('error', ERR_INTERNAL, str(exc), False)
    if isinstance(exc, OSError) and getattr(exc, 'errno', None) in _DISK_FULL_ERRNOS:
        return ('error', ERR_DISK_FULL, f'Out of disk space: {exc}', False)
    log.error('%s %s failed', what, req_id, exc_info=exc)
    return ('error', ERR_INTERNAL, f'{type(exc).__name__}: {exc}', False)


def _finish(req_id: str, outcome: tuple) -> None:
    if outcome[0] == 'result':
        _emit_progress(req_id, 1.0, '')
        _emit_result(req_id, outcome[1])
    else:
        _emit_error(req_id, *outcome[1:])


def _audio_of(state: '_Request', params: dict) -> tuple[str, str] | None:
    """(audio_path, ffmpeg), or None after sending the error."""
    audio_path = params.get('audio_path')
    if not isinstance(audio_path, str) or not audio_path.strip():
        _emit_error(state.req_id, ERR_BAD_PARAMS, 'audio_path is required')
        return None
    if not os.path.isfile(audio_path):
        _emit_error(state.req_id, ERR_BAD_PARAMS, f'audio_path is not a file: {audio_path!r}')
        return None
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        _emit_error(state.req_id, ERR_BAD_PARAMS,
                    'ffmpeg not found. Set SUBTITLD_FFMPEG_EXECUTABLE or put ffmpeg on PATH.')
        return None
    return audio_path, ffmpeg


def _handle_transcribe(state: _Request, params: dict) -> None:
    req_id = state.req_id
    options = _options(params.get('options'))
    asked = _language_code(params.get('language'))
    if asked and asked not in spec.LANGUAGES:
        _emit_error(req_id, ERR_UNSUPPORTED_LANGUAGE,
                    f'Whistle transcribes {", ".join(spec.LANGUAGES)}, not {params.get("language")!r}.')
        return
    weights = spec.WHISTLE
    found = _audio_of(state, params)
    if found is None:
        return
    audio_path, ffmpeg = found

    outcome: tuple = ('error', ERR_INTERNAL, 'no outcome', False)
    try:
        log.info('transcribe %s: %s, language %s, one per sentence=%s', req_id, weights.name,
                 asked or 'detected', options['slice_by_phrases'])
        _emit_progress(req_id, 0.0, f'Waiting for {weights.name}...')
        with _model_lock:
            if state.cancel.is_set():
                raise _Cancelled()
            _models(state, options['threads'])
            _emit_progress(req_id, 0.18, 'Reading the sound...')
            samples = _decode(ffmpeg, audio_path, state.cancel)
            duration = len(samples) / float(SAMPLE_RATE)
            if state.cancel.is_set():
                raise _Cancelled()
            _emit_progress(req_id, 0.2, 'Finding the pauses...')
            spans = engine.speech(_vad, samples) if len(samples) >= _MIN_SAMPLES else []
            cuts = timing.windows(samples, spans, SAMPLE_RATE, spec.WINDOW_MAX_SEC, spec.WINDOW_MIN_SEC)
            cuts = [(a, b) for a, b in cuts if b - a >= _MIN_SAMPLES and not timing.silent(samples, a, b)]
            # Whistle writes words, often "Thank you.", into music and noise:
            # a window where Silero VAD heard no speech is left out.
            cuts = [(a, b) for a, b in cuts if timing.speech_in(spans, a, b) >= spec.MIN_SPEECH_SEC * SAMPLE_RATE]
            log.info('transcribe %s: %.1f s of sound, %d windows, VAD heard %.1f s of speech', req_id, duration,
                     len(cuts), sum(b - a for a, b in spans) / SAMPLE_RATE)
            started = time.monotonic()
            segments, heard = _transcribe_windows(state, samples, cuts, spans, asked or None,
                                                  options['slice_by_phrases'])
            took = time.monotonic() - started
        log.info('transcribe %s: %d cues in %.1f s (real-time factor %.2f)', req_id, len(segments), took,
                 took / duration if duration else 0.0)
        outcome = ('result', {
            'segments': segments,
            'duration_sec': round(duration, 3),
            'model': weights.key,
            'language': asked or heard or '',
        })
    except BaseException as exc:  # noqa: BLE001 — every path must end in one terminal frame
        outcome = _outcome_of(exc, req_id, 'transcribe', spec.RAM_GB)
    _finish(req_id, outcome)


def _transcribe_windows(state: _Request, samples: array, cuts: list, spans: list, language: str | None,
                        by_sentence: bool) -> tuple[list[dict], str]:
    """The cues of every window, sent as partials as they are finished, and the
    language Whistle heard most."""
    req_id = state.req_id
    view = memoryview(samples)
    segments: list[dict] = []
    words: list[dict] = []   # timed words not yet in a finished cue
    heard: dict[str, int] = {}
    done = 0
    total = sum(b - a for a, b in cuts) or 1
    for begin, end in cuts:
        if state.cancel.is_set():
            raise _Cancelled()
        text, found = engine.transcribe(_recognizer, array('f', view[begin:end]), language)
        tokens = text.split()
        if found:
            heard[found] = heard.get(found, 0) + len(tokens)
        for token, (start, stop) in zip(tokens, timing.place(tokens, spans, begin, end, SAMPLE_RATE)):
            words.append({'word': token, 'start': start, 'end': stop})
        # Every cue of the words so far but the last is finished: send those.
        cues = words_to_segments(words, 0.0, by_sentence=by_sentence, pause_sec=PAUSE_SEC)
        if len(cues) > 1:
            for cue in cues[:-1]:
                segments.append(cue)
                _emit_partial(req_id, cue)
            kept = len(cues[-1]['words'])
            words = words[-kept:]
        done += end - begin
        _emit_progress(req_id, 0.2 + 0.8 * done / total, 'Transcribing...')
    for cue in words_to_segments(words, 0.0, by_sentence=by_sentence, pause_sec=PAUSE_SEC):
        segments.append(cue)
        _emit_partial(req_id, cue)
    return segments, max(heard, key=heard.get) if heard else ''


def _spawn(req_id: str, target, params: dict) -> None:
    state = _Request(req_id)
    with _active_lock:
        _active[req_id] = state

    def _run():
        try:
            target(state, params)
        except BaseException:  # noqa: BLE001
            log.exception('worker crashed')
            tail = traceback.format_exc().strip().splitlines()[-1]
            _emit_error(req_id, ERR_INTERNAL, f'worker crashed: {tail}')
        finally:
            with _active_lock:
                _active.pop(req_id, None)

    thread = threading.Thread(target=_run, name=f'{ADDON_ID}-{req_id}', daemon=True)
    state.thread = thread
    thread.start()


# ---------------------------------------------------------------------------
# Handshake + frame loop
# ---------------------------------------------------------------------------
def _send_hello() -> None:
    _emit({
        'type': 'hello',
        'protocol': PROTOCOL_VERSION,
        'addon': ADDON_ID,
        'version': ADDON_VERSION,
        'capabilities': [
            {'task': TASK_TRANSCRIBE, 'languages': list(spec.LANGUAGES), 'streaming': False},
        ],
    })


def _read_frame() -> dict | None:
    source = _PROTO_IN if _PROTO_IN is not None else sys.stdin.buffer
    line = source.readline()
    if not line:
        return None  # stdin closed: the host went away
    text = line.decode('utf-8', errors='replace').strip().lstrip('﻿')
    if not text:
        return {}
    try:
        frame = json.loads(text)
    except ValueError as exc:
        log.warning('malformed frame %r: %s', line[:200], exc)
        return {}
    return frame if isinstance(frame, dict) else {}


def _main_loop() -> int:
    while True:
        frame = _read_frame()
        if frame is None:
            log.info('stdin closed; exiting')
            return 0
        if not frame:
            continue
        ftype = frame.get('type')

        if ftype == 'shutdown':
            log.info('shutdown requested')
            return 0

        if ftype == 'ready':
            log.info('handshake complete; host=%s host_version=%s',
                     frame.get('host'), frame.get('host_version'))
            continue

        if ftype == 'cancel':
            target = frame.get('target')
            with _active_lock:
                state = _active.get(target) if isinstance(target, str) else None
            if state is not None:
                log.info('cancel %s', target)
                state.cancel.set()
            continue

        if ftype == TASK_TRANSCRIBE:
            req_id = frame.get('id')
            params = frame.get('params')
            if not isinstance(req_id, str) or not req_id:
                log.warning('%s without id', ftype)
                continue
            if params is None:
                params = {}
            if not isinstance(params, dict):
                _emit_error(req_id, ERR_BAD_PARAMS, 'params must be an object')
                continue
            _spawn(req_id, _handle_transcribe, params)
            continue

        # Unknown task: still answer, so the host's future resolves instead of
        # hanging until its timeout.
        req_id = frame.get('id')
        if isinstance(req_id, str) and req_id:
            _emit_error(req_id, ERR_BAD_PARAMS, f'unsupported frame type {ftype!r}')


def _stop_workers(budget_sec: float = 3.5) -> bool:
    """Cancel and join every worker. True when none is left running.

    The host allows 5 s between `shutdown` and SIGTERM, so stay under it.
    """
    with _active_lock:
        states = list(_active.values())
    for state in states:
        state.cancel.set()
    deadline = time.monotonic() + budget_sec
    for state in states:
        if state.thread is not None:
            state.thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return not any(s.thread is not None and s.thread.is_alive() for s in states)


def _self_test() -> int:
    """Exercise what the frozen bundle needs to transcribe, short of a recording.

    Loads audio.cpp and finds both families in it, runs Silero VAD (its
    weights are in the archive) on a second of tone, and makes the TLS context
    a download uses. A library or module left out of the bundle then fails
    the build instead of the user's first transcription.
    """
    import math
    import ssl

    families = engine.families()
    for family in (spec.ASR_FAMILY, spec.VAD_FAMILY):
        if family not in families:
            raise SystemExit(f'audio.cpp has no {family} family, only {families}')
    vad = engine.load(engine.vad_path(), spec.VAD_FAMILY, 'vad', 2)
    try:
        tone = array('f', (0.3 * math.sin(2 * math.pi * 220 * i / SAMPLE_RATE) for i in range(SAMPLE_RATE)))
        spans = engine.speech(vad, tone)
    finally:
        engine.close(vad)
    report = {
        'ok': True,
        'version': ADDON_VERSION,
        'runtime': engine.runtime_version(),
        'families': families,
        'vad_spans': len(spans),
        'threads': engine.default_threads(),
        'performance_cpus': engine.performance_cpus(),
        'models': {spec.WHISTLE.key: engine.weights_present(spec.WHISTLE)},
        'openssl': ssl.OPENSSL_VERSION,
    }
    engine._ssl_context()
    print(json.dumps(report), file=sys.__stdout__, flush=True)
    return 0


def main() -> int:
    if '--version' in sys.argv[1:]:
        print(f'{ADDON_ID}-addon {ADDON_VERSION}')
        return 0
    logging.basicConfig(
        level=(os.environ.get(f'{spec.ENV_PREFIX}_ADDON_LOG_LEVEL') or 'INFO').strip().upper(),
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        stream=sys.stderr,
    )
    tls.configure_ca_bundle()
    if '--self-test' in sys.argv[1:]:
        return _self_test()
    _claim_protocol_stdio()
    log.info('%s-addon %s on %s %s, python %s', ADDON_ID,
             ADDON_VERSION, platform.system(), platform.machine(), platform.python_version())

    _send_hello()
    rc = 1
    try:
        rc = _main_loop()
    except KeyboardInterrupt:
        rc = 130
    except Exception:  # noqa: BLE001
        log.exception('main loop crashed')
        rc = 1
    finally:
        stopped = _stop_workers()
    if not stopped:
        # A worker is still inside audio.cpp (a stretch of speech, or loading a model).
        # Normal teardown could free what it is using, so leave without it.
        log.warning('a request is still running; exiting without cleanup')
        try:
            sys.stderr.flush()
        finally:
            os._exit(rc)
    return rc


if __name__ == '__main__':
    sys.exit(main())
