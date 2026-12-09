# Whistle (offline) add-on for Subtitld

Offline **speech-to-text** for [Subtitld](https://subtitld.org), on the CPU,
with no PyTorch: [Whistle](https://huggingface.co/Cactus-Compute/whistle), the
speech model from Cactus Compute (Apache-2.0), writes what is said in English,
German, French, Spanish, Italian, Dutch or Polish.

It serves `asr.transcribe`. Other languages are refused with
`unsupported_language`. When the project names no language, Whistle detects it.
Linux, macOS (Apple Silicon), Windows and Haiku.

## What it needs

- **Disk:** the model downloads from Hugging Face the first time it is
  needed, at a pinned revision, checked by sha256, into Subtitld's model
  cache: 221 MB. An interrupted download resumes. `HF_ENDPOINT` points it at a
  mirror; `WHISTLE_WHISTLE_DIR` at a folder that already holds the file.
- **Memory:** about 470 MB at its peak on a 12-minute film; the decoded sound
  adds about 4 MB a minute.
- **Time:** on an Intel Core i7-13700T (8 performance cores), the 12-minute
  film *Tears of Steel*, music and effects included: 17 to 43 seconds.
  Against the film's own English subtitles, 67% of their words came out, and
  71% of the words written were theirs.

After the download nothing leaves the machine.

## Settings

| Setting | Default | |
|---|---|---|
| One cue per sentence | on | off: a long sentence is cut at about two lines or 7 seconds |
| CPU threads | 0 | the performance cores on a CPU that has efficiency cores too, else one per core |

Each comes from the request's `options`, else from `WHISTLE_<KEY>` as Subtitld
sets it from Configure.

## How it works

ffmpeg (Subtitld's own) reads the first audio track at 16 kHz mono.
[Silero VAD](https://github.com/snakers4/silero-vad) (MIT, in the archive)
finds the stretches of speech, and the recording is cut into windows of 3 to
12 seconds that end in a pause. A window where Silero heard no speech is left
out: Whistle writes words, often "Thank you.", into music and noise. Whistle
writes the text of each window; it gives no times for the words, so the add-on
lays them over the window's stretches of speech, each word taking a share in
proportion to its length. Subtitles close at the end of a sentence, at a
pause of 1.5 seconds, or (with one cue per sentence off) at two lines or 7
seconds. Each is sent to Subtitld as soon as it is finished. A cancel stops
between two windows.

The model runs in [audio.cpp](https://github.com/0xShug0/audio.cpp)
(Apache-2.0), a C++ runtime on ggml, which the add-on calls through its C API
with ctypes. `tools/build_native.py` builds audio.cpp 0.9.5 from source at a
pinned commit with only Whistle and Silero VAD compiled in; on Haiku it first
applies `tools/patches/haiku/`. ggml picks the build for the processor it runs
on, from SSE4.2 to AVX-512. Whistle runs as the audio.cpp project converted it
to GGUF (32-bit), from Cactus Compute's published checkpoint. The add-on
itself needs nothing but Python's standard library.

### Before 26.12

Up to 26.10.1 the add-on bundled Cactus Compute's 16.9 MB `whistle.cact` and
ran it in their libneedle3 engine. Cactus publishes that engine only as
prebuilt binaries for three systems, so it could not come to Haiku. On
audio.cpp, Whistle no longer times each word or favours keywords: the
Keywords setting is gone, and word times are estimated. On *Tears of Steel*
the old engine took 382 s; 72% of the reference words came out, 62% of the
words written were right, and 53% of its cues sat on a reference cue with the
same words (60% now).

## Building

Linux, in the AlmaLinux 8 container, so the archive runs on glibc 2.28 and
newer (needs Docker):

```bash
tools/build_linux.sh                      # audio.cpp, tests, the bundle, the archive
tools/test_archive.sh almalinux:8         # the archive, installed as Subtitld does, on AlmaLinux 8
```

Haiku, on Haiku, with HaikuPorts' Python 3.14 (no PyInstaller there: a shell
launcher runs the package):

```bash
python3.14 tools/build_native.py
python3.14 tools/build_haiku.py --out dist
```

From source:

```bash
python tools/build_native.py              # Linux: tools/build_native_linux.sh
pip install -e '.[build,dev]'
pytest                                    # the tests marked `weights` run once the model is in the cache
pyinstaller pyinstaller.spec --noconfirm
dist/whistle-addon/whistle-addon --self-test
```

The tests need ffmpeg on `PATH`. The release workflow builds, proves and
publishes Linux, macOS and Windows on a tag `v<version>` matching
`manifest.json`; a manual run can build only some platforms (`targets`). The
Haiku archive is built on Haiku and attached to the release.
`tools/assemble_licences.py` fails the build when a native file in the bundle
has no notice.

## Licence

The add-on is Apache-2.0, and so are Whistle's weights (Cactus Compute; see
`THIRD_PARTY_LICENSES/models/`); Silero VAD is MIT. audio.cpp is Apache-2.0,
with ggml, cJSON, libyaml and llama.cpp's tokenizer (MIT) compiled in.
`THIRD_PARTY_LICENSES/` in each archive lists every file and its notice.
