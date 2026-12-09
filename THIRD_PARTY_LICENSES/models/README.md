# The models

One model is in this archive; the other is downloaded the first time it is
needed, from Hugging Face at the revision `whistle_addon/spec.py` pins, and
checked against its sha256.

| Model | Licence | Where it comes from | When it downloads |
|-------|---------|---------------------|-------------------|
| Silero VAD (`silero_vad_16k.safetensors`, 1.2 MB): finds the stretches of speech, and the pauses the sound is cut at | MIT, by the Silero Team ([Silero-VAD-MIT.txt](Silero-VAD-MIT.txt)) | [snakers4/silero-vad](https://github.com/snakers4/silero-vad), as audio.cpp 0.9.5 prepares and ships it | In this archive |
| Whistle (`Whistle-GGUF/whistle-f32.gguf`, 221 MB): writes what is said, in English, German, French, Spanish, Italian, Dutch or Polish | Apache-2.0, by Cactus Compute ([Whistle-Apache-2.0.txt](Whistle-Apache-2.0.txt)) | [Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle) at revision b358ddadd89b7a713b5aa131f23032d3cca1b251, converted to GGUF (32-bit) by the audio.cpp project in [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf) | The first transcription |

Whistle: Copyright Cactus Compute, licensed under the Apache License, Version
2.0. The audio.cpp project converted the published FP32 checkpoint, with the
tokenizer, mel filterbank and Hadamard permutations from its whistle.cact, to
one GGUF file; Subtitld runs that file on your computer and changes nothing in
it. Up to version 26.10.1 the add-on bundled whistle.cact itself (revision
ca5287601bef25af26dcf2e1b2bdc0843a7c19e5) and ran it in Cactus Compute's
libneedle3.
