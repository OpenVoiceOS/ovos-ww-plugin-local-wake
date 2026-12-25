# Python
<!-- agent-hint
covers: how to load the engine from Python, the engine methods and the inference functions
source: ovos_ww_plugin_local_wake/__init__.py, ovos_ww_plugin_local_wake/inference.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: detection.md, ../README.md
-->

This page is for a program that feeds audio to the engine itself. The [README](../README.md) has a complete example.

## Load the engine

The plugin manager loads the engine by its module name, as the listener does:

```python
from ovos_plugin_manager.wakewords import OVOSWakeWordFactory

config = {"hotwords": {"hey_computer": {
    "module": "ovos-ww-plugin-local-wake",
    "samples": "~/wakewords/hey_computer"
}}}
engine = OVOSWakeWordFactory.create_hotword("hey_computer", config)
```

You can also make the class directly: `LocalWakeHotwordPlugin(key_phrase="hey mycroft", config=None)`. With no `config`, the class reads `hotwords.<key_phrase>` from the OpenVoiceOS configuration.

## Methods

| Method | What it does |
|---|---|
| `update(chunk)` | Takes 16-bit mono PCM bytes at 16 kHz. After each full hop, it compares the buffer with the recordings, unless the buffer is too quiet |
| `found_wake_word()` | Returns `True` once after a detection |
| `reset()` | Clears the audio buffer and the detection |

The `last_distance` attribute holds the smallest distance of the last comparison. Its value is infinity before the first comparison, and after a buffer that is too quiet.

## Functions

`read_wav(path)`, in `ovos_ww_plugin_local_wake`, returns a 16-bit PCM WAV file as mono `float32` audio at 16 kHz.

The `ovos_ww_plugin_local_wake.inference` module holds the calculations:

| Name | Result |
|---|---|
| `SpeechEmbedding(model_path, providers=None)` | The model. Its `features(audio)` method returns frames of shape (96, time) |
| `dtw_distance(x, y)` | The DTW distance between two frame arrays |
| `frame_db(audio, frame=320)` | The energy in dB of each 20 ms frame |
| `trim_silence(audio, top_db=35.0, margin=1600)` | The audio without the silence around the sound |

---
[← Prev](detection.md) · [Home](index.md)
