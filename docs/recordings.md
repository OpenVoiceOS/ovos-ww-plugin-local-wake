# Recordings
<!-- agent-hint
covers: the WAV files that the samples key names, how the plugin prepares them, and the load messages
source: ovos_ww_plugin_local_wake/__init__.py, ovos_ww_plugin_local_wake/inference.py
generated: no
verify: python3 docs/check_examples.py
see: detection.md, ../README.md
-->

This page tells what the plugin does with the recordings of the wake word. Use it when a recording does not load, or when detection is poor.

## Name the files

The `samples` key takes a folder or a list.

- A string is a folder. The plugin loads each `.wav` file in it, and not the files of its subfolders.
- A list holds the paths of WAV files.

The plugin expands `~` in the folder and in each path.

The plugin accepts one recording or more. Use 3 or 4 recordings of the voice that uses the device. The plugin compares the audio with each recording, so more recordings cost more time.

## What the plugin does at load

1. It reads each file as 16-bit PCM WAV. Other sample widths give an error.
2. It mixes the channels to mono.
3. It converts the audio to 16 kHz by linear interpolation, so each sample rate works.
4. It cuts the silence. It keeps the part that is within 35 dB of the loudest 20 ms, plus 0.1 s on each side.
5. It widens a result shorter than 0.775 s with the audio around it. That is the shortest audio that the model reads.
6. It adds silence around a file that is shorter than 0.775 s in total.
7. It computes the speech-embedding frames of each recording.

## Record in a quiet place

Step 4 removes only sound that is more than 35 dB below the loudest sound. A louder background stays in the recording, and becomes part of the match. So record in a quiet room, close to the microphone.

A recording must hold only the wake word. The plugin logs a warning when a recording holds more than 2.5 s of sound after step 4.

## Messages

When the load fails, the plugin raises an error. The plugin manager then logs that the wake word failed to load. When the entry has a `fallback_ww` key, the plugin manager loads that entry in its place.

| Message | Level | Cause |
|---|---|---|
| `local-wake needs 'samples' for '<name>'` | error | The entry has no `samples` key, or the value is empty |
| `samples folder not found: <folder>` | error | The `samples` string is not a folder |
| `no WAV recordings found for '<name>'` | error | The folder holds no `.wav` file |
| `<file>: only 16-bit PCM WAV is supported` | error | The file has a different sample width |
| `buffer_seconds must be at least <seconds>` | error | `buffer_seconds` is less than 0.775 |
| `local-wake: <file> holds <seconds> s of sound after trimming` | warning | The recording holds more than the wake word, or the room is loud |
| `local-wake loaded <count> recordings for '<name>'` | info | The load is complete |

---
[Home](index.md) · [Next →](detection.md)
