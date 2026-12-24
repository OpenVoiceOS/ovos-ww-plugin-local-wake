# Detection
<!-- agent-hint
covers: the comparison that decides a detection, threshold tuning, processing cost and test coverage
source: ovos_ww_plugin_local_wake/__init__.py, ovos_ww_plugin_local_wake/inference.py, test/test_e2e.py
generated: no
verify: python3 docs/check_examples.py
see: recordings.md, python.md
-->

This page tells how the plugin decides that it heard the wake word. Use it to set the threshold, or to lower the processing cost.

## The comparison

```mermaid
flowchart TD
    A[Audio from the listener] --> B[Buffer of the last seconds, one hop forward]
    B --> C{Loud enough?}
    C -- no --> A
    C -- yes --> D[Speech-embedding frames]
    D --> E[DTW distance to each recording]
    E --> F{Smallest distance below the threshold?}
    F -- no --> A
    F -- yes --> G[Detection, and the buffer is cleared]
```

1. The plugin collects audio until it has one hop, 0.25 s by default.
2. It moves the buffer forward by that hop.
3. It skips the buffer when the loudest 20 ms is too quiet. The limit is `silence_db` below the loudest 20 ms of the quietest recording.
4. It computes the speech-embedding frames of the buffer.
5. It computes the DTW distance to each recording. The cost of two frames is their cosine distance. The plugin divides the total cost by the sum of the two frame counts.
6. A smallest distance below `threshold` is a detection. The plugin clears the buffer, so the same word does not match again.

## Buffer length

The buffer holds the length of the longest recording after the silence cut, plus 0.25 s, and at least 0.775 s. DTW aligns the whole buffer with the whole recording. So one long recording changes the comparison for all the recordings. The `buffer_seconds` key sets the length in its place.

## Set the threshold

The plugin logs the distance of a detection at the debug level. It logs nothing for a miss. To read the distance of each file, save this script as `distance.py`. The script sets `threshold` to 0, because a detection clears the buffer and hides the later distances.

```python
import sys

import numpy as np

from ovos_ww_plugin_local_wake import LocalWakeHotwordPlugin, read_wav

engine = LocalWakeHotwordPlugin("hey computer", {"samples": "~/wakewords/hey_computer", "threshold": 0})
audio = np.pad(read_wav(sys.argv[1]), 16000)  # 1 s of silence on each side
pcm = (audio * 32767).astype(np.int16).tobytes()

best = float("inf")
for i in range(0, len(pcm), 2048):
    engine.update(pcm[i:i + 2048])
    best = min(best, engine.last_distance)
print(f"smallest distance: {best:.3f}")
```

```bash
python distance.py test.wav
```

1. Record test files of the wake word, and files of other speech. Keep them out of the `samples` folder.
2. Run the script on each file.
3. Set `threshold` above the distances of the wake word files, and below the distances of the other files.

The script prints `inf` when the plugin skips each buffer as too quiet.

## Processing cost

The model runs on the CPU with one thread. Each comparison runs the model over the whole buffer, then runs DTW against each recording. On slow hardware, increase `hop_seconds`.

## What the tests check

`test/test_e2e.py` streams the audio in `test/clips/` through the engine with the default settings.

| Recordings in `samples` | Audio | Result |
|---|---|---|
| 2 "okay rhasspy", one person | the third "okay rhasspy" | detection |
| 3 "okay rhasspy" | 20 clips of other speech | no detection |
| 4 synthetic "alexa" voices | a fifth synthetic voice | detection |
| 4 synthetic "alexa" voices | 20 clips of other speech | no detection |

20 clips are too few to give a false activation rate. Measure it on your own audio before you use a wake word. The listener repository has a script for that: [measure_false_activations.py](https://github.com/OpenVoiceOS/ovos-dinkum-listener/blob/dev/examples/measure_false_activations.py).

---
[← Prev](recordings.md) · [Home](index.md) · [Next →](python.md)
