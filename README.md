# ovos-ww-plugin-local-wake
<!-- agent-hint
covers: install, recordings, mycroft.conf configuration and one Python example of the local-wake wake-word plugin
source: ovos_ww_plugin_local_wake/__init__.py, ovos_ww_plugin_local_wake/inference.py, pyproject.toml, test/test_e2e.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://github.com/OpenVoiceOS) wake-word plugin detects a wake word that you record. Record the word 3 or 4 times. The plugin needs no training.

The method comes from [local-wake](https://github.com/st-matskevich/local-wake). The plugin turns the last seconds of audio into frames of Google's speech-embedding model. It compares them with the frames of your recordings by dynamic time warping (DTW). A detection is a DTW distance below 0.16 to one of the recordings.

## Install

The package has only prerelease versions, so the command needs `--prerelease=allow`.

```bash
uv pip install --prerelease=allow ovos-ww-plugin-local-wake
```

Run the command in the environment that runs the OpenVoiceOS listener, then restart OpenVoiceOS.

The package holds the 2.4 MB speech-embedding model, and the plugin needs no network to run. It depends on `onnxruntime`, `numpy`, `ovos-plugin-manager` and `ovos-utils`.

## Record the wake word

Record with the microphone of the device, in the room of the device. Put one wake word in each 16-bit PCM WAV file, and nothing else. For example, on Linux:

```bash
mkdir -p ~/wakewords/hey_computer
arecord -d 2 -r 16000 -c 1 -f S16_LE ~/wakewords/hey_computer/1.wav
```

Run `arecord` again for `2.wav` and `3.wav`. [Recordings](docs/recordings.md) tells what the plugin does with each file.

## Configuration

Add this to `mycroft.conf`:

```json
{
  "listener": {"wake_word": "hey_computer"},
  "hotwords": {
    "hey_computer": {
      "module": "ovos-ww-plugin-local-wake",
      "samples": "~/wakewords/hey_computer",
      "listen": true
    }
  }
}
```

The plugin reads these keys from the entry of the wake word, under `hotwords`:

| Key | Default | Effect |
|---|---|---|
| `samples` | required | A folder of WAV recordings of the wake word, or a list of WAV paths |
| `threshold` | `0.16` | A DTW distance below this value is a detection |
| `buffer_seconds` | longest recording + 0.25 s, at least 0.775 s | Length of the audio that the plugin compares with the recordings. The default measures each recording after the plugin cuts its silence |
| `hop_seconds` | `0.25` | New audio between two comparisons |
| `silence_db` | `20` | The plugin skips a buffer that is more than this many dB quieter than the quietest recording |

A lower `threshold` gives fewer false detections and more misses. The best value depends on the recordings and the microphone.

The listener also reads keys of the entry. It enables the entry that `listener.wake_word` names. For a second wake word, set `"active": true` and `"listen": true` in its entry.

## Example

This script uses the test recordings of the repository, so run it from a clone. It gives two "okay rhasspy" recordings to the engine, then streams a third one.

```python
from pathlib import Path

import numpy as np

from ovos_ww_plugin_local_wake import LocalWakeHotwordPlugin, read_wav

clips = Path("test/clips/okay_rhasspy")
samples = [str(clips / "okay-rhasspy-01.wav"), str(clips / "okay-rhasspy-02.wav")]
engine = LocalWakeHotwordPlugin("okay rhasspy", {"samples": samples})

audio = np.pad(read_wav(str(clips / "okay-rhasspy-00.wav")), 8000)  # 0.5 s of silence on each side
pcm = (audio * 32767).astype(np.int16).tobytes()

detected = False
for i in range(0, len(pcm), 2048):
    engine.update(pcm[i:i + 2048])
    detected = engine.found_wake_word() or detected
print(detected)
```

```text
True
```

`test/test_e2e.py` asserts this result.

## Documentation

| Page | What you get there |
|---|---|
| [Recordings](docs/recordings.md) | How the plugin prepares each file, and the messages that it logs |
| [Detection](docs/detection.md) | How the plugin decides a detection, and how to set the threshold |
| [Python](docs/python.md) | The engine class and the functions that it uses |
| [OVOS technical manual: wake-word plugins](https://openvoiceos.github.io/beta-technical-manual/wake-word-plugins/) | The other wake-word plugins, and the keys that the listener reads |

Report problems at [the issue tracker](https://github.com/OpenVoiceOS/ovos-ww-plugin-local-wake/issues).

## Credits

local-wake is by Stanislau Matskevich, MIT. The speech-embedding model is by Google, Apache-2.0. [NOTICE](NOTICE) lists the changes to the local-wake method.

## License

MIT. See [LICENSE](LICENSE).

## Funding

[![NGI0 Commons Fund](ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund), a fund established by [NLnet](https://nlnet.nl) with financial support from the European Commission's [Next Generation Internet](https://ngi.eu) programme, under the aegis of DG Communications Networks, Content and Technology under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).
