#!/usr/bin/env python3
"""Compare the README and docs/ with the source files, read as text. Imports only the standard library."""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "ovos_ww_plugin_local_wake"
PAGES = {name: (ROOT / name).read_text(encoding="utf-8")
         for name in ["README.md", "docs/index.md", "docs/recordings.md", "docs/detection.md", "docs/python.md"]}
# keys that the listener and the plugin manager read, not the plugin
HOST_KEYS = {"module", "listen", "active"}
errors = []


def check(ok, message):
    if not ok:
        errors.append(message)


def blocks(language):
    for page, text in PAGES.items():
        for body in re.findall(rf"^```{language}\n(.*?)^```", text, re.S | re.M):
            yield page, body


def rows(page, header):
    """Cells of each row of the table whose header line starts with `header`."""
    lines = PAGES[page].split(header, 1)[1].splitlines()[2:]
    out = []
    for line in lines:
        if not line.startswith("|"):
            break
        out.append([cell.strip() for cell in line.strip("|").split("|")])
    return out


def signature(node):
    args = [a.arg for a in node.args.args if a.arg != "self"]
    defaults = [ast.literal_eval(d) for d in node.args.defaults]
    first = len(args) - len(defaults)
    parts = args[:first] + [f"{a}={json.dumps(d)}".replace("=null", "=None")
                            for a, d in zip(args[first:], defaults)]
    return ", ".join(parts)


def definitions(tree):
    return {n.name: n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef))}


init_tree = ast.parse((PACKAGE / "__init__.py").read_text(encoding="utf-8"))
inference_tree = ast.parse((PACKAGE / "inference.py").read_text(encoding="utf-8"))
project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
(entry_point, target), = project["entry-points"]["opm.wake_word"].items()

# config keys and defaults
keys = {}
warn_seconds = None
for node in ast.walk(init_tree):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
            and ast.unparse(node.func.value) == "self.config"):
        keys[node.args[0].value] = node.args[1].value if len(node.args) > 1 else None
    elif isinstance(node, ast.Compare) and ast.unparse(node.comparators[0]) == "self.config":
        keys[node.left.value] = None
    elif isinstance(node, ast.Compare) and ast.unparse(node.left) == "len(a)":
        warn_seconds = node.comparators[0].left.value

constants = {t.id: n.value.value for n in inference_tree.body if isinstance(n, ast.Assign)
             for t in n.targets if isinstance(n.value, ast.Constant)}
rate, window = constants["SAMPLE_RATE"], constants["MIN_SAMPLES"]
inference = definitions(inference_tree)
top_db, margin = [d.value for d in inference["trim_silence"].args.defaults]
frame = inference["frame_db"].args.defaults[0].value
extra = re.search(r"longest \+ SAMPLE_RATE // (\d+)", ast.unparse(init_tree))
extra_seconds = 1 / int(extra.group(1))

table = {key.strip("`"): default for key, default, _ in rows("README.md", "| Key | Default | Effect |")}
check(set(table) == set(keys), f"README key table {sorted(table)} != code keys {sorted(keys)}")
for key, default in keys.items():
    if key == "samples":
        expected = "required"
    elif key == "buffer_seconds":
        expected = f"longest recording + {extra_seconds:g} s, at least {window / rate:g} s"
    else:
        expected = f"`{default:g}`"
    check(table.get(key) == expected, f"README default of {key}: {table.get(key)!r} != {expected!r}")

# numbers in prose, each built from the code
model_mb = (PACKAGE / "models" / "speech-embedding.onnx").stat().st_size / 1e6
ms = 1000 * frame / rate
for page, phrase in [
    ("README.md", f"a DTW distance below {keys['threshold']:g}"),
    ("README.md", f"the {model_mb:.1f} MB speech-embedding model"),
    ("docs/recordings.md", f"converts the audio to {rate // 1000} kHz"),
    ("docs/recordings.md", f"within {top_db:g} dB of the loudest {ms:g} ms, plus {margin / rate:g} s"),
    ("docs/recordings.md", f"more than {top_db:g} dB below"),
    ("docs/recordings.md", f"shorter than {window / rate:g} s with the audio around it"),
    ("docs/recordings.md", f"shorter than {window / rate:g} s in total"),
    ("docs/recordings.md", f"more than {warn_seconds:g} s of sound"),
    ("docs/recordings.md", f"`buffer_seconds` is less than {window / rate:g}"),
    ("docs/detection.md", f"one hop, {keys['hop_seconds']:g} s by default"),
    ("docs/detection.md", f"the loudest {ms:g} ms is too quiet"),
    ("docs/detection.md", f"plus {extra_seconds:g} s, and at least {window / rate:g} s"),
]:
    check(phrase in PAGES[page], f"{page}: missing {phrase!r}")

# JSON and Python blocks
for page, body in blocks("json"):
    for name, entry in json.loads(body)["hotwords"].items():
        check(entry["module"] == entry_point, f"{page}: module {entry['module']!r} != {entry_point!r}")
        check(set(entry) <= set(keys) | HOST_KEYS, f"{page}: unknown keys {set(entry) - set(keys) - HOST_KEYS}")

modules = {"ovos_ww_plugin_local_wake": definitions(init_tree), "ovos_ww_plugin_local_wake.inference": inference}
for page, body in blocks("python"):
    for node in ast.walk(ast.parse(body)):
        if isinstance(node, ast.ImportFrom) and node.module in modules:
            for alias in node.names:
                check(alias.name in modules[node.module], f"{page}: {node.module} has no {alias.name}")
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if key.value == "module":
                    check(value.value == entry_point, f"{page}: module {value.value!r} != {entry_point!r}")

# the README example mirrors an end-to-end test
e2e = (ROOT / "test" / "test_e2e.py").read_text(encoding="utf-8")
check("scan(RHASSPY[1:], pcm(RHASSPY[0]))\n    assert detected" in e2e, "test_e2e: the example's test changed")
clips = sorted((ROOT / "test" / "clips" / "okay_rhasspy").glob("*.wav"))
example = next(body for page, body in blocks("python") if page == "README.md")
check(re.findall(r'"(okay-rhasspy-\d+\.wav)"', example) == [c.name for c in clips[1:] + clips[:1]],
      "README example: clip names differ from the test")
gap = float(re.search(r"def pcm\(\*paths, gap=([\d.]+)\)", e2e).group(1))
check(f", {int(gap * rate)})  # {gap:g} s of silence" in example, "README example: silence differs from the test")
negatives = len(list((ROOT / "test" / "clips" / "negative").glob("*.wav")))
check(PAGES["docs/detection.md"].count(f"| {negatives} clips of other speech |") == 2,
      f"docs/detection.md: the tests use {negatives} negative clips")

# log and error messages
templates = []
for node in ast.walk(init_tree):
    if isinstance(node, ast.JoinedStr):
        templates.append("".join(v.value if isinstance(v, ast.Constant) else "<>" for v in node.values))
messages = rows("docs/recordings.md", "| Message | Level | Cause |")
for message, _, _ in messages:
    needle = re.sub(r"<[^>]+>", "<>", message.strip("`"))
    check(any(needle in t for t in templates), f"docs/recordings.md: no message {message} in the code")

# signatures and names
plugin = definitions(init_tree)["LocalWakeHotwordPlugin"]
methods = {n.name: n for n in plugin.body if isinstance(n, ast.FunctionDef)}
wanted = f"`LocalWakeHotwordPlugin({signature(methods['__init__'])})`"
check(wanted in PAGES["docs/python.md"], f"docs/python.md: missing {wanted}")
for cell, _ in rows("docs/python.md", "| Method | What it does |"):
    name = cell.strip("`").split("(")[0]
    check(name in methods and cell == f"`{name}({signature(methods[name])})`", f"docs/python.md: method {cell}")
for cell, _ in rows("docs/python.md", "| Name | Result |"):
    name = cell.strip("`").split("(")[0]
    node = inference.get(name)
    if isinstance(node, ast.ClassDef):
        node = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    check(node is not None and cell == f"`{name}({signature(node)})`", f"docs/python.md: name {cell}")

check(target == f"{PACKAGE.name}:{plugin.name}", f"entry point target {target}")
check(f"uv pip install --prerelease=allow {project['name']}\n" in PAGES["README.md"], "README: install line")

print(f"entry point: {entry_point} = {target}")
print(f"config keys compared: {', '.join(sorted(keys))}")
print(f"blocks compared: {len(list(blocks('json')))} JSON, {len(list(blocks('python')))} Python")
print(f"messages compared: {len(messages)}")
for error in errors:
    print(f"FAIL {error}")
print(f"differences: {len(errors)}")
sys.exit(1 if errors else 0)
