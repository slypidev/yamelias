"""Tests for the visual editor of `yamelias serve`: its built files, and a real browser that edits a workflow (T6.2)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from tests.unit.test_report_layout import find_browser
from tests.unit.test_web_monitor import TOKEN, MonitorCase
from yamelias.cli.web_server import ASSETS, PAGE_CSP, REPORT_CSP
from yamelias.core.workflow import _SCALAR_COMPAT, load_and_validate_workflow
from yamelias.core.workflow_editor import build_editor_catalog

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "frontend"
WEB_ASSETS = ROOT / "src" / "yamelias" / "cli" / "web_assets"

TEMPLATE = """\
# Shared by several projects
inputs:
  corpus: dataset
outputs:
  report: {from: train, output: report}
jobs:
  train:
    step: classification
    inputs:
      data: {from: workflow, input: corpus}
  words:
    step: wordclouds
    inputs:
      data: {from: workflow, input: corpus}
"""

FLOW = """\
# Owner: the data team
name: demo   # shown in the web

x-train: &train   # shared settings
  epochs: 3
  learning_rate: 2.0e-5

runtime:
  random_state: 7      # do not change
  experiments_dir: "exp"

storage_roots:
  disk: {path: ./saved, allow_private: true}

# ---- Jobs ----
jobs:
  # Clean the raw file first
  clean:
    step: preprocessing
    inputs:
      files:
        - raw.csv   # the old export

  # Fine-tuning
  tune:
    step: llm
    inputs: { data: {from: clean, output: corpus} }   # odd spacing
    with:
      <<: *train
      batch_size: 4   # fits in 8 GB
    # keep this one last

  bench:
    workflow: bench.yml   # the shared template
    inputs:
      corpus: {from: clean, output: corpus}

  all:
    step: merge_reports
    inputs:
      reports:
        - {from: tune, output: report}
        - {from: bench, output: report}

save:
  final: {from: all, output: report, to: disk}   # for the meeting
# the end
"""


class Socket:
    """The few parts of the WebSocket protocol that a browser needs to be driven, to avoid one more dependency."""

    def __init__(self, url: str) -> None:
        parts = urlsplit(url)
        self.raw = socket.create_connection((parts.hostname, parts.port), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        self.raw.sendall(
            f"GET {parts.path} HTTP/1.1\r\nHost: {parts.netloc}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode()
        )
        self.stream = self.raw.makefile("rb")
        if b" 101 " not in self.stream.readline():
            raise ConnectionError("The browser refused the connection.")
        while self.stream.readline().strip():
            pass

    def send(self, text: str) -> None:
        data, mask = text.encode(), os.urandom(4)
        size = len(data)
        head = bytes([0x81])
        if size < 126:
            head += bytes([0x80 | size])
        elif size < 65536:
            head += bytes([0x80 | 126]) + size.to_bytes(2, "big")
        else:
            head += bytes([0x80 | 127]) + size.to_bytes(8, "big")
        self.raw.sendall(head + mask + bytes(byte ^ mask[i % 4] for i, byte in enumerate(data)))

    def receive(self) -> str:
        text = b""
        while True:
            first, second = self.stream.read(2)
            size = second & 0x7F
            if size >= 126:
                size = int.from_bytes(self.stream.read(2 if size == 126 else 8), "big")
            data = self.stream.read(size)
            if first & 0x0F == 8:
                raise ConnectionError("The browser closed the connection.")
            if first & 0x0F in (0, 1):
                text += data
                if first & 0x80:
                    return text.decode("utf-8")

    def close(self) -> None:
        self.stream.close()
        self.raw.close()


class Browser:
    """One page of a real headless browser, driven with the DevTools protocol."""

    def __init__(self, program: str, profile: Path, width: int = 1280, height: int = 800) -> None:
        self.process = subprocess.Popen(
            [
                program, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0",
                f"--user-data-dir={profile}", f"--window-size={width},{height}", *(["--no-sandbox"] if os.name != "nt" else []), "about:blank",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )  # fmt: skip
        self.problems: list[str] = []
        self.count = 0
        self.socket: Socket | None = None
        try:
            port, path = self._address(profile / "DevToolsActivePort")
            self.socket = Socket(f"ws://127.0.0.1:{port}{path}")
            self.session = None
            target = next(item for item in self.call("Target.getTargets")["targetInfos"] if item["type"] == "page")
            self.session = self.call("Target.attachToTarget", targetId=target["targetId"], flatten=True)["sessionId"]
            for domain in ("Page", "Runtime", "Log"):
                self.call(f"{domain}.enable")
            self.resize(width, height)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _address(file: Path) -> tuple[str, str]:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                port, path = file.read_text(encoding="utf-8").split()
                return port, path
            except (OSError, ValueError):
                time.sleep(0.05)
        raise TimeoutError("The browser did not start.")

    def call(self, method: str, **params: Any) -> dict[str, Any]:
        self.count += 1
        message = {"id": self.count, "method": method, "params": params}
        if self.session:
            message["sessionId"] = self.session
        self.socket.send(json.dumps(message))
        while True:
            reply = json.loads(self.socket.receive())
            if reply.get("id") == self.count:
                if "error" in reply:
                    raise AssertionError(f"{method}: {reply['error']['message']}")
                return reply["result"]
            self._note(reply)

    def _note(self, event: dict[str, Any]) -> None:
        """Remember what a person would see in red or yellow in the console, with every refusal of the page policy."""
        params = event.get("params", {})
        if event.get("method") == "Runtime.exceptionThrown":
            details = params["exceptionDetails"]
            self.problems.append(details.get("exception", {}).get("description") or details["text"])
        elif event.get("method") == "Runtime.consoleAPICalled" and params["type"] in ("error", "warning", "assert"):
            self.problems.append(" ".join(str(arg.get("value", arg.get("description"))) for arg in params["args"]))
        elif event.get("method") == "Log.entryAdded" and params["entry"]["level"] in ("error", "warning"):
            self.problems.append(f"{params['entry']['text']} {params['entry'].get('url', '')}")
        elif event.get("method") == "Page.javascriptDialogOpening":
            self.problems.append(f"Unexpected question: {params['message']}")

    def resize(self, width: int, height: int) -> None:
        self.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)

    def js(self, code: str) -> Any:
        """Run the body of an async function in the page."""
        result = self.call("Runtime.evaluate", expression=f"(async () => {{ {code} }})()", awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in result:
            raise AssertionError(result["exceptionDetails"]["exception"].get("description"))
        return result["result"].get("value")

    def wait(self, condition: str, seconds: float = 10) -> Any:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if value := self.js(f"const found = {condition}; return found instanceof Node || found;"):
                return value
            time.sleep(0.05)
        raise AssertionError(f"Never happened: {condition}\n{self.js('return document.body.innerText')}\n{self.problems}")

    def mouse(self, kind: str, x: float, y: float) -> None:
        pressed = 0 if kind == "mouseReleased" else 1
        button = "none" if kind == "mouseMoved" and not self.holding else "left"
        self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button=button, buttons=pressed if button == "left" else 0, clickCount=1)

    holding = False

    def center(self, selector: str) -> tuple[float, float]:
        """Return the middle of an element, once it stays still and a person could click there."""
        found = self.js(f"""
            let last = null;
            for (const end = Date.now() + 5000; Date.now() < end; await new Promise(done => setTimeout(done, 40))) {{
                const element = document.querySelector({json.dumps(selector)});
                if (!element) continue;
                element.scrollIntoView({{ block: "nearest", inline: "nearest" }});
                const box = element.getBoundingClientRect();
                const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
                const top = document.elementFromPoint(x, y);
                const free = Boolean(top && (element.contains(top) || top.contains(element)));
                if (free && last?.x === x && last.y === y) return {{ x, y, free }};
                last = {{ x, y, free: false }};
            }}
            return last;""")
        if not found or not found["free"]:
            raise AssertionError(f"Nobody can click {selector}: {found}")
        return found["x"], found["y"]

    def click(self, selector: str) -> None:
        x, y = self.center(selector)
        self.mouse("mouseMoved", x, y)
        self.mouse("mousePressed", x, y)
        self.mouse("mouseReleased", x, y)

    def drag(self, start: tuple[float, float], end: tuple[float, float], *, drop: bool = True) -> None:
        self.mouse("mouseMoved", *start)
        self.mouse("mousePressed", *start)
        self.holding = True
        for step in range(1, 9):
            self.mouse("mouseMoved", *(a + (b - a) * step / 8 for a, b in zip(start, end)))
        if drop:
            self.drop(end)

    def drop(self, at: tuple[float, float]) -> None:
        self.mouse("mouseReleased", *at)
        self.holding = False

    def fill(self, selector: str, text: str) -> None:
        """Replace the text of a box, as a person who types does."""
        self.click(selector)
        self.js(f"document.querySelector({json.dumps(selector)}).select()")
        self.call("Input.insertText", text=text)

    def screenshot(self, path: Path) -> None:
        path.write_bytes(base64.b64decode(self.call("Page.captureScreenshot", format="png")["data"]))

    def close(self) -> None:
        if self.socket:
            try:
                self.session = None
                self.call("Browser.close")
            except (OSError, ConnectionError, ValueError):
                pass
            self.socket.close()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(10)


class AssetTests(MonitorCase):
    def test_files_are_served_with_a_strict_policy(self) -> None:
        self.serve()
        for name in ("editor.js", "editor.css"):
            reply = self.ask("GET", f"/assets/{name}", auth=False)
            self.assertEqual(reply.status, 200)
            self.assertEqual(reply.headers["Content-Type"], ASSETS[name])
            self.assertEqual(reply.headers["X-Content-Type-Options"], "nosniff")
        policy = self.ask("GET", "/", auth=False).headers["Content-Security-Policy"]
        self.assertEqual(policy, PAGE_CSP)
        rules = dict(rule.strip().split(" ", 1) for rule in policy.split(";"))
        strict = {"default-src": "'none'", "script-src": "'self'", "style-src": "'self'", "connect-src": "'self'", "frame-ancestors": "'none'"}
        self.assertEqual(rules | strict, rules)
        self.assertNotIn("allow-same-origin", REPORT_CSP)

    def test_the_bundle_is_self_contained(self) -> None:
        script, style = ((WEB_ASSETS / name).read_text(encoding="utf-8") for name in ("editor.js", "editor.css"))
        self.assertNotRegex(script, r"\beval\(|\bnew Function\b|\bimport\(|importScripts")
        self.assertNotIn("sourceMappingURL", script + style)
        self.assertNotRegex(style, r"@import|url\(")
        for package in ("react", "react-dom", "@xyflow/react", "@xyflow/system"):
            self.assertRegex(script, rf"(?m)^{re.escape(package)} \d+\.\d+\.\d+$", "The license of each package goes with it.")

    def test_the_bundle_comes_from_the_current_sources(self) -> None:
        names = ["build.mjs", "package-lock.json", "package.json", *(f"src/{path.name}" for path in (FRONTEND / "src").iterdir())]
        found = hashlib.sha256()
        for name in sorted(names):
            found.update(f"{name}\n{(FRONTEND / name).read_text(encoding='utf-8')}\n".encode())
        for name in ("editor.js", "editor.css"):
            first_line = (WEB_ASSETS / name).read_text(encoding="utf-8").partition("\n")[0]
            self.assertIn(found.hexdigest(), first_line, "Run `npm --prefix frontend run build`.")

    def test_the_editor_knows_the_same_port_rules_as_the_server(self) -> None:
        text = (FRONTEND / "src" / "model.js").read_text(encoding="utf-8")
        listed = json.loads(re.search(r"FILE_COMPATIBLE = (\[.*?\]);", text).group(1))
        self.assertEqual({kind: {kind, "file"} for kind in listed}, _SCALAR_COMPAT)

    @unittest.skipUnless(shutil.which("node"), "Node.js is only needed to work on the editor.")
    def test_the_model_of_the_editor(self) -> None:
        done = subprocess.run(
            ["node", "--test", str(FRONTEND / "test" / "model.test.mjs")], capture_output=True, text=True, encoding="utf-8", timeout=60, check=False
        )
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)

    def test_the_wheel_has_the_editor(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, "source")
            shutil.copytree(ROOT / "src", source / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
            for name in ("pyproject.toml", "README.md"):
                shutil.copy(ROOT / name, source / name)
            build = "import sys; from setuptools import build_meta; print(build_meta.build_wheel(sys.argv[1]))"
            done = subprocess.run(
                [sys.executable, "-c", build, folder], cwd=source, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=False
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            with zipfile.ZipFile(next(Path(folder).glob("*.whl"))) as wheel:
                for name in ("editor.js", "editor.css", "app.js", "index.html"):
                    self.assertEqual(wheel.read(f"yamelias/cli/web_assets/{name}"), files("yamelias.cli.web_assets").joinpath(name).read_bytes())


NODE = '.react-flow__node[data-id="{}"]'
SAVE = ".ye-save"
CLEAN = """document.querySelector('.ye-dirty')?.dataset.state === 'saved'"""
VALID = """document.querySelector('[data-check]')?.dataset.check === 'valid'"""


def setting(name: str, control: str = "input") -> str:
    return f'[data-setting="{name}"] {control}'


@unittest.skipUnless(find_browser(), "Needs Chrome, Chromium or Edge.")
class BrowserTests(MonitorCase):
    """Every test ends without errors in the console, which is also where the page policy complains."""

    def setUp(self) -> None:
        super().setUp()
        (self.root / "bench.yml").write_text(TEMPLATE, encoding="utf-8")
        self.path = self.root / "flow.yml"
        self.layout = self.root / "flow.layout.json"
        self.path.write_bytes(FLOW.encode("utf-8"))

    def open(self, *, expected: tuple[str, ...] = ()) -> Browser:
        """Sign in with the token and open the editor. ``expected`` are the only problems that the console may have."""
        self.serve(self.path)
        profile = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(profile.cleanup)
        page = Browser(find_browser(), Path(profile.name))
        self.page = page

        def finish() -> None:
            try:
                page.js("return 1")  # also reads the messages that are still on their way
                self.assertEqual([text for text in page.problems if not any(part in text for part in expected)], [])
            finally:
                page.close()

        self.addCleanup(finish)
        page.call("Page.navigate", url=self.server.url)
        # Before signing in, the browser reports the refused request.
        page.wait("!document.querySelector('#signin')?.hidden && document.querySelector('#signin') && document.readyState === 'complete'")
        self.assertTrue(page.js("return document.querySelector('#mode').hidden && !window.YameliasEditor"))
        page.wait("document.activeElement?.id === 'token'")
        page.problems = [text for text in page.problems if "401" not in text]
        page.fill("#token", TOKEN)
        page.click('#signin-form [type="submit"]')
        page.wait("document.querySelectorAll('#dag .node').length")
        page.click('#mode input[value="editor"]')
        page.wait("document.querySelector('.ye-body') && document.querySelector('.ye-dirty').dataset.state === 'saved'")
        return page

    def disk(self) -> str:
        return self.path.read_bytes().decode("utf-8")

    def save(self) -> None:
        self.page.wait(VALID)
        self.page.click(SAVE)
        self.page.wait(CLEAN)

    def test_moving_and_folding_boxes_never_touches_the_yaml(self) -> None:
        page = self.open()
        page.wait("document.querySelectorAll('.react-flow__node').length === 4 && document.querySelectorAll('.react-flow__edge').length === 4")
        self.assertEqual(page.js("return [...document.querySelectorAll('.ye-children li')].map(item => item.innerText)"), ["train classification", "words wordclouds"])
        self.assertFalse(self.layout.exists())

        page.click(f"{NODE.format('bench')} .ye-toggle")
        page.wait("!document.querySelector('.ye-children') && document.querySelector('.ye-toggle').getAttribute('aria-expanded') === 'false'")
        x, y = page.center(f"{NODE.format('clean')} .ye-node-name")
        page.drag((x, y), (x + 40, y + 90))
        deadline = time.monotonic() + 10
        while not (self.layout.exists() and json.loads(self.layout.read_text("utf-8"))["nodes"]["clean"]["y"] > 50) and time.monotonic() < deadline:
            time.sleep(0.05)
        layout = json.loads(self.layout.read_text("utf-8"))
        self.assertEqual(sorted(layout["nodes"]), ["all", "bench", "clean", "tune"])
        self.assertTrue(layout["nodes"]["bench"]["collapsed"])
        self.assertGreater(layout["nodes"]["clean"]["y"], 50)
        self.assertEqual(self.disk(), FLOW)
        self.assertEqual((self.root / "bench.yml").read_text("utf-8"), TEMPLATE)
        self.assertEqual(self.get("/api/editor/workflow")["revision"], hashlib.sha256(FLOW.encode()).hexdigest())
        self.assertTrue(page.js(f"return {CLEAN}"), "Moving a box is not a change of the workflow.")

        page.call("Page.reload")
        page.wait("document.querySelectorAll('.react-flow__node').length === 4 && !document.querySelector('.ye-children')")

    def test_the_form_changes_only_its_line(self) -> None:
        page = self.open()
        page.click(f"{NODE.format('tune')} .ye-node-name")
        self.assertEqual(page.wait(f"document.querySelector('{setting('batch_size')}')?.value"), "4")
        self.assertEqual(page.js(f"return document.querySelector('{setting('epochs')}').max !== ''"), True)
        self.assertEqual(page.js("return document.querySelectorAll('.ye-presets input').length"), 6)
        page.fill(setting("batch_size"), "8")
        page.wait("document.querySelector('.ye-dirty').dataset.state === 'dirty'")
        self.assertEqual(self.disk(), FLOW, "Nothing is written before saving.")
        self.save()
        self.assertEqual(self.disk(), FLOW.replace("batch_size: 4 ", "batch_size: 8 "))
        before, after = (load_and_validate_workflow(path) for path in (self.write_copy(), self.path))
        self.assertEqual(after.jobs["tune"].with_config, {**before.jobs["tune"].with_config, "batch_size": 8})
        self.assertEqual({**after.jobs, "tune": None}, {**before.jobs, "tune": None})

    def choose(self, selector: str, value: str) -> None:
        """Choose an option of a list. A headless browser does not draw the list itself."""
        self.page.wait(f"document.querySelector({json.dumps(selector)})")
        self.page.js(f"""
            const list = document.querySelector({json.dumps(selector)});
            Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(list, {json.dumps(value)});
            if (list.value !== {json.dumps(value)}) throw new Error('No such option: ' + [...list.options].map(option => option.value));
            list.dispatchEvent(new Event('change', {{ bubbles: true }}));""")

    def press_enter(self) -> None:
        self.page.call("Input.dispatchKeyEvent", type="keyDown", key="Enter", code="Enter", windowsVirtualKeyCode=13)

    def test_every_step_has_a_form(self) -> None:
        steps = {step["name"]: step for step in build_editor_catalog()["steps"]}
        inputs = dict.fromkeys(steps, "data: x.csv") | {
            "preprocessing": "files: [x.csv]",
            "merge_reports": "reports: [{from: rag, output: report}]",
        }
        jobs = "".join(f"  {name}:\n    step: {name}\n    inputs: {{{inputs[name]}}}\n" for name in steps)
        self.path.write_text(f"name: all\njobs:\n{jobs}", encoding="utf-8")
        page = self.open()
        for name, step in steps.items():
            page.js(f"[...document.querySelectorAll('.ye-jobs button')].find(button => button.innerText === '{name}').click()")
            page.wait(f"document.querySelector('.ye-side h2')?.innerText === '{name}'")
            shown = page.js("return [...document.querySelectorAll('.ye-side [data-setting]')].map(item => item.dataset.setting)")
            hidden = {"preset_version"} if name == "llm" else set()
            self.assertEqual(set(step["config_schema"]["properties"]) - hidden - set(shown), set(), name)
            page.js("[...document.querySelectorAll('.ye-side details')].forEach(item => { item.open = true; }); document.querySelector('.ye-side .link').click()")
            page.wait("document.querySelector('.ye-jobs')")

    def test_every_kind_of_control_writes_its_yaml(self) -> None:
        self.path.write_text(
            "name: kinds\njobs:\n  clean:\n    step: preprocessing\n    inputs: {files: [raw.csv]}\n    with: {config: {language: en}}\n"
            "  fit:\n    step: classification\n    inputs: {data: {from: clean, output: corpus}}\n    with: {test_size: 0.25}\n",
            encoding="utf-8",
        )
        page = self.open()
        page.click(f"{NODE.format('fit')} .ye-node-name")
        page.fill(setting("test_size"), "0.3")
        page.click(f'{setting("search", "summary")}')
        self.choose(setting("method", "select"), '"grid"')
        page.fill(setting("parameters", "textarea"), '{"n_iter": ')
        page.wait(f"document.querySelector('{SAVE}').disabled")  # half-written JSON is never saved
        page.fill(setting("parameters", "textarea"), '{"n_iter": 3}')
        page.click('.ye-find input')
        page.call("Input.insertText", text="models")
        page.fill(setting("models", 'input[placeholder="Name"]'), "lr")
        self.press_enter()
        page.wait("document.querySelector('[data-setting=\"models\"] details')")
        page.fill('[data-slot="matrix"] input', "random_state")
        self.press_enter()
        for value in ("1", "2"):
            page.fill('[data-slot="matrix"] .ye-tags input', value)
            self.press_enter()
        page.fill(setting("runs_on"), "desktop")
        page.fill(setting("retries"), "2")
        page.click(setting("private"))
        written = '"with": {"test_size": 0.3, "search": {"method": "grid", "parameters": {"n_iter": 3}}, "models": {"lr": {}}}'
        expected = json.loads(
            f'{{"step": "classification", "inputs": {{"data": {{"from": "clean", "output": "corpus"}}}}, {written}, '
            '"matrix": {"random_state": [1, 2]}, "runs_on": "desktop", "retries": 2, "private": true}'
        )
        page.click('.ye-toolbar input[value="yaml"]')
        text = page.wait("document.querySelector('.ye-yaml textarea')?.value.includes('private: true') && document.querySelector('.ye-yaml textarea').value")
        self.assertEqual(yaml.safe_load(text)["jobs"]["fit"], expected)

    def write_copy(self) -> Path:
        path = self.root / "original.yml"
        path.write_text(FLOW, encoding="utf-8")
        return path

    def test_a_renamed_job_keeps_its_comments_and_its_wires(self) -> None:
        page = self.open()
        page.click(f"{NODE.format('tune')} .ye-node-name")
        page.wait("document.querySelector('[name=\"job-id\"]')?.value === 'tune'")
        page.fill('[name="job-id"]', "clean")
        page.wait("document.querySelector('.ye-side .is-failed')?.innerText.includes('already')")
        page.fill('[name="job-id"]', "fit")
        self.press_enter()
        page.wait("document.querySelector('.ye-side h2')?.innerText === 'fit'")
        self.save()
        self.assertEqual(self.disk(), FLOW.replace("  tune:", "  fit:").replace("from: tune", "from: fit"))
        page.wait(f"document.querySelector('{NODE.format('fit')}') && document.querySelector('.ye-side h2')?.innerText === 'fit'")

    def test_a_renamed_saved_result_keeps_its_comments_and_its_place(self) -> None:
        final = "  # For the meeting\n  final:   # main\n    from: all   # everything\n    output: report\n    to: disk   # lasting\n"
        final += "\n  # For the team\n  tuned: {from: tune, output: report, to: disk}   # only the model\n"
        flow = FLOW.replace("  final: {from: all, output: report, to: disk}   # for the meeting\n", final)
        self.path.write_bytes(flow.encode("utf-8"))
        page = self.open()

        def rename(old: str, new: str) -> None:
            page.fill(f'[data-save="{old}"] input', new)
            self.press_enter()
            page.wait(f"document.querySelector('[data-save=\"{new}\"]')")

        rename("final", "draft")
        rename("draft", "best")
        self.save()
        expected = flow.replace("  final:", "  best:")
        self.assertEqual(self.disk(), expected)
        rename("tuned", "model")
        rename("best", "final")
        self.save()
        self.assertEqual(self.disk(), flow.replace("  tuned:", "  model:"))

    def test_private_can_be_turned_on_and_off_without_losing_comments(self) -> None:
        text = (
            "name: files\njobs:\n  clean:\n    step: preprocessing\n    inputs:\n      files:\n        - raw.csv   # old export\n"
            "        - new.csv   # this year\n  fit:\n    step: classification\n    inputs:\n      data: b.csv   # old export\n"
        )
        self.path.write_bytes(text.encode("utf-8"))
        page = self.open()
        box = '.ye-slot[data-slot="{}"] .is-file input[type="checkbox"]'
        for job, slot, path in (("clean", "files", "raw.csv"), ("fit", "data", "b.csv")):
            page.click(f"{NODE.format(job)} .ye-node-name")
            page.wait(f"document.querySelector('{box.format(slot)}')")
            page.click(box.format(slot))
            self.save()
            self.assertIn({"path": path, "private": True}, yaml.safe_load(self.disk())["jobs"][job]["inputs"].values() if slot == "data" else yaml.safe_load(self.disk())["jobs"][job]["inputs"][slot])
            self.assertEqual(re.findall("#.*", self.disk()), re.findall("#.*", text))
            page.click(box.format(slot))
            self.save()
            self.assertEqual(self.disk(), text)
        # A person usually writes the comment next to the path.
        for old, block in (("- raw.csv   # old export\n", "- path: raw.csv   # old export\n          private: true\n"), ("data: b.csv   # old export\n", "data:\n        path: b.csv   # old export\n        private: true\n")):
            text = text.replace(old, block)
        self.path.write_bytes(text.encode("utf-8"))
        page.call("Page.reload")
        for job, slot in (("clean", "files"), ("fit", "data")):
            page.wait(f"document.querySelector('{NODE.format(job)}') && {CLEAN}")
            page.click(f"{NODE.format(job)} .ye-node-name")
            page.wait(f"document.querySelector('{box.format(slot)}')?.checked")
            page.click(box.format(slot))
            self.save()
        self.assertIn("        - raw.csv   # old export\n        - new.csv   # this year\n", self.disk())
        self.assertTrue(self.disk().endswith("      data: b.csv   # old export\n"), self.disk())

    def test_odd_names_and_inputs_do_not_break_the_page(self) -> None:
        page = self.open()
        odd = (
            "name: odd\njobs:\n  constructor:\n    step: classification\n    inputs:\n      data: {from: workflow, input: {a: 1}}\n"
            "  toString:\n    step: wordclouds\n    inputs: {data: x.csv}\n"
        )
        self.path.write_text(odd, encoding="utf-8")
        page.call("Page.reload")
        page.wait("document.querySelector('.ye-yaml textarea')")
        page.click('.ye-toolbar input[value="canvas"]')
        page.wait("document.querySelectorAll('.react-flow__node').length === 2")
        places = page.js("return [...document.querySelectorAll('.react-flow__node')].map(node => node.style.transform)")
        self.assertEqual(len(set(places)), 2, places)
        self.assertNotIn("NaN", "".join(places))
        page.click(f"{NODE.format('constructor')} .ye-node-name")
        shown = page.wait("document.querySelector('.ye-slot[data-slot=\"data\"] textarea')?.value")
        self.assertEqual(json.loads(shown), {"from": "workflow", "input": {"a": 1}})

    def test_an_error_while_drawing_keeps_the_unsaved_changes(self) -> None:
        page = self.open(expected=("on purpose",))
        page.click(f"{NODE.format('tune')} .ye-node-name")
        page.wait(f"document.querySelector('{setting('batch_size')}')")

        def crash(value: str) -> None:
            # Only the settings of `llm` use this function.
            page.js("window.realAt = Array.prototype.at; Array.prototype.at = () => { throw new Error('Broken on purpose'); };")
            page.fill(setting("batch_size"), value)
            page.wait("document.querySelector('.ye-crash')?.innerText.includes('Broken on purpose')")

        crash("8")
        page.wait("document.querySelector('.ye-crash').innerText.includes('unsaved changes are still here')")
        page.click(".ye-crash button.primary")
        changed = FLOW.replace("batch_size: 4 ", "batch_size: 8 ")
        page.wait(f"document.querySelector('.ye-yaml textarea')?.value === {json.dumps(changed)}")
        page.js("Array.prototype.at = window.realAt")
        self.save()
        self.assertEqual(self.disk(), changed)

        page.click('.ye-toolbar input[value="canvas"]')
        page.wait(f"document.querySelector('{setting('batch_size')}')")
        crash("16")
        page.js("Array.prototype.at = window.realAt")
        page.click(".ye-crash button:not(.primary)")
        page.wait(f"!document.querySelector('.ye-crash') && {CLEAN} && document.querySelectorAll('.react-flow__node').length === 4")
        self.assertEqual(self.disk(), changed)

    def test_wires_are_checked_while_they_are_drawn(self) -> None:
        page = self.open()
        page.wait("document.querySelectorAll('.react-flow__edge').length === 4")

        def handle(job: str, name: str) -> tuple[float, float]:
            return page.center(f'{NODE.format(job)} .react-flow__handle[data-handleid="{name}"]')

        page.drag(handle("tune", "out:adapter"), handle("all", "in:reports"), drop=False)
        page.wait("""document.querySelector('.ye-legend').innerText.includes('tune.adapter is "model_dir", but all.reports needs "html_report_list"')""")
        page.drop(handle("all", "in:reports"))
        page.wait("document.querySelector('.ye-legend').innerText.startsWith('Blocked')")
        page.drag(handle("all", "done"), handle("clean", "needs"))
        page.wait("document.querySelector('.ye-legend').innerText.includes('cycle')")
        self.assertTrue(page.js(f"return {CLEAN}"), "A blocked wire changes nothing.")

        page.drag(handle("clean", "out:report"), handle("all", "in:reports"))
        page.drag(handle("bench", "done"), handle("tune", "needs"))
        page.wait("document.querySelectorAll('.react-flow__edge').length === 6")
        self.save()
        expected = FLOW.replace(
            "        - {from: bench, output: report}\n", "        - {from: bench, output: report}\n        - {from: clean, output: report}\n"
        ).replace("      batch_size: 4   # fits in 8 GB\n", "      batch_size: 4   # fits in 8 GB\n    needs: [bench]\n")
        self.assertEqual(self.disk(), expected)

    def test_jobs_can_be_added_and_removed(self) -> None:
        page = self.open()
        page.click(".ye-add")
        page.click('.ye-dialog input[value="wordclouds"]')
        page.fill('.ye-dialog [name="job"]', "clouds")
        page.click('.ye-dialog [type="submit"]')
        page.wait("document.querySelectorAll('.react-flow__node').length === 5 && document.querySelector('.ye-side h2')?.innerText === 'clouds'")
        page.wait("document.querySelector('[data-check]').dataset.check === 'invalid' && document.querySelector('.ye-problems').innerText.includes(\"'data'\")")
        self.choose('[data-slot="data"] select', '{"from":"clean","output":"corpus"}')
        page.wait(VALID)
        page.click(f"{NODE.format('bench')} .ye-node-name")
        page.wait("document.querySelector('.ye-side h2')?.innerText === 'bench'")
        page.call("Input.dispatchKeyEvent", type="keyDown", key="Delete", code="Delete", windowsVirtualKeyCode=46)
        page.wait("document.querySelectorAll('.react-flow__node').length === 4")
        self.save()
        text = self.disk()
        self.assertNotIn("bench", text)
        self.assertIn("  clouds:\n    step: wordclouds\n    inputs:\n      data: {from: clean, output: corpus}\n", text)
        for comment in re.findall("#.*", FLOW):
            self.assertEqual(comment in text, comment != "# the shared template", comment)

    def test_a_change_on_disk_is_never_overwritten(self) -> None:
        page = self.open(expected=("409",))
        page.click(f"{NODE.format('tune')} .ye-node-name")
        page.wait(f"document.querySelector('{setting('batch_size')}')")
        theirs = FLOW.replace("random_state: 7 ", "random_state: 99 ")
        self.path.write_bytes(theirs.encode("utf-8"))
        page.fill(setting("batch_size"), "16")
        page.wait(f"!document.querySelector('{SAVE}').disabled")
        page.click(SAVE)
        page.wait("document.querySelector('.ye-conflict')?.dataset.conflict === 'refused'")
        self.assertIn("Nothing was saved", page.js("return document.querySelector('.ye-conflict').innerText"))
        self.assertEqual(self.disk(), theirs)
        self.assertTrue(any("409" in text for text in page.problems))
        self.assertEqual(page.js(f"return document.querySelector('{setting('batch_size')}').value"), "16", "The edits stay on screen.")

        page.click(".ye-conflict button")
        page.wait(f"!document.querySelector('.ye-conflict') && {CLEAN}")
        page.click(f"{NODE.format('tune')} .ye-node-name")
        page.wait(f"document.querySelector('{setting('batch_size')}')?.value === '4'")
        page.fill(setting("batch_size"), "16")
        self.save()
        self.assertEqual(self.disk(), theirs.replace("batch_size: 4 ", "batch_size: 16 "))

    def test_the_editor_notices_changes_on_disk_by_itself(self) -> None:
        page = self.open()
        page.wait("document.querySelectorAll('.react-flow__node').length === 4")
        time.sleep(0.05)
        self.path.write_bytes(FLOW.replace("  # Fine-tuning\n", "").encode("utf-8"))
        page.wait("document.querySelector('.ye-conflict')?.dataset.conflict === 'noticed'")

    def test_yaml_view(self) -> None:
        page = self.open()
        page.click(f"{NODE.format('tune')} .ye-node-name")
        page.wait(f"document.querySelector('{setting('batch_size')}')")
        page.fill(setting("batch_size"), "8")
        page.click('.ye-toolbar input[value="yaml"]')
        changed = FLOW.replace("batch_size: 4 ", "batch_size: 8 ")
        page.wait(f"document.querySelector('.ye-yaml textarea')?.value === {json.dumps(changed)}")
        self.assertEqual(self.disk(), FLOW, "The preview is not written.")

        page.click('.ye-toolbar input[value="canvas"]')
        page.fill(setting("batch_size"), "-3")
        page.wait("document.querySelector('.ye-node.has-problem .ye-node-name')?.innerText === 'tune'")
        page.fill(setting("batch_size"), "8")
        page.click('.ye-toolbar input[value="yaml"]')
        page.wait(f"document.querySelector('.ye-yaml textarea')?.value === {json.dumps(changed)}")
        page.fill(".ye-yaml textarea", changed.replace("step: merge_reports", "step: merge_report"))
        page.wait("document.querySelector('.ye-problems')?.innerText.includes('YAM-')")
        final = changed.replace("# the end", "# written by hand")
        page.fill(".ye-yaml textarea", final)
        page.wait(VALID)
        page.click('.ye-toolbar input[value="canvas"]')
        page.wait("document.querySelector('.ye-readonly') && document.querySelectorAll('.react-flow__node').length === 4")
        self.save()
        self.assertEqual(self.disk(), final)

    def test_a_broken_file_opens_as_text_and_can_be_repaired(self) -> None:
        page = self.open()
        self.path.write_bytes(FLOW.replace("output: corpus} }", "output: nothing} }").encode("utf-8"))
        page.call("Page.reload")
        page.wait("document.querySelector('.ye-yaml textarea') && document.querySelector('.ye-problems')?.innerText.includes('YAM-')")
        page.fill(".ye-yaml textarea", FLOW)
        self.save()
        self.assertEqual(self.disk(), FLOW)
        page.click('#mode input[value="monitor"]')
        page.wait("document.querySelectorAll('#dag .node').length && document.querySelector('#editor').hidden")

    def test_the_page_fits_small_screens(self) -> None:
        page = self.open()
        page.click(f"{NODE.format('tune')} .ye-node-name")
        page.wait("document.querySelector('.ye-side h2')?.innerText === 'tune'")
        for width, height in ((1280, 800), (390, 844)):
            page.resize(width, height)
            for view in ("yaml", "canvas"):
                page.click(f'.ye-toolbar input[value="{view}"]')
                wide = page.js("""
                    await new Promise(requestAnimationFrame);
                    const places = [document.documentElement, document.querySelector('.ye-toolbar'), document.querySelector('.ye-side'), document.querySelector('.topbar')];
                    return places.filter(item => item.scrollWidth > item.clientWidth).map(item => item.className || item.tagName);""")
                self.assertEqual(wide, [], f"{view} at {width}px")
            page.click(f"{NODE.format('tune')} .ye-node-name")
            page.wait("document.querySelector('.ye-side h2')?.innerText === 'tune'")
            page.js("document.querySelector('.ye-side .ye-danger').scrollIntoView()")
            self.assertEqual(page.js("return document.querySelector('.topbar').getBoundingClientRect().top"), 0, "Only the panel scrolls.")
        self.assertTrue(page.js("return !document.querySelector('#run-button').hidden"))

    def test_plugins_are_only_shown(self) -> None:
        page = self.open()
        text = page.wait("document.querySelector('[data-section=\"plugins\"]')?.innerText")
        self.assertIn("Plugin allowlist is edited in YAML on disk only", text)
        self.assertEqual(page.js("return document.querySelectorAll('[data-section=\"plugins\"] :is(input, button, select, textarea)').length"), 0)


class NoWorkflowTests(MonitorCase):
    def test_the_editor_needs_a_workflow(self) -> None:
        self.serve()
        self.assertIsNone(self.get("/api/overview")["configured_workflow"])
        script = (WEB_ASSETS / "app.js").read_text(encoding="utf-8")
        self.assertIn('.disabled = !canEdit', script)


if __name__ == "__main__":
    unittest.main()
