"""Optional offline reading-edition check in a locally installed Chromium browser."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from urllib.request import urlopen

import websocket  # Installed with the Jupyter learning environment.

ROOT = Path(__file__).resolve().parents[1]


class Tab:
    def __init__(self, url):
        self.ws = websocket.create_connection(url, timeout=25, suppress_origin=True)
        self.sequence = 0
        self.events = []

    def call(self, method, **params):
        self.sequence += 1
        self.ws.send(json.dumps({"id": self.sequence, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.sequence:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg["result"]
            self.events.append(msg)

    def evaluate(self, expression):
        response = self.call(
            "Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True
        )
        if "exceptionDetails" in response:
            raise RuntimeError(response["exceptionDetails"])
        return response["result"].get("value")

    def navigate(self, url):
        self.events.clear()
        reply = self.call("Page.navigate", url=url)
        if reply.get("errorText"):
            raise RuntimeError(reply["errorText"])
        while not any(event.get("method") == "Page.loadEventFired" for event in self.events):
            self.events.append(json.loads(self.ws.recv()))


def check(tab, book):
    tab.call("Page.enable")
    tab.call("Runtime.enable")
    tab.call("Network.enable")
    tab.call("Network.setBlockedURLs", urls=["http://*", "https://*"])
    tab.navigate((book / "index.html").as_uri())
    # Exercise the input handler, then use its remaining link as a navigation target.
    filtered = tab.evaluate("""(() => {
      const input = document.querySelector('#search');
      input.value='decay'; input.dispatchEvent(new Event('input'));
      return [...document.querySelectorAll('a.card:not([hidden])')].map(a=>a.getAttribute('href'));
    })()""")
    if filtered != ["16_case_parameter_estimation.html"]:
        raise ValueError(f"Index search returned {filtered}")
    pages = []
    for page in sorted(book.glob("[0-9][0-9]*.html")):
        tab.navigate(page.as_uri())
        tab.evaluate("MathJax.startup.promise.then(() => true)")
        result = tab.evaluate("""(() => ({
          title: document.title,
          formulas: document.querySelectorAll('mjx-container svg').length,
          math_errors: document.querySelectorAll('[data-mml-node="merror"],mjx-merror').length,
          figures: document.querySelectorAll('img').length,
          broken_figures: [...document.images].filter(i=>!i.complete || !i.naturalWidth).length,
          broken_fragments: [...document.querySelectorAll('a[href^="#"]')].filter(
              a=>a.hash && !document.getElementById(decodeURIComponent(a.hash.slice(1)))).length,
          links: [...document.querySelectorAll('nav a')].map(a=>a.getAttribute('href')),
          local_scripts: [...document.scripts].filter(s=>s.src).map(s=>s.getAttribute('src'))
        }))()""")
        result["page"] = page.name
        result["failed_resources"] = [
            ev["params"]["errorText"]
            for ev in tab.events
            if ev.get("method") == "Network.loadingFailed"
        ]
        if (
            not result["formulas"]
            or result["math_errors"]
            or result["broken_figures"]
            or result["broken_fragments"]
            or result["failed_resources"]
            or "index.html" not in result["links"]
        ):
            raise ValueError(f"Rendering check failed: {result}")
        pages.append(result)
    # Test a narrow reading viewport on the longest mathematical chapter.
    tab.call(
        "Emulation.setDeviceMetricsOverride",
        width=390,
        height=844,
        deviceScaleFactor=1,
        mobile=False,
    )
    tab.navigate((book / filtered[0]).as_uri())
    tab.evaluate("MathJax.startup.promise.then(() => true)")
    width = tab.evaluate("({viewport:innerWidth, content:document.documentElement.scrollWidth})")
    if width["content"] > width["viewport"] + 1:
        raise ValueError(f"Chapter overflows narrow viewport: {width}")
    return {
        "browser": tab.call("Browser.getVersion")["product"],
        "reading_mode": "local file",
        "http_and_https_blocked": True,
        "index_search": filtered,
        "mobile_width": width,
        "chapters": pages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", help="path to a Chrome/Chromium executable")
    parser.add_argument("--book", type=Path, default=ROOT / "book")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/browser.json")
    args = parser.parse_args()
    browser = args.browser or shutil.which("chromium") or shutil.which("google-chrome")
    if not browser:
        parser.error("pass --browser with the path to a locally installed Chromium browser")
    with tempfile.TemporaryDirectory(prefix="cml-chrome-") as profile:
        process = subprocess.Popen(
            [
                browser,
                "--headless",
                "--disable-background-networking",
                "--no-first-run",
                "--disable-extensions",
                "--disable-sync",
                "--no-default-browser-check",
                "--remote-debugging-address=127.0.0.1",
                "--remote-debugging-port=0",
                f"--user-data-dir={profile}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        tab = None
        try:
            port_file = Path(profile) / "DevToolsActivePort"
            deadline = time.monotonic() + 25
            while not port_file.exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(
                        "the isolated headless browser did not open its debugging port"
                    )
                time.sleep(0.1)
            port = port_file.read_text().splitlines()[0]
            with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=10) as response:
                targets = json.load(response)
            tab = Tab(next(t["webSocketDebuggerUrl"] for t in targets if t["type"] == "page"))
            report = check(tab, args.book.resolve())
        finally:
            if tab:
                tab.ws.close()
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"{report['browser']}: {len(report['chapters'])} chapters rendered, search and narrow viewport passed"
    )


if __name__ == "__main__":
    main()
