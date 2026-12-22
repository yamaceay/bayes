# /// script
# requires-python = ">=3.12"
# dependencies = ["playwright>=1.50"]
# ///
"""Record the README demo from the real playground.

    uv run scripts/record_demo.py                       # docs/demo.gif
    uv run scripts/record_demo.py --mp4 build/demo.mp4  # and a video with an end card

Needs ffmpeg, a network connection (the playground loads Pyodide) and a
browser: Google Chrome, or `uvx playwright install chromium`.

Nothing is filmed in real time: each distinct frame is captured once and held
as long as the story needs. The numbers in the captions are read from the page.
"""
import argparse
import functools
import http.server
import pathlib
import subprocess
import sys
import tempfile
import threading
import time

from playwright.sync_api import Error, sync_playwright

ROOT = pathlib.Path(__file__).resolve().parent.parent
WIDTH, HEIGHT, BAR = 1016, 548, 52
TICK = 0.04   # seconds per animation frame

GRID = [['CodeBroken', 'FlakyTest', 'RunnerUnhealthy'],
        ['DiffTouchesCode', 'TestFailed', 'OtherJobsFailing'],
        ['FailsLocally', 'PassesOnRetry', 'FlakedBefore']]

# (what to click, caption, seconds to hold). A state is "Variable=state", a
# bare name opens the side panel, None is the opening shot. {Variable=state}
# in a caption becomes the probability on screen.
STORY = [
    (None, "Your CI just went red. Broken code, or a flaky test?", 1.6),
    ('TestFailed=yes', "The test failed: broken code is now at {CodeBroken=yes}", 1.8),
    ('CodeBroken', "What should you check next? bayesq ranks the clues", 2.2),
    ('PassesOnRetry=yes', "It passes on retry: broken code drops to {CodeBroken=yes}", 1.8),
    ('FlakedBefore=yes', "It has flaked before: flaky test, {FlakyTest=yes}", 1.8),
    ('FlakyTest', "Why? Each clue's share of the evidence", 3.0),
]

# Presentation only: hide what the story doesn't use, add a caption and cursor.
CSS = f"""
header.top, .left, .mode-note, .ghost, tspan.alt {{ display: none !important; }}
.workspace {{ grid-template-columns: 716px 300px !important; }}
.workspace > section {{ overflow: hidden !important; }}
.right {{ grid-column: auto !important; border-top: none !important;
  border-left: 1px solid var(--line) !important; }}   /* beside the graph, also when narrow */
body.play {{ height: {HEIGHT - BAR}px !important; overflow: hidden !important; }}
#panel h3:nth-of-type(n+4), #panel h3:nth-of-type(n+4) ~ * {{ display: none; }}
#demo-caption {{ position: fixed; inset: auto 0 0 0; height: {BAR}px; z-index: 9; display: flex;
  align-items: center; justify-content: space-between; padding: 0 20px; background: #171c26;
  color: #fff; font: 600 20px var(--sans); }}
#demo-caption b {{ color: #8aa2ff; }}
#demo-cursor {{ position: fixed; z-index: 10; left: 0; top: 0; pointer-events: none; }}
#demo-ring {{ position: fixed; z-index: 9; border: 2px solid var(--accent); border-radius: 50%;
  transform: translate(-50%, -50%); pointer-events: none; }}
#demo-end {{ position: fixed; inset: 0; z-index: 11; background: var(--paper); display: flex;
  flex-direction: column; align-items: center; justify-content: center; gap: 18px; font: 20px var(--sans); }}
#demo-end h1 {{ font-size: 60px; margin: 0; }}
#demo-end code {{ background: #171c26; color: #fff; padding: 12px 22px; border-radius: 10px; font-size: 22px; }}
#demo-end a {{ color: var(--accent); }}
"""

SETUP = """(grid) => {
  grid.forEach((row, r) => row.forEach((v, c) => {
    S.size[v].w = 205;
    S.pos[v] = { x: 10 + c * 225, y: 6 + r * 128 };
  }));
  render();
  document.body.insertAdjacentHTML('beforeend', `
    <div id="demo-caption"><span></span><b>bayesq</b></div>
    <div id="demo-ring" hidden></div>
    <svg id="demo-cursor" width="22" height="26" viewBox="0 0 22 26"><path d="M2 2v18l5-4 3 7 3-1-3-7h7z"
      fill="#111" stroke="#fff" stroke-width="1.5"/></svg>`);
}"""

END_CARD = """() => document.body.insertAdjacentHTML('beforeend', `<div id="demo-end">
  <h1>bayesq</h1><div>Bayesian networks you can read, question and explain</div>
  <code>pip install bayesq</code><a>yamaceay.github.io/bayes</a></div>`)"""

BAR_WIDTHS = "() => [...document.querySelectorAll('#graph rect.bar')].map((r) => +r.getAttribute('width'))"
SET_BARS = """(ws) => document.querySelectorAll('#graph rect.bar').forEach((r, i) => {
  r.style.transition = 'none'; r.setAttribute('width', ws[i]); })"""


def ease(t):
    return t * t * (3 - 2 * t)


class Recorder:
    def __init__(self, page, folder):
        self.page, self.folder = page, folder
        self.frames = []   # (file, seconds)
        self.at = (560, 440)

    def shoot(self, seconds=TICK):
        path = self.folder / f"{len(self.frames):04}.png"
        self.page.screenshot(path=path)
        self.frames.append((path, seconds))

    def caption(self, text):
        self.page.evaluate("(t) => { document.querySelector('#demo-caption span').textContent = t; }", text)

    def cursor(self, x, y):
        self.page.mouse.move(x, y)
        self.page.evaluate("([x, y]) => { document.getElementById('demo-cursor').style.transform"
                           " = `translate(${x - 2}px, ${y - 2}px)`; }", [x, y])

    def glide(self, x, y, steps=9):
        x0, y0 = self.at
        for i in range(1, steps + 1):
            t = ease(i / steps)
            self.cursor(x0 + (x - x0) * t, y0 + (y - y0) * t)
            self.shoot()
        self.at = (x, y)

    def ring(self, size):
        self.page.evaluate("""([x, y, d]) => { const r = document.getElementById('demo-ring');
            r.hidden = !d; r.style.cssText = `left:${x}px;top:${y}px;width:${d}px;height:${d}px`; }""",
                           [*self.at, size])

    def target(self, what):
        variable, _, state = what.partition('=')
        node = self.page.locator(f'.node[data-var="{variable}"]')
        if state:
            index = self.page.evaluate("([v, s]) => S.info.states[v].indexOf(s)", [variable, state])
            box = node.locator('.state').nth(index).locator('rect.hit').bounding_box()
            return box['x'] + box['width'] * 0.4, box['y'] + box['height'] / 2
        box = node.locator('text.title').bounding_box()
        return box['x'] + box['width'] * 0.6, box['y'] + box['height'] / 2

    def fill(self, caption):
        """Replace {Variable=state} with the probability the page shows."""
        while '{' in caption:
            before, rest = caption.split('{', 1)
            name, after = rest.split('}', 1)
            p = self.page.evaluate("([v, s]) => S.beliefs[v][S.info.states[v].indexOf(s)]", name.split('='))
            caption = f"{before}{p:.0%}{after}"
        return caption

    def step(self, what, caption, hold):
        if what is None:
            self.cursor(*self.at)
            self.caption(self.fill(caption))
            self.shoot(hold)
            return
        self.glide(*self.target(what))
        old = self.page.evaluate(BAR_WIDTHS)
        self.page.mouse.down()
        self.page.mouse.up()
        landed = self.page.evaluate(
            "([v, s]) => s ? S.evidence[v] === S.info.states[v].indexOf(s) : S.focus === v",
            [what.partition('=')[0], what.partition('=')[2]])
        if not landed:
            raise SystemExit(f"the click on {what} did not register: is something covering it?")
        new = self.page.evaluate(BAR_WIDTHS)
        self.caption(self.fill(caption))
        steps = 7
        for i in range(1, steps + 1):   # the bars slide to their new values
            t = ease(i / steps)
            self.page.evaluate(SET_BARS, [a + (b - a) * t for a, b in zip(old, new)])
            self.ring(10 + 4 * i if i < steps else 0)
            self.shoot()
        self.shoot(hold)


def launch(p):
    try:
        return p.chromium.launch(channel='chrome')
    except Error:
        return p.chromium.launch()


def encode(frames, out, folder, options):
    listing = folder / 'frames.txt'
    lines = [f"file '{path}'\nduration {seconds:.2f}\n" for path, seconds in frames]
    listing.write_text(''.join(lines) + f"file '{frames[-1][0]}'\n")   # concat ignores the last duration
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', listing,
                    *options, out], check=True)
    print(f"{out}: {sum(s for _, s in frames):.1f} s, {out.stat().st_size / 1e6:.2f} MB")


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--gif', type=pathlib.Path, default=ROOT / 'docs' / 'demo.gif')
    parser.add_argument('--mp4', type=pathlib.Path, help="also write a video that ends on a title card")
    args = parser.parse_args()
    started = time.monotonic()

    subprocess.run([sys.executable, ROOT / 'site' / 'build.py'], check=True)
    server = http.server.ThreadingHTTPServer(
        ('127.0.0.1', 0), functools.partial(Quiet, directory=ROOT / '_site'))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        folder = pathlib.Path(tmp)
        browser = launch(p)
        page = browser.new_page(viewport={'width': WIDTH, 'height': HEIGHT},
                                device_scale_factor=2, color_scheme='light')
        page.goto(f'http://127.0.0.1:{server.server_port}/playground.html#model=flaky_ci')
        page.wait_for_function("() => S.beliefs", timeout=120_000)
        page.add_style_tag(content=CSS)
        page.evaluate(SETUP, GRID)

        recorder = Recorder(page, folder)
        for step in STORY:
            recorder.step(*step)
        frames = list(recorder.frames)
        if args.mp4:
            page.evaluate(END_CARD)
            recorder.shoot(3.0)
        browser.close()

        encode(frames, args.gif, folder, [
            '-vf', 'scale=1600:-1:flags=lanczos,split[a][b];[a]palettegen=stats_mode=full[p];'
                   '[b][p]paletteuse=dither=none:diff_mode=rectangle',
            '-fps_mode', 'vfr', '-loop', '0'])
        if args.mp4:
            encode(recorder.frames, args.mp4, folder, [
                '-r', '25', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart'])
    print(f"done in {time.monotonic() - started:.0f} s")


if __name__ == '__main__':
    main()
