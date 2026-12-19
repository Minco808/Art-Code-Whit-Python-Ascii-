"""
binary_tunnel.py  -  a 3 second, perfectly looping video:
an endless tunnel of 0s and 1s flying at you, where every "pixel" is a letter of Python code.

How it works
  1. A procedural tunnel picture is computed with numpy (marble walls, black hole, glowing
     halo, dark spokes) and a swarm of big/small 0 and 1 digits flies outwards from the hole.
  2. A page of Python code is drawn once as a big text image and scrolls upwards.
  3. Picture x code: the code letters are only visible where the picture is bright, so the
     tunnel and the digits are "painted" with real code letters.
  4. Everything is periodic in time (same sine frequencies, digits that travel exactly one
     lap, code that scrolls exactly one page), so the last frame flows into the first one.

Install:  python -m pip install numpy pillow imageio-ffmpeg
Run:      python binary_tunnel.py
Result:   binary_tunnel.mp4  and  binary_tunnel.html  (a page that plays it forever)
"""
import base64
import math
import os
import random
import re
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 720, 1078                  # picture size
CW, CH = 6, 11                    # one code letter = 6 x 11 pixels
COLS, LINES = W // CW, 32         # 120 letters per line, the code page repeats every 32 lines
FPS, SECONDS = 30, 3.0
N = int(FPS * SECONDS)            # 90 frames
T = SECONDS
CX, CY = W * 0.5, H * 0.49        # the middle of the tunnel
RH = 0.176 * W                    # radius of the black hole
GAIN = 1.45                       # brightness of the letters


# ------------------------------------------------------------------ fonts
def font(size):
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "LiberationMono-Regular.ttf", "Menlo.ttc", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


# ------------------------------------------------------------------ the page of python code
KW = {"def", "class", "for", "while", "if", "else", "elif", "return", "import", "in", "and", "or", "yield",
      "lambda", "assert", "not", "from", "as", "True", "False", "None", "print", "with", "try", "except"}
C_DEF, C_KW, C_NUM, C_STR, C_COM = (0.93, 0.95, 1.0), (0.45, 0.78, 1.0), (0.65, 1.0, 0.75), (1.0, 0.78, 0.5), (0.62, 0.70, 0.85)
TEMPL = [
    "for i in range({a}): bits = bin(i ^ {b})[2:].zfill({c}); out.append(int(bits, 2) >> {d})",
    "while True: x = (x << 1 | {bit}) & 0x{h}; y = x ^ (y >> {d}); yield x, y",
    "def tunnel_{a}(z, t): return math.sin(z * {d} - t) * math.exp(-z / {c}) + {a} % {b}",
    "if n & {b}: stack.append(('1', n)) else: stack.append(('0', -n))",
    "import numpy as np, itertools, math, random, time",
    "class Wormhole{a}(object): def __init__(self, r={c}.{d}, depth={b}): self.r, self.depth = r, depth",
    "print(f'{n:064b}', end='\\r'); time.sleep(0.{d}); n = (n + {b}) % 2 ** 64",
    "assert 0 < len(bits) <= {b}, 'the loop never ends'",
    "frame = np.roll(frame, {d}, axis=0) ^ np.frombuffer(bits.encode(), dtype=np.uint8)",
    "for z in itertools.count({a}): depth = 1 / (z + {d}); r = depth * {c}; yield r",
    "data = [int(c) for c in format(seed ^ {b}, '0{c}b')]  # 0 and 1 forever",
    "result = sum(1 for bit in bits if bit == '1') / {c}.0 if bits else {bit}",
    "from itertools import cycle, islice; ring = cycle('01'); word = ''.join(islice(ring, {c}))",
    "def next_state(s): return ((s << {d}) | (s >> ({c} - {d}))) & 0x{h}",
    "lambda z: (z * {a} + {b}) % {c} if z else {bit}",
    "while not done: step += {d}; done = step > 10 ** {d} and False  # to infinity",
]


def make_code(seed=7):
    rng = random.Random(seed)
    lines = []
    for _ in range(LINES):
        s = rng.choice(TEMPL).replace("{n:064b}", "@@")
        s = s.format(a=rng.randint(2, 99), b=rng.randint(2, 255), c=rng.randint(2, 64), d=rng.randint(1, 9),
                     h="%02x" % rng.randint(0, 255), bit=rng.randint(0, 1)).replace("@@", "{n:064b}")
        s = (" " * rng.choice([0, 0, 4, 4, 8, 12]) + s)[:COLS]
        room = COLS - len(s) - 4
        if room > 0:                              # fill the line with a comment made of 0 and 1
            s += "  # " + "".join(rng.choice("01") if k % 9 != 8 else " " for k in range(room))
        lines.append(s.ljust(COLS)[:COLS])
    return lines


def colorize(line):
    cols = [C_DEF] * len(line)

    def paint(rx, c):
        for m in re.finditer(rx, line):
            for i in range(m.start(), m.end()):
                cols[i] = c
    paint(r"\b\d+\b", C_NUM)
    for m in re.finditer(r"[A-Za-z_]+", line):
        if m.group() in KW:
            for i in range(m.start(), m.end()):
                cols[i] = C_KW
    paint(r"'[^']*'", C_STR)
    paint(r"#.*$", C_COM)
    return cols


def make_code_canvas():
    lines = make_code()
    f = font(10)
    img = Image.new("L", (W, LINES * CH), 0)
    d = ImageDraw.Draw(img)
    for r, line in enumerate(lines):
        for c, ch in enumerate(line):
            if ch != " ":
                d.text((c * CW, r * CH), ch, font=f, fill=255)
    alpha = np.asarray(img, np.float32) / 255
    col = np.array([colorize(l) for l in lines], np.float32)          # (LINES, COLS, 3)
    col = np.repeat(np.repeat(col, CH, axis=0), CW, axis=1)           # (LINES*CH, W, 3)
    return alpha, col


# ------------------------------------------------------------------ the tunnel picture
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
DX, DY = xx - CX, yy - CY
R = np.hypot(DX, DY) + 1e-3
TH = np.arctan2(DY, DX)
LR = np.log(R / RH)


def sstep(a, b, x):
    k = np.clip((x - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


RHE = RH * (1 + 0.07 * np.sin(5 * TH + 1.0) + 0.04 * np.sin(9 * TH))       # a slightly uneven hole
HOLE = sstep(0.9 * RHE, 1.12 * RHE, R)
SPOKES = np.ones_like(R)                                                    # dark seams of the tunnel
for a in (0.25, 0.9, 1.45, 2.15, 2.8, 3.55, 4.15, 4.85, 5.55):
    d = np.abs((TH - a + np.pi) % (2 * np.pi) - np.pi)
    SPOKES *= 1 - 0.97 * np.exp(-(d / 0.011) ** 2) * sstep(RH * 0.95, RH * 1.1, R)


def walls(t):
    """marble walls flowing towards you. Only whole numbers of waves per loop -> seamless."""
    w = 2 * np.pi * t / T
    w1 = np.sin(2 * TH + 3.1 * LR - w + 0.7)
    w2 = np.sin(3 * TH - 2.3 * LR - 2 * w)
    marble = 0.5 + 0.5 * np.sin(5.5 * LR - w + 2.1 * w1 + 1.5 * w2)
    streak = 0.55 + 0.45 * np.sin(22 * TH + 4 * w1)
    cloud = 0.5 + 0.5 * np.sin(7 * TH + 4.0 * LR - w + 1.3 * w2)
    base = 0.015 + 0.62 * marble ** 2.6 * (0.45 + 0.55 * streak)
    gain = 0.55 + 0.45 * sstep(RH, 3 * RH, R)
    halo = np.exp(-((R - 1.28 * RH) / (0.22 * RH)) ** 2) * (0.55 + 0.45 * cloud)
    L = (base * gain + 1.1 * halo) * HOLE * SPOKES
    tw = (0.5 + 0.5 * np.sin(3 * TH + 2.0 * LR - w))[..., None]
    tint = np.array([0.80, 0.86, 1.0], np.float32) * (1 - tw) + np.array([1.0, 0.94, 0.80], np.float32) * tw
    return L[..., None] * tint


# ------------------------------------------------------------------ flying 0 / 1 / spiral
def glyph_mask(ch):
    img = Image.new("L", (460, 600), 0)
    ImageDraw.Draw(img).text((230, 300), ch, font=font(400), fill=255, anchor="mm", stroke_width=16, stroke_fill=255)
    return img.crop(img.getbbox())


def spiral_mask():
    img = Image.new("L", (400, 400), 0)
    pts = [(200 + 190 * (a / (6 * math.pi)) * math.cos(a), 200 + 190 * (a / (6 * math.pi)) * math.sin(a))
           for a in np.linspace(0, 6 * math.pi, 400)]
    ImageDraw.Draw(img).line(pts, fill=255, width=14, joint="curve")
    return img


MASKS = {0: glyph_mask("0"), 1: glyph_mask("1"), 2: spiral_mask()}


def make_particles():
    rng = random.Random(3)
    ps = []
    for pop, n, r_end, smin, smax in ((0, 26, 820, 0.9, 1.5), (1, 150, 330, 0.55, 0.95)):
        for i in range(n):
            kind = rng.choice([0, 0, 0, 1, 1, 1, 1, 2]) if pop == 0 else rng.choice([0, 1])
            if pop == 0 and i < 2:
                kind = 2
            ps.append(dict(kind=kind, ang=rng.uniform(0, 2 * math.pi), r0=RH * rng.uniform(1.0, 1.5),
                           r_end=r_end * rng.uniform(0.85, 1.15), u=rng.random(), size=rng.uniform(smin, smax), trail=(pop == 0)))
    return ps


PARTICLES = make_particles()


def stamp(canvas, mask, cx, cy, h, alpha):
    mw, mh = mask.size
    h = int(h)
    w = int(h * mw / mh)
    if w < 2 or h < 2 or alpha < 0.02:
        return
    m = np.asarray(mask.resize((w, h), Image.BILINEAR), np.float32) / 255 * alpha
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    ax0, ay0, ax1, ay1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if ax0 >= ax1 or ay0 >= ay1:
        return
    region = canvas[ay0:ay1, ax0:ax1]
    np.maximum(region, m[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0], out=region)


def digits(t):
    """every digit travels exactly one lap during the 3 seconds, so it loops perfectly"""
    canvas = np.zeros((H, W), np.float32)
    for P in PARTICLES:
        for dp, wgt in (((0, 1.0), (0.012, 0.5), (0.024, 0.25)) if P["trail"] else ((0, 1.0),)):   # little motion blur
            p = (P["u"] + t / T - dp) % 1.0
            r = P["r0"] * (P["r_end"] / P["r0"]) ** p
            a = P["ang"] + 0.6 * p
            h = (0.00035 * r * r + 0.04 * r) * P["size"] * (1.3 if P["kind"] == 2 else 1.0)
            fade = sstep(0, 0.08, p) * (1 if P["trail"] else 1 - sstep(0.8, 1.0, p))
            stamp(canvas, MASKS[P["kind"]], CX + r * math.cos(a), CY + r * math.sin(a), h, wgt * fade)
    return canvas


# ------------------------------------------------------------------ one frame
AL, CC = make_code_canvas()
HC = AL.shape[0]


def frame(k):
    t = k * T / N
    idx = (np.arange(H) + int(round(t / T * HC))) % HC               # the code page scrolls up by exactly one page
    letters = AL[idx][..., None]
    dig = digits(t)[..., None] * np.array([0.93, 0.98, 1.0], np.float32) * 1.3
    img = (walls(t) * (0.05 + 0.95 * letters) + dig * (0.42 + 0.58 * letters)) * (0.55 + 0.45 * CC[idx]) * GAIN
    u8 = Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))
    g1 = np.asarray(u8.filter(ImageFilter.GaussianBlur(3)), np.float32)
    g2 = np.asarray(u8.reduce(4).filter(ImageFilter.GaussianBlur(5)).resize((W, H), Image.BILINEAR), np.float32)
    return np.clip(np.asarray(u8, np.float32) + 0.45 * g1 + 0.6 * g2, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ video + html
def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "binary_tunnel.mp4"
    ff = find_ffmpeg()
    if not ff:
        sys.exit("ffmpeg not found. Run:  python -m pip install imageio-ffmpeg   and try again.")
    cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H), "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(N):
        p.stdin.write(frame(k).tobytes())
        print("\rframe %d / %d" % (k + 1, N), end="", flush=True)
    p.stdin.close()
    p.wait()
    print("\nsaved", out)
    html = os.path.splitext(out)[0] + ".html"
    src = "data:video/mp4;base64," + base64.b64encode(open(out, "rb").read()).decode()
    page = ("<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>Binary tunnel</title><style>html,body{margin:0;height:100%;background:#000}"
            "video{width:100%;height:100%;object-fit:contain;display:block}</style>"
            "<video src='" + src + "' autoplay loop muted playsinline></video>")
    open(html, "w", encoding="utf-8").write(page)
    print("saved", html)


if __name__ == "__main__":
    main()
