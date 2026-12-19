"""
ocular_scan.py  -  a pixel eye on a green terminal screen.

  * the pupil follows your mouse (move the mouse over the window)
  * the eye blinks every 3 seconds, forever
  * when you stop moving the mouse for 4 seconds the eye looks around by itself
  * dithered pixels, green targeting grid, ID text, scrolling assembly code, CRT scanlines

Install:  python -m pip install pygame-ce numpy
Run:      python ocular_scan.py
Keys:     ESC quit | F fullscreen | resize the window freely
Test:     python ocular_scan.py --shot out.png --at 2880 --mouse 850,420
"""
import math
import os
import sys
import time

import numpy as np

# Virtual design resolution: the original 16:9 composition is preserved.
W, H = 256, 144
S = 4
CW, CH = W * S, H * S
EX, EY = round(W * .43), round(H * .5)   # centre of the eye
A, HU, HL, RI = W * .34, 46, 30, 34   # half width, upper lid, lower lid, iris radius
PERIOD, BLINK = 3000, 260             # blink every 3000 ms, one blink lasts 260 ms
GREEN = (57, 255, 122)
ON, OFF = (200, 255, 186), (6, 10, 5)  # the two colours of the dither

CODE = ["CenterScreen proc hwnd:HWND", "LOCAL DigHight:DWORD", "LOCAL DigWidth:DWORD", "  LOCAL DigRect:RECT",
        "  LOCAL DesktopRect:RECT", "invoke GetWindowRect,", "  hwnd,ADDR DigRect", "  invoke GetDesktopWindow",
        "    mov hwnd,eax", "invoke GetWindowRect,", "  eax,ADDR DesktopRect", "  push 0", "mov eax,DigRect.right",
        "  sub eax,DigRect.left", "    mov DigWidth,eax", "mov eax,DigRect.bottom", "  sub eax,DigRect.top",
        "    mov DigHight,eax", "mov eax,DesktopRect.right", "  shr eax,1", "pop ebx", "invoke MoveWindow,hwnd,",
        "  eax,ebx,DigWidth,", "  DigHight,TRUE", "ret", "CenterScreen endp", "", "call HeapAlloc", "  cmp eax,0",
        "    jz @fail"]


def clamp(v, a, b):
    return min(b, max(a, v))


# ------------------------------------------------------------------ the eye as numbers
Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
NOISE = (np.random.default_rng(1).random((H, W)).astype(np.float32) - .5) * .05


def bayer(n):
    m = np.array([[0]])
    while len(m) < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + .5) / (n * n)


BAYER = np.tile(bayer(8), (H // 8 + 1, W // 8 + 1))[:H, :W].astype(np.float32)


def openness(now):
    """1 = eye open, 0 = closed. One quick blink at the end of every 3 seconds."""
    ph = now % PERIOD
    if ph < PERIOD - BLINK:
        return 1.0
    u = (ph - (PERIOD - BLINK)) / BLINK
    u = u / .35 * .5 if u < .35 else .5 + (u - .35) / .65 * .5     # closes fast, opens slowly
    return 1 - math.sin(math.pi * u) ** 1.2


def eye_luminance(o, ox, oy, now):
    """brightness 0..1 of every pixel: sclera, iris with fibres, pupil, lids, lashes, skin"""
    IX, IY = EX + ox, EY + oy                      # iris centre
    PX, PY = IX + ox * .2, IY + oy * .2            # the pupil moves a little more than the iris
    RP = 14 + 1.6 * math.sin(now / 900)            # the pupil breathes
    u = (X - EX) / A
    au = np.abs(u)
    k = np.maximum(0, 1 - u * u)
    mid = EY + 4 * u
    top = mid - o * HU * k ** .8                   # upper lid
    bot = mid + o * HL * k ** .9                   # lower lid
    inside = (au < 1) & (Y > top) & (Y < bot)

    t = (Y - top) / (bot - top + 1e-6)
    lid = np.minimum(1, (Y - top) / 11)
    L_in = (.6 + .4 * (1 - np.abs(t - .55) * 1.3)) * (1 - .5 * au ** 3)
    dx, dy = X - IX, Y - IY
    d = np.hypot(dx, dy)
    a = np.arctan2(dy, dx)
    iris = .2 + .32 * (.5 + .5 * np.sin(a * 26 + np.sin(a * 5) * 2)) * (.4 + d / RI)
    iris = np.where(d > RI * .82, iris * .4, iris)                               # dark ring
    iris = np.where((X - PX) ** 2 + (Y - PY) ** 2 < RP * RP, .02, iris)         # pupil
    iris = np.where((X - PX + 8) ** 2 + (Y - PY + 8) ** 2 < 10, 1.0, iris)      # shine
    L_in = np.where(d < RI, iris, L_in)
    L_in = L_in * (.3 + .7 * lid)                                                # shadow of the upper lid
    L_in = np.where(bot - Y < 1.6, np.maximum(L_in, .8), L_in)
    L_in = np.where(Y - top < 1.4, .02, L_in)                                    # black lid line

    e = np.where(au < 1, np.where(Y < mid, top - Y, Y - bot), np.hypot((au - 1) * A, Y - mid))   # distance to the opening
    L_out = .04 + .2 * np.exp(-e / 9)
    L_out = np.where(e < 1.6, .02, L_out)
    up = Y < mid
    lash = .55 + .45 * (.5 + .5 * np.sin(X * 2.3 + np.sin(Y * .2) * 2))
    L_out = np.where(up & (e < 10), L_out * lash, L_out)                         # eyelashes
    L_out = L_out + np.where(up, .17 * np.exp(-((e - 17) / 2.4) ** 2), 0)        # fold of the lid
    L_out = L_out * (.2 + .8 * np.exp(-e / 70)) + NOISE
    return np.where(inside, L_in, L_out)


def eye_pixels(o, ox, oy, now):
    on = eye_luminance(o, ox, oy, now) > BAYER                                   # ordered dithering
    rgb = np.where(on[..., None], np.array(ON, np.uint8), np.array(OFF, np.uint8))
    return rgb.astype(np.uint8)


# ------------------------------------------------------------------ the screen
def main():
    args = sys.argv[1:]
    shot = args[args.index("--shot") + 1] if "--shot" in args else None
    if shot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame as pg
    pg.init()

    # Start at a comfortable size for the current monitor (never larger than
    # the original 1024x576 design). The window can also be resized manually.
    info = pg.display.Info()
    max_w = max(320, int(info.current_w * 0.80))
    max_h = max(180, int(info.current_h * 0.80))
    start_scale = min(1.0, max_w / CW, max_h / CH)
    window_size = (max(1, int(CW * start_scale)), max(1, int(CH * start_scale)))
    screen = pg.display.set_mode(window_size, pg.RESIZABLE)
    pg.display.set_caption("Ocular scan  -  drag a corner to resize | F fullscreen | ESC quit")

    # Everything is drawn on this fixed virtual canvas. It is then fitted
    # into the real window, so text, HUD, eye and effects all scale together.
    canvas = pg.Surface((CW, CH))
    small = pg.Surface((W, H))

    def mono(size):
        return pg.font.SysFont("couriernew,consolas,dejavusansmono,liberationmono,monospace", size)
    f1, f2 = mono(max(9, int(CW * .026))), mono(max(7, int(CW * .0145)))
    code_surf = [f2.render(s, True, GREEN) for s in CODE]
    l2 = f2.get_height() * 1.05

    grid = pg.Surface((CW, CH), pg.SRCALPHA)                  # dark lines between the big pixels
    for i in range(0, CW, S):
        pg.draw.line(grid, (0, 0, 0, 158), (i, 0), (i, CH))
    for j in range(0, CH, S):
        pg.draw.line(grid, (0, 0, 0, 158), (0, j), (CW, j))
    yy, xx = np.mgrid[0:CH, 0:CW]
    r = np.sqrt(((xx - CW / 2) / (CW / 2)) ** 2 + ((yy - CH / 2) / (CH / 2)) ** 2)
    alpha = np.clip((r - .55) / .45, 0, 1) * 165 + (yy % 3 == 0) * 50                # vignette + scanlines
    crt = pg.Surface((CW, CH), pg.SRCALPHA)
    pg.surfarray.pixels3d(crt)[:] = 0
    pg.surfarray.pixels_alpha(crt)[:] = np.clip(alpha, 0, 255).astype(np.uint8).T
    hud = pg.Surface((CW, CH), pg.SRCALPHA)

    st = dict(ox=0.0, oy=0.0, hx=float(EX), hy=float(EY), last_pos=None, last_move=-1e9)

    def draw(now, tgx, tgy):
        o = openness(now)
        small_arr = eye_pixels(o, st["ox"], st["oy"], now)
        pg.surfarray.blit_array(small, small_arr.transpose(1, 0, 2))
        pg.transform.scale(small, (CW, CH), canvas)
        canvas.blit(grid, (0, 0))

        # green targeting grid + ring that follow the iris
        hud.fill((0, 0, 0, 0))
        cx, cy, cell = st["hx"] * S, st["hy"] * S, CW * .044
        gx0, gy0 = cx - 3.5 * cell, cy - 3 * cell
        for i in range(8):
            pg.draw.line(hud, (*GREEN, 215), (gx0 + i * cell, gy0), (gx0 + i * cell, gy0 + 6 * cell))
        for j in range(7):
            pg.draw.line(hud, (*GREEN, 215), (gx0, gy0 + j * cell), (gx0 + 7 * cell, gy0 + j * cell))
        hud.fill((0, 0, 0, 0), (gx0 - 1, gy0 - 1, cell + 2, cell + 2))                       # cut two corners
        hud.fill((0, 0, 0, 0), (gx0 + 6 * cell - 1, gy0 + 5 * cell - 1, cell + 3, cell + 3))
        pg.draw.rect(hud, (*GREEN, 215), (gx0 + 7 * cell, cy - .5 * cell, cell * .9, cell), 1)
        rad = RI * S * 1.25
        for k in range(0, 64, 2):                                                           # dashed ring that turns
            a0 = k / 64 * 2 * math.pi + now * .0003
            a1 = a0 + 2 * math.pi / 64 * 1.2
            pg.draw.line(hud, (*GREEN, 230), (cx + rad * math.cos(a0), cy + rad * math.sin(a0)),
                         (cx + rad * math.cos(a1), cy + rad * math.sin(a1)), 2)
        canvas.blit(hud, (0, 0))

        # ID text (bottom left)
        cursor = "_" if (now // 500) % 2 else ""
        for i, t in enumerate(["ID>85583035-13", "DOB>15/08/2059", "Class> C", "Status> Ready for disposal" + cursor]):
            canvas.blit(f1.render(t, True, GREEN), (CW * .07, CH * .66 + i * f1.get_height() * 1.1))

        # assembly code scrolling up, forever (right side)
        x0, y0, y1 = CW * .715, CH * .11, CH * .97
        total = len(CODE) * l2
        off = (now / 1000 * 1.6 * l2) % total
        canvas.set_clip((int(x0) - 4, int(y0), CW, int(y1 - y0)))
        for i in range(len(CODE) * 2):
            y = y0 + i * l2 - off
            fade = min(1, (y - y0) / (l2 * 3), (y1 - y) / (l2 * 3))
            if fade > 0:
                s = code_surf[i % len(CODE)]
                s.set_alpha(int(230 * fade))
                canvas.blit(s, (x0, y))
        canvas.set_clip(None)

        # little panel in the corner
        for rc in ((CW * .865, CH * .025, CW * .06, CH * .05), (CW * .935, CH * .025, CW * .05, CH * .05), (CW * .865, CH * .085, CW * .12, CH * .03)):
            pg.draw.rect(canvas, GREEN, rc, 1)
        pg.draw.rect(canvas, GREEN, (CW * .87, CH * .09, CW * .11 * (.5 + .5 * math.sin(now / 350)), CH * .02))
        pg.draw.rect(canvas, GREEN, (CW * .94, CH * .03, CW * .04 * (.5 + .5 * math.sin(now / 230)), CH * .04))
        canvas.blit(crt, (0, 0))

    def fitted_rect():
        """Return the centered 16:9 canvas rectangle inside the window."""
        win_w, win_h = screen.get_size()
        scale = min(win_w / CW, win_h / CH)
        draw_w = max(1, int(CW * scale))
        draw_h = max(1, int(CH * scale))
        return pg.Rect((win_w - draw_w) // 2, (win_h - draw_h) // 2, draw_w, draw_h)

    def present():
        """Scale the complete composition to the current window size."""
        rect = fitted_rect()
        screen.fill((0, 0, 0))
        scaled = pg.transform.scale(canvas, rect.size)  # nearest-neighbour keeps the pixel look
        screen.blit(scaled, rect.topleft)
        pg.display.flip()

    def mouse_on_canvas():
        """Convert real window mouse coordinates to virtual canvas coordinates."""
        mx, my = pg.mouse.get_pos()
        rect = fitted_rect()
        return ((mx - rect.x) * CW / rect.width,
                (my - rect.y) * CH / rect.height)

    def gaze(mx, my):
        return clamp((mx - EX * S) / (CW * .3), -1, 1), clamp((my - EY * S) / (CH * .3), -1, 1)

    if shot:                                                  # one picture for testing
        at = float(args[args.index("--at") + 1]) if "--at" in args else 1500
        mx, my = (map(float, args[args.index("--mouse") + 1].split(","))) if "--mouse" in args else (CW / 2, CH / 2)
        gx, gy = gaze(mx, my)
        st["ox"], st["oy"] = gx * 30, gy * 15
        st["hx"], st["hy"] = EX + st["ox"], EY + st["oy"]
        draw(at, gx, gy)
        pg.image.save(canvas, shot)
        return

    clock, t0, fullscreen = pg.time.Clock(), pg.time.get_ticks(), False
    while True:
        dt = clock.tick(60) / 1000
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                return
            if e.type == pg.VIDEORESIZE:
                screen = pg.display.set_mode(e.size, pg.RESIZABLE)
            if e.type == pg.KEYDOWN and e.key == pg.K_f:
                pg.display.toggle_fullscreen()
                screen = pg.display.get_surface()
        now = pg.time.get_ticks() - t0
        pos = mouse_on_canvas()
        if pos != st["last_pos"]:
            st["last_pos"], st["last_move"] = pos, now
        if now - st["last_move"] > 4000:                       # idle: the eye wanders by itself
            tgx, tgy = .55 * math.sin(now / 1700), .35 * math.cos(now / 2300)
        else:
            tgx, tgy = gaze(*pos)
        k1, k2 = 1 - math.exp(-dt * 11), 1 - math.exp(-dt * 7.5)
        st["ox"] += (tgx * 30 - st["ox"]) * k1
        st["oy"] += (tgy * 15 - st["oy"]) * k1
        st["hx"] += (EX + st["ox"] - st["hx"]) * k2
        st["hy"] += (EY + st["oy"] - st["hy"]) * k2
        draw(now, tgx, tgy)
        present()
        if int(now / 1000) != int((now - dt * 1000) / 1000):
            pg.display.set_caption("Ocular scan  -  %d fps" % clock.get_fps())


if __name__ == "__main__":
    main()
