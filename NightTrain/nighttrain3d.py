"""
Night Train 3D  -  PS2-style snowy night ride, seen from a train cabin window.

A real (software) 3D engine written with numpy + pygame:
  * the world is made of low-poly 3D triangles/quads (hills, mountains, village,
    forest, rails, wires, lamps, a christmas tree...) and a camera moves through it
  * baked lighting (moon + warm window lights), distance fog, painter's-algorithm sorting
  * PS2 look: low resolution, flat-shaded polygons, ordered dithering to a
    limited colour palette, bloom glow, scanlines
  * the music and the wheel sounds are synthesised with numpy too

Install:  python -m pip install pygame-ce numpy
Run:      python nighttrain3d.py

Keys:  ESC quit | M mute | SPACE pause | D dither (off/32/16/8 levels)
       C scanlines on/off | B bloom on/off
Extra: python nighttrain3d.py --shot out.png --at 14   (save one picture and exit)
       python nighttrain3d.py --bench                  (measure speed, no window)
"""
import math
import os
import random
import sys
import time

import numpy as np

# ===================================================================== settings
W, H = 252, 448                       # internal (PS2-like) resolution, portrait 9:16
FOCAL = 0.556 * W                     # camera focal length in pixels
CXS, CYS = W / 2, 0.385 * H           # where the camera looks (centre / horizon)
LOOP, BEAT, SR = 32.0, 0.5, 22050     # ride length (s), beat length (s), audio rate
EYE = 2.4                             # camera height above the snow (m)
FOG = np.array([0.20, 0.25, 0.46])    # fog / horizon colour
AMB = (0.20, 0.23, 0.33)              # moonlit ambient light
KEYC = (0.30, 0.36, 0.52)             # moonlight colour
KEYD = (-0.35, 0.75, -0.35)           # moonlight direction (towards the light)
WARM = (255, 190, 95)
BULB = [(255, 70, 50), (255, 200, 70), (80, 230, 110), (90, 170, 255), (255, 120, 220)]

# ===================================================================== timeline
KEY_T = [0, 8, 14, 18, 26, 29, 32]
KEY_V = [17, 17, 4, 4, 4, 15, 17]


def speed(t):
    """train speed in metres per second at time t of the loop"""
    return np.interp(np.asarray(t, float) % LOOP, KEY_T, KEY_V)


_tt = np.arange(0, LOOP + 1 / 240, 1 / 240)
_dd = np.concatenate([[0], np.cumsum((speed(_tt[:-1]) + speed(_tt[1:])) / 2 / 240)])
TOTAL = float(_dd[-1])                # length of the looping track, metres


def dist(t):
    """metres travelled at time t"""
    return np.interp(np.asarray(t, float) % LOOP, _tt, _dd)


def darkness(t):
    """0 = outside, 1 = inside the tunnel at the end of the loop"""
    return np.interp(np.asarray(t, float) % LOOP, [0, 1.5, 28.8, 30, 32], [1, 0, 0, 1, 1])


def lights_on(t):
    t = t % LOOP
    if t < 2 or t >= 29:
        return 999
    return int(max(0, (t - 18) * 4))


T_CROSS = 11.0                        # the level crossing passes the window at this time
Z_CROSS = float(dist(T_CROSS))
TOWN0, TOWN1 = float(dist(12.5)), float(dist(27.0))


# ===================================================================== terrain
def smooth(e0, e1, x):
    k = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return k * k * (3 - 2 * k)


def ground_y(x, z):
    """height of the snowy ground. Repeats every TOTAL metres along the track."""
    x = np.asarray(x, float)
    z = np.asarray(z, float)
    k = 2 * math.pi / TOTAL
    h = (3.2 * np.sin(k * 3 * z + 0.04 * x + 0.5) * np.cos(0.033 * x + 1.0)
         + 1.7 * np.sin(k * 7 * z + 0.05 * x + 2.0)
         + 0.8 * np.sin(k * 15 * z + 0.11 * x))
    amp = smooth(10, 55, x)
    town = smooth(TOWN0 - 25, TOWN0 + 5, z) * (1 - smooth(TOWN1 - 5, TOWN1 + 25, z))
    amp = amp * (1 - 0.92 * town * (1 - smooth(60, 110, x)))
    return amp * h


def gy(x, z):
    return float(ground_y(x, z))


# ===================================================================== mesh
class Mesh:
    """A pile of flat-coloured quads (triangles are quads with a repeated point)."""

    def __init__(self):
        self.q, self.c, self.e, self.n, self.o, self.b, self.l = [], [], [], [], [], [], []
        self.oc = []

    def obj(self, centre):
        self.oc.append(tuple(centre))
        return len(self.oc) - 1

    def quad(self, pts, color, o, normal=None, outward=None, emit=0.0, bias=0.0, lod=0):
        p = np.array(pts, float)
        if len(p) == 3:
            p = np.vstack([p, p[2:3]])
        cen = p.mean(0)
        if normal is None:
            n = np.cross(p[1] - p[0], p[2] - p[0])
            if np.linalg.norm(n) < 1e-9:
                n = np.cross(p[2] - p[0], p[3] - p[0])
            n = n / (np.linalg.norm(n) + 1e-12)
            if outward is not None and n @ (cen - np.asarray(outward, float)) < 0:
                n = -n
        else:
            n = np.asarray(normal, float)
        self.q.append(p)
        self.c.append(color)
        self.e.append(emit)
        self.n.append(n)
        self.o.append(o)
        self.b.append(bias)
        self.l.append(lod)

    def finish(self, seed=1):
        self.Q = np.array(self.q)                      # (M,4,3)
        self.C = np.array(self.c, float)
        self.E = np.array(self.e, float)
        self.N = np.array(self.n)
        self.O = np.array(self.o)
        self.B = np.array(self.b)
        self.L = np.array(self.l)
        self.OC = np.array(self.oc, float) if self.oc else np.zeros((1, 3))
        self.cen = self.Q.mean(1)
        rng = np.random.default_rng(seed)               # tiny random shade per face = "texture"
        self.C = np.clip(self.C * (1 + 0.07 * rng.standard_normal((len(self.C), 1)) * (1 - self.E[:, None])), 0, 1)


def bake(mesh, amb, key_dir, key_col, plights):
    """Pre-compute the light on every face (moon + point lights)."""
    n, cen = mesh.N, mesh.cen
    kd = np.array(key_dir, float)
    kd /= np.linalg.norm(kd)
    lit = np.array(amb)[None, :] + np.array(key_col)[None, :] * np.clip(n @ kd, 0, 1)[:, None]
    for pos, col, R, I in plights:
        v = np.array(pos, float) - cen
        d = np.linalg.norm(v, axis=1) + 1e-6
        att = np.clip(1 - d / R, 0, 1) ** 2
        ndl = 0.3 + 0.7 * np.clip((n * v).sum(1) / d, 0, 1)
        lit = lit + (att * ndl * I)[:, None] * np.array(col)[None, :]
    k = mesh.E[:, None]
    mesh.lit = mesh.C * k + np.clip(mesh.C * lit, 0, 1) * (1 - k)


def rot(p, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return (p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c)


def make_T(pos, yaw=0.0):
    def T(p):
        r = rot(p, yaw)
        return (r[0] + pos[0], r[1] + pos[1], r[2] + pos[2])
    return T


def box(M, o, mn, mx, col, T, skip=(), bias=0.0, emit=0.0, lod=0, topcol=None):
    x0, y0, z0 = mn
    x1, y1, z1 = mx
    c = T(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    v = lambda x, y, z: T((x, y, z))
    faces = {
        "py": ([v(x0, y1, z0), v(x1, y1, z0), v(x1, y1, z1), v(x0, y1, z1)], topcol or col),
        "px": ([v(x1, y0, z0), v(x1, y0, z1), v(x1, y1, z1), v(x1, y1, z0)], col),
        "nx": ([v(x0, y0, z0), v(x0, y0, z1), v(x0, y1, z1), v(x0, y1, z0)], col),
        "pz": ([v(x0, y0, z1), v(x1, y0, z1), v(x1, y1, z1), v(x0, y1, z1)], col),
        "nz": ([v(x0, y0, z0), v(x1, y0, z0), v(x1, y1, z0), v(x0, y1, z0)], col),
    }
    for k, (pts, cc) in faces.items():
        if k not in skip:
            M.quad(pts, cc, o, outward=c, emit=emit, bias=bias, lod=lod)


def decal(M, o, T, axis, c, u0, u1, v0, v1, col, centre, emit=0.0, bias=-0.4):
    if axis == "z":
        pts = [(u0, v0, c), (u1, v0, c), (u1, v1, c), (u0, v1, c)]
    else:
        pts = [(c, v0, u0), (c, v0, u1), (c, v1, u1), (c, v1, u0)]
    M.quad([T(p) for p in pts], col, o, outward=centre, emit=emit, bias=bias)


def cone(M, o, T, base, r, h, sides, col, lod=0, bias=0.0, r1=0.0, topcol=None):
    """cone (r1=0) or cone-frustum standing on `base`."""
    ang = [2 * math.pi * k / sides + math.pi / sides for k in range(sides)]
    b = [T((base[0] + r * math.cos(a), base[1], base[2] + r * math.sin(a))) for a in ang]
    ctr = T((base[0], base[1] + h * 0.3, base[2]))
    if r1 <= 0:
        apex = T((base[0], base[1] + h, base[2]))
        for k in range(sides):
            M.quad([b[k], b[(k + 1) % sides], apex], col, o, outward=ctr, lod=lod, bias=bias)
    else:
        t = [T((base[0] + r1 * math.cos(a), base[1] + h, base[2] + r1 * math.sin(a))) for a in ang]
        for k in range(sides):
            M.quad([b[k], b[(k + 1) % sides], t[(k + 1) % sides], t[k]], col, o, outward=ctr, lod=lod, bias=bias)
        for i in range(1, sides - 1, 2):
            idx = [0, i, i + 1] + ([i + 2] if i + 2 < sides else [])
            M.quad([t[j] for j in idx], topcol or col, o, outward=ctr, lod=lod, bias=bias)


def sphere(M, o, c, r, col, rings=4, seg=8):
    def p(lat, lon):
        return (c[0] + r * math.cos(lat) * math.cos(lon), c[1] + r * math.sin(lat), c[2] + r * math.cos(lat) * math.sin(lon))
    for i in range(rings):
        a0 = -math.pi / 2 + math.pi * i / rings
        a1 = -math.pi / 2 + math.pi * (i + 1) / rings
        for k in range(seg):
            l0, l1 = 2 * math.pi * k / seg, 2 * math.pi * (k + 1) / seg
            M.quad([p(a0, l0), p(a0, l1), p(a1, l1), p(a1, l0)], col, o, outward=c)


# ===================================================================== lights (glowing points)
class Lights:
    """Glowing points: window glow, string lights, star, lamps, crossing signal, smoke."""
    STATIC, BLINK, STAR, CROSS, SMOKE = 0, 1, 2, 3, 4

    def __init__(self):
        self.p, self.c, self.s, self.k, self.ph, self.d = [], [], [], [], [], []

    def add(self, pos, col, size, kind=0, phase=0.0, dot=True):
        self.p.append(pos)
        self.c.append(col)
        self.s.append(size)
        self.k.append(kind)
        self.ph.append(phase)
        self.d.append(dot)

    def finish(self):
        self.P = np.array(self.p, float)
        self.Cc = np.array(self.c, float)
        self.S = np.array(self.s, float)
        self.K = np.array(self.k)
        self.PH = np.array(self.ph, float)
        self.D = np.array(self.d, bool)


# ===================================================================== world
SNOW = (0.90, 0.93, 1.0)
WINLIT = (1.0, 0.78, 0.42)
WINDARK = (0.10, 0.12, 0.20)
WARM01 = (1.0, 0.62, 0.28)


def add_house(M, LT, pl, x, z, yaw, w, d, h, rh, wall, lit, strings, rng):
    g = gy(x, z) - 0.1
    T = make_T((x, g, z), yaw)
    ctr = T((0, h / 2, 0))
    o = M.obj(ctr)
    box(M, o, (-w / 2, -0.8, -d / 2), (w / 2, h, d / 2), wall, T)
    X, Zf = w / 2 + 0.35, d / 2 + 0.45
    M.quad([T((-X, h - 0.1, Zf)), T((X, h - 0.1, Zf)), T((X, h + rh, 0)), T((-X, h + rh, 0))], SNOW, o, outward=ctr, bias=-0.1)
    M.quad([T((-X, h - 0.1, -Zf)), T((X, h - 0.1, -Zf)), T((X, h + rh, 0)), T((-X, h + rh, 0))], SNOW, o, outward=ctr, bias=-0.1)
    for s in (-1, 1):
        M.quad([T((s * w / 2, h, -d / 2)), T((s * w / 2, h, d / 2)), T((s * w / 2, h + rh, 0))], tuple(c * 0.9 for c in wall), o, outward=ctr, bias=-0.05)
    box(M, o, (w * 0.18, h + rh * 0.25, -d * 0.18 - 0.3), (w * 0.18 + 0.7, h + rh + 1.1, -d * 0.18 + 0.4), (0.30, 0.14, 0.11), T, bias=-0.3, topcol=SNOW)
    winc, wine = (WINLIT, 1.0) if lit else (WINDARK, 0.0)
    zf = d / 2 + 0.03
    for s in (-1, 1):
        cx = s * w * 0.27
        decal(M, o, T, "z", zf, cx - 0.5, cx + 0.5, 1.1, 2.3, winc, ctr, wine)
        decal(M, o, T, "z", zf + 0.01, cx - 0.05, cx + 0.05, 1.1, 2.3, (0.12, 0.07, 0.04), ctr, 0, -0.6)
        if lit:
            LT.add(T((cx, 1.7, d / 2 + 0.6)), WARM, 2.3, Lights.STATIC, dot=False)
    decal(M, o, T, "z", zf, -0.5, 0.5, -0.1, 2.1, (0.26, 0.15, 0.08), ctr)
    for s in (-1, 1):
        decal(M, o, T, "x", s * (w / 2 + 0.03), -0.5, 0.5, 1.1, 2.3, winc, ctr, wine)
        if lit:
            LT.add(T((s * (w / 2 + 0.6), 1.7, 0)), WARM, 2.0, Lights.STATIC, dot=False)
    decal(M, o, T, "z", -(d / 2 + 0.03), -0.5, 0.5, 1.1, 2.3, winc, ctr, wine)
    if lit:
        pl.append((T((0, 1.4, d / 2 + 2.5)), WARM01, 15.0, 0.9))
        LT.add(T((w * 0.18 + 0.35, h + rh + 1.4, -d * 0.18)), (70, 72, 90), 1.6, Lights.SMOKE, rng.random(), dot=False)
    if strings:
        n = int((2 * X) / 0.9)
        for i in range(n + 1):
            LT.add(T((-X + i * 2 * X / n, h - 0.2, Zf + 0.03)), BULB[(i + int(x)) % 5], 0.5, Lights.BLINK, i * 0.9 + x, True)


def add_tree(M, x, z, ht, rng):
    g = gy(x, z) - 0.2
    T = make_T((x, g, z), 0)
    o = M.obj((x, g + ht / 2, z))
    s = rng.uniform(0.85, 1.15)
    col = (0.05 * s, 0.17 * s, 0.16 * s)
    cap = (0.82, 0.88, 0.98)
    box(M, o, (-0.15, 0, -0.15), (0.15, ht * 0.25, 0.15), (0.18, 0.10, 0.07), T, lod=1)
    for i in range(3):
        y0, th, r = ht * (0.14 + 0.27 * i), ht * 0.40, ht * 0.26 * (1 - 0.27 * i)
        cone(M, o, T, (0, y0, 0), r, th, 7, col, lod=1)
        cone(M, o, T, (0, y0 + th * 0.45, 0), r * 0.55, th * 0.55, 7, cap, lod=1, bias=-0.2)
    for i in range(2):
        y0, th, r = ht * (0.10 + 0.33 * i), ht * 0.55, ht * 0.27 * (1 - 0.35 * i)
        cone(M, o, T, (0, y0, 0), r, th, 4, col, lod=2)
        cone(M, o, T, (0, y0 + th * 0.5, 0), r * 0.5, th * 0.5, 4, cap, lod=2, bias=-0.2)


def build_world():
    rng = random.Random(11)
    M, LT, pl = Mesh(), Lights(), []
    wires = []

    # ---- snowy ground (tiles share corners so there are no cracks)
    XE = [1.0, 3.0, 7.5, 11, 16, 22, 30, 41, 55, 72, 95, 125, 165, 215]
    NZ = 54
    ZE = np.linspace(0, TOTAL, NZ + 1)
    for i in range(NZ):
        for j in range(len(XE) - 1):
            x0, x1, z0, z1 = XE[j], XE[j + 1], ZE[i], ZE[i + 1]
            pts = [(x0, gy(x0, z0), z0), (x1, gy(x1, z0), z0), (x1, gy(x1, z1), z1), (x0, gy(x0, z1), z1)]
            c = np.mean(pts, 0)
            col = (0.56, 0.58, 0.68) if j == 1 else SNOW
            M.quad(pts, col, M.obj(c), outward=(c[0], c[1] - 5, c[2]), bias=1000)

    # ---- the second track: sleepers and rails
    ZN = TOTAL / NZ
    for i in range(NZ):
        z0, z1 = ZE[i], ZE[i + 1]
        o = M.obj((6.0, 0.2, (z0 + z1) / 2))
        for rx in (4.85, 6.285):
            M.quad([(rx, 0.26, z0), (rx + 0.1, 0.26, z0), (rx + 0.1, 0.26, z1), (rx, 0.26, z1)], (0.70, 0.74, 0.82), o, outward=(rx, 0, (z0 + z1) / 2), bias=-0.2)
            M.quad([(rx, 0.12, z0), (rx, 0.12, z1), (rx, 0.26, z1), (rx, 0.26, z0)], (0.20, 0.22, 0.30), o, normal=(-1, 0, 0), bias=-0.2)
    k = 0
    while k * 1.3 < TOTAL:
        z = k * 1.3
        o = M.obj((5.6, 0.15, z))
        M.quad([(4.45, 0.14, z - 0.13), (6.75, 0.14, z - 0.13), (6.75, 0.14, z + 0.13), (4.45, 0.14, z + 0.13)], (0.30, 0.22, 0.18), o, normal=(0, 1, 0), bias=-0.1)
        M.quad([(4.45, 0.02, z - 0.13), (4.45, 0.02, z + 0.13), (4.45, 0.14, z + 0.13), (4.45, 0.14, z - 0.13)], (0.18, 0.12, 0.09), o, normal=(-1, 0, 0), bias=-0.1)
        k += 1

    # ---- telegraph poles and wires
    npole = int(TOTAL // 38)
    gap = TOTAL / npole
    for i in range(npole):
        z = i * gap + 3
        T = make_T((9.0, gy(9.0, z), z))
        o = M.obj(T((0, 3, 0)))
        cone(M, o, T, (0, 0, 0), 0.13, 6.8, 6, (0.17, 0.12, 0.10), r1=0.11)
        box(M, o, (-0.8, 6.3, -0.08), (0.8, 6.45, 0.08), (0.17, 0.12, 0.10), T, bias=-0.1)
        for dx in (-0.7, 0.7):
            M.quad([T((dx - 0.06, 6.45, -0.06)), T((dx + 0.06, 6.45, -0.06)), T((dx + 0.06, 6.7, 0)), T((dx - 0.06, 6.7, 0))], (0.55, 0.6, 0.7), o, outward=T((0, 3, 0)), bias=-0.2)
            for s in range(6):
                a, b = s / 6, (s + 1) / 6
                sag = lambda f: 0.55 * math.sin(f * math.pi)
                wires.append(([9.0 + dx, 6.6 - sag(a), z + gap * a], [9.0 + dx, 6.6 - sag(b), z + gap * b]))

    # ---- level crossing: road, signals with red flashing lights
    zc = Z_CROSS
    for j in range(len(XE) - 1):
        x0, x1 = max(XE[j], 1.5), XE[j + 1]
        if x1 < x0:
            continue
        pts = [(x0, gy(x0, zc - 3.2) + 0.06, zc - 3.2), (x1, gy(x1, zc - 3.2) + 0.06, zc - 3.2),
               (x1, gy(x1, zc + 3.2) + 0.06, zc + 3.2), (x0, gy(x0, zc + 3.2) + 0.06, zc + 3.2)]
        c = np.mean(pts, 0)
        M.quad(pts, (0.50, 0.53, 0.64), M.obj(c), outward=(c[0], c[1] - 5, c[2]), bias=-0.5)
    for s in (-1, 1):
        zz = zc + s * 4.2
        T = make_T((8.0, 0, zz))
        o = M.obj(T((0, 1.6, 0)))
        cone(M, o, T, (0, 0, 0), 0.07, 3.2, 6, (0.75, 0.75, 0.78), r1=0.06)
        box(M, o, (-0.04, 2.5, -0.7), (0.04, 2.6, 0.7), (0.9, 0.9, 0.92), T, bias=-0.2)
        box(M, o, (-0.15, 2.8, -0.45), (0.0, 3.3, 0.45), (0.1, 0.1, 0.12), T, bias=-0.2)
        LT.add(T((-0.25, 3.05, -0.25)), (255, 40, 30), 1.7, Lights.CROSS, 0.0)
        LT.add(T((-0.25, 3.05, 0.25)), (255, 40, 30), 1.7, Lights.CROSS, 1.0)

    # ---- trees in the forest
    for _ in range(230):
        z, x = rng.uniform(0, TOTAL), rng.uniform(9, 78)
        if TOWN0 - 10 < z < TOWN1 + 10 and rng.random() < 0.8:
            continue
        if abs(z - zc) < 6 and x < 90:
            continue
        add_tree(M, x, z, rng.uniform(3.5, 7.5), rng)

    # ---- lonely houses in the fields
    walls = [(0.42, 0.22, 0.16), (0.52, 0.34, 0.20), (0.30, 0.34, 0.40), (0.55, 0.50, 0.40), (0.40, 0.18, 0.18)]
    for _ in range(9):
        z, x = rng.uniform(0, TOTAL), rng.uniform(28, 62)
        if TOWN0 - 20 < z < TOWN1 + 20 or abs(z - zc) < 14:
            continue
        add_house(M, LT, pl, x, z, -math.pi / 2 + rng.uniform(-0.6, 0.6), rng.uniform(6, 8), rng.uniform(4.5, 5.5), 3.0, 2.0,
                  rng.choice(walls), rng.random() < 0.7, False, rng)

    # ---- the village
    zmid = (TOWN0 + TOWN1) / 2
    zs = np.linspace(TOWN0 + 4, TOWN1 - 2, 11)
    for i, z in enumerate(zs):                                   # front row
        if abs(z - zmid) < 9:
            continue
        add_house(M, LT, pl, rng.uniform(16, 19), z, -math.pi / 2 + rng.uniform(-0.35, 0.35), rng.uniform(6.5, 8), 5, 3.0, 2.2,
                  rng.choice(walls), rng.random() < 0.8, True, rng)
    for z in np.linspace(TOWN0, TOWN1, 9):                       # back row
        add_house(M, LT, pl, rng.uniform(28, 40), z + rng.uniform(-3, 3), -math.pi / 2 + rng.uniform(-0.8, 0.8), rng.uniform(6.5, 9), 5.5, 3.2, 2.4,
                  rng.choice(walls), rng.random() < 0.75, rng.random() < 0.6, rng)

    # fence along the village
    z = TOWN0 - 6
    while z < TOWN1 + 6:
        T = make_T((11.2, gy(11.2, z), z))
        o = M.obj(T((0, 0.5, 1)))
        box(M, o, (-0.06, 0, -0.06), (0.06, 1.1, 0.06), (0.35, 0.25, 0.18), T, skip=("py",), topcol=SNOW)
        for y in (0.45, 0.85):
            box(M, o, (-0.03, y, 0), (0.03, y + 0.12, 2.0), (0.40, 0.30, 0.22), T, bias=-0.1, topcol=SNOW)
        z += 2.0

    # street lamps
    for z in list(np.arange(TOWN0 + 2, TOWN1, 22)) + [zc - 8, zc + 8]:
        T = make_T((10.0, gy(10.0, z), z))
        o = M.obj(T((0, 2, 0)))
        cone(M, o, T, (0, 0, 0), 0.08, 4.2, 6, (0.12, 0.12, 0.15), r1=0.06)
        box(M, o, (-0.25, 4.2, -0.25), (0.25, 4.6, 0.25), (1.0, 0.85, 0.55), T, emit=1.0, topcol=SNOW)
        LT.add(T((0, 4.4, 0)), (255, 200, 120), 4.0, Lights.STATIC)
        pl.append((T((0, 4.0, 0)), WARM01, 13.0, 1.0))

    # the big christmas tree and its presents
    T = make_T((23.0, gy(23, zmid), zmid))
    o = M.obj(T((0, 6, 0)))
    for i in range(6):
        y0, th, r = 1.0 + i * 1.7, 3.2, 3.4 * (1 - 0.16 * i)
        cone(M, o, T, (0, y0, 0), r, th, 8, (0.06, 0.42, 0.22))
    box(M, o, (-0.4, 0, -0.4), (0.4, 1.2, 0.4), (0.18, 0.10, 0.07), T)
    for i in range(70):
        yy = rng.uniform(1.6, 10.8)
        rr = max(0.3, 3.4 * (1 - 0.16 * ((yy - 1.0) / 1.7)) * (1 - ((yy - 1.0) % 1.7) / 3.2) * 0.9)
        a = rng.uniform(math.pi * 0.55, math.pi * 1.45)
        LT.add(T((rr * math.cos(a), yy, rr * math.sin(a))), BULB[i % 5], 0.7, Lights.BLINK, i * 1.7, True)
    LT.add(T((0, 11.9, 0)), (255, 250, 210), 5.0, Lights.STAR, 0.0, True)
    pl.append((T((-3, 4, 0)), (0.9, 0.9, 0.7), 20.0, 0.7))
    for i, c in enumerate([(0.8, 0.1, 0.12), (0.1, 0.5, 0.2), (0.9, 0.7, 0.15), (0.2, 0.3, 0.8)]):
        gx, gz = -4.2 + i * 0.3, -1.5 + i * 1.0
        box(M, o, (gx, 0, gz), (gx + 0.9, 0.7 + 0.1 * i, gz + 0.8), c, T, bias=-0.1)

    # snowmen
    for z in (zmid - 12, zmid + 15):
        x = 13.2
        g = gy(x, z)
        o = M.obj((x, g + 1, z))
        for r, yy in ((0.62, 0.55), (0.45, 1.5), (0.30, 2.2)):
            sphere(M, o, (x, g + yy, z), r, (0.92, 0.95, 1.0))
        box(M, o, (x - 0.9, g + 2.1, z - 0.05), (x - 0.35, g + 2.2, z + 0.05), (0.9, 0.4, 0.1), make_T((0, 0, 0)), bias=-0.2)

    M.finish(1)
    bake(M, AMB, KEYD, KEYC, pl)
    LT.finish()
    M.wires = np.array(wires, float)
    return M, LT


def build_mountains():
    M = Mesh()
    rng = random.Random(5)
    for xd, hs, rock in ((380, 1.0, (0.16, 0.19, 0.30)), (270, 0.7, (0.13, 0.16, 0.27))):
        z = -560.0
        while z < 560:
            R = rng.uniform(70, 120)
            hgt = rng.uniform(60, 120) * hs
            cx, cz = xd + rng.uniform(-15, 15), z
            o = M.obj((cx, hgt / 2, cz))
            n = 9
            ring0 = [(cx + R * math.cos(2 * math.pi * k / n) * rng.uniform(0.8, 1.15), -6, cz + R * math.sin(2 * math.pi * k / n) * rng.uniform(0.8, 1.15)) for k in range(n)]
            ring1 = [(cx + R * 0.55 * math.cos(2 * math.pi * (k + 0.4) / n) * rng.uniform(0.7, 1.2), hgt * rng.uniform(0.5, 0.72), cz + R * 0.55 * math.sin(2 * math.pi * (k + 0.4) / n) * rng.uniform(0.7, 1.2)) for k in range(n)]
            apex = (cx + rng.uniform(-8, 8), hgt, cz + rng.uniform(-8, 8))
            for k in range(n):
                k2 = (k + 1) % n
                M.quad([ring0[k], ring0[k2], ring1[k2], ring1[k]], rock, o, outward=(cx, 0, cz))
                M.quad([ring1[k], ring1[k2], apex], (0.80, 0.86, 0.98), o, outward=(cx, 0, cz))
            z += rng.uniform(80, 120)
    M.finish(2)
    bake(M, AMB, KEYD, KEYC, [])
    return M


# ===================================================================== cabin (inside of the train)
LAMP = np.array([-0.33, -0.55, 0.68])
ZW, ZG = 0.80, 0.98                    # wall depth and window-glass depth (m)
HOLE_CY = 0.02


def pj(x, y, z):
    return (CXS + FOCAL * x / z, CYS - FOCAL * y / z)


def rr_outline(hx, hy, r, cy, n=6):
    pts = []
    for (ccx, ccy, a0) in [(hx - r, cy + hy - r, 0), (-(hx - r), cy + hy - r, 90), (-(hx - r), cy - hy + r, 180), (hx - r, cy - hy + r, 270)]:
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            pts.append((ccx + r * math.cos(a), ccy + r * math.sin(a)))
    return pts


def resample(pts, n):
    p = np.array(pts + [pts[0]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    out = []
    for s in np.linspace(0, cum[-1], n, endpoint=False):
        i = min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)
        f = (s - cum[i]) / (seg[i] + 1e-9)
        out.append(tuple(p[i] + (p[i + 1] - p[i]) * f))
    return out


def wall_shade(albedo, p, n):
    p = np.asarray(p, float)
    d = LAMP - p
    d2 = (d ** 2).sum(-1)
    ndl = 0.35 + 0.65 * np.clip((n * d).sum(-1) / np.sqrt(d2 + 1e-9), 0, 1)
    warm = (1.0 / (1.0 + d2 / 0.45)) * ndl
    lit = np.array([0.16, 0.13, 0.12]) + np.array([1.0, 0.72, 0.42]) * 0.95 * warm[..., None]
    return np.clip(np.array(albedo) * lit, 0, 1)


def to255(c):
    return tuple(int(v * 255) for v in np.clip(c, 0, 1))


def make_cabin(pg):
    cab = pg.Surface((W, H))
    cab.fill((20, 12, 8))
    # wooden wall (planks x bands, each lit by the table lamp)
    for i in range(-16, 17):
        xa, xb = i * 0.14, i * 0.14 + 0.14
        base = np.array([0.26, 0.16, 0.10]) * (0.9 + 0.1 * ((i * 7) % 3) / 2)
        for j in range(-9, 10):
            ya, yb = j * 0.25, j * 0.25 + 0.25
            col = to255(wall_shade(base, ((xa + xb) / 2, (ya + yb) / 2, ZW), np.array([0, 0, -1.0])))
            pg.draw.polygon(cab, col, [pj(xa, ya, ZW), pj(xb, ya, ZW), pj(xb, yb, ZW), pj(xa, yb, ZW)])
        pg.draw.line(cab, (18, 10, 7), pj(xa, -3, ZW), pj(xa, 3, ZW))
    F = rr_outline(0.56, 0.63, 0.20, HOLE_CY)               # window opening in the wall
    G = rr_outline(0.53, 0.60, 0.19, HOLE_CY)               # glass (a bit smaller: wooden rim)
    ZT = ZW - 0.05
    TOo = rr_outline(0.67, 0.74, 0.28, HOLE_CY)             # outer edge of the trim
    n = len(F)
    ring_col = np.array([0.34, 0.21, 0.12])
    for i in range(n):                                       # thick recess around the glass
        j = (i + 1) % n
        oy = (F[i][1] - HOLE_CY) / 0.63
        f = 0.8 - 0.35 * oy
        c = to255(wall_shade(ring_col * f / 0.8, (F[i][0], F[i][1], 0.9), np.array([0, 0, -1.0])) * 0.9)
        pg.draw.polygon(cab, c, [pj(*F[i], ZW), pj(*F[j], ZW), pj(*G[j], ZG), pj(*G[i], ZG)])
    for i in range(n):                                       # moulding around the window
        j = (i + 1) % n
        oy = (F[i][1] - HOLE_CY) / 0.63
        c = to255(wall_shade(np.array([0.55, 0.36, 0.20]) * (1.0 + 0.12 * oy), (F[i][0], F[i][1], ZT), np.array([0, 0, -1.0])))
        pg.draw.polygon(cab, c, [pj(*TOo[i], ZT), pj(*TOo[j], ZT), pj(*F[j], ZT), pj(*F[i], ZT)])
    pg.draw.polygon(cab, (255, 0, 255), [pj(*p, ZG) for p in G])   # the see-through hole
    cab.set_colorkey((255, 0, 255))

    # things in the cabin (own tiny 3D scene, camera at the origin)
    CB = Mesh()
    ident = lambda p: p
    I = ident
    o = CB.obj((0, -0.7, 0.7))
    box(CB, o, (-0.72, -0.69, 0.64), (0.72, -0.64, ZW), (0.62, 0.42, 0.24), I, bias=0)          # window sill
    o = CB.obj((0.4, -0.83, 0.55))
    box(CB, o, (-0.40, -0.86, 0.30), (1.3, -0.80, ZW), (0.46, 0.30, 0.18), I, bias=5)            # table top
    CB.quad([(0.05, -0.799, 0.34), (1.0, -0.799, 0.34), (1.0, -0.799, 0.78), (0.05, -0.799, 0.78)], (0.40, 0.07, 0.10), CB.obj((0.5, -0.8, 0.55)), normal=(0, 1, 0), bias=4)  # runner
    o = CB.obj((0.42, -0.69, 0.60))                                                               # gift box
    box(CB, o, (0.30, -0.80, 0.49), (0.54, -0.57, 0.71), (0.70, 0.10, 0.13), I)
    box(CB, o, (0.405, -0.80, 0.485), (0.435, -0.565, 0.715), (0.95, 0.75, 0.2), I, bias=-0.05)
    box(CB, o, (0.295, -0.80, 0.585), (0.545, -0.565, 0.615), (0.95, 0.75, 0.2), I, bias=-0.05)
    box(CB, o, (0.35, -0.57, 0.57), (0.40, -0.53, 0.63), (0.95, 0.75, 0.2), I)
    box(CB, o, (0.44, -0.57, 0.57), (0.49, -0.53, 0.63), (0.95, 0.75, 0.2), I)
    o = CB.obj((0.05, -0.76, 0.62))                                                               # mug
    cone(CB, o, I, (0.05, -0.80, 0.62), 0.05, 0.10, 6, (0.80, 0.80, 0.82), r1=0.05, topcol=(0.25, 0.12, 0.06))
    box(CB, o, (0.095, -0.77, 0.61), (0.125, -0.72, 0.63), (0.80, 0.80, 0.82), I)
    o = CB.obj(tuple(LAMP))                                                                       # table lamp
    cone(CB, o, I, (LAMP[0], -0.80, LAMP[2]), 0.06, 0.12, 6, (0.35, 0.25, 0.12), r1=0.03)
    cone(CB, o, I, (LAMP[0], -0.68, LAMP[2]), 0.11, 0.17, 6, (1.0, 0.82, 0.5), r1=0.06, topcol=(1.0, 0.85, 0.55))
    o = CB.obj((-0.65, -1.0, 0.5))                                                                # blue seat
    box(CB, o, (-1.2, -1.7, 0.28), (-0.42, -0.62, 0.74), (0.12, 0.24, 0.52), I, bias=8, topcol=(0.17, 0.32, 0.66))
    box(CB, o, (-1.2, -0.62, 0.28), (-0.42, -0.55, 0.74), (0.20, 0.36, 0.72), I, bias=7)
    for k in range(6):                                                                            # curtain folds
        xa = 0.56 + k * 0.05
        shade = 0.85 if k % 2 else 1.1
        CB.quad([(xa, 0.84, 0.73), (xa + 0.05, 0.84, 0.73), (xa + 0.05, -0.62, 0.73), (xa, -0.62, 0.73)],
                (0.45 * shade, 0.07 * shade, 0.10 * shade), CB.obj((xa, 0.1, 0.73)), normal=(0, 0, -1), bias=-3)
    CB.finish(3)
    bake(CB, (0.15, 0.12, 0.11), (0.3, 0.8, -0.5), (0.08, 0.08, 0.12), [(tuple(LAMP), (1.0, 0.72, 0.42), 1.8, 1.7)])
    sel, scr, key, col = prep(CB, np.zeros(3), np.eye(3), wrap=False, cabin=True, maxd=99, fog=None)
    order = np.argsort(-key)
    for pts, c in zip(scr[order].tolist(), col[order].tolist()):
        pg.draw.polygon(cab, c, pts)

    bulbs = [pj(x, y, ZT - 0.02) for x, y in resample(rr_outline(0.60, 0.68, 0.24, HOLE_CY), 58)]
    pg.draw.lines(cab, (10, 30, 14), True, [(int(x), int(y)) for x, y in bulbs])               # string of the fairy lights
    hole = [pj(*p, ZG) for p in G]
    xs, ys = [p[0] for p in hole], [p[1] for p in hole]
    # frosty glass: white haze that gets thicker towards the edge of the window
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cxh, cyh = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    hx, hy = (max(xs) - min(xs)) / 2, (max(ys) - min(ys)) / 2
    rad = 0.19 * FOCAL / ZG
    qx, qy = np.abs(xx - cxh) - (hx - rad), np.abs(yy - cyh) - (hy - rad)
    sd = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2) + np.minimum(np.maximum(qx, qy), 0) - rad
    rng = np.random.default_rng(4)
    noise = pg.surfarray.array3d(pg.transform.smoothscale(pg.surfarray.make_surface((rng.random((W // 7, H // 7, 3)) * 255).astype(np.uint8)), (W, H)))[..., 0].T / 255.0
    alpha = np.clip(1 + sd / 24.0, 0, 1) ** 2.4 * (0.35 + 0.9 * noise) * 150
    alpha = np.where(sd < 0, alpha, 0).clip(0, 255)
    frost = pg.Surface((W, H), pg.SRCALPHA)
    pg.surfarray.pixels3d(frost)[:] = (205, 218, 242)
    pg.surfarray.pixels_alpha(frost)[:] = alpha.T.astype(np.uint8)
    for _ in range(24):                                                                           # little drops on the glass
        pg.draw.circle(frost, (235, 242, 255, 120), (int(rng.uniform(min(xs), max(xs))), int(rng.uniform(min(ys), max(ys)))), 1)
    lamp_px = pj(LAMP[0], LAMP[1] + 0.05, LAMP[2])
    mug_px = pj(0.05, -0.70, 0.62)
    return cab, bulbs, frost, lamp_px, mug_px


# ===================================================================== the 3D pipeline
def view_rot(roll, pitch):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return Rx @ Rz


def to_cam(P, cam, Rr):
    v = P - cam
    return np.stack([v[..., 2], v[..., 1], v[..., 0]], -1) @ Rr.T


def prep(mesh, cam, Rr, wrap=True, cabin=False, lod_d=48.0, maxd=190.0, fog=(18.0, 160.0, 0.9)):
    """Project a mesh to the screen. Returns the faces to draw (screen points, sort key, colour)."""
    Q, cen, O = mesh.Q, mesh.cen, mesh.O
    if cabin:
        pc = Q
        zobj = mesh.OC[:, 2]
        cen_w = cen
    else:
        shift = np.zeros(len(mesh.OC))
        if wrap:
            shift = np.round((mesh.OC[:, 2] - cam[2]) / TOTAL) * TOTAL
        fs = shift[O]
        v = Q - cam
        v[..., 2] -= fs[:, None]
        pc = np.stack([v[..., 2], v[..., 1], v[..., 0]], -1) @ Rr.T
        oc = mesh.OC - cam
        oc[:, 2] -= shift
        zobj = (np.stack([oc[:, 2], oc[:, 1], oc[:, 0]], -1) @ Rr.T)[:, 2]
        cen_w = cen - np.array([0, 0, 0]) - np.stack([np.zeros_like(fs), np.zeros_like(fs), fs], -1)
    z = pc[..., 2]
    zm = z.mean(1)
    zo = zobj[O]
    ok = (z.min(1) > 0.5) & (zo < maxd)
    ok &= (mesh.N * ((np.zeros(3) if cabin else cam) - cen_w)).sum(1) > 0
    if not cabin:
        ok &= ((mesh.L == 0) | ((mesh.L == 1) & (zo < lod_d)) | ((mesh.L == 2) & (zo >= lod_d)))
    zz = np.maximum(z, 0.3)
    sx = CXS + FOCAL * pc[..., 0] / zz
    sy = CYS - FOCAL * pc[..., 1] / zz
    ok &= (sx.max(1) >= 0) & (sx.min(1) <= W) & (sy.max(1) >= 0) & (sy.min(1) <= H)
    ok &= ((sx.max(1) - sx.min(1)) + (sy.max(1) - sy.min(1))) > 1.0
    sel = np.nonzero(ok)[0]
    key = (zo + 0.05 * (zm - zo) + mesh.B)[sel]
    col = mesh.lit[sel]
    if fog is not None:
        f0, f1, fm = fog
        k = np.clip((zm[sel] - f0) / f1, 0, 1) ** 1.3 * fm
        k = k * (1 - 0.6 * mesh.E[sel])
        col = col * (1 - k[:, None]) + FOG[None, :] * k[:, None]
    scr = np.stack([sx[sel], sy[sel]], -1)
    scr = np.clip(np.rint(scr), -3000, 3000).astype(np.int32)
    return sel, scr, key, (np.clip(col, 0, 1) * 255).astype(np.uint8)


HALO = {}
RQ = [2, 3, 4, 6, 8, 11, 15, 21, 30]


def get_halo(pg, r, col):
    key = (r, col)
    s = HALO.get(key)
    if s is None:
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        a = np.clip(1 - np.sqrt(xx * xx + yy * yy) / r, 0, 1) ** 2
        arr = (a[..., None] * np.array(col, float)[None, None, :]).astype(np.uint8)
        s = pg.Surface((2 * r + 1, 2 * r + 1))
        pg.surfarray.blit_array(s, arr)
        HALO[key] = s
    return s


def make_bg(pg):
    bg = pg.Surface((W, H))
    top = np.array([5, 9, 30], float)
    hor = FOG * 255
    hy = int(CYS)
    for y in range(H):
        k = min(1.0, y / hy) ** 1.5
        bg.fill(tuple(int(v) for v in top + (hor - top) * k), (0, y, W, 1))
    rng = random.Random(3)
    for _ in range(70):
        bg.set_at((rng.randrange(W), rng.randrange(8, hy - 30)), (190, 200, 255))
    mx, my = 62, 78
    for r in range(18, 4, -1):                                  # the moon with a glow
        k = ((18 - r) / 14) ** 2 * 0.6
        base = bg.get_at((mx, my))[:3]
        pg.draw.circle(bg, tuple(int(base[i] + (np.array([210, 220, 250])[i] - base[i]) * k) for i in range(3)), (mx, my), r)
    pg.draw.circle(bg, (240, 244, 255), (mx, my), 5)
    return bg


def bayer(n):
    m = np.array([[0]])
    while len(m) < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return (m + 0.5) / (n * n)


BAYER = np.tile(bayer(8), (W // 8 + 1, H // 8 + 1))[:W, :H]
_yy, _xx = np.mgrid[0:H, 0:W]
VIGN = (1 - 0.35 * (((_xx - W / 2) / (W / 2)) ** 2 + ((_yy - H / 2) / (H / 2)) ** 2) ** 1.2).T.astype(np.float32)


class Scene:
    def __init__(self, pg):
        self.pg = pg
        self.bg = make_bg(pg)
        self.world, self.lt = build_world()
        self.mount = build_mountains()
        self.cab, self.bulbs, self.frost, self.lamp_px, self.mug_px = make_cabin(pg)
        rng = np.random.default_rng(1)
        self.fl = np.column_stack([rng.uniform(1.5, 32, 420), rng.uniform(-2.4, 14, 420), rng.uniform(-34, 34, 420)])
        self.fx = pg.Surface((W, H))
        self.veil = pg.Surface((W, H))
        self.veil.fill((2, 2, 8))
        self.flags = {"dither": 2, "scan": True, "bloom": True}
        self.levels = [0, 32, 16, 8]

    # ---- snow
    def step_snow(self, v, dt):
        f = self.fl
        f[:, 0] += -1.2 * dt
        f[:, 1] += -1.4 * dt
        f[:, 2] += (2.0 - v) * dt
        f[:, 0] = np.where(f[:, 0] < 1.5, 32, f[:, 0])
        f[:, 1] = np.where(f[:, 1] < -2.4, 14, f[:, 1])
        f[:, 2] = np.where(f[:, 2] < -34, 34, np.where(f[:, 2] > 34, -34, f[:, 2]))

    def camera(self, t):
        v = float(speed(t))
        d = float(dist(t))
        tau = (d % 12.0) / max(v, 1.0)                     # time since the last rail joint ("clack")
        tau2 = max(0.0, tau - 0.085)
        k = min(1.0, v / 17)
        bump = k * (0.012 * math.exp(-tau * 20) * math.sin(tau * 60) + 0.007 * math.exp(-tau2 * 20) * math.sin(tau2 * 60))
        roll = 0.004 * k * math.sin(t * 2.1) + 0.5 * bump
        cam = np.array([0.0, EYE + 0.5 * bump * 6 + 0.01 * k * math.sin(t * 3.3), d])
        return cam, view_rot(roll, bump)

    # ---- one picture
    def render(self, surf, t):
        pg = self.pg
        t %= LOOP
        cam, Rr = self.camera(t)
        surf.blit(self.bg, (0, 0))

        # mountains (very far, they barely move)
        mcam = np.array([0.0, EYE, 14 * math.sin(2 * math.pi * t / LOOP)])
        sel, scr, key, col = prep(self.mount, mcam, Rr, wrap=False, maxd=1e9, fog=(0, 450, 0.78))
        for i in np.argsort(-key):
            pg.draw.polygon(surf, col[i].tolist(), scr[i].tolist())

        # world: polygons + glowing points + wires, all sorted far -> near
        W3 = self.world
        sel, scr, key, col = prep(W3, cam, Rr)
        n_poly = len(sel)
        poly_pts, poly_col = scr.tolist(), col.tolist()
        L = self.lt
        zs = L.P[:, 2] - np.round((L.P[:, 2] - cam[2]) / TOTAL) * TOTAL
        P = L.P.copy()
        P[:, 2] = zs
        pc = to_cam(P, cam, Rr)
        z = pc[:, 2]
        sx = CXS + FOCAL * pc[:, 0] / np.maximum(z, 0.3)
        sy = CYS - FOCAL * pc[:, 1] / np.maximum(z, 0.3)
        lvl = np.ones(len(z))
        kind = L.K
        lvl = np.where(kind == Lights.BLINK, np.where(np.sin(t * 3 + L.PH) > -0.35, 1.0, 0.3), lvl)
        lvl = np.where(kind == Lights.STAR, 0.75 + 0.25 * math.sin(t * 5), lvl)
        active = (T_CROSS - 5.0 <= t <= T_CROSS + 1.8)
        flash = np.where(((t * 2 + L.PH) % 2) < 1, 1.0, 0.12) if active else 0.25
        lvl = np.where(kind == Lights.CROSS, flash, lvl)
        age = (t * 0.45 + L.PH) % 1.0
        sy = np.where(kind == Lights.SMOKE, sy - age * 28 * FOCAL / 160 * 8 / np.maximum(z, 1) * 4, sy)
        sx = np.where(kind == Lights.SMOKE, sx + age * 6 * FOCAL / np.maximum(z, 1) * 0.5, sx)
        lvl = np.where(kind == Lights.SMOKE, (1 - age) * 0.55, lvl)
        size = np.where(kind == Lights.SMOKE, L.S * (0.6 + age * 1.6), L.S)
        okl = (z > 1.0) & (z < 110) & (sx > -40) & (sx < W + 40) & (sy > -40) & (sy < H + 40) & (lvl > 0.1)
        li = np.nonzero(okl)[0]
        rpx = FOCAL * size[li] / z[li]
        cols = (L.Cc[li] * lvl[li, None]).astype(int)
        cq = ((cols // 32) * 32).clip(0, 255).tolist()
        lx, ly, lz = sx[li].astype(int).tolist(), sy[li].astype(int).tolist(), z[li].tolist()
        lrp, ldot = rpx.tolist(), L.D[li].tolist()
        lcol_full = cols.clip(0, 255).tolist()
        wi = M_wires = W3.wires
        wz = (wi[:, 0, 2] + wi[:, 1, 2]) / 2
        wsh = np.round((wz - cam[2]) / TOTAL) * TOTAL
        a = wi[:, 0].copy()
        b = wi[:, 1].copy()
        a[:, 2] -= wsh
        b[:, 2] -= wsh
        pa, pb = to_cam(a, cam, Rr), to_cam(b, cam, Rr)
        okw = (pa[:, 2] > 1) & (pb[:, 2] > 1) & (pa[:, 2] < 150)
        wi_idx = np.nonzero(okw)[0]
        wa = np.stack([CXS + FOCAL * pa[wi_idx, 0] / pa[wi_idx, 2], CYS - FOCAL * pa[wi_idx, 1] / pa[wi_idx, 2]], -1).astype(int).clip(-2000, 2000).tolist()
        wb = np.stack([CXS + FOCAL * pb[wi_idx, 0] / pb[wi_idx, 2], CYS - FOCAL * pb[wi_idx, 1] / pb[wi_idx, 2]], -1).astype(int).clip(-2000, 2000).tolist()
        wcol = [tuple(int(v) for v in (np.array([26, 28, 46]) * (1 - kk) + FOG * 255 * kk)) for kk in np.clip((pa[wi_idx, 2] - 18) / 160, 0, 1) ** 1.3 * 0.9]

        keys = np.concatenate([key, z[li] - 0.4, ((pa[wi_idx, 2] + pb[wi_idx, 2]) / 2) - 0.1])
        kinds = np.concatenate([np.zeros(n_poly, int), np.ones(len(li), int), np.full(len(wi_idx), 2)])
        idxs = np.concatenate([np.arange(n_poly), np.arange(len(li)), np.arange(len(wi_idx))])
        order = np.argsort(-keys)
        dpoly, dline, dfill = pg.draw.polygon, pg.draw.line, surf.fill
        blit, ADD = surf.blit, pg.BLEND_RGB_ADD
        for kd, ix in zip(kinds[order].tolist(), idxs[order].tolist()):
            if kd == 0:
                dpoly(surf, poly_col[ix], poly_pts[ix])
            elif kd == 1:
                rp = lrp[ix]
                if rp >= 1.2:
                    r = next((q for q in RQ if q >= rp), RQ[-1])
                    blit(get_halo(pg, r, tuple(cq[ix])), (lx[ix] - r, ly[ix] - r), special_flags=ADD)
                if ldot[ix] and lz[ix] < 85:
                    dfill(lcol_full[ix], (lx[ix] - 1, ly[ix] - 1, 2, 2))
            else:
                dline(surf, wcol[ix], wa[ix], wb[ix])

        # falling snow + long streaks flying across the glass (additive layer)
        fx = self.fx
        fx.fill((0, 0, 0))
        rel = self.fl
        P0 = np.stack([rel[:, 2], rel[:, 1] - EYE + EYE, rel[:, 0]], -1)        # x right, y up, depth
        P0[:, 1] = rel[:, 1]
        vel = np.array([2.0 - float(speed(t)), -1.4, -1.2])
        P1 = P0 - np.array([vel[0], vel[1], vel[2]]) * 0.06
        ok = (P0[:, 2] > 1.2) & (P1[:, 2] > 1.2)
        s0 = np.stack([CXS + FOCAL * P0[:, 0] / P0[:, 2], CYS - FOCAL * P0[:, 1] / P0[:, 2]], -1)
        s1 = np.stack([CXS + FOCAL * P1[:, 0] / P1[:, 2], CYS - FOCAL * P1[:, 1] / P1[:, 2]], -1)
        br = np.clip(1.25 - P0[:, 2] / 30, 0.28, 1.0) * 215
        for i in np.nonzero(ok)[0].tolist():
            c = int(br[i])
            dline(fx, (c, c, min(255, c + 12)), s0[i].tolist(), s1[i].tolist())
        for i in range(7):
            ph = (t * 0.33 + i * 0.143) % 1.0
            x0 = W * (1.25 - 1.5 * ph) + (i * 37) % 60
            y0 = H * 0.18 + (i * 53) % 150 + ph * 60
            dline(fx, (70, 80, 105), (x0, y0), (x0 + 46, y0 - 17))
        blit(fx, (0, 0), special_flags=ADD)

        # tunnel at the end of the loop
        dk = float(darkness(t))
        if dk > 0:
            self.veil.set_alpha(int(255 * dk))
            surf.blit(self.veil, (0, 0))
            if dk > 0.25:
                d0 = cam[2]
                for k in range(-3, 6):
                    zl = round(d0 / 12) * 12 + k * 12 - d0
                    px = CXS + FOCAL * zl / 2.6
                    py = CYS - FOCAL * (3.4 - EYE) / 2.6 - 6
                    s = get_halo(pg, 21, (int(210 * dk), int(150 * dk) // 32 * 32, int(80 * dk) // 32 * 32))
                    surf.blit(s, (px - 21, py - 21), special_flags=ADD)

        # frosty glass, then the cabin on top
        surf.blit(self.frost, (0, 0))
        surf.blit(self.cab, (0, 0))
        n_on = lights_on(t)
        for i, (bx, by) in enumerate(self.bulbs):
            if i >= n_on:
                break
            c = BULB[i % 5]
            k = 0.72 + 0.28 * math.sin(t * 3 + i)
            c = tuple(int(q * k) for q in c)
            surf.fill(c, (int(bx) - 1, int(by) - 1, 2, 2))
            surf.blit(get_halo(pg, 6, tuple(int(q * 0.45) // 32 * 32 for q in c)), (int(bx) - 6, int(by) - 6), special_flags=ADD)
        surf.blit(get_halo(pg, 30, (200, 128, 64)), (self.lamp_px[0] - 30, self.lamp_px[1] - 30), special_flags=ADD)
        for k in range(5):                                                       # steam from the mug
            a = (t * 0.7 + k * 0.2) % 1.0
            r = 2 + int(a * 4)
            q = int(70 * (1 - a)) // 16 * 16
            surf.blit(get_halo(pg, max(2, r), (q, q, q + 8)), (self.mug_px[0] + math.sin(a * 6 + k) * 3 * a - r, self.mug_px[1] - a * 30 - r), special_flags=ADD)

    # ---- PS2 look: bloom, ordered dithering, scanlines
    def post(self, surf, out):
        pg = self.pg
        if self.flags["bloom"]:
            small = pg.transform.smoothscale(surf, (W // 4, H // 4))
            a = pg.surfarray.array3d(small).astype(np.int16)
            glow = pg.surfarray.make_surface((np.clip(a - 110, 0, 255) * 1.5).clip(0, 255).astype(np.uint8))
            surf.blit(pg.transform.smoothscale(glow, (W, H)), (0, 0), special_flags=pg.BLEND_RGB_ADD)
        arr = pg.surfarray.array3d(surf).astype(np.float32) * VIGN[..., None]
        if self.flags["scan"]:
            arr[:, ::2] *= 0.9
        lv = self.levels[self.flags["dither"]]
        if lv:
            q = np.floor(arr / 255.0 * (lv - 1) + BAYER[..., None])
            arr = np.clip(q, 0, lv - 1) * (255.0 / (lv - 1))
        pg.surfarray.blit_array(out, np.clip(arr, 0, 255).astype(np.uint8))


# ===================================================================== sound
MELODY = [(64, 1), (64, 1), (64, 2), (64, 1), (64, 1), (64, 2), (64, 1), (67, 1), (60, 1.5), (62, .5),
          (64, 4), (65, 1), (65, 1), (65, 1.5), (65, .5), (65, 1), (64, 1), (64, 1), (64, .5), (64, .5),
          (64, 1), (62, 1), (62, 1), (64, 1), (62, 2), (67, 2)]
CHORDS = {"C": (48, 52, 55), "F": (53, 57, 60), "G": (43, 47, 50)}
BARS = ["C", "C", "C", "C", "F", "C", "G", "G"] * 2


def hz(n):
    return 440.0 * 2 ** ((n - 69) / 12)


def add(buf, start, sig):
    n, end = len(buf), start + len(sig)
    if end <= n:
        buf[start:end] += sig
    else:
        k = n - start
        buf[start:] += sig[:k]
        buf[:end - n] += sig[k:]


def bell(f, dur=2.2):
    t = np.arange(int(SR * dur)) / SR
    s = (np.sin(2 * np.pi * f * t) * np.exp(-t * 3) + 0.5 * np.sin(2 * np.pi * f * 2.76 * t) * np.exp(-t * 6)
         + 0.25 * np.sin(2 * np.pi * f * 5.4 * t) * np.exp(-t * 11))
    return s * np.minimum(1, t / 0.004)


def musicbox(f, dur=2.2):
    t = np.arange(int(SR * dur)) / SR
    s = sum(a * np.sin(2 * np.pi * f * m * t) * np.exp(-t * dec) for m, a, dec in [(1, 1, 3.5), (2, .4, 6), (3, .2, 9)])
    return s * np.minimum(1, t / 0.003)


def pad(notes, dur=2.4):
    t = np.arange(int(SR * dur)) / SR
    env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 2
    return sum(np.sin(2 * np.pi * hz(n) * t) + 0.4 * np.sin(2 * np.pi * hz(n) * 2.003 * t) for n in notes) * env / 3


def clack():
    n = int(SR * 0.12)
    t = np.arange(n) / SR
    noise = np.convolve(np.random.default_rng(5).normal(size=n), np.ones(4) / 4, "same")
    return noise * np.exp(-t * 60) * 0.7 + np.sin(2 * np.pi * 95 * t) * np.exp(-t * 35) * 0.8


def build_audio():
    n = int(LOOP * SR)
    music, padb, wheels, dings = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    beat = 0.0
    for p in range(2):                                      # tune twice: music box, then bells an octave higher
        for note, length in MELODY:
            i = int(beat * BEAT * SR)
            add(music, i, musicbox(hz(note)) * 0.5 if p == 0 else bell(hz(note + 12)) * 0.4 + musicbox(hz(note)) * 0.25)
            beat += length
    for bar, name in enumerate(BARS):
        add(padb, int(bar * 4 * BEAT * SR), pad(CHORDS[name]) * 0.25)
    ts = np.arange(n) / SR
    d = dist(ts)
    ck = clack()
    for i in np.nonzero(np.diff(np.floor(d / 12.0)) > 0)[0]:  # one "clack" for every 12 m of rail
        amp = 0.35 + 0.65 * float(speed(ts[i])) / 17
        add(wheels, int(i), ck * amp)
        add(wheels, int(i) + int(0.085 * SR), ck * amp * 0.7)
    tt = T_CROSS - 5.0                                       # the crossing bell, in time with the red lights
    while tt < T_CROSS + 1.8:
        add(dings, int(tt * SR), bell(hz(84), 1.0) * 0.45)
        tt += BEAT
    rumble = np.convolve(np.random.default_rng(9).normal(size=n), np.ones(24) / 24, "same")
    rumble *= (speed(ts) / 17) * 0.5 * (1 + darkness(ts))
    out = music * 0.55 + padb * 0.35 + wheels * 0.4 + rumble * 0.5 + dings * 0.5
    out = out / max(1e-6, np.abs(out).max()) * 0.85
    pcm = (out * 32767).astype(np.int16)
    return np.ascontiguousarray(np.column_stack([pcm, pcm]))


# ===================================================================== main
def main():
    args = sys.argv[1:]
    shot = args[args.index("--shot") + 1] if "--shot" in args else None
    at = float(args[args.index("--at") + 1]) if "--at" in args else 12.0
    bench = "--bench" in args
    if shot or bench:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame as pg
    if not (shot or bench):
        pg.mixer.pre_init(SR, -16, 2, 512)
    pg.init()
    t0 = time.time()
    scene = Scene(pg)
    print("world built in %.1fs" % (time.time() - t0))
    small = pg.Surface((W, H))
    out = pg.Surface((W, H))
    if shot or bench:
        for _ in range(40):
            scene.step_snow(float(speed(at)), 1 / 30)
        if shot:
            scene.render(small, at)
            scene.post(small, out)
            pg.image.save(pg.transform.scale(out, (W * 2, H * 2)), shot)
            return
        t1 = time.time()
        for i in range(30):
            scene.step_snow(float(speed(at + i / 30)), 1 / 30)
            scene.render(small, at + i / 30)
            scene.post(small, out)
        print("%.1f ms per picture" % ((time.time() - t1) / 30 * 1000))
        return
    try:
        screen = pg.display.set_mode((W, H), pg.SCALED | pg.RESIZABLE)
        direct = True
    except Exception:
        screen = pg.display.set_mode((W * 2, H * 2))
        direct = False
    pg.display.set_caption("Night Train 3D")
    sound, muted = None, False
    try:
        sound = pg.mixer.Sound(buffer=build_audio().tobytes())
        sound.play(-1)
    except Exception as e:
        print("sound off:", e)
    clock, t, paused, frames, tfps = pg.time.Clock(), 0.0, False, 0, time.time()
    while True:
        dt = clock.tick(30) / 1000
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                return
            if e.type == pg.KEYDOWN:
                if e.key == pg.K_m and sound:
                    muted = not muted
                    sound.set_volume(0 if muted else 1)
                elif e.key == pg.K_SPACE:
                    paused = not paused
                    pg.mixer.pause() if paused else pg.mixer.unpause()
                elif e.key == pg.K_d:
                    scene.flags["dither"] = (scene.flags["dither"] + 1) % 4
                elif e.key == pg.K_c:
                    scene.flags["scan"] = not scene.flags["scan"]
                elif e.key == pg.K_b:
                    scene.flags["bloom"] = not scene.flags["bloom"]
        if not paused:
            t = (t + dt) % LOOP
            scene.step_snow(float(speed(t)), dt)
        scene.render(small, t)
        scene.post(small, out)
        if direct:
            screen.blit(out, (0, 0))
        else:
            pg.transform.scale(out, screen.get_size(), screen)
        pg.display.flip()
        frames += 1
        if time.time() - tfps > 1:
            pg.display.set_caption("Night Train 3D  -  %d fps" % frames)
            frames, tfps = 0, time.time()


if __name__ == "__main__":
    main()
