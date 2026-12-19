"""
Matrix Cyber Scarab Beetle — Lifelike Organic 3D Carapace + Huge Chessboard Mouse-Follow
========================================================================================
An ultra-lifelike, 60 FPS Python (Pygame + NumPy) simulation of a glossy obsidian
and neon-emerald Matrix scarab beetle walking across a huge glossy chessboard:
  - Organic, natural scarab anatomy: micro-striated 3D chitin carapace (elytra,
    scutellum, pronotum, head) with curved studio reflections, subtle chitin
    grain, sleek compound eyes, curved golden mandibles & live beaded antennae
  - Bowed muscular femurs, saber-curved spiny tibiae, sculpted teardrop tarsal
    beads, twin curved golden claws & real height-reactive ground shadows!
  - True World-Space Foot-Planted Alternating Tripod Gait (ZERO foot sliding!):
    every foot locks physically onto the chessboard tiles while planted, lifts
    cleanly with separating ground shadow during swing, and turns step-by-step!
  - Live Matrix code rain cascading inside the curved wing cases & thorax flanks
    with 3D cylindrical foreshortening and occasional warm amber-gold glyphs
  - Huge glossy scrollable chessboard where the beetle naturally steers, turns,
    and walks to follow your mouse cursor (or roams in an endless smooth loop!)

Controls:
  - Move Mouse      : Beetle turns & walks across the chessboard to follow cursor!
  - Click Left Mouse: Tap a square to send beetle there / wake mouse follow
  - A               : Toggle Auto-Loop patrol vs Mouse-Follow mode
  - T               : Switch Chessboard theme (Dark Cyber Obsidian / Classic Slate)
  - Space           : Pause / Resume
  - Up / Down       : Increase / Decrease walking speed
  - Esc / Q         : Quit

Optional headless export:
  python matrix_beetle.py --export-frame preview.png
  python matrix_beetle.py --export-gif matrix_beetle_loop.gif --frames 48 --fps 24
"""

from __future__ import annotations

import argparse
import math
import os
import numpy as np


# ---------------------------------------------------------------------------
# Helpers: Smooth Math, Angle Wrapping & Analytical 2D IK
# ---------------------------------------------------------------------------
def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _solve_2bone_ik_2d(
    root: tuple[float, float],
    target: tuple[float, float],
    l1: float,
    l2: float,
    bend_sign: float,
) -> tuple[float, float]:
    dx = target[0] - root[0]
    dy = target[1] - root[1]
    raw_d = math.hypot(dx, dy)
    dist = max(abs(l1 - l2) + 2.0, min(l1 + l2 - 1.5, raw_d))
    ux = dx / (raw_d + 1e-6)
    uy = dy / (raw_d + 1e-6)

    cos_a = _clamp((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist), -1.0, 1.0)
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    px = -uy * bend_sign
    py = ux * bend_sign
    return (
        root[0] + ux * (l1 * cos_a) + px * (l1 * sin_a),
        root[1] + uy * (l1 * cos_a) + py * (l1 * sin_a),
    )


def _quad_bezier(p0, p1, p2, n: int):
    pts = []
    for i in range(n + 1):
        u = i / n
        mt = 1.0 - u
        pts.append((
            mt * mt * p0[0] + 2.0 * mt * u * p1[0] + u * u * p2[0],
            mt * mt * p0[1] + 2.0 * mt * u * p1[1] + u * u * p2[1],
        ))
    return pts


# ---------------------------------------------------------------------------
# 1. Realistic Organic 3D-Shaded Chitin Plate Synthesizer (NumPy Bump + Striae!)
# ---------------------------------------------------------------------------
def _render_organic_shell_plate(
    pg,
    width: int,
    height: int,
    sdf_fn,
    dome_scale: float = 1.0,
    rim_width: float = 2.2,
    spec_gain: float = 1.0,
    add_striae: bool = False,
    eye_specs: list[tuple[float, float, float, float, float]] | None = None,
    seed: int = 11,
):
    """
    Synthesizes realistic glossy organic scarab chitin plates using analytical
    3D dome height fields + organic micro-pitting grain + optional scarab wing
    longitudinal striae (grooves) + curved studio overhead reflections + neon rims.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - width * 0.5) / (width * 0.5)
    ny = (yy - height * 0.5) / (height * 0.5)

    sdf = sdf_fn(nx, ny)
    px_scale = min(width, height) * 0.5
    dist_px = sdf * px_scale
    edge_aa = np.clip(0.5 - dist_px, 0.0, 1.0)

    # Organic convex 3D dome height field
    depth_in = np.maximum(0.0, -sdf)
    z_dome = np.sqrt(np.maximum(0.0, 1.0 - np.exp(-depth_in * 6.5))) * dome_scale

    # Subtle biological chitin surface micro-texture (delicate pores + curved elytra striae!)
    # Smooth low-amplitude organic pore grain (gives real insect shell realism!)
    noise = rng.normal(0.0, 1.0, size=(height // 2 + 2, width // 2 + 2)).astype(np.float32)
    # Bilinear smooth upscale via simple 2x repeat + 3x3 average
    n_up = np.repeat(np.repeat(noise, 2, axis=0), 2, axis=1)[:height, :width]
    n_pad = np.pad(n_up, 1, mode="edge")
    chitin_grain = (
        n_pad[0:-2, 1:-1] + n_pad[2:, 1:-1] + n_pad[1:-1, 0:-2] + n_pad[1:-1, 2:] + n_up * 2.0
    ) / 6.0
    z_bump = z_dome + chitin_grain * 0.0013

    if add_striae:
        # Subtle curved scarab longitudinal wing grooves following the oval wing contour!
        curve_x = np.abs(nx) / np.maximum(0.28, np.sqrt(np.maximum(0.08, 1.0 - 0.55 * (ny ** 2))))
        striae = np.sin(curve_x * 38.0) * 0.0042 * np.clip(depth_in * 5.0, 0.0, 1.0)
        z_bump = z_bump + striae

    dz_dy, dz_dx = np.gradient(z_bump)
    grad_gain = px_scale * 0.175
    N_x = -dz_dx * grad_gain
    N_y = -dz_dy * grad_gain
    N_z = np.ones_like(z_bump)
    nlen = np.sqrt(N_x * N_x + N_y * N_y + N_z * N_z) + 1e-6
    N_x /= nlen
    N_y /= nlen
    N_z /= nlen

    def spec_light(lx, ly, lz, power):
        ll = math.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / ll, ly / ll, lz / ll
        hx, hy, hz = lx, ly, lz + 1.0
        hl = math.sqrt(hx * hx + hy * hy + hz * hz)
        hx, hy, hz = hx / hl, hy / hl, hz / hl
        ndoth = np.maximum(0.0, N_x * hx + N_y * hy + N_z * hz)
        return ndoth ** power

    # Realistic studio softbox + subtle warm-cool iridescence (real scarab beetles have emerald-teal sheen!)
    spec_l = spec_light(-0.60, -0.46, 0.68, 16.0) * 0.62 + spec_light(-0.62, -0.42, 0.66, 82.0) * 0.98
    spec_r = spec_light( 0.60, -0.46, 0.68, 16.0) * 0.62 + spec_light( 0.62, -0.42, 0.66, 82.0) * 0.98
    spec_top = spec_light(0.0, -0.74, 0.68, 22.0) * 0.32
    spec_total = np.clip((spec_l + spec_r + spec_top) * spec_gain, 0.0, 1.25)

    # Iridescent emerald-teal Fresnel sheen near curved carapace edges
    fresnel = (1.0 - np.clip(N_z, 0.0, 1.0)) ** 2.25
    # Subtle natural dark shading toward the rear/underside of dome
    ambient_grad = np.clip(0.88 - 0.22 * ny, 0.55, 1.05)

    # 1) Base glossy wet-obsidian chitin with deep scarab-emerald iridescence
    base_rgb = np.zeros((height, width, 4), dtype=np.uint8)
    base_rgb[..., 0] = np.clip((2.0 + 14.0 * fresnel + 10.0 * spec_total * 0.28) * ambient_grad, 0, 255).astype(np.uint8)
    base_rgb[..., 1] = np.clip((6.0 + 52.0 * fresnel + 26.0 * spec_total * 0.42) * ambient_grad, 0, 255).astype(np.uint8)
    base_rgb[..., 2] = np.clip((5.0 + 34.0 * fresnel + 20.0 * spec_total * 0.36) * ambient_grad, 0, 255).astype(np.uint8)
    base_rgb[..., 3] = (edge_aa * 255.0).astype(np.uint8)

    # 2) Opaque black silhouette for clean plate-over-plate occlusion
    occ_rgb = np.zeros((height, width, 4), dtype=np.uint8)
    occ_rgb[..., 3] = np.clip((0.5 - (dist_px + 0.4)) * 255.0, 0, 255).astype(np.uint8)

    # 3) Curved studio glass specular sheen (composited ON TOP of Matrix code!)
    spec_rgb = np.zeros((height, width, 4), dtype=np.uint8)
    inner_fade = np.clip((-dist_px - 2.0) / 8.0, 0.0, 1.0)
    s_str = np.clip(spec_total * inner_fade, 0.0, 1.0)
    spec_rgb[..., 0] = np.clip(182.0 * s_str, 0, 255).astype(np.uint8)
    spec_rgb[..., 1] = np.clip(245.0 * s_str, 0, 255).astype(np.uint8)
    spec_rgb[..., 2] = np.clip(228.0 * s_str, 0, 255).astype(np.uint8)
    spec_rgb[..., 3] = np.clip(182.0 * (s_str ** 1.18) * edge_aa, 0, 255).astype(np.uint8)

    # 4) Razor-crisp Neon Mint-Green Rim Outline + Glossy Compound Eyes
    rim_rgb = np.zeros((height, width, 4), dtype=np.uint8)
    rim_core = np.exp(-((dist_px + 0.85) / (rim_width * 0.52)) ** 2)
    rim_halo = np.exp(-((dist_px + 0.95) / (rim_width * 2.0)) ** 2) * 0.58

    if eye_specs:
        for ex, ey, erx, ery, tilt in eye_specs:
            ct, st = math.cos(tilt), math.sin(tilt)
            dx_e, dy_e = nx - ex, ny - ey
            rx_e = (dx_e * ct - dy_e * st) / erx
            ry_e = (dx_e * st + dy_e * ct) / ery
            er_norm = np.sqrt(rx_e * rx_e + ry_e * ry_e)
            ed_px = (er_norm - 1.0) * (px_scale * min(erx, ery))

            in_eye = ed_px <= 0.5
            eye_aa = np.clip(0.5 - ed_px, 0.0, 1.0)
            ez = np.sqrt(np.maximum(0.0, 1.0 - np.minimum(1.0, er_norm ** 2)))
            # Subtle compound eye ommatidia micro-glint + sharp curved studio reflection
            gx = rx_e - (0.32 if ex > 0 else -0.32)
            gy = ry_e + 0.30
            glint = np.exp(-(gx * gx + gy * gy) / 0.11)
            ommat = 0.5 + 0.5 * np.sin(rx_e * 28.0) * np.sin(ry_e * 28.0)
            es = np.clip(4.0 + 20.0 * (ez ** 2.2) + 8.0 * ommat * ez + 220.0 * (glint ** 2.0), 0, 255)

            base_rgb[in_eye, 0] = np.clip(es[in_eye] * 0.72, 0, 255).astype(np.uint8)
            base_rgb[in_eye, 1] = np.clip(es[in_eye] * 1.00, 0, 255).astype(np.uint8)
            base_rgb[in_eye, 2] = np.clip(es[in_eye] * 0.90, 0, 255).astype(np.uint8)
            base_rgb[in_eye, 3] = np.maximum(base_rgb[in_eye, 3], (eye_aa[in_eye] * 255.0).astype(np.uint8))
            occ_rgb[in_eye, 3] = np.maximum(occ_rgb[in_eye, 3], (eye_aa[in_eye] * 255.0).astype(np.uint8))

            inner_side = np.clip((-rx_e * (1.0 if ex > 0 else -1.0)) * 1.45 + 0.45, 0.0, 1.0)
            head_clip = np.clip(1.0 - np.maximum(0.0, dist_px - 0.5) / 2.2, 0.0, 1.0)
            eye_core = np.exp(-((ed_px) / (rim_width * 0.50)) ** 2) * inner_side * head_clip
            eye_halo = np.exp(-((ed_px) / (rim_width * 1.55)) ** 2) * 0.46 * inner_side * head_clip
            rim_core = np.maximum(rim_core, eye_core)
            rim_halo = np.maximum(rim_halo, eye_halo)

    rim_val = np.clip(rim_core + rim_halo, 0.0, 1.0)
    rim_rgb[..., 0] = np.clip(218.0 * (rim_core ** 1.55) + 22.0 * rim_halo, 0, 255).astype(np.uint8)
    rim_rgb[..., 1] = np.clip(255.0 * np.minimum(1.0, rim_core * 1.2 + rim_halo * 0.95), 0, 255).astype(np.uint8)
    rim_rgb[..., 2] = np.clip(232.0 * (rim_core ** 1.15) + 138.0 * rim_halo, 0, 255).astype(np.uint8)
    rim_rgb[..., 3] = np.clip(255.0 * rim_val, 0, 255).astype(np.uint8)

    def to_surf(arr_rgba: np.ndarray):
        return pg.image.frombuffer(arr_rgba.tobytes(), (width, height), "RGBA")

    code_mask = dist_px < -(rim_width * 1.35)
    return to_surf(base_rgb), to_surf(occ_rgb), to_surf(spec_rgb), to_surf(rim_rgb), code_mask


# ---------------------------------------------------------------------------
# 2. Curved 3D-Foreshortened Matrix Code Streams Embedded Inside Carapace
# ---------------------------------------------------------------------------
class ShellMatrixCode:
    """
    Flowing Matrix code columns mapped onto the curved 3D carapace with realistic
    horizontal dome foreshortening near the edges (tighter spacing near flanks!)
    and crisp neon-mint + warm-amber glyphs!
    """

    def __init__(self, width: int, height: int, mask: np.ndarray, mode: str, seed: int = 101):
        self.W = width
        self.H = height
        self.mask = mask
        self.mode = mode
        rng = np.random.default_rng(seed)

        self.row_step = max(8, int(height * (0.044 if mode == "elytra" else 0.088)))
        n_rows = height // self.row_step + 4

        # Place columns using sin(u) cylindrical dome projection -> naturally denser near curved sides!
        self.columns = []
        n_slots = 15 if mode == "elytra" else 11
        for k in range(n_slots):
            u = ((k + 0.5) / n_slots) * 2.0 - 1.0  # -1..+1
            # Cylindrical dome projection compresses spacing gracefully toward curved carapace sides!
            nx = math.sin(u * math.pi * 0.46)
            cx = int(width * 0.5 + nx * width * 0.47)
            cx = max(3, min(width - 4, cx))

            if mode == "pronotum" and abs(nx) < 0.34:
                continue
            if mode == "elytra" and abs(nx) < 0.08:
                continue

            ys = np.flatnonzero(mask[:, cx])
            if len(ys) < 6:
                continue

            self.columns.append({
                "x": cx,
                "nx": nx,
                "y_min": int(ys[0]),
                "y_max": int(ys[-1]),
                "speed": float(rng.uniform(22.0, 52.0)),
                "offset1": float(rng.uniform(0.0, height)),
                "offset2": float(rng.uniform(0.0, height)),
                "len1": float(rng.uniform(height * 0.28, height * 0.64)),
                "len2": float(rng.uniform(height * 0.20, height * 0.46)),
                "char_seeds": rng.integers(0, 10000, size=n_rows, dtype=np.int32),
                "char_rates": rng.uniform(2.0, 7.5, size=n_rows).astype(np.float32),
                "amber_slots": rng.random(n_rows) < (0.11 if (mode == "elytra" and nx > 0.14) else 0.015),
                "skip_slots": rng.random(n_rows) < (0.28 if mode == "elytra" else 0.26),
            })

    def render_onto(self, target_surf, time_s: float, green_atlas, amber_atlas, n_chars: int):
        target_surf.fill((0, 0, 0, 0))
        blits = []
        n_lvl = len(green_atlas)
        step_r = self.row_step
        H = self.H
        mask = self.mask

        for col in self.columns:
            cx = col["x"]
            y_min, y_max = col["y_min"], col["y_max"]
            span = max(20.0, float(y_max - y_min + 36))

            drift = (time_s * col["speed"] * 0.46) % step_r
            head1 = y_min - 16.0 + ((time_s * col["speed"] + col["offset1"]) % (span + col["len1"]))
            head2 = y_min - 16.0 + ((time_s * col["speed"] * 0.76 + col["offset2"]) % (span + col["len2"]))

            seeds, rates = col["char_seeds"], col["char_rates"]
            ambers, skips = col["amber_slots"], col["skip_slots"]
            len1, len2 = col["len1"], col["len2"]

            y_start = y_min if self.mode == "elytra" else max(y_min, int(H * 0.52))
            r0 = max(0, y_start // step_r)
            r1 = min(len(seeds) - 1, (y_max // step_r) + 1)

            for r in range(r0, r1):
                if skips[r]:
                    continue
                cy = int(r * step_r + drift)
                if cy < y_start or cy > y_max or cy >= H - 3 or cy < 3:
                    continue
                if not mask[cy, cx]:
                    continue

                d1 = head1 - cy
                d2 = head2 - cy
                b1 = ((1.0 - d1 / len1) ** 1.6 + (0.48 if d1 < step_r * 1.1 else 0.0)) if (0.0 <= d1 <= len1) else 0.0
                b2 = (((1.0 - d2 / len2) ** 1.75) * 0.85 + (0.36 if d2 < step_r else 0.0)) if (0.0 <= d2 <= len2) else 0.0

                bright = min(1.0, 0.24 + max(b1, b2) * 0.86 + 0.14 * (abs(col["nx"]) ** 1.5))
                lvl = min(n_lvl - 1, max(0, int(bright * (n_lvl - 1))))
                ch_idx = int((seeds[r] + int(time_s * rates[r])) % n_chars)

                spr = amber_atlas[lvl][ch_idx] if (ambers[r] and lvl >= 2) else green_atlas[lvl][ch_idx]
                blits.append((spr, (cx - spr.get_width() // 2, cy - spr.get_height() // 2)))

        if blits:
            target_surf.blits(blits)


# ---------------------------------------------------------------------------
# 3. World-Space Foot-Planted Walking Scarab on a Huge Glossy Chessboard!
# ---------------------------------------------------------------------------
class ChessboardMatrixBeetle:
    """
    A lifelike organic Matrix scarab walking on a huge, smoothly scrolling glossy
    chessboard. Tracks your mouse cursor smoothly across squares with TRUE
    world-space foot-planted alternating tripod gait (zero foot sliding!) and
    realistic soft ground shadows beneath every leg and curved shell plate!
    """

    def __init__(self, width: int = 1120, height: int = 760, headless: bool = False):
        if headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"

        import pygame
        self.pg = pygame
        pygame.init()
        pygame.font.init()

        self.W = width
        self.H = height
        self.headless = headless

        if headless:
            self.screen = pygame.Surface((width, height))
        else:
            pygame.display.set_caption("Matrix Cyber Scarab on Chessboard — سوسک ماتریکسی روی صفحه شطرنجی")
            self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)

        self.rng = np.random.default_rng(77)

        # Master beetle scale & large chessboard tile size
        self.S = 148.0          # crisp detailed beetle size (~290px tall across ~3.5 chess tiles!)
        self.tile_size = 96.0   # spacious glossy chessboard squares

        # World coordinates: beetle starts at center of the large chessboard facing UP (-pi/2)
        self.wx = 0.0
        self.wy = 0.0
        self.heading = -math.pi * 0.5   # 0=+X right, -pi/2=-Y up
        self.speed = 0.0
        self.ang_vel = 0.0
        self.speed_mult = 1.0

        # Smooth camera following beetle across the HUGE infinite chessboard
        self.cam_x = 0.0
        self.cam_y = 0.0

        # Interaction state: starts in graceful Auto-Loop patrol until mouse moves inside window!
        self.auto_patrol = True
        self.mouse_screen = (width * 0.5, height * 0.30)
        self.target_wx = 0.0
        self.target_wy = -240.0
        self.has_mouse_target = False

        # Head curiosity turn relative to body heading
        self.head_turn = 0.0
        self.time_s = 0.0
        self.paused = False
        self.classic_theme = False  # False = Dark Luxury Obsidian Chessboard; True = Bright Marble Chessboard

        # Footstep ripple highlights left gently on chessboard tiles
        self.step_ripples: list[list[float]] = []  # [wx, wy, age, max_age]

        # Build surfaces, glyph atlases, organic 3D chitin plates, and 6 world-space legs!
        self._init_surfaces(width, height)
        self._build_glyph_atlases()
        self._bake_shell_plates()
        self._init_world_legs()

        self.hud_font = self._pick_font(13)
        self.coord_font = self._pick_font(11)

    def _init_surfaces(self, width: int, height: int):
        pg = self.pg
        self.W = width
        self.H = height
        self.scene_layer = pg.Surface((width, height))
        self.shadow_layer = pg.Surface((width, height), pg.SRCALPHA)
        self.glow_layer = pg.Surface((width, height))
        self.bloom_w1 = max(64, width // 4)
        self.bloom_h1 = max(64, height // 4)
        self.bloom_w2 = max(32, width // 8)
        self.bloom_h2 = max(32, height // 8)

    def _pick_font(self, size: int):
        pg = self.pg
        avail = set(pg.font.get_fonts())
        for name in ("consolas", "cascadiamono", "lucidaconsole", "couriernew", "msgothic"):
            if name in avail:
                return pg.font.SysFont(name, size, bold=True)
        return pg.font.SysFont(None, size, bold=True)

    def _build_glyph_atlases(self):
        chars = list("0110012356789CMVENOT10:=|-01750")
        self.n_chars = len(chars)

        green_pal = [
            (6, 56, 36), (10, 98, 64), (16, 148, 96), (28, 198, 130),
            (58, 238, 162), (116, 255, 198), (188, 255, 228), (242, 255, 248),
        ]
        amber_pal = [
            (72, 46, 16), (115, 76, 26), (158, 108, 36), (198, 140, 48),
            (228, 170, 68), (248, 200, 98), (255, 224, 148), (255, 242, 202),
        ]

        f_ely = self._pick_font(max(9, int(self.S * 0.068)))
        f_pro = self._pick_font(max(8, int(self.S * 0.050)))

        def make_atlas(font, pal):
            out = []
            for col in pal:
                row = []
                for ch in chars:
                    s = font.render(ch, True, col)
                    if not self.headless:
                        s = s.convert_alpha()
                    row.append(s)
                out.append(row)
            return out

        self.ely_green = make_atlas(f_ely, green_pal)
        self.ely_amber = make_atlas(f_ely, amber_pal)
        self.pro_green = make_atlas(f_pro, green_pal)
        self.pro_amber = make_atlas(f_pro, amber_pal)

    def _bake_shell_plates(self):
        pg = self.pg
        S = self.S

        # ---- 1. Twin Organic Scarab Elytra (with Micro-Striae & Scutellum Notch!) ----
        ew = max(120, int(S * 1.18))
        eh = max(140, int(S * 1.34))
        self.ely_w, self.ely_h = ew, eh

        def sdf_single_wing(nx, ny, side: float):
            sx = nx * side
            y_c = np.clip((ny + 0.88) / 1.76, 0.0, 1.0)
            outer_x = 0.88 * (np.maximum(0.0, np.sin(np.power(y_c, 0.72) * np.pi)) ** 0.30)
            outer_x = outer_x * (0.95 + 0.06 * np.sin(y_c * np.pi * 1.25))
            # Iconic subtle triangular scutellum cutout right at top-center + rear cleft at bottom
            seam_gap = (
                0.022
                + 0.125 * np.exp(-((y_c) / 0.068) ** 2)
                + 0.095 * np.exp(-((y_c - 1.0) / 0.075) ** 2)
            )
            cx_w = 0.5 * (seam_gap + outer_x)
            hx_w = np.maximum(0.02, 0.5 * (outer_x - seam_gap))
            dx = np.abs(sx - cx_w) - hx_w
            dy = np.abs(ny) - 0.88
            r_round = 0.14
            qx = np.maximum(dx + r_round, 0.0)
            qy = np.maximum(dy + r_round, 0.0)
            return np.sqrt(qx * qx + qy * qy) - r_round + np.minimum(np.maximum(dx, dy), 0.0)

        def sdf_elytra(nx, ny):
            return np.minimum(sdf_single_wing(nx, ny, -1.0), sdf_single_wing(nx, ny, +1.0))

        (
            self.ely_base, self.ely_occ, self.ely_spec, self.ely_rim, self.ely_mask
        ) = _render_organic_shell_plate(
            pg, ew, eh, sdf_elytra, dome_scale=1.22, rim_width=max(1.8, S * 0.013),
            spec_gain=1.12, add_striae=True, seed=11,
        )
        self.ely_code_surf = pg.Surface((ew, eh), pg.SRCALPHA)
        self.ely_matrix = ShellMatrixCode(ew, eh, self.ely_mask, mode="elytra", seed=108)

        # ---- 2. Pronotum (Domed Thorax Armor Shield with Organic Micro-Chitin Grain!) ----
        pw = max(100, int(S * 0.98))
        ph = max(62, int(S * 0.55))
        self.pro_w, self.pro_h = pw, ph

        def sdf_pronotum(nx, ny):
            y_c = np.clip((ny + 0.80) / 1.60, 0.0, 1.0)
            half_w = 0.56 + 0.30 * (y_c ** 0.55) - 0.04 * (y_c ** 3.2)
            top_y = -0.78 + 0.10 * (nx * nx)
            bot_y = 0.78 - 0.08 * (nx * nx)
            cy = 0.5 * (top_y + bot_y)
            hy = 0.5 * (bot_y - top_y)
            dx = np.abs(nx) - half_w
            dy = np.abs(ny - cy) - hy
            r_round = 0.26
            qx = np.maximum(dx + r_round, 0.0)
            qy = np.maximum(dy + r_round, 0.0)
            return np.sqrt(qx * qx + qy * qy) - r_round + np.minimum(np.maximum(dx, dy), 0.0)

        (
            self.pro_base, self.pro_occ, self.pro_spec, self.pro_rim, self.pro_mask
        ) = _render_organic_shell_plate(
            pg, pw, ph, sdf_pronotum, dome_scale=1.14, rim_width=max(1.7, S * 0.0125),
            spec_gain=1.20, add_striae=False, seed=22,
        )
        self.pro_code_surf = pg.Surface((pw, ph), pg.SRCALPHA)
        self.pro_matrix = ShellMatrixCode(pw, ph, self.pro_mask, mode="pronotum", seed=209)

        # ---- 3. Sleek Head Shield + Faceted Glossy Compound Eyes ----
        hw = max(76, int(S * 0.64))
        hh = max(50, int(S * 0.39))
        self.head_w, self.head_h = hw, hh

        def sdf_head(nx, ny):
            y_c = np.clip((ny + 0.76) / 1.52, 0.0, 1.0)
            half_w = 0.36 + 0.42 * (y_c ** 0.72)
            top_y = -0.74 + 0.08 * (nx * nx)
            bot_y = 0.78 - 0.16 * (nx * nx)
            cy = 0.5 * (top_y + bot_y)
            hy = 0.5 * (bot_y - top_y)
            dx = np.abs(nx) - half_w
            dy = np.abs(ny - cy) - hy
            r_round = 0.24
            qx = np.maximum(dx + r_round, 0.0)
            qy = np.maximum(dy + r_round, 0.0)
            return np.sqrt(qx * qx + qy * qy) - r_round + np.minimum(np.maximum(dx, dy), 0.0)

        eye_specs = [
            (-0.62, 0.04, 0.21, 0.32,  0.34),
            ( 0.62, 0.04, 0.21, 0.32, -0.34),
        ]
        (
            self.head_base, self.head_occ, self.head_spec, self.head_rim, _
        ) = _render_organic_shell_plate(
            pg, hw, hh, sdf_head, dome_scale=1.0, rim_width=max(1.6, S * 0.011),
            spec_gain=1.12, eye_specs=eye_specs, seed=33,
        )

    # ----- Coordinate Transforms: Beetle Local Space <-> World Space -----
    # In Beetle Local Space (matching plate drawing):
    #   lx > 0 : right side of beetle, lx < 0 : left side
    #   ly < 0 : forward (head),       ly > 0 : backward (tail)
    # World heading `heading`: 0 means facing +X, -pi/2 means facing -Y (up on screen).
    # So local (lx, ly) rotates by `rot = heading + pi/2`!
    def _local_to_world(self, lx: float, ly: float, bx: float | None = None, by: float | None = None, hdg: float | None = None) -> tuple[float, float]:
        rot = (self.heading if hdg is None else hdg) + math.pi * 0.5
        c, s = math.cos(rot), math.sin(rot)
        ox = self.wx if bx is None else bx
        oy = self.wy if by is None else by
        return (ox + (lx * c - ly * s) * self.S, oy + (lx * s + ly * c) * self.S)

    def _world_to_screen(self, wx: float, wy: float) -> tuple[float, float]:
        return (self.W * 0.5 + (wx - self.cam_x), self.H * 0.5 + (wy - self.cam_y))

    # ----- True World-Space Foot-Planted Leg State Machine (6 Scarab Legs!) -----
    def _init_world_legs(self):
        # Leg blueprints (pair, side, tripod_group, root_loc, ankle_rest_loc, tarsus_loc_offset)
        # Tripod 0: L1, R2, L3  |  Tripod 1: R1, L2, R3
        specs = [
            (0, -1.0, 0, (-0.34, -0.44), (-0.68, -0.82), (-0.05, -0.32)),
            (0, +1.0, 1, ( 0.34, -0.44), ( 0.68, -0.82), ( 0.05, -0.32)),
            (1, -1.0, 1, (-0.44, -0.08), (-0.78,  0.26), ( 0.02,  0.22)),
            (1, +1.0, 0, ( 0.44, -0.08), ( 0.78,  0.26), (-0.02,  0.22)),
            (2, -1.0, 0, (-0.38,  0.22), (-0.62,  0.78), ( 0.19,  0.29)),
            (2, +1.0, 1, ( 0.38,  0.22), ( 0.62,  0.78), (-0.19,  0.29)),
        ]
        self.legs = []
        for pair, side, tripod, root_l, ank_l, tar_l in specs:
            awx, awy = self._local_to_world(ank_l[0], ank_l[1])
            self.legs.append({
                "pair": pair,
                "side": side,
                "tripod": tripod,
                "root_loc": root_l,
                "ankle_rest": ank_l,
                "tarsus_off": tar_l,
                # World-space planted ankle coordinates!
                "wx": awx,
                "wy": awy,
                "stepping": False,
                "step_t": 0.0,
                "step_dur": 0.16,
                "start_x": awx,
                "start_y": awy,
                "end_x": awx,
                "end_y": awy,
                "lift": 0.0,
            })
        self.active_tripod = 0
        self.tripod_cooldown = 0.0
        self.body_sway = 0.0

    def _update_steering_and_gait(self, dt: float):
        if self.paused:
            return

        # 1) Determine world target: Auto-Loop smooth figure-8 / wandering patrol OR live mouse cursor!
        if self.auto_patrol or not self.has_mouse_target:
            # Graceful endless figure-8 patrol across the giant chessboard!
            ang = self.time_s * 0.42 * self.speed_mult
            self.target_wx = math.sin(ang) * 440.0
            self.target_wy = math.sin(ang * 2.0) * 260.0 - 120.0
        else:
            # Convert live mouse screen coordinates to exact world chessboard point!
            self.target_wx = self.cam_x + (self.mouse_screen[0] - self.W * 0.5)
            self.target_wy = self.cam_y + (self.mouse_screen[1] - self.H * 0.5)

        dx = self.target_wx - self.wx
        dy = self.target_wy - self.wy
        dist = math.hypot(dx, dy)

        # Desired heading toward target
        desired_hdg = math.atan2(dy, dx)
        ang_err = _wrap_angle(desired_hdg - self.heading)

        # Head turns curiously toward target even when standing still near mouse cursor!
        target_head = _clamp(ang_err * 0.52, -0.34, 0.34)
        self.head_turn += (target_head - self.head_turn) * (1.0 - math.exp(-9.0 * dt))

        # Natural insect locomotion: turns smoothly and scurries briskly toward mouse,
        # slowing organically as it arrives right in front of the cursor!
        stop_dist = self.S * 0.92 if (not self.auto_patrol and self.has_mouse_target) else 24.0
        max_spd = 195.0 * self.speed_mult
        max_turn = 3.4 * self.speed_mult

        if dist > stop_dist:
            # Steer smoothly toward cursor
            turn_cmd = _clamp(ang_err * 4.2, -max_turn, max_turn)
            # Slow forward crawl while making a sharp turn so it pivots naturally on its legs!
            align_fac = max(0.18, math.cos(min(math.pi * 0.48, abs(ang_err))))
            arrive_fac = _clamp((dist - stop_dist) / (self.S * 1.15), 0.0, 1.0)
            target_spd = max_spd * align_fac * (0.28 + 0.72 * arrive_fac)
        else:
            # Gently face cursor when arrived, then rest calmly while codes & antennae stay alive!
            turn_cmd = _clamp(ang_err * 2.8, -max_turn * 0.6, max_turn * 0.6) if abs(ang_err) > 0.14 else 0.0
            target_spd = 0.0

        self.ang_vel += (turn_cmd - self.ang_vel) * (1.0 - math.exp(-10.0 * dt))
        self.speed += (target_spd - self.speed) * (1.0 - math.exp(-8.5 * dt))

        # Integrate beetle world pose
        self.heading = _wrap_angle(self.heading + self.ang_vel * dt)
        self.wx += math.cos(self.heading) * self.speed * dt
        self.wy += math.sin(self.heading) * self.speed * dt

        # Smooth camera follow across the huge chessboard (gentle deadzone/lag feels cinematic!)
        cam_lead_x = self.wx + math.cos(self.heading) * (self.speed * 0.22)
        cam_lead_y = self.wy + math.sin(self.heading) * (self.speed * 0.22)
        cam_smooth = 1.0 - math.exp(-3.6 * dt)
        self.cam_x += (cam_lead_x - self.cam_x) * cam_smooth
        self.cam_y += (cam_lead_y - self.cam_y) * cam_smooth

        # 2) World-Space Alternating Tripod Foot-Planting State Machine!
        # Compute how stretched each planted leg is from its ideal resting world position
        any_stepping = False
        tripod_err = [0.0, 0.0]
        for leg in self.legs:
            if leg["stepping"]:
                any_stepping = True
                leg["step_t"] += dt / max(0.08, leg["step_dur"])
                if leg["step_t"] >= 1.0:
                    leg["stepping"] = False
                    leg["step_t"] = 0.0
                    leg["wx"] = leg["end_x"]
                    leg["wy"] = leg["end_y"]
                    leg["lift"] = 0.0
                    # Subtle glowing emerald footstep ripple on the chessboard tile where claw plants!
                    rot = self.heading + math.pi * 0.5
                    c, s = math.cos(rot), math.sin(rot)
                    to = leg["tarsus_off"]
                    fx = leg["wx"] + (to[0] * c - to[1] * s) * self.S
                    fy = leg["wy"] + (to[0] * s + to[1] * c) * self.S
                    self.step_ripples.append([fx, fy, 0.0, 0.42])
                else:
                    u = _smoothstep(leg["step_t"])
                    leg["wx"] = _lerp(leg["start_x"], leg["end_x"], u)
                    leg["wy"] = _lerp(leg["start_y"], leg["end_y"], u)
                    leg["lift"] = math.sin(leg["step_t"] * math.pi) ** 1.05
            else:
                ideal_x, ideal_y = self._local_to_world(leg["ankle_rest"][0], leg["ankle_rest"][1])
                err = math.hypot(leg["wx"] - ideal_x, leg["wy"] - ideal_y)
                tripod_err[leg["tripod"]] = max(tripod_err[leg["tripod"]], err)

        # Trigger alternating tripod step when current tripod stretches past natural stride threshold!
        step_thresh = self.S * 0.165
        if not any_stepping:
            self.tripod_cooldown = max(0.0, self.tripod_cooldown - dt)
            # Pick whichever tripod is more stretched (favoring strict alternation!)
            cand = self.active_tripod
            if tripod_err[cand] < step_thresh and tripod_err[1 - cand] > step_thresh * 1.15:
                cand = 1 - cand

            if tripod_err[cand] > step_thresh and self.tripod_cooldown <= 0.0:
                # Predict beetle pose half a step ahead so feet reach naturally forward!
                step_dur = _clamp(0.21 - (self.speed / 320.0) * 0.08, 0.11, 0.22) / max(0.5, self.speed_mult)
                lead_t = step_dur * 0.62
                fut_hdg = _wrap_angle(self.heading + self.ang_vel * lead_t)
                fut_wx = self.wx + math.cos(fut_hdg) * self.speed * lead_t
                fut_wy = self.wy + math.sin(fut_hdg) * self.speed * lead_t

                for leg in self.legs:
                    if leg["tripod"] == cand:
                        tx, ty = self._local_to_world(
                            leg["ankle_rest"][0], leg["ankle_rest"][1],
                            bx=fut_wx, by=fut_wy, hdg=fut_hdg,
                        )
                        leg["stepping"] = True
                        leg["step_t"] = 0.0
                        leg["step_dur"] = step_dur
                        leg["start_x"] = leg["wx"]
                        leg["start_y"] = leg["wy"]
                        leg["end_x"] = tx
                        leg["end_y"] = ty
                        leg["lift"] = 0.0

                self.active_tripod = 1 - cand
                self.tripod_cooldown = 0.02

        # Subtle natural body sway counter-balancing whichever tripod is lifted!
        sway_target = 0.0
        for leg in self.legs:
            if leg["stepping"] and leg["pair"] == 1:
                sway_target = -leg["side"] * leg["lift"] * 0.032
        self.body_sway += (sway_target - self.body_sway) * (1.0 - math.exp(-14.0 * dt))

        # Update footstep ripples
        alive = []
        for rp in self.step_ripples:
            rp[2] += dt
            if rp[2] < rp[3]:
                alive.append(rp)
        self.step_ripples = alive

    # ----- Rendering: Large Glossy Cyber Chessboard With Beetle Glow Reflection -----
    def _draw_chessboard(self, scene_surf, glow_surf):
        pg = self.pg
        W, H = self.W, self.H
        ts = self.tile_size

        # World bounds visible on screen
        wx0 = self.cam_x - W * 0.5
        wy0 = self.cam_y - H * 0.5
        col0 = int(math.floor(wx0 / ts)) - 1
        col1 = int(math.ceil((wx0 + W) / ts)) + 1
        row0 = int(math.floor(wy0 / ts)) - 1
        row1 = int(math.ceil((wy0 + H) / ts)) + 1

        if self.classic_theme:
            # High-contrast refined stone/marble chessboard (keeps neon glow crisp!)
            dark_fill = (18, 26, 24)
            light_fill = (76, 94, 88)
            bevel_dark = (28, 42, 38)
            bevel_light = (102, 126, 118)
            grid_line = (12, 18, 16)
            coord_col = (54, 72, 66)
        else:
            # Luxury polished dark obsidian & satin charcoal-jade cyber chessboard!
            dark_fill = (5, 9, 9)
            light_fill = (26, 41, 38)
            bevel_dark = (11, 19, 18)
            bevel_light = (38, 60, 56)
            grid_line = (3, 6, 6)
            coord_col = (44, 74, 68)

        letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
        for r in range(row0, row1 + 1):
            sy = int(round(r * ts - wy0))
            sh = int(round((r + 1) * ts - wy0)) - sy
            for c in range(col0, col1 + 1):
                sx = int(round(c * ts - wx0))
                sw = int(round((c + 1) * ts - wx0)) - sx
                is_light = ((r + c) & 1) == 0

                fill = light_fill if is_light else dark_fill
                bev = bevel_light if is_light else bevel_dark
                rect = (sx, sy, sw, sh)
                pg.draw.rect(scene_surf, fill, rect)

                # Subtle glossy chamfer highlight on top & left edge of each tile
                pg.draw.line(scene_surf, bev, (sx + 1, sy + 1), (sx + sw - 2, sy + 1), 1)
                pg.draw.line(scene_surf, bev, (sx + 1, sy + 1), (sx + 1, sy + sh - 2), 1)
                pg.draw.rect(scene_surf, grid_line, rect, 1)

                # Subtle chess coordinate stamp on alternating tiles (e.g. C4, D5)
                if is_light and sw >= 60:
                    lbl = f"{letters[c % len(letters)]}{(-r) % 99 + 1}"
                    t_s = self.coord_font.render(lbl, True, coord_col)
                    scene_surf.blit(t_s, (sx + 6, sy + 5))

        # Soft emerald neon reflection cast by the glowing beetle onto the glossy tiles beneath it!
        bsx, bsy = self._world_to_screen(self.wx, self.wy)
        refl_r = int(self.S * 1.45)
        for k in range(6, 0, -1):
            frac = k / 6.0
            rr = int(refl_r * frac)
            g_v = int(20 * ((1.15 - frac) ** 1.3))
            pg.draw.circle(glow_surf, (2, g_v, int(g_v * 0.68)), (int(bsx), int(bsy)), rr)

        # Delicate emerald footstep ripples on chessboard squares where claws just planted!
        for rx_w, ry_w, age, max_age in self.step_ripples:
            u = age / max_age
            fade = (1.0 - u) ** 1.6
            rsx, rsy = self._world_to_screen(rx_w, ry_w)
            rad = max(3, int(self.S * (0.04 + 0.14 * u)))
            col = (int(15 * fade), int(125 * fade), int(85 * fade))
            pg.draw.circle(glow_surf, col, (int(rsx), int(rsy)), rad, 1)

        # Subtle glowing target marker at the user's mouse cursor on the chessboard!
        if not self.auto_patrol and self.has_mouse_target and not self.headless:
            tsx, tsy = self._world_to_screen(self.target_wx, self.target_wy)
            pulse = 1.0 + 0.16 * math.sin(self.time_s * 5.2)
            r_in = max(4, int(6 * pulse))
            r_out = max(10, int(17 * pulse))
            pg.draw.circle(glow_surf, (45, 220, 155), (int(tsx), int(tsy)), r_out, 1)
            pg.draw.circle(glow_surf, (140, 255, 210), (int(tsx), int(tsy)), r_in, 1)
            pg.draw.circle(scene_surf, (190, 255, 232), (int(tsx), int(tsy)), 2)

    # ----- Drawing: Smooth Bowed Organic Limb Segment (Bezier Muscular Tube!) -----
    def _draw_organic_curved_limb(
        self,
        scene_surf,
        shadow_surf,
        pts: list[tuple[float, float]],
        r_start: float,
        r_mid: float,
        r_end: float,
        base_col: tuple[int, int, int],
        hi_col: tuple[int, int, int],
        edge_col: tuple[int, int, int],
        shadow_off: tuple[float, float],
        shadow_alpha: int,
    ):
        pg = self.pg
        n = len(pts) - 1
        if n < 1:
            return

        # Compute organic tapered left/right contour around smooth curve
        left_p, right_p, hi_p = [], [], []
        sh_left, sh_right = [], []
        sox, soy = shadow_off

        for i, p in enumerate(pts):
            u = i / n
            # Muscular profile: swells smoothly near r_mid then tapers organically
            if u < 0.5:
                r = _lerp(r_start, r_mid, _smoothstep(u * 2.0))
            else:
                r = _lerp(r_mid, r_end, _smoothstep((u - 0.5) * 2.0))

            p_prev = pts[max(0, i - 1)]
            p_next = pts[min(n, i + 1)]
            dx, dy = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
            L = math.hypot(dx, dy) + 1e-6
            nx, ny = -dy / L, dx / L

            left_p.append((p[0] + nx * r, p[1] + ny * r))
            right_p.append((p[0] - nx * r, p[1] - ny * r))
            hi_p.append((p[0] + nx * r * 0.34, p[1] + ny * r * 0.34))

            sh_r = r * 1.18
            sh_left.append((p[0] + sox + nx * sh_r, p[1] + soy + ny * sh_r))
            sh_right.append((p[0] + sox - nx * sh_r, p[1] + soy - ny * sh_r))

        # 1) Soft ground shadow projected onto chessboard tile!
        sh_poly = sh_left + sh_right[::-1]
        pg.draw.polygon(shadow_surf, (0, 0, 0, shadow_alpha), sh_poly)

        # 2) Organic dark chitin limb body
        body_poly = left_p + right_p[::-1]
        pg.draw.polygon(scene_surf, base_col, body_poly)
        pg.draw.circle(scene_surf, base_col, (int(pts[0][0]), int(pts[0][1])), max(1, int(r_start)))
        pg.draw.circle(scene_surf, base_col, (int(pts[-1][0]), int(pts[-1][1])), max(1, int(r_end)))

        # 3) Multi-band curved 3D chitin shading (deep dark outer shadow + rich metallic studio highlight!)
        for i in range(n):
            u = i / n
            w_mid = max(2, int(_lerp(r_start, r_end, u) * 0.72))
            w_hi  = max(1, int(_lerp(r_start, r_end, u) * 0.34))
            mid_col = (
                (base_col[0] + hi_col[0]) // 2,
                (base_col[1] + hi_col[1]) // 2,
                (base_col[2] + hi_col[2]) // 2,
            )
            pg.draw.line(scene_surf, mid_col, hi_p[i], hi_p[i + 1], w_mid)
            pg.draw.line(scene_surf, hi_col, hi_p[i], hi_p[i + 1], w_hi)

        # Soft subtle chitin rim contour (no harsh vector wireframe!)
        sub_edge = (edge_col[0] // 2, edge_col[1] // 2, edge_col[2] // 2)
        pg.draw.aalines(scene_surf, sub_edge, True, body_poly)

    # ----- Drawing: One Lifelike Curved Spiny Scarab Leg (With Ground Shadow & Organic Spurs!) -----
    def _draw_world_scarab_leg(self, scene_surf, shadow_surf, glow_surf, leg: dict, b_hdg: float):
        pg = self.pg
        S = self.S
        pair = leg["pair"]
        side = leg["side"]
        lift = leg["lift"]

        # Hip socket in world -> screen
        rwx, rwy = self._local_to_world(leg["root_loc"][0], leg["root_loc"][1], hdg=b_hdg)
        root = self._world_to_screen(rwx, rwy)
        ankle = self._world_to_screen(leg["wx"], leg["wy"])

        # Leg scale & shadow lift response (lifted leg rises slightly & casts separated softer shadow!)
        lift_px = lift * S * 0.085
        # Light comes slightly from upper-left (-0.4, -0.5) -> shadow falls gently toward (+X, +Y)!
        base_sh_x = S * 0.055
        base_sh_y = S * 0.075
        sh_off = (base_sh_x + lift_px * 1.35, base_sh_y + lift_px * 1.55)
        sh_alpha = int(_lerp(135, 62, lift))

        if pair == 0:
            l_fem, l_tib = 0.34 * S, 0.35 * S
            bend_sign = side
            n_spines = 4
            spine_fill = (24, 46, 42)
            spine_rim = (212, 238, 228)
            tip_col = (232, 168, 86)
            bow_f, bow_t = 0.14 * side, 0.13 * side
        elif pair == 1:
            l_fem, l_tib = 0.31 * S, 0.35 * S
            bend_sign = -side
            n_spines = 4
            spine_fill = (36, 42, 24)
            spine_rim = (230, 178, 86)
            tip_col = (236, 180, 92)
            bow_f, bow_t = -0.14 * side, 0.11 * side
        else:
            l_fem, l_tib = 0.35 * S, 0.45 * S
            bend_sign = -side
            n_spines = 4
            spine_fill = (32, 32, 18)
            spine_rim = (238, 184, 92)
            tip_col = (242, 188, 96)
            bow_f, bow_t = -0.15 * side, 0.12 * side

        # Visual lift nudges the raised foot slightly upward in perspective
        ankle_vis = (ankle[0], ankle[1] - lift_px * 0.55)
        knee = _solve_2bone_ik_2d(root, ankle_vis, l_fem, l_tib, bend_sign)

        # Outward unit direction away from beetle centerline (for natural bowing & outer spines!)
        rot = b_hdg + math.pi * 0.5
        c_r, s_r = math.cos(rot), math.sin(rot)
        out_vx, out_vy = side * c_r, side * s_r

        # 1) Bowed Muscular Femur (root -> knee)
        f_mid_x = 0.5 * (root[0] + knee[0])
        f_mid_y = 0.5 * (root[1] + knee[1])
        fdx, fdy = knee[0] - root[0], knee[1] - root[1]
        flen = math.hypot(fdx, fdy) + 1e-6
        fnx, fny = -fdy / flen, fdx / flen
        if fnx * out_vx + fny * out_vy < 0:
            fnx, fny = -fnx, -fny
        f_ctrl = (f_mid_x + fnx * flen * abs(bow_f), f_mid_y + fny * flen * abs(bow_f))
        fem_pts = _quad_bezier(root, f_ctrl, knee, 7)

        lift_hi = 1.0 + 0.14 * lift
        f_base = (min(255, int(10 * lift_hi)), min(255, int(44 * lift_hi)), min(255, int(26 * lift_hi)))
        f_hi   = (min(255, int(92 * lift_hi)), min(255, int(208 * lift_hi)), min(255, int(152 * lift_hi)))
        f_edge = (24, 148, 90) if pair > 0 else (85, 196, 174)
        self._draw_organic_curved_limb(
            scene_surf, shadow_surf, fem_pts,
            r_start=S * 0.044, r_mid=S * (0.056 if pair == 2 else 0.050), r_end=S * 0.032,
            base_col=f_base, hi_col=f_hi, edge_col=f_edge,
            shadow_off=(sh_off[0] * 0.72, sh_off[1] * 0.72), shadow_alpha=sh_alpha,
        )

        # Glossy 3D knee condyle bead
        pg.draw.circle(scene_surf, (22, 68, 48), (int(knee[0]), int(knee[1])), max(2, int(S * 0.032)))
        pg.draw.circle(scene_surf, (150, 235, 200), (int(knee[0] - 1), int(knee[1] - 1)), max(1, int(S * 0.014)))

        # 2) Saber-Curved Spiny Scarab Tibia (knee -> ankle_vis)
        t_mid_x = 0.5 * (knee[0] + ankle_vis[0])
        t_mid_y = 0.5 * (knee[1] + ankle_vis[1])
        tdx, tdy = ankle_vis[0] - knee[0], ankle_vis[1] - knee[1]
        tlen = math.hypot(tdx, tdy) + 1e-6
        tnx, tny = -tdy / tlen, tdx / tlen
        if tnx * out_vx + tny * out_vy < 0:
            tnx, tny = -tnx, -tny
        t_ctrl = (t_mid_x + tnx * tlen * abs(bow_t), t_mid_y + tny * tlen * abs(bow_t))
        tib_pts = _quad_bezier(knee, t_ctrl, ankle_vis, 8)

        t_base = (10, 30, 24) if pair == 0 else (11, 44, 24)
        t_hi   = (168, 238, 218) if pair == 0 else (88, 192, 124)
        t_edge = (82, 212, 174) if pair == 0 else (46, 138, 76)
        self._draw_organic_curved_limb(
            scene_surf, shadow_surf, tib_pts,
            r_start=S * 0.030, r_mid=S * (0.042 if pair == 0 else 0.033), r_end=S * (0.038 if pair == 0 else 0.025),
            base_col=t_base, hi_col=t_hi, edge_col=t_edge,
            shadow_off=sh_off, shadow_alpha=sh_alpha,
        )

        # Organic Curved Tapered Tibial Spurs (curving smoothly out from the arched tibia!)
        for si in range(n_spines):
            idx_f = 2 + int((si / max(1, n_spines - 1)) * (len(tib_pts) - 3))
            p_b = tib_pts[idx_f]
            p_p = tib_pts[max(0, idx_f - 1)]
            p_n = tib_pts[min(len(tib_pts) - 1, idx_f + 1)]
            sdx, sdy = p_n[0] - p_p[0], p_n[1] - p_p[1]
            sl = math.hypot(sdx, sdy) + 1e-6
            sux, suy = sdx / sl, sdy / sl
            snx, sny = -suy, sux
            if snx * out_vx + sny * out_vy < 0:
                snx, sny = -snx, -sny

            frac = (si + 1) / n_spines
            sp_len = S * (0.078 if pair == 0 else 0.062) * (0.74 + 0.34 * frac)
            sp_w = S * (0.032 if pair == 0 else 0.024)
            pa = (p_b[0] - sux * sp_w, p_b[1] - suy * sp_w)
            pb = (p_b[0] + sux * sp_w, p_b[1] + suy * sp_w)
            p_curve = (p_b[0] + snx * sp_len * 0.62 + sux * sp_len * 0.14, p_b[1] + sny * sp_len * 0.62 + suy * sp_len * 0.14)
            p_tip = (p_b[0] + snx * sp_len + sux * sp_len * 0.42, p_b[1] + sny * sp_len + suy * sp_len * 0.42)

            pg.draw.polygon(scene_surf, spine_fill, [pa, p_curve, p_tip, pb])
            pg.draw.line(scene_surf, spine_rim, pa, p_curve, max(1, int(S * 0.009)))
            pg.draw.line(scene_surf, spine_rim, p_curve, p_tip, max(1, int(S * 0.008)))
            pg.draw.aaline(scene_surf, spine_rim, pb, p_tip)

        # 3) Sculpted Teardrop-Beaded Curved Tarsus + Curved Golden Double Claws!
        to = leg["tarsus_off"]
        t_dx_w = (to[0] * c_r - to[1] * s_r) * S
        t_dy_w = (to[0] * s_r + to[1] * c_r) * S
        foot_tip = (ankle_vis[0] + t_dx_w, ankle_vis[1] + t_dy_w)

        bow_tar = (0.085 if pair == 0 else 0.065) * S
        tar_ctrl = (
            ankle_vis[0] + t_dx_w * 0.46 + out_vx * bow_tar,
            ankle_vis[1] + t_dy_w * 0.46 + out_vy * bow_tar,
        )
        n_segs = 6 if pair != 1 else 5
        tar_pts = _quad_bezier(ankle_vis, tar_ctrl, foot_tip, n_segs)

        # Tarsus shadow (tightens right under claw tip when planted!)
        for k in range(n_segs):
            u = k / n_segs
            # Shadow offset interpolates down to near-zero right at the planted foot tip!
            sh_fac = _lerp(1.0, 0.20 if lift < 0.05 else 1.0, u)
            sx0 = tar_pts[k][0] + sh_off[0] * sh_fac
            sy0 = tar_pts[k][1] + sh_off[1] * sh_fac
            sx1 = tar_pts[k + 1][0] + sh_off[0] * sh_fac
            sy1 = tar_pts[k + 1][1] + sh_off[1] * sh_fac
            pg.draw.line(shadow_surf, (0, 0, 0, sh_alpha), (sx0, sy0), (sx1, sy1), max(2, int(S * 0.024)))

        # Sculpted glossy chitin beads along tarsus
        for k in range(n_segs):
            u = k / n_segs
            r_seg = S * _lerp(0.022 if pair == 0 else 0.017, 0.011, u)
            seg_base = (
                int(_lerp(24, 158, u ** 1.5)),
                int(_lerp(46, 118, u ** 1.5)),
                int(_lerp(38, 52, u ** 1.5)),
            )
            seg_hi = (
                int(_lerp(138, 248, u)),
                int(_lerp(205, 206, u)),
                int(_lerp(182, 120, u)),
            )
            p0, p1 = tar_pts[k], tar_pts[k + 1]
            pg.draw.line(scene_surf, seg_base, p0, p1, max(2, int(r_seg * 1.8)))
            # Teardrop joint knuckle bead
            pg.draw.circle(scene_surf, seg_base, (int(p1[0]), int(p1[1])), max(1, int(r_seg * 1.05)))
            pg.draw.circle(scene_surf, seg_hi, (int(p1[0] - r_seg * 0.25), int(p1[1] - r_seg * 0.25)), max(1, int(r_seg * 0.55)))

        # Curved double golden tarsal claws
        p_prev, p_end = tar_pts[-2], tar_pts[-1]
        cdx, cdy = p_end[0] - p_prev[0], p_end[1] - p_prev[1]
        cl = math.hypot(cdx, cdy) + 1e-6
        cux, cuy = cdx / cl, cdy / cl
        cnx, cny = -cuy, cux
        claw_len = S * 0.050
        for cs in (-1.0, 1.0):
            c_mid = (p_end[0] + (cux * 0.58 + cnx * 0.48 * cs) * claw_len, p_end[1] + (cuy * 0.58 + cny * 0.48 * cs) * claw_len)
            c_tip = (p_end[0] + (cux * 1.12 + cnx * 0.14 * cs) * claw_len, p_end[1] + (cuy * 1.12 + cny * 0.14 * cs) * claw_len)
            pg.draw.line(scene_surf, tip_col, p_end, c_mid, max(1, int(S * 0.010)))
            pg.draw.aaline(scene_surf, (255, 232, 165), c_mid, c_tip)

        # Tiny soft emerald contact glint when claw is firmly planted on chessboard
        if lift < 0.08:
            pg.draw.circle(glow_surf, (10, 62, 42), (int(p_end[0]), int(p_end[1])), max(3, int(S * 0.032)))

    # ----- Drawing: Natural Curved Golden Mandibles & Expressive Sweeping Antennae -----
    def _draw_head_appendages(self, scene_surf, shadow_surf, glow_surf, hx: float, hy: float, head_rot: float):
        pg = self.pg
        S = self.S
        ch, sh = math.cos(head_rot), math.sin(head_rot)

        def to_sc(lx, ly):
            return (hx + (lx * ch - ly * sh) * S, hy + (lx * sh + ly * ch) * S)

        # 1) Fine golden sensory bristles along front labrum
        for k in range(-5, 6):
            b0 = to_sc(k * 0.016, -0.145)
            b1 = to_sc(k * 0.022, -0.200 + abs(k) * 0.005)
            pg.draw.aaline(scene_surf, (226, 174, 84), b0, b1)

        # 2) Smooth Curved Organic Golden Mandibles (Bezier crescent pincers!)
        pinch = 0.022 * math.sin(self.time_s * 4.4)
        for side in (-1.0, 1.0):
            p0 = to_sc(side * 0.078, -0.142)
            p1 = to_sc(side * (0.165 + pinch), -0.228)
            p2 = to_sc(side * (0.064 + pinch * 0.4), -0.292)
            m_pts = _quad_bezier(p0, p1, p2, 7)
            self._draw_organic_curved_limb(
                scene_surf, shadow_surf, m_pts,
                r_start=S * 0.022, r_mid=S * 0.016, r_end=S * 0.006,
                base_col=(152, 98, 34), hi_col=(252, 212, 128), edge_col=(226, 170, 78),
                shadow_off=(S * 0.04, S * 0.055), shadow_alpha=90,
            )

        # 3) Articulated Beaded Antennae sweeping & probing inquisitively!
        speed_excitement = 1.0 + 0.65 * _clamp(self.speed / 180.0)
        for side in (-1.0, 1.0):
            sweep = 0.062 * math.sin(self.time_s * 3.4 * speed_excitement + (0.0 if side < 0 else 1.9))
            twitch = 0.024 * math.sin(self.time_s * 7.8 + (0.5 if side < 0 else 2.6))
            n_beads = 12
            prev_pt = to_sc(side * 0.130, -0.130)

            for k in range(1, n_beads + 1):
                u = k / n_beads
                ang_curve = u * 2.55
                lx = side * (0.130 + 0.250 * math.sin(ang_curve * 0.85) + (sweep + twitch * u) * (u ** 1.2))
                ly = -0.130 - 0.295 * (u ** 1.12) - 0.045 * math.sin(u * math.pi)
                pt = to_sc(lx, ly)

                # Antenna cast shadow on chessboard!
                pg.draw.line(
                    shadow_surf, (0, 0, 0, 75),
                    (prev_pt[0] + S * 0.06, prev_pt[1] + S * 0.08),
                    (pt[0] + S * 0.06, pt[1] + S * 0.08),
                    max(1, int(S * 0.014)),
                )
                pg.draw.line(scene_surf, (20, 46, 38), prev_pt, pt, max(1, int(S * 0.012)))
                rad = max(2, int(S * _lerp(0.013, 0.021, math.sin(u * math.pi * 0.85))))
                bead_col = (
                    int(_lerp(54, 34, u)),
                    int(_lerp(82, 168, u ** 1.5)),
                    int(_lerp(72, 114, u ** 1.5)),
                )
                pg.draw.circle(scene_surf, bead_col, (int(pt[0]), int(pt[1])), rad)
                pg.draw.circle(scene_surf, (198, 248, 226), (int(pt[0] - rad * 0.25), int(pt[1] - rad * 0.25)), max(1, rad // 2))
                if u > 0.72:
                    g_a = int(170 * (u - 0.72) / 0.28)
                    pg.draw.circle(glow_surf, (28, g_a, int(g_a * 0.72)), (int(pt[0]), int(pt[1])), rad + 1)
                prev_pt = pt

    # ----- Drawing: Soft Feathery Golden Rear Pygidium Bristles -----
    def _draw_rear_bristles(self, surf, ely_sx: float, ely_sy: float, rot: float):
        pg = self.pg
        S = self.S
        cb, sb = math.cos(rot), math.sin(rot)

        def to_sc(lx, ly):
            return (ely_sx + (lx * cb - ly * sb) * S, ely_sy + (lx * sb + ly * cb) * S)

        n_b = 25
        for i in range(n_b):
            f = (i / (n_b - 1)) * 2.0 - 1.0
            ang = f * 0.56
            y_base = 0.54 - 0.06 * (f * f)
            r_len = 0.128 * (1.0 - 0.28 * abs(f)) * (0.84 + 0.20 * math.sin(i * 3.1))
            p0 = to_sc(f * 0.22, y_base)
            p1 = to_sc(f * 0.25 + math.sin(ang) * r_len * 0.45, y_base + r_len)
            pg.draw.line(surf, (162, 104, 38), p0, p1, max(1, int(S * 0.009)))
            pg.draw.aaline(surf, (246, 200, 114), p0, p1)

    def step(self, dt: float):
        self.time_s += dt
        self._update_steering_and_gait(dt)

    def render_frame(self, draw_hud: bool = True):
        pg = self.pg
        W, H, S = self.W, self.H, self.S

        self.scene_layer.fill((4, 7, 7))
        self.shadow_layer.fill((0, 0, 0, 0))
        self.glow_layer.fill((0, 0, 0))

        # 1) Render Huge Glossy Chessboard + Beetle Glow Reflection + Footstep Ripples
        self._draw_chessboard(self.scene_layer, self.glow_layer)

        # Effective body world heading including subtle tripod counter-sway
        b_hdg = self.heading + self.body_sway
        b_rot = b_hdg + math.pi * 0.5  # rotation relative to vertical upright plate orientation

        # Beetle center in screen space
        bsx, bsy = self._world_to_screen(self.wx, self.wy)

        # 2) Cast Soft Realistic Ambient Occlusion Shadow Beneath Curved Beetle Body on Chessboard!
        sh_cx = bsx + S * 0.075
        sh_cy = bsy + S * 0.105
        sh_surf = pg.Surface((int(S * 1.8), int(S * 2.5)), pg.SRCALPHA)
        sw, sh = sh_surf.get_size()
        for k in range(6, 0, -1):
            frac = k / 6.0
            rx = int(S * 0.62 * frac)
            ry = int(S * 0.96 * frac)
            alpha = int(34 * (1.2 - frac))
            pg.draw.ellipse(sh_surf, (0, 0, 0, alpha), (sw // 2 - rx, sh // 2 - ry, rx * 2, ry * 2))
        rot_sh = pg.transform.rotozoom(sh_surf, -math.degrees(b_rot), 1.0)
        self.shadow_layer.blit(rot_sh, (int(sh_cx - rot_sh.get_width() // 2), int(sh_cy - rot_sh.get_height() // 2)))

        # 3) Draw All 6 World-Space Planted Organic Scarab Legs (+ Their Real Ground Shadows!)
        # Composite shadows onto chessboard BEFORE painting the legs & body on top!
        legs_layer = pg.Surface((W, H), pg.SRCALPHA)
        for leg in self.legs:
            self._draw_world_scarab_leg(legs_layer, self.shadow_layer, self.glow_layer, leg, b_hdg)

        # Composite soft ground shadows right onto the chessboard tiles
        self.scene_layer.blit(self.shadow_layer, (0, 0))
        # Now draw the 6 legs crisply over their own shadows!
        self.scene_layer.blit(legs_layer, (0, 0))

        # 4) Compute World->Screen Centers of Elytra, Pronotum & Head
        ewx, ewy = self._local_to_world(0.0, 0.22, hdg=b_hdg)
        esx, esy = self._world_to_screen(ewx, ewy)

        pwx, pwy = self._local_to_world(0.0, -0.55, hdg=b_hdg)
        psx, psy = self._world_to_screen(pwx, pwy)
        pro_rot = b_rot + self.head_turn * 0.24

        hwx, hwy = self._local_to_world(math.sin(self.head_turn) * 0.05, -0.86, hdg=b_hdg)
        hsx, hsy = self._world_to_screen(hwx, hwy)
        head_rot = b_rot + self.head_turn

        # 5) Rear Golden Pygidium Bristles
        self._draw_rear_bristles(self.scene_layer, esx, esy, b_rot)

        # Helper to blit a 3D organic chitin plate with live Matrix code + specular sheen + neon rim!
        def blit_plate(base_s, occ_s, code_s, spec_s, rim_s, cx_p, cy_p, rot_rad):
            deg = -math.degrees(rot_rad)
            comp = base_s.copy()
            if code_s is not None:
                comp.blit(code_s, (0, 0))
            comp.blit(spec_s, (0, 0))
            comp.blit(rim_s, (0, 0))

            rot_c = pg.transform.rotozoom(comp, deg, 1.0)
            rot_o = pg.transform.rotozoom(occ_s, deg, 1.0)
            rot_r = pg.transform.rotozoom(rim_s, deg, 1.0)
            rot_cd = pg.transform.rotozoom(code_s, deg, 1.0) if code_s is not None else None

            dx_c = int(cx_p - rot_c.get_width() // 2)
            dy_c = int(cy_p - rot_c.get_height() // 2)
            self.scene_layer.blit(rot_c, (dx_c, dy_c))
            self.glow_layer.blit(rot_o, (dx_c, dy_c))
            self.glow_layer.blit(rot_r, (dx_c, dy_c))
            if rot_cd is not None:
                self.glow_layer.blit(rot_cd, (dx_c, dy_c))

        # 6) Update Live Flowing Matrix Code Inside Elytra & Pronotum
        self.ely_matrix.render_onto(self.ely_code_surf, self.time_s, self.ely_green, self.ely_amber, self.n_chars)
        self.pro_matrix.render_onto(self.pro_code_surf, self.time_s, self.pro_green, self.pro_amber, self.n_chars)

        # 7) Composite Carapace Back-to-Front: Elytra -> Scutellum -> Pronotum -> Appendages -> Head
        blit_plate(self.ely_base, self.ely_occ, self.ely_code_surf, self.ely_spec, self.ely_rim, esx, esy, b_rot)

        # Dark sculpted triangular scarab scutellum nestled right at top-center V of elytra!
        sc_w1 = self._local_to_world(-0.085, -0.34, hdg=b_hdg)
        sc_w2 = self._local_to_world( 0.085, -0.34, hdg=b_hdg)
        sc_w3 = self._local_to_world( 0.000, -0.21, hdg=b_hdg)
        sc_poly = [self._world_to_screen(*sc_w1), self._world_to_screen(*sc_w2), self._world_to_screen(*sc_w3)]
        pg.draw.polygon(self.scene_layer, (6, 18, 13), sc_poly)
        pg.draw.aalines(self.scene_layer, (42, 205, 135), True, sc_poly)

        blit_plate(self.pro_base, self.pro_occ, self.pro_code_surf, self.pro_spec, self.pro_rim, psx, psy, pro_rot)

        # Draw curved golden mandibles & sweeping beaded antennae with shadows
        app_sh = pg.Surface((W, H), pg.SRCALPHA)
        self._draw_head_appendages(self.scene_layer, app_sh, self.glow_layer, hsx, hsy, head_rot)
        self.scene_layer.blit(app_sh, (0, 0))
        blit_plate(self.head_base, self.head_occ, None, self.head_spec, self.head_rim, hsx, hsy, head_rot)

        # 8) Multi-Scale Additive Neon Mint-Emerald Bloom Composite!
        self.screen.blit(self.scene_layer, (0, 0))

        b1 = pg.transform.smoothscale(self.glow_layer, (self.bloom_w1, self.bloom_h1))
        b2 = pg.transform.smoothscale(b1, (self.bloom_w2, self.bloom_h2))
        bloom_mid = pg.transform.smoothscale(b1, (W, H))
        bloom_wide = pg.transform.smoothscale(b2, (W, H))
        bloom_mid.set_alpha(114)
        bloom_wide.set_alpha(92)
        self.screen.blit(bloom_mid, (0, 0), special_flags=pg.BLEND_RGB_ADD)
        self.screen.blit(bloom_wide, (0, 0), special_flags=pg.BLEND_RGB_ADD)

        if draw_hud and not self.headless:
            mode_str = "AUTO LOOP" if self.auto_patrol else "FOLLOWING MOUSE"
            theme_str = "CLASSIC BOARD" if self.classic_theme else "OBSIDIAN BOARD"
            hud_text = (
                f"MATRIX SCARAB  |  {mode_str}  |  {theme_str}  |  "
                f"Move Mouse: Guide   A: Auto-Loop   T: Board Theme   Space: Pause   Up/Down: Speed"
            )
            # Subtle dark pill behind HUD text so it's readable on both board themes
            txt = self.hud_font.render(hud_text, True, (110, 240, 178))
            pill = pg.Surface((txt.get_width() + 20, txt.get_height() + 10), pg.SRCALPHA)
            pill.fill((4, 12, 10, 185))
            self.screen.blit(pill, (12, H - 34))
            self.screen.blit(txt, (22, H - 29))

        if not self.headless:
            pg.display.flip()

    def run_interactive(self):
        pg = self.pg
        clock = pg.time.Clock()
        running = True

        while running:
            dt = min(0.05, clock.tick(60) / 1000.0)
            for ev in pg.event.get():
                if ev.type == pg.QUIT:
                    running = False
                elif ev.type == pg.VIDEORESIZE:
                    self.screen = pg.display.set_mode((ev.w, ev.h), pg.RESIZABLE)
                    self._init_surfaces(ev.w, ev.h)
                elif ev.type == pg.KEYDOWN:
                    if ev.key in (pg.K_ESCAPE, pg.K_q):
                        running = False
                    elif ev.key == pg.K_SPACE:
                        self.paused = not self.paused
                    elif ev.key == pg.K_a:
                        self.auto_patrol = not self.auto_patrol
                    elif ev.key == pg.K_t:
                        self.classic_theme = not self.classic_theme
                    elif ev.key in (pg.K_UP, pg.K_PLUS, pg.K_EQUALS):
                        self.speed_mult = min(2.2, self.speed_mult + 0.18)
                    elif ev.key in (pg.K_DOWN, pg.K_MINUS):
                        self.speed_mult = max(0.35, self.speed_mult - 0.18)
                elif ev.type == pg.MOUSEMOTION:
                    # Moving mouse immediately switches into live Mouse-Follow across the chessboard!
                    self.auto_patrol = False
                    self.has_mouse_target = True
                    self.mouse_screen = ev.pos
                elif ev.type == pg.MOUSEBUTTONDOWN and ev.button == 1:
                    self.auto_patrol = False
                    self.has_mouse_target = True
                    self.mouse_screen = ev.pos

            self.step(dt)
            self.render_frame(draw_hud=True)

        pg.quit()

    def export_frame(self, path: str, sim_seconds: float = 1.6, classic: bool = False):
        from PIL import Image
        self.classic_theme = classic
        steps = max(1, int(sim_seconds * 60))
        for _ in range(steps):
            self.step(1.0 / 60.0)
        self.render_frame(draw_hud=False)
        raw = self.pg.image.tobytes(self.screen, "RGB")
        Image.frombytes("RGB", (self.W, self.H), raw).save(path)

    def export_gif(self, path: str, n_frames: int = 52, fps: int = 24):
        """Exports a crisp animated preview of the beetle walking & steering smoothly across the chessboard!"""
        from PIL import Image
        # Pre-warm gait so feet are naturally mid-stride
        for _ in range(28):
            self.step(1.0 / 60.0)

        frames = []
        dt = 1.0 / fps
        # Smoothly steer along a graceful curve across the chessboard squares
        for i in range(n_frames):
            # Sub-step physics at 72Hz for ultra-crisp tripod foot planting
            for _ in range(3):
                self.step(dt / 3.0)
            self.render_frame(draw_hud=False)
            raw = self.pg.image.tobytes(self.screen, "RGB")
            im = Image.frombytes("RGB", (self.W, self.H), raw)
            frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=128))
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / fps),
            loop=0,
            optimize=True,
        )


def parse_args():
    p = argparse.ArgumentParser(description="Lifelike Matrix Scarab Beetle on Interactive Chessboard")
    p.add_argument("--size", default="1120x760", help="Window/render size WxH (default: 1120x760)")
    p.add_argument("--export-frame", default="", help="Headlessly export a PNG frame and exit")
    p.add_argument("--sim-sec", type=float, default=1.4, help="Simulation seconds before exporting frame")
    p.add_argument("--classic", action="store_true", help="Use brighter classic marble chessboard theme")
    p.add_argument("--export-gif", default="", help="Headlessly export an animated chessboard-walk GIF")
    p.add_argument("--frames", type=int, default=52, help="Number of frames for --export-gif")
    p.add_argument("--fps", type=int, default=24, help="FPS for --export-gif")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        w_str, h_str = args.size.lower().split("x")
        width, height = int(w_str), int(h_str)
    except ValueError:
        width, height = 1120, 760

    headless = bool(args.export_frame or args.export_gif)
    app = ChessboardMatrixBeetle(width=width, height=height, headless=headless)
    if args.classic:
        app.classic_theme = True

    if args.export_frame:
        app.export_frame(args.export_frame, sim_seconds=args.sim_sec, classic=args.classic)
        print(f"Exported frame -> {args.export_frame}")
        return
    if args.export_gif:
        app.export_gif(args.export_gif, n_frames=args.frames, fps=args.fps)
        print(f"Exported animated GIF -> {args.export_gif}")
        return

    app.run_interactive()


if __name__ == "__main__":
    main()
