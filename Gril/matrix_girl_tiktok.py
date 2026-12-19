"""
Matrix Y2K Anime Smoking Girl — 9:16 TikTok Seamless 5-Second Loop
===================================================================
Pure Python (Pygame + NumPy + Pillow) animated 9:16 vertical TikTok loop:
  - Live2D-style articulated character animation from character_source.jpg:
      * Smooth rhythmic breathing (chest rise/fall) & subtle organic hair/body sway
      * Natural anime eye blinking (moody half-lid during inhale + crisp full blink)
      * Articulated right forearm & hand pivoted seamlessly at the right elbow:
        smoothly raises the lit cigarette to her parted lips, takes a drag while
        the glowing orange ember flares & casts warm light on her face/fingers,
        lowers her hand back, and exhales a curling plume of volumetric smoke!
      * Dynamic emerald Matrix bounce-light shimmer across her skin & tank top
  - 100% procedural 9:16 animated 3D Matrix room background:
      * Multi-depth cathedral curtains of cascading white-and-emerald Katakana/hex
        Matrix code wrapping seamlessly every 5.00 seconds
      * True 3D raycast perspective Matrix code floor scrolling seamlessly beneath her
      * Retro Y2K cel-shaded beige CRT monitor & consoles with live animated green
        phosphor static, horizontal refresh sweep & micro-glitch pulse
  - Procedural turbulent curling cigarette smoke & exhaled smoke plume with exact
    5.00-second periodic phase wrapping (zero loop cut!)
  - Exports native Full-HD TikTok 9:16 MP4 (1080x1920 @ 30fps via ffmpeg) & GIF!

Controls (Interactive Mode):
  - Space     : Pause / Resume 5-second loop
  - R         : Restart loop at 0.0s
  - S         : Toggle subtle Y2K CRT scanlines
  - Esc / Q   : Quit

Export Examples:
  python matrix_girl_tiktok.py --size 1080x1920 --export-mp4 tiktok_matrix_girl.mp4 --fps 30
  python matrix_girl_tiktok.py --size 360x640  --export-gif tiktok_matrix_girl.gif --fps 20
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from rig_assets import LANDMARKS, build_character_layers


LOOP_SECONDS = 5.0


# ---------------------------------------------------------------------------
# Smooth Periodic Easing Helpers (Exact C1 Continuity at u=0 and u=1!)
# ---------------------------------------------------------------------------
def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = _clamp((x - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _bump(u: float, t0: float, t1: float, t2: float, t3: float) -> float:
    """Smooth trapezoidal bell: 0 outside [t0, t3], rises t0->t1, holds 1 on [t1, t2], falls t2->t3."""
    if u <= t0 or u >= t3:
        return 0.0
    if u < t1:
        return _smoothstep(t0, t1, u)
    if u <= t2:
        return 1.0
    return 1.0 - _smoothstep(t2, t3, u)


# ---------------------------------------------------------------------------
# 1. Procedural 9:16 Matrix Digital Rain Wall & 3D Perspective Floor Engine
# ---------------------------------------------------------------------------
class MatrixRoomBackdrop:
    """
    Renders the iconic dense white/emerald Matrix cathedral walls, 3D perspective
    scrolling code floor, and retro Y2K beige CRT monitor with live static —
    mathematically locked to an exact 5.00-second seamless loop!
    """

    def __init__(self, pg, width: int, height: int, horizon_y: int, seed: int = 2001):
        self.pg = pg
        self.W = width
        self.H = height
        self.horizon_y = horizon_y
        self.rng = np.random.default_rng(seed)

        self._build_glyph_atlas()
        self._build_rain_columns()
        self._build_perspective_floor()
        self._build_retro_props()

    def _pick_matrix_font(self, size: int):
        pg = self.pg
        avail = set(pg.font.get_fonts())
        for name in ("msgothic", "yugothic", "meiryo", "consolas", "couriernew"):
            if name in avail:
                return pg.font.SysFont(name, size, bold=True)
        return pg.font.SysFont(None, size, bold=True)

    def _build_glyph_atlas(self):
        pg = self.pg
        # Authentic half-width Katakana + Matrix numerals & symbols
        self.chars = list("ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜﾝ0123456789:;=+-*<>|")
        self.sizes = [
            max(8, int(self.W * 0.017)),   # far center hallway
            max(10, int(self.W * 0.023)),  # mid corridor
            max(13, int(self.W * 0.031)),  # close dramatic side walls
        ]
        # 5 luminance tiers per size matching the dense bright white-green aesthetic of the reference!
        self.tier_cols = [
            (18, 72, 24),
            (38, 138, 48),
            (78, 212, 88),
            (158, 248, 162),
            (238, 255, 238),
        ]
        self.atlas = []
        for sz in self.sizes:
            font = self._pick_matrix_font(sz)
            by_tier = []
            for col in self.tier_cols:
                glyphs = [font.render(ch, True, col) for ch in self.chars]
                by_tier.append(glyphs)
            self.atlas.append(by_tier)

    def _build_rain_columns(self):
        """
        Pre-bakes dense vertical seamless Matrix code strips across the full 9:16 wall.
        Each strip has height H_strip = wall_h + extra, and scrolls by an EXACT integer
        multiple of H_strip over the 5.0-second loop -> 100% mathematically seamless!
        """
        pg = self.pg
        rng = self.rng
        wall_h = self.horizon_y + int(self.H * 0.08)
        self.wall_h = wall_h
        self.columns = []

        # Dense wall curtains (matching the packed bright white-green vertical curtains in reference!)
        n_cols = 86
        for i in range(n_cols):
            xf = (i + 0.5) / n_cols
            # Perspective depth: edges (xf near 0 or 1) are close & large; center (0.45) recedes deep!
            edge_dist = abs(xf - 0.44) / 0.56
            if edge_dist > 0.62:
                depth = 2
            elif edge_dist > 0.25:
                depth = 1
            else:
                depth = 0

            sz = self.sizes[depth]
            step_y = max(7, int(sz * 0.96))
            # Strip wraps cleanly over integer cells
            n_cells = max(24, int(math.ceil(wall_h / step_y)) + 8)
            strip_h = n_cells * step_y

            strip = pg.Surface((sz + 4, strip_h), pg.SRCALPHA)
            # Subtle vertical glow column backdrop (authentic dense curtain glow from reference!)
            glow_a = 18 + depth * 12
            pg.draw.rect(strip, (14, 58, 20, glow_a), (1, 0, max(2, sz - 2), strip_h))

            # 2-3 bright cascades per vertical strip so curtain stays lushly populated at all times!
            n_heads = 2 if depth == 2 else 3
            head_cells = sorted(rng.choice(n_cells, size=n_heads, replace=False).tolist())
            char_ids = rng.integers(0, len(self.chars), size=n_cells)

            for c_idx in range(n_cells):
                # Circular distance behind nearest downward-moving head
                min_d = n_cells
                for hc in head_cells:
                    d = (hc - c_idx) % n_cells
                    if d < min_d:
                        min_d = d
                trail_len = max(7, n_cells // n_heads)
                if min_d == 0:
                    tier = 4
                elif min_d <= 2:
                    tier = 3
                elif min_d < trail_len * 0.45:
                    tier = 2
                elif min_d < trail_len * 0.78:
                    tier = 1
                else:
                    tier = 0

                # Dim center corridor slightly for rich 3D tunnel perspective!
                if depth == 0 and tier > 0 and rng.random() < 0.45:
                    tier -= 1

                g_surf = self.atlas[depth][tier][int(char_ids[c_idx])]
                strip.blit(g_surf, (0, c_idx * step_y))

            # Convert to fast opaque/colorkey or keep SRCALPHA (only 86 blits -> ~1.5 ms!)
            x_px = int(xf * self.W - sz * 0.5 + rng.uniform(-2, 2))
            # EXACT integer cycles per 5.0s loop (1, 2, or 3) -> ZERO loop jump!
            cycles = int(rng.choice([1, 1, 2, 2, 3] if depth >= 1 else [1, 1, 2]))
            phase0 = float(rng.uniform(0.0, 1.0))

            self.columns.append({
                "x": x_px,
                "strip": strip,
                "h": strip_h,
                "cycles": cycles,
                "phase0": phase0,
                "depth": depth,
            })

        # Sort far-to-near so closer bright columns layer cleanly over distant ones
        self.columns.sort(key=lambda c: c["depth"])

    def _build_perspective_floor(self):
        """
        Precomputes a true 3D raycast perspective Matrix code floor extending cleanly
        from horizon_y all the way down to the bottom of the 9:16 TikTok frame!
        """
        pg = self.pg
        rng = self.rng
        tex_w, tex_h = 512, 512
        tex_surf = pg.Surface((tex_w, tex_h))
        tex_surf.fill((3, 12, 5))

        font = self._pick_matrix_font(18)
        n_lanes = 28
        lane_w = tex_w / n_lanes
        for lane in range(n_lanes):
            lx = int(lane * lane_w)
            bright_lane = (lane % 3 != 0)
            # Subtle phosphor green floor trace
            pg.draw.rect(tex_surf, (8, 38, 14) if bright_lane else (4, 18, 7), (lx + 1, 0, int(lane_w) - 2, tex_h))
            step_y = 20
            head_row = int(rng.integers(0, tex_h // step_y))
            n_rows = tex_h // step_y
            for r in range(n_rows):
                d = (head_row - r) % n_rows
                if d <= 2 and bright_lane:
                    col = (242, 255, 240)
                elif d <= 6 and bright_lane:
                    col = (145, 245, 150)
                elif d <= 13:
                    col = (60, 192, 74) if bright_lane else (32, 112, 42)
                else:
                    col = (22, 86, 30) if bright_lane else (10, 42, 16)
                ch = self.chars[int(rng.integers(0, len(self.chars)))]
                gs = font.render(ch, True, col)
                tex_surf.blit(gs, (lx + 1, r * step_y))

        # Store as (tex_h, tex_w, 3) uint8 numpy array for ultra-fast vectorized perspective lookup!
        self.floor_tex = np.transpose(pg.surfarray.array3d(tex_surf), (1, 0, 2)).copy()
        self.floor_th = tex_h
        self.floor_tw = tex_w

        # Precompute 3D raycast floor UVs & distance fog for y in [horizon_y .. H)
        fh = self.H - self.horizon_y
        self.floor_h = fh
        yy, xx = np.mgrid[0:fh, 0:self.W].astype(np.float32)
        dy = yy + 6.0  # distance below horizon vanishing line
        vx = self.W * 0.44
        # Perspective projection: z proportional to 1 / dy
        cam_h = self.H * 0.24
        z = cam_h / dy
        u_world = (xx - vx) * z * 0.145
        v_world = z * 58.0

        self.floor_u = np.floor(u_world).astype(np.int32) % tex_w
        self.floor_v0 = np.floor(v_world).astype(np.int32)

        # Smooth atmospheric distance fog toward horizon + crisp foreground visibility!
        fog = np.clip((dy / (fh * 0.42)) ** 0.78, 0.14, 1.0)
        # Subtle radial highlight right beneath her squatting boots
        boot_glow = 1.0 + 0.22 * np.exp(-(((xx - self.W * 0.48) / (self.W * 0.42)) ** 2) - (((dy - fh * 0.65) / (fh * 0.45)) ** 2))
        self.floor_atten = np.clip(fog * boot_glow, 0.10, 1.18)[..., None].astype(np.float32)
        self.floor_surf = pg.Surface((self.W, fh))

    def _build_retro_props(self):
        """
        Pre-bakes the iconic Y2K cel-shaded beige retro CRT monitor on pole (right side)
        and boxy retro consoles (left & right), leaving the recessed CRT glass screen
        dynamic so static, scanline sweep & green Matrix phosphor flicker live!
        """
        pg = self.pg
        W, H = self.W, self.H
        hy = self.horizon_y

        # Right-side CRT monitor positioned cleanly beside her left shoulder (exact reference framing!)
        self.props_surf = pg.Surface((W, H), pg.SRCALPHA)
        s = self.props_surf

        ink = (18, 24, 18, 245)
        beige_lit = (162, 168, 138, 255)
        beige_mid = (122, 128, 102, 255)
        beige_dark = (74, 82, 62, 255)
        rim_g = (118, 214, 126, 175)

        # 1) Far-left subtle atmospheric retro console block receding into shadow (matches reference!)
        lx0, lx1 = int(W * 0.04), int(W * 0.21)
        ly0, ly1 = hy - int(H * 0.068), hy + int(H * 0.012)
        for dy_i in range(max(1, ly1 - ly0)):
            tf = dy_i / max(1, ly1 - ly0)
            c_l = (int(84 - 30 * tf), int(86 - 26 * tf), int(68 - 22 * tf), 235)
            pg.draw.line(s, c_l, (lx0, ly0 + dy_i), (lx1, ly0 + dy_i))
        pg.draw.polygon(s, (108, 114, 90, 240), [(lx0, ly0), (lx1, ly0 + 4), (lx1 - 6, ly0 - 5), (lx0 + 4, ly0 - 7)])
        pg.draw.line(s, (42, 48, 36, 220), (lx0 + int((lx1 - lx0) * 0.62), ly0 + 4), (lx0 + int((lx1 - lx0) * 0.62), ly1), 1)
        pg.draw.polygon(s, ink, [(lx0, ly0), (lx1, ly0 + 4), (lx1, ly1), (lx0, ly1)], 2)

        # 2) Right-side lower retro beige desk/console block with cel-shaded bevel & panel seams
        rx0, rx1 = int(W * 0.82), W + 6
        ry0, ry1 = hy - int(H * 0.085), hy + int(H * 0.08)
        pg.draw.polygon(s, beige_mid, [(rx0, ry0 + 6), (rx1, ry0 - 6), (rx1, ry1), (rx0, ry1 - 8)])
        # Subtle recessed cabinet panel detail & top bevel highlight
        pg.draw.polygon(s, beige_lit, [(rx0, ry0 + 6), (rx1, ry0 - 6), (rx1, ry0 - 18), (rx0 + 12, ry0 - 4)])
        pg.draw.line(s, (88, 96, 74, 220), (rx0 + 10, ry0 + 26), (rx1, ry0 + 14), 2)
        pg.draw.line(s, rim_g, (rx0 + 1, ry0 + 6), (rx0 + 1, ry1 - 8), 2)
        pg.draw.polygon(s, ink, [(rx0, ry0 + 6), (rx1, ry0 - 6), (rx1, ry1), (rx0, ry1 - 8)], 2)

        # 3) Iconic tilted retro CRT monitor mounted on dark vertical pole (right side!)
        cx = int(W * 0.87)
        cy = hy - int(H * 0.165)
        mw = int(W * 0.20)
        mh = int(H * 0.105)

        # Vertical stand pole connecting CRT to right console
        pole_w = max(8, int(W * 0.028))
        pg.draw.rect(s, (42, 50, 38, 255), (cx - pole_w // 2, cy + mh // 2 - 4, pole_w, ry0 - cy - mh // 2 + 12))
        pg.draw.rect(s, ink, (cx - pole_w // 2, cy + mh // 2 - 4, pole_w, ry0 - cy - mh // 2 + 12), 2)

        # Monitor outer tilted chassis (angled slightly toward viewer just like reference!)
        tl = (cx - mw // 2 - 4, cy - mh // 2 + 8)
        tr = (cx + mw // 2 + 2, cy - mh // 2 - 8)
        br = (cx + mw // 2 + 6, cy + mh // 2 - 4)
        bl = (cx - mw // 2 - 2, cy + mh // 2 + 8)
        # Side depth bevel (right side thickness)
        tr_b = (tr[0] + 10, tr[1] + 2)
        br_b = (br[0] + 10, br[1] - 2)
        bl_b = (bl[0] + 8, bl[1] + 6)
        pg.draw.polygon(s, beige_dark, [tr, tr_b, br_b, br])
        pg.draw.polygon(s, (54, 62, 46, 255), [bl, br, br_b, bl_b])
        pg.draw.polygon(s, beige_mid, [tl, tr, br, bl])
        pg.draw.line(s, rim_g, tl, bl, 2)
        pg.draw.polygon(s, ink, [tl, tr, br, bl], 2)
        pg.draw.polygon(s, ink, [tr, tr_b, br_b, br], 2)

        # Inner recessed CRT screen bezel
        def _lerp2(p, q, t):
            return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)

        def _bilerp(u_f, v_f):
            top = _lerp2(tl, tr, u_f)
            bot = _lerp2(bl, br, u_f)
            pt = _lerp2(top, bot, v_f)
            return (int(round(pt[0])), int(round(pt[1])))

        self.crt_screen_poly = [_bilerp(0.11, 0.14), _bilerp(0.84, 0.13), _bilerp(0.85, 0.82), _bilerp(0.12, 0.84)]
        pg.draw.polygon(s, (22, 30, 24, 255), self.crt_screen_poly)
        pg.draw.polygon(s, ink, self.crt_screen_poly, 2)

        # Tiny glowing green power LED on lower bezel
        led_p = _bilerp(0.78, 0.90)
        pg.draw.circle(s, (95, 255, 115, 255), led_p, max(2, int(W * 0.004)))

        # Precompute bounding rect & mask for fast animated CRT static inside screen polygon!
        xs = [p[0] for p in self.crt_screen_poly]
        ys = [p[1] for p in self.crt_screen_poly]
        self.crt_rect = pg.Rect(min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1)
        m_surf = pg.Surface((self.crt_rect.w, self.crt_rect.h), pg.SRCALPHA)
        rel_poly = [(p[0] - self.crt_rect.x, p[1] - self.crt_rect.y) for p in self.crt_screen_poly]
        pg.draw.polygon(m_surf, (255, 255, 255, 255), rel_poly)
        self.crt_mask = pg.surfarray.array_alpha(m_surf) > 128  # (cw, ch)
        # Pre-bake 12 periodic seamless CRT snow frames!
        self.crt_frames = []
        cw, ch = self.crt_rect.w, self.crt_rect.h
        for k in range(12):
            arr = np.zeros((cw, ch, 4), dtype=np.uint8)
            noise = self.rng.integers(108, 185, size=(cw, ch), dtype=np.int16)
            # Subtle CRT glass curvature vignette
            gx = np.linspace(-1.0, 1.0, cw, dtype=np.float32)[:, None]
            gy = np.linspace(-1.0, 1.0, ch, dtype=np.float32)[None, :]
            vig = np.clip(1.08 - 0.32 * (gx * gx + gy * gy), 0.55, 1.05)
            # Horizontal scanline bar sweeping downward periodically
            scan_y = int(((k / 12.0) * ch)) % max(1, ch)
            bar = np.exp(-(((np.arange(ch)[None, :] - scan_y) / max(3.0, ch * 0.10)) ** 2)) * 42.0
            base = np.clip((noise * vig + bar), 0, 255)
            arr[..., 0] = np.clip(base * 0.78, 0, 255).astype(np.uint8)
            arr[..., 1] = np.clip(base * 0.96, 0, 255).astype(np.uint8)
            arr[..., 2] = np.clip(base * 0.76, 0, 255).astype(np.uint8)
            arr[..., 3] = np.where(self.crt_mask, 245, 0).astype(np.uint8)
            fs = pg.Surface((cw, ch), pg.SRCALPHA)
            pg.surfarray.blit_array(fs, arr[..., :3])
            pg.surfarray.pixels_alpha(fs)[:] = arr[..., 3]
            self.crt_frames.append(fs)

    def render(self, surf, u: float):
        """Renders the animated 9:16 Matrix corridor walls, 3D floor, and retro CRT monitor at phase u in [0, 1)."""
        pg = self.pg
        W, H = self.W, self.H
        surf.fill((2, 10, 4))

        # 1) Dense cascading Matrix digital rain cathedral walls (exact periodic wrap!)
        wall_clip = pg.Rect(0, 0, W, self.horizon_y + 10)
        surf.set_clip(wall_clip)
        for col in self.columns:
            sh = col["h"]
            y_off = int(((col["phase0"] + u * col["cycles"]) % 1.0) * sh)
            # Tile twice vertically for gap-free wrap
            surf.blit(col["strip"], (col["x"], y_off - sh))
            surf.blit(col["strip"], (col["x"], y_off))
        surf.set_clip(None)

        # Subtle dark central corridor recession gradient (frames the girl dramatically!)
        # 2) True 3D raycast perspective Matrix code floor (exact integer 3-cycle scroll in 5.0s!)
        v_shift = int(round(u * 3.0 * self.floor_th))
        v_idx = (self.floor_v0 - v_shift) % self.floor_th
        floor_rgb = (self.floor_tex[v_idx, self.floor_u] * self.floor_atten).clip(0, 255).astype(np.uint8)
        pg.surfarray.blit_array(self.floor_surf, np.transpose(floor_rgb, (1, 0, 2)))
        surf.blit(self.floor_surf, (0, self.horizon_y))

        # Soft green horizon seam glow blending walls smoothly into perspective floor
        hy = self.horizon_y
        glow_h = max(14, int(H * 0.025))
        g_strip = pg.Surface((W, glow_h), pg.SRCALPHA)
        for dy in range(glow_h):
            t = 1.0 - abs(dy - glow_h * 0.5) / (glow_h * 0.5)
            pg.draw.line(g_strip, (28, 125, 42, int(68 * t * t)), (0, dy), (W, dy))
        surf.blit(g_strip, (0, hy - glow_h // 2))

        # 3) Retro Y2K beige CRT monitor + live animated static screen + consoles
        surf.blit(self.props_surf, (0, 0))
        crt_idx = int((u * 24.0) % len(self.crt_frames))
        surf.blit(self.crt_frames[crt_idx], self.crt_rect.topleft)


# ---------------------------------------------------------------------------
# 2. Procedural Volumetric Curling Smoke Engine (100% Periodic Seamless Loop!)
# ---------------------------------------------------------------------------
class VolumetricSmokeRenderer:
    """
    Renders painterly, wispy, curling translucent cigarette smoke & exhaled mouth smoke
    using multi-octave noise-textured smoke puff sprites and exact periodic trails.
    """

    def __init__(self, pg, scale: float, seed: int = 77):
        self.pg = pg
        self.scale = scale
        self.rng = np.random.default_rng(seed)
        self.sprites = self._bake_wispy_smoke_sprites()

    def _bake_wispy_smoke_sprites(self):
        """Creates 4 distinct organic wispy painterly smoke cloud sprites (64x64 RGBA)."""
        pg = self.pg
        sprites = []
        N = 64
        yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
        nx = (xx / (N - 1) - 0.5) * 2.0
        ny = (yy / (N - 1) - 0.5) * 2.0
        r = np.hypot(nx, ny)
        ang = np.arctan2(ny, nx)

        for k in range(4):
            ph = k * 1.7 + 0.5
            # Multi-harmonic wispy radial distortion (painterly smoke curl, ZERO hard circles!)
            wisp = (
                0.55
                + 0.25 * np.sin(nx * 3.8 + ny * 2.4 + ph)
                + 0.16 * np.cos(nx * 6.5 - ny * 5.2 + ph * 1.5)
                + 0.10 * np.sin(ang * 3.0 + r * 4.5 + ph)
            )
            env = np.clip(1.0 - (r / (0.86 + 0.14 * np.sin(ang * 2.0 + ph))) ** 1.75, 0.0, 1.0)
            alpha = np.clip((env ** 1.55) * wisp * 1.35, 0.0, 1.0)

            surf = pg.Surface((N, N), pg.SRCALPHA)
            # Soft pale silver-white with whisper of cool green Matrix ambient backlight!
            rgb = np.zeros((N, N, 3), dtype=np.uint8)
            rgb[..., 0] = np.clip(212 + 40 * wisp, 0, 255).astype(np.uint8)
            rgb[..., 1] = np.clip(236 + 18 * wisp, 0, 255).astype(np.uint8)
            rgb[..., 2] = np.clip(220 + 30 * wisp, 0, 255).astype(np.uint8)
            pg.surfarray.blit_array(surf, rgb)
            pg.surfarray.pixels_alpha(surf)[:] = (alpha * 255.0).astype(np.uint8)
            sprites.append(surf)
        return sprites

    def _blit_puff(self, surf, x: float, y: float, radius: float, alpha_f: float, rot_deg: float, kind: int):
        if alpha_f <= 0.01 or radius < 2.0:
            return
        pg = self.pg
        d = max(4, int(radius * 2.0))
        sp = pg.transform.smoothscale(self.sprites[kind & 3], (d, d))
        if abs(rot_deg) > 1.0:
            sp = pg.transform.rotate(sp, rot_deg)
        sp.set_alpha(int(_clamp(alpha_f, 0.0, 1.0) * 255))
        rect = sp.get_rect(center=(int(round(x)), int(round(y))))
        surf.blit(sp, rect)

    def render_cigarette_smoke(self, surf, u: float, tip_pos_fn, ember_boost_fn):
        """
        Continuous curling smoke ribbon rising from the moving cigarette tip!
        Uses periodic past-emission lookup u_emit = (u - age * trail_u) % 1.0 so
        smoke trails organically behind her moving hand AND loops seamlessly at 5.0s!
        """
        sc = self.scale
        n_puffs = 54
        trail_u = 0.44  # each wisp lives ~2.2 seconds as it rises up into the Matrix rain

        for i in range(n_puffs):
            # Periodic age wrapping smoothly over 2 full emission cycles per 5.0s loop
            age = ((i / n_puffs) + u * 2.0) % 1.0
            u_emit = (u - age * trail_u) % 1.0
            tx, ty = tip_pos_fn(u_emit)
            eb = ember_boost_fn(u_emit)

            # Rise smoothly upward into the upper Matrix sky with authentic S-curve ribbon curl!
            rise = (age ** 0.86) * 340.0 * sc
            curl_x = (
                math.sin(age * 8.4 + 2.0 * math.pi * u * 1.0 + i * 0.18) * (10.0 + 36.0 * age)
                + math.cos(age * 4.6 - 2.0 * math.pi * u * 2.0 + i * 0.30) * (11.0 * age)
                - 14.0 * (age ** 1.35)
            ) * sc

            px = tx + curl_x
            py = ty - rise

            # Crisp concentrated silky thread near ember -> lush billowing translucent curls higher up!
            rad = (5.0 + 42.0 * (age ** 1.10)) * sc * (1.0 + 0.16 * eb)
            fade_in = _smoothstep(0.0, 0.055, age)
            fade_out = (1.0 - _smoothstep(0.28, 1.0, age)) ** 1.10
            alpha = fade_in * fade_out * (0.44 + 0.18 * eb)
            rot = (age * 95.0 + i * 37.0) % 360.0
            self._blit_puff(surf, px, py, rad, alpha, rot, i)

    def render_exhale_plume(self, surf, u: float, mouth_pos: tuple[float, float]):
        """
        Dramatic moody smoke plume exhaled from her parted lips after taking a drag
        (u in [0.51 .. 0.96]), completely dissolved before u=1.0 for a seamless 5s loop!
        """
        u_start = 0.51
        u_end = 0.96
        if u <= u_start or u >= u_end:
            return

        sc = self.scale
        mx, my = mouth_pos
        ex_t = (u - u_start) / (u_end - u_start)

        n_puffs = 44
        for i in range(n_puffs):
            birth = (i / n_puffs) * 0.44
            if ex_t <= birth:
                continue
            life = (ex_t - birth) / (1.0 - birth)
            if life >= 1.0:
                continue

            # Forward-left exhale jet decelerating smoothly & curling dramatically upward!
            jet_x = -76.0 * (1.0 - math.exp(-life * 3.4)) * sc
            drift_y = (-22.0 * life - 245.0 * (life ** 1.32)) * sc
            swirl_x = (
                math.sin(life * 6.8 + i * 0.55) * (10.0 + 44.0 * life)
                + math.cos(life * 4.5 + i * 0.9) * (18.0 * life)
            ) * sc

            px = mx + jet_x + swirl_x
            py = my + drift_y

            rad = (8.5 + 58.0 * (life ** 1.06)) * sc
            breath_env = math.sin(_clamp(birth / 0.44) * math.pi) ** 0.62
            fade_in = _smoothstep(0.0, 0.07, life)
            fade_out = (1.0 - _smoothstep(0.24, 1.0, life)) ** 1.20
            alpha = fade_in * fade_out * (0.54 * (0.45 + 0.55 * breath_env))
            rot = (life * 120.0 + i * 43.0) % 360.0
            self._blit_puff(surf, px, py, rad, alpha, rot, i + 1)


# ---------------------------------------------------------------------------
# 3. Live2D-Style Character Rig Animator (Blink, Breath, Hair, Cigarette Drag!)
# ---------------------------------------------------------------------------
class AnimatedCharacterRig:
    """
    Drives the segmented Y2K anime character with buttery-smooth Live2D animations:
      - Eye blink (real upper-eyelid skin texture pull + crisp dark lash curve!)
      - Mouth exhale parting (subtle lower-lip drop + soft interior dark opening)
      - Rhythmic breathing chest expansion & gentle body/hair micro-sway
      - Articulated right forearm + hand + cigarette (smooth elbow pivot + foreshortening
        bringing the cigarette filter right to her lips -> fiery orange ember flare!)
      - Dynamic green Matrix bounce-light shimmer synchronized to the Matrix rain
    """

    def __init__(self, pg, src_path: Path, target_size: int):
        self.pg = pg
        self.S = target_size
        self.scale = target_size / 736.0

        layers = build_character_layers(src_path)
        self.body_pil_base = Image.fromarray(layers["body_rgba"], mode="RGBA").resize(
            (target_size, target_size), Image.LANCZOS
        )
        self.fore_pil_base = Image.fromarray(layers["forearm_rgba"], mode="RGBA").resize(
            (target_size, target_size), Image.LANCZOS
        )
        self.body_np = np.asarray(self.body_pil_base, dtype=np.uint8)
        self.fore_np = np.asarray(self.fore_pil_base, dtype=np.uint8)

        # Precompute scaled landmarks in target_size coordinates
        self.lm = {
            k: (v[0] * self.scale, v[1] * self.scale)
            for k, v in LANDMARKS.items()
            if k != "src_size"
        }

        # Precompute smooth localized breathing/hair Live2D warp masks STRICTLY on active upper-body ROI!
        # (Lower legs/boots stay 100% planted -> 3x faster live playback with ZERO quality loss!)
        self.warp_y1 = min(target_size, int(515.0 * self.scale))
        self.warp_x0 = max(0, int(185.0 * self.scale))
        self.warp_x1 = min(target_size, int(605.0 * self.scale))
        wy0, wy1 = 0, self.warp_y1
        wx0, wx1 = self.warp_x0, self.warp_x1
        yy_w, xx_w = np.mgrid[wy0:wy1, wx0:wx1].astype(np.float32)
        self.yy_w = yy_w
        self.xx_w = xx_w

        cx, cy = self.lm["chest"]
        self.w_chest = np.exp(-(((xx_w - cx) / (135.0 * self.scale)) ** 2) - (((yy_w - cy) / (125.0 * self.scale)) ** 2))
        hip_y = 485.0 * self.scale
        self.w_upper = np.clip((hip_y - yy_w) / (230.0 * self.scale), 0.0, 1.0) ** 1.5
        hx_l, hy_l = 248.0 * self.scale, 200.0 * self.scale
        hx_r, hy_r = 415.0 * self.scale, 165.0 * self.scale
        self.w_hair = (
            np.exp(-(((xx_w - hx_l) / (46.0 * self.scale)) ** 2) - (((yy_w - hy_l) / (68.0 * self.scale)) ** 2))
            + np.exp(-(((xx_w - hx_r) / (54.0 * self.scale)) ** 2) - (((yy_w - hy_r) / (58.0 * self.scale)) ** 2))
        )

        # Precompute smooth green-lit bounce mask on full body
        r_b = self.body_np[..., 0].astype(np.float32)
        g_b = self.body_np[..., 1].astype(np.float32)
        b_b = self.body_np[..., 2].astype(np.float32)
        green_affinity = np.clip((g_b - 0.55 * r_b - 0.45 * b_b) / 90.0, 0.0, 1.0)
        self.green_bounce_mask = green_affinity * (self.body_np[..., 3].astype(np.float32) / 255.0)
        # Precompute warm face-glow distance mask strictly on upper-body ROI
        mx, my = self.lm["mouth"]
        self.warm_face_w = np.clip(
            1.0 - np.hypot(xx_w - (mx - 12.0 * self.scale), yy_w - (my - 8.0 * self.scale)) / (70.0 * self.scale),
            0.0, 1.0
        ) ** 2.1

        # Precompute soft pre-multiplied radial ember glow sprite (for clean BLEND_RGB_ADD with ZERO hard ring!)
        self._init_ember_glow_sprite()
        self._init_eye_regions()
        self._init_contact_shadow()

    def _init_ember_glow_sprite(self):
        pg = self.pg
        N = 48
        yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
        r = np.hypot((xx / (N - 1) - 0.5) * 2.0, (yy / (N - 1) - 0.5) * 2.0)
        # Smooth exponential Gaussian falloff hitting pure (0,0,0) before border -> ZERO hard circle!
        f = np.clip(1.0 - r, 0.0, 1.0) ** 2.6
        rgb = np.zeros((N, N, 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(f * 255.0, 0, 255).astype(np.uint8)
        rgb[..., 1] = np.clip((f ** 1.45) * 165.0, 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip((f ** 2.4) * 55.0, 0, 255).astype(np.uint8)
        self.ember_glow_surf = pg.surfarray.make_surface(rgb)

    def _init_eye_regions(self):
        sc = self.scale
        # Exact eye boxes & upper/lower curve geometry from our 10px face grid!
        self.eyes = [
            {  # Viewer-left eye
                "x0": int(248 * sc), "x1": int(289 * sc),
                "y0": int(138 * sc), "y1": int(164 * sc),
                "cx": 268.5 * sc, "cy": 152.5 * sc,
                "rx": 18.5 * sc, "ry": 8.5 * sc,
                "tilt": -0.14,
            },
            {  # Viewer-right eye
                "x0": int(313 * sc), "x1": int(356 * sc),
                "y0": int(122 * sc), "y1": int(151 * sc),
                "cx": 334.5 * sc, "cy": 137.0 * sc,
                "rx": 19.5 * sc, "ry": 9.8 * sc,
                "tilt": -0.22,
            },
        ]

    def _init_contact_shadow(self):
        pg = self.pg
        S = self.S
        sh = pg.Surface((S, int(S * 0.20)), pg.SRCALPHA)
        sw, sh_h = sh.get_size()
        yy, xx = np.mgrid[0:sh_h, 0:sw].astype(np.float32)
        nx = (xx - sw * 0.48) / (sw * 0.36)
        ny = (yy - sh_h * 0.58) / (sh_h * 0.44)
        a = np.clip(1.0 - (nx * nx + ny * ny), 0.0, 1.0) ** 1.6
        arr = np.zeros((sw, sh_h, 3), dtype=np.uint8)
        pg.surfarray.blit_array(sh, arr)
        pg.surfarray.pixels_alpha(sh)[:] = (a.T * 185.0).astype(np.uint8)
        self.shadow_surf = sh

    # ---- Exact 5.0-Second Periodic Animation Curves ----
    @staticmethod
    def drag_amount(u: float) -> float:
        """0 = resting beside face, 1 = cigarette held right to parted lips taking a drag!"""
        return _bump(u, 0.18, 0.33, 0.43, 0.57)

    @staticmethod
    def ember_intensity(u: float) -> float:
        """Bright fiery orange ember flare while inhaling on the cigarette!"""
        inhale_flare = _bump(u, 0.30, 0.36, 0.43, 0.52)
        idle_pulse = 0.5 + 0.5 * math.sin(2.0 * math.pi * u * 3.0)
        return _clamp(0.28 + 0.12 * idle_pulse + 0.72 * inhale_flare)

    @staticmethod
    def blink_amount(u: float) -> float:
        """Moody half-lidded eyes during cigarette drag + crisp natural blink near u=0.83."""
        drag_squint = 0.46 * _bump(u, 0.31, 0.37, 0.43, 0.50)
        full_blink = _bump(u, 0.80, 0.828, 0.836, 0.875)
        return max(drag_squint, full_blink)

    @staticmethod
    def exhale_mouth_amount(u: float) -> float:
        """Soft lip parting during smoke exhale."""
        return _bump(u, 0.51, 0.56, 0.72, 0.86)

    @staticmethod
    def breath_amount(u: float) -> float:
        """Chest expansion: deep inhale during drag -> slow smooth release during exhale."""
        base = 0.35 * (0.5 - 0.5 * math.cos(2.0 * math.pi * u))
        deep_in = 0.65 * _bump(u, 0.31, 0.44, 0.53, 0.82)
        return base + deep_in

    def forearm_affine_params(self, u: float):
        """
        Computes exact articulated transform for Layer 2 (Right Forearm + Hand + Cigarette):
        pivots cleanly at elbow_r with subtle foreshortening so cigarette filter meets her lips!
        """
        d = self.drag_amount(u)
        # Tiny relaxed hand hover/bob when resting (periodic!)
        idle_rot = 1.4 * math.sin(2.0 * math.pi * u * 1.0) * (1.0 - d)
        idle_dy = 2.0 * math.sin(2.0 * math.pi * u * 1.0 + 0.8) * (1.0 - d) * self.scale

        ang_deg = 22.8 * d + idle_rot          # clockwise toward lips
        sc_arm = 1.0 - 0.10 * d                # natural 3D foreshortening toward camera/lips
        shift_x = 14.5 * d * self.scale
        shift_y = (16.5 * d * self.scale) + idle_dy
        return ang_deg, sc_arm, shift_x, shift_y

    def get_cigarette_tip_canvas(self, u: float, char_x0: float, char_y0: float) -> tuple[float, float]:
        """Returns exact canvas (x, y) of the lit cigarette ember tip at loop phase u."""
        ex, ey = self.lm["elbow_r"]
        tx, ty = self.lm["cig_tip"]
        ang_deg, sc_arm, sx, sy = self.forearm_affine_params(u)
        rad = math.radians(ang_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        dx, dy = tx - ex, ty - ey
        rx = (dx * ca - dy * sa) * sc_arm + ex + sx
        ry = (dx * sa + dy * ca) * sc_arm + ey + sy
        return char_x0 + rx, char_y0 + ry

    def get_mouth_canvas(self, u: float, char_x0: float, char_y0: float) -> tuple[float, float]:
        """Returns exact canvas (x, y) of her lips accounting for subtle head/breathing motion."""
        mx, my = self.lm["mouth"]
        br = self.breath_amount(u)
        d = self.drag_amount(u)
        exh = self.exhale_mouth_amount(u)
        dx = (-3.2 * d + 1.5 * math.sin(2.0 * math.pi * u)) * self.scale
        dy = (-3.5 * br + 2.2 * d - 2.8 * exh) * self.scale
        return char_x0 + mx + dx, char_y0 + my + dy

    def _apply_live2d_body(self, u: float) -> np.ndarray:
        """
        Applies fast vectorized NumPy Live2D breathing, head sway, hair flutter,
        natural eyelid blinking, lip parting & dynamic Matrix bounce-light to Layer 1!
        """
        S = self.S
        sc = self.scale
        br = self.breath_amount(u)
        d = self.drag_amount(u)
        exh = self.exhale_mouth_amount(u)
        sway = math.sin(2.0 * math.pi * u)
        hair_w = math.sin(2.0 * math.pi * u * 2.0 + 0.5)

        img = self.body_np.copy()
        wy1 = self.warp_y1
        wx0, wx1 = self.warp_x0, self.warp_x1

        # 1) Fast vectorized Live2D warp strictly on active upper-body ROI (3x faster!)
        cx, cy = self.lm["chest"]
        dx_map = (
            -(self.xx_w - cx) * (0.018 * br) * self.w_chest
            - (1.8 * sway - 3.0 * d) * sc * self.w_upper
            - (3.4 * hair_w) * sc * self.w_hair
        )
        dy_map = (
            -(self.yy_w - cy) * (0.022 * br) * self.w_chest
            + (3.8 * br - 2.2 * d + 2.5 * exh) * sc * self.w_upper
            + (1.4 * math.cos(2.0 * math.pi * u * 2.0)) * sc * self.w_hair
        )

        src_x = np.clip(self.xx_w + dx_map, 0.0, S - 1.001)
        src_y = np.clip(self.yy_w + dy_map, 0.0, S - 1.001)
        x0 = src_x.astype(np.int32)
        y0 = src_y.astype(np.int32)
        fx = (src_x - x0)[..., None]
        fy = (src_y - y0)[..., None]
        x1 = np.minimum(S - 1, x0 + 1)
        y1 = np.minimum(S - 1, y0 + 1)

        img[0:wy1, wx0:wx1] = (
            self.body_np[y0, x0] * ((1.0 - fx) * (1.0 - fy))
            + self.body_np[y0, x1] * (fx * (1.0 - fy))
            + self.body_np[y1, x0] * ((1.0 - fx) * fy)
            + self.body_np[y1, x1] * (fx * fy)
        ).astype(np.uint8)

        # 2) Photorealistic Live2D Eye Blinking (pulls real upper-eyelid skin texture down!)
        blink = self.blink_amount(u)
        if blink > 0.02:
            for ey in self.eyes:
                x_a, x_b = max(0, ey["x0"]), min(S, ey["x1"])
                y_a, y_b = max(0, ey["y0"]), min(S, ey["y1"])
                if x_b <= x_a or y_b <= y_a:
                    continue
                yy_e, xx_e = np.mgrid[y_a:y_b, x_a:x_b].astype(np.float32)
                dx_e = (xx_e - ey["cx"])
                dy_e = (yy_e - ey["cy"]) - dx_e * ey["tilt"]
                nx_e = dx_e / max(1.0, ey["rx"])
                ny_e = dy_e / max(1.0, ey["ry"])

                inside = (nx_e * nx_e + ny_e * ny_e) <= 1.05
                arch = 0.28 * (nx_e * nx_e)
                lid_y = -1.05 + blink * 1.98 - arch * (1.0 - 0.55 * blink)
                covered = inside & (ny_e <= lid_y)
                if np.any(covered):
                    pull_px = int(max(2, round(ey["ry"] * 1.35 * blink)))
                    sy_lid = np.clip(yy_e.astype(np.int32) - pull_px, 0, S - 1)
                    sx_lid = xx_e.astype(np.int32)
                    skin_rgb = img[sy_lid, sx_lid, :3].astype(np.float32) * 0.92
                    img[y_a:y_b, x_a:x_b, :3][covered] = np.clip(skin_rgb[covered], 0, 255).astype(np.uint8)

                lash_band = (np.abs(nx_e) <= 1.02) & (np.abs(ny_e - lid_y) <= (0.22 + 0.08 * blink))
                if np.any(lash_band):
                    cur = img[y_a:y_b, x_a:x_b, :3][lash_band].astype(np.float32)
                    img[y_a:y_b, x_a:x_b, :3][lash_band] = (cur * 0.18).astype(np.uint8)

        # 3) Subtle Exhale Lip Parting
        if exh > 0.04:
            mx, my = self.lm["mouth"]
            my_cur = my - (3.5 * br - 2.2 * d + 2.5 * exh) * sc
            x_a, x_b = max(0, int(mx - 15 * sc)), min(S, int(mx + 15 * sc))
            y_a, y_b = max(0, int(my_cur - 7 * sc)), min(S, int(my_cur + 11 * sc))
            if x_b > x_a and y_b > y_a:
                yy_m, xx_m = np.mgrid[y_a:y_b, x_a:x_b].astype(np.float32)
                nx_m = (xx_m - mx) / max(1.0, 9.0 * sc)
                ny_m = (yy_m - (my_cur + 1.5 * sc)) / max(1.0, (2.2 + 3.0 * exh) * sc)
                m_mask = np.clip(1.0 - (nx_m * nx_m + ny_m * ny_m), 0.0, 1.0) * exh
                if np.any(m_mask > 0.01):
                    roi = img[y_a:y_b, x_a:x_b, :3].astype(np.float32)
                    dark = np.array([18.0, 26.0, 20.0], dtype=np.float32)
                    w_m = (m_mask[..., None] ** 0.7) * 0.85
                    img[y_a:y_b, x_a:x_b, :3] = np.clip(roi * (1.0 - w_m) + dark * w_m, 0, 255).astype(np.uint8)

        # 4) Dynamic Emerald Matrix Bounce-Light Shimmer + Subtle Warm Cigarette Glow on Lips/Nose!
        shimmer = 0.06 * math.sin(2.0 * math.pi * u * 3.0) + 0.04 * math.cos(2.0 * math.pi * u * 5.0 + 1.1)
        if abs(shimmer) > 0.005:
            g_ch = img[..., 1].astype(np.float32)
            g_ch += shimmer * 110.0 * self.green_bounce_mask
            img[..., 1] = np.clip(g_ch, 0, 255).astype(np.uint8)

        eb = self.ember_intensity(u)
        warm_drag = self.drag_amount(u) * eb
        if warm_drag > 0.05:
            roi_a = img[0:wy1, wx0:wx1, 3].astype(np.float32) / 255.0
            gw = self.warm_face_w * warm_drag * roi_a
            rgb_f = img[0:wy1, wx0:wx1, :3].astype(np.float32)
            rgb_f[..., 0] += gw * 92.0
            rgb_f[..., 1] += gw * 32.0
            rgb_f[..., 2] += gw * 8.0
            img[0:wy1, wx0:wx1, :3] = np.clip(rgb_f, 0, 255).astype(np.uint8)

        return img

    def _apply_articulated_forearm(self, u: float) -> Image.Image:
        """Transforms Layer 2 (Right Forearm + Hand + Cigarette) smoothly around elbow pivot."""
        S = self.S
        ex, ey = self.lm["elbow_r"]
        ang_deg, sc_arm, sx, sy = self.forearm_affine_params(u)

        rad = math.radians(ang_deg)
        ca, sa = math.cos(rad) / sc_arm, math.sin(rad) / sc_arm
        nx, ny = ex + sx, ey + sy
        a, b = ca, sa
        d_m, e_m = -sa, ca
        c = ex - a * nx - b * ny
        f = ey - d_m * nx - e_m * ny

        fore_img = self.fore_pil_base.transform(
            (S, S), Image.AFFINE, (a, b, c, d_m, e_m, f), resample=Image.BICUBIC
        )
        return fore_img

    def render(self, surf, u: float, char_x0: int, char_y0: int):
        pg = self.pg
        # 1) Grounded contact shadow beneath boots & hand on Matrix floor
        surf.blit(self.shadow_surf, (char_x0, char_y0 + int(self.S * 0.83)))

        # 2) Live2D Animated Main Body (Layer 1) — zero-copy frombuffer!
        body_arr = self._apply_live2d_body(u)
        body_pg = pg.image.frombuffer(body_arr.data, (self.S, self.S), "RGBA")
        surf.blit(body_pg, (char_x0, char_y0))

        # 3) Articulated Right Forearm + Hand + Cigarette (Layer 2)
        fore_pil = self._apply_articulated_forearm(u)
        fore_pg = pg.image.frombytes(fore_pil.tobytes(), fore_pil.size, "RGBA")
        surf.blit(fore_pg, (char_x0, char_y0))

        # 4) Realistic Fiery Cigarette Cherry & Silky Radial Optical Halo (ZERO hard circle!)
        tx, ty = self.get_cigarette_tip_canvas(u, char_x0, char_y0)
        eb = self.ember_intensity(u)
        sc = self.scale

        # Subtle pre-multiplied radial glow scaled cleanly by ember intensity!
        gd = max(12, int((18.0 + 26.0 * eb) * sc))
        glow = pg.transform.smoothscale(self.ember_glow_surf, (gd, gd))
        glow.set_alpha(int(95 + 145 * eb))
        surf.blit(glow, (int(round(tx)) - gd // 2, int(round(ty)) - gd // 2), special_flags=pg.BLEND_RGB_ADD)

        # Tiny authentic glowing cherry-red/orange cigarette tip (2-4 px!)
        cr = max(2, int((2.6 + 1.6 * eb) * sc))
        pg.draw.circle(surf, (255, int(78 + 115 * eb), int(18 + 52 * eb)), (int(round(tx)), int(round(ty))), cr)
        if eb > 0.55:
            pg.draw.circle(surf, (255, 232, 162), (int(round(tx)), int(round(ty))), max(1, cr // 2))


# ---------------------------------------------------------------------------
# 4. Complete 9:16 TikTok Matrix Smoking Girl Application & Exporter
# ---------------------------------------------------------------------------
class MatrixGirlTikTokApp:
    def __init__(self, width: int = 540, height: int = 960, headless: bool = False):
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
            pygame.display.set_caption("MATRIX Y2K // 9:16 TikTok Seamless 5s Loop — Python")
            self.screen = pygame.display.set_mode((width, height))

        # Character placement: flush with bottom of 9:16 frame (ZERO floating crop line!),
        # leaving dramatic upper 43% for cascading Matrix rain & rising curling smoke!
        self.char_size = int(round(width * 1.06))
        self.char_x0 = (width - self.char_size) // 2
        self.char_y0 = height - self.char_size + max(2, int(round(height * 0.004)))
        self.horizon_y = self.char_y0 + int(round(438.0 * (self.char_size / 736.0)))

        src_path = Path(__file__).parent / "character_source.jpg"
        if not src_path.exists():
            raise FileNotFoundError(f"Character artwork not found: {src_path}")

        self.backdrop = MatrixRoomBackdrop(pygame, width, height, self.horizon_y, seed=2001)
        self.rig = AnimatedCharacterRig(pygame, src_path, self.char_size)
        self.smoke = VolumetricSmokeRenderer(pygame, self.char_size / 736.0, seed=77)

        self.show_scanlines = True
        self.paused = False
        self.time_s = 0.0
        self._build_postfx_overlays()

    def _build_postfx_overlays(self):
        pg = self.pg
        W, H = self.W, self.H
        # Subtle nostalgic Y2K CRT horizontal scanlines & cinematic portrait edge vignette
        ov = pg.Surface((W, H), pg.SRCALPHA)
        step = max(2, H // 320)
        for y in range(0, H, step):
            pg.draw.line(ov, (0, 12, 4, 22), (0, y), (W, y))
        # Subtle portrait vignette focusing viewer attention right on the smoking girl
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        nx = (xx / max(1, W - 1) - 0.5) * 2.0
        ny = (yy / max(1, H - 1) - 0.52) * 2.0
        rad2 = nx * nx * 0.85 + ny * ny * 0.65
        vig_a = np.clip((rad2 - 0.55) / 1.15, 0.0, 1.0) ** 1.6 * 120.0
        vig_surf = pg.Surface((W, H), pg.SRCALPHA)
        pg.surfarray.blit_array(vig_surf, np.zeros((W, H, 3), dtype=np.uint8))
        pg.surfarray.pixels_alpha(vig_surf)[:] = vig_a.T.astype(np.uint8)
        ov.blit(vig_surf, (0, 0))
        self.postfx_surf = ov

    def render_at_phase(self, u: float):
        """Renders ONE exact frame at periodic loop phase u in [0, 1)."""
        u = u % 1.0
        surf = self.screen

        # 1) Animated 9:16 Matrix corridor rain walls, 3D scrolling floor & live CRT monitor
        self.backdrop.render(surf, u)

        # 2) Live2D articulated smoking anime character (breathing, blink, forearm drag, ember!)
        self.rig.render(surf, u, self.char_x0, self.char_y0)

        # 3) Procedural curling volumetric smoke from BOTH the cigarette tip AND exhaled lips!
        self.smoke.render_cigarette_smoke(
            surf,
            u,
            tip_pos_fn=lambda ue: self.rig.get_cigarette_tip_canvas(ue, self.char_x0, self.char_y0),
            ember_boost_fn=self.rig.ember_intensity,
        )
        mouth_xy = self.rig.get_mouth_canvas(u, self.char_x0, self.char_y0)
        self.smoke.render_exhale_plume(surf, u, mouth_xy)

        # 4) Subtle Y2K CRT scanlines & vignette polish
        if self.show_scanlines:
            surf.blit(self.postfx_surf, (0, 0))

        if not self.headless:
            self.pg.display.flip()

    def run_interactive(self):
        pg = self.pg
        clock = pg.time.Clock()
        running = True
        while running:
            dt = min(0.05, clock.tick(30) / 1000.0)
            for ev in pg.event.get():
                if ev.type == pg.QUIT:
                    running = False
                elif ev.type == pg.KEYDOWN:
                    if ev.key in (pg.K_ESCAPE, pg.K_q):
                        running = False
                    elif ev.key == pg.K_SPACE:
                        self.paused = not self.paused
                    elif ev.key == pg.K_r:
                        self.time_s = 0.0
                    elif ev.key == pg.K_s:
                        self.show_scanlines = not self.show_scanlines

            if not self.paused:
                self.time_s = (self.time_s + dt) % LOOP_SECONDS
            self.render_at_phase(self.time_s / LOOP_SECONDS)

        pg.quit()

    def export_frame(self, path: str, phase: float = 0.0):
        self.render_at_phase(phase)
        raw = self.pg.image.tobytes(self.screen, "RGB")
        Image.frombytes("RGB", (self.W, self.H), raw).save(path)

    def export_gif(self, path: str, fps: int = 20):
        n_frames = int(round(LOOP_SECONDS * fps))
        frames = []
        for i in range(n_frames):
            self.render_at_phase(i / n_frames)
            raw = self.pg.image.tobytes(self.screen, "RGB")
            im = Image.frombytes("RGB", (self.W, self.H), raw)
            frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=224))
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=int(round(1000.0 / fps)),
            loop=0,
            optimize=True,
        )

    def export_mp4(self, path: str, fps: int = 30):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("ffmpeg not found on PATH; cannot export MP4.")
        n_frames = int(round(LOOP_SECONDS * fps))
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{self.W}x{self.H}",
            "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "17",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            path,
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for i in range(n_frames):
                self.render_at_phase(i / n_frames)
                raw = self.pg.image.tobytes(self.screen, "RGB")
                proc.stdin.write(raw)
        finally:
            proc.stdin.close()
        _, err = proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err.decode(errors='ignore')[-400:]}")


def parse_args():
    p = argparse.ArgumentParser(description="9:16 TikTok Matrix Smoking Girl 5-Second Seamless Loop (Python)")
    p.add_argument("--size", default="540x960", help="Render size WxH (9:16 TikTok: 540x960 or 1080x1920)")
    p.add_argument("--export-frame", default="", help="Headlessly export a PNG frame at --phase [0..1]")
    p.add_argument("--phase", type=float, default=0.0, help="Normalized loop phase [0..1) for --export-frame")
    p.add_argument("--export-gif", default="", help="Headlessly export 5.0-second seamless loop GIF")
    p.add_argument("--export-mp4", default="", help="Headlessly export 5.0-second TikTok H.264 MP4 via ffmpeg")
    p.add_argument("--fps", type=int, default=30, help="FPS for --export-mp4 (30) or --export-gif (20)")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        w_str, h_str = args.size.lower().split("x")
        width, height = int(w_str), int(h_str)
    except ValueError:
        width, height = 540, 960

    headless = bool(args.export_frame or args.export_gif or args.export_mp4)
    app = MatrixGirlTikTokApp(width=width, height=height, headless=headless)

    if args.export_frame:
        app.export_frame(args.export_frame, phase=args.phase)
        print(f"Exported frame -> {args.export_frame}")
        return
    if args.export_gif:
        app.export_gif(args.export_gif, fps=args.fps)
        print(f"Exported 5.0s seamless GIF -> {args.export_gif}")
        return
    if args.export_mp4:
        app.export_mp4(args.export_mp4, fps=args.fps)
        print(f"Exported 5.0s TikTok MP4 -> {args.export_mp4}")
        return

    app.run_interactive()


if __name__ == "__main__":
    main()
