#!/usr/bin/env python3
"""
Gargantua — Cinematic Relativistic ASCII Black Hole
===================================================
A high-definition, awe-inspiring General Relativistic black hole animation
rendered live in your terminal with:
  - Exact curved Schwarzschild + Kerr-asymmetric null geodesics (2x2 supersampled)
  - 3D front-to-back optical compositing (foreground disk sweeps cleanly in front)
  - Flow-aligned directional ASCII glyphs curving along relativistic streamlines
  - Domain-warped turbulent Keplerian plasma + orbiting incandescent flares
  - Relativistic Doppler temperature color shift (blazing cream-gold -> molten amber)
  - Real 2D optical Gaussian bloom + subtle volumetric plasma glow on pure obsidian void
  - Gravitationally lensed background starfield
  - 100% mathematically seamless infinite loop at silky 30 FPS

Controls (while running):
  q / Esc / Ctrl+C : Quit cleanly
  Space            : Pause / Resume
  c                : Cycle render style (Cinema Bloom Gold / Pure Black-BG Gold / 256 / Mono)
  v                : Cycle camera angle (Majestic Tilted / Horizon Close-Up / Classic Wide)
  b                : Toggle background volumetric bloom glow on/off
  + / -            : Increase / Decrease swirl speed
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass

try:
    import numpy as np
except ImportError:
    sys.stderr.write(
        "This script requires numpy. Install it with: pip install numpy\n"
    )
    sys.exit(1)

if os.name == "nt":
    import msvcrt
else:
    import select
    import termios
    import tty


# ---------------------------------------------------------------------------
# Visual, Color & Physics Constants
# ---------------------------------------------------------------------------

# Loop duration in seconds (every harmonic uses exact integer revolutions/loop)
LOOP_SECONDS = 11.0
TARGET_FPS = 30.0

# Black hole physics constants (Schwarzschild radius RS = 1.0)
RS = 1.0
R_HORIZON = 1.03
R_DISK_IN = 1.50
SPIN_ASYMMETRY = 0.18  # Kerr-like D-shaped shadow asymmetry

# Rich multi-tier ASCII density ramps
# Aspect-corrected directional strokes follow curved streamlines smoothly:
#   angle bin 0: gentle/horizontal (- ~ =)   angle bin 1: steep up-right (/)
#   angle bin 2: steep vertical (| !)        angle bin 3: steep down-right (\)
FLOW_GLYPHS_DIM = np.array([".", ".", ":", "."])
FLOW_GLYPHS_SOFT = np.array(["-", "/", "|", "\\"])
FLOW_GLYPHS_MED = np.array(["~", "/", "!", "\\"])
FLOW_GLYPHS_BOLD = np.array(["=", "=", "|", "="])

# High-intensity fiery core glyphs (omnidirectional luminous density progression)
CORE_RAMP = " .,:;-~=+*#%@"
CORE_CHARS = np.array(list(CORE_RAMP))
CORE_LEN = len(CORE_RAMP)

# Two blackbody temperature palettes blended dynamically by Doppler + inner heating:
#   Cooler/Receding side: deep molten copper-orange -> rich gold -> warm yellow
#   Hotter/Approaching side: radiant gold -> blazing lemon-gold -> incandescent ivory-white
COOL_STOPS = np.array(
    [
        [0.00, 0.0, 0.0, 0.0],
        [0.08, 84.0, 26.0, 2.0],
        [0.22, 162.0, 58.0, 6.0],
        [0.40, 218.0, 108.0, 14.0],
        [0.60, 248.0, 160.0, 28.0],
        [0.78, 255.0, 202.0, 58.0],
        [0.92, 255.0, 232.0, 128.0],
        [1.00, 255.0, 248.0, 205.0],
    ],
    dtype=np.float32,
)

HOT_STOPS = np.array(
    [
        [0.00, 0.0, 0.0, 0.0],
        [0.08, 120.0, 52.0, 6.0],
        [0.22, 204.0, 108.0, 16.0],
        [0.40, 248.0, 168.0, 34.0],
        [0.60, 255.0, 212.0, 74.0],
        [0.78, 255.0, 236.0, 134.0],
        [0.90, 255.0, 249.0, 202.0],
        [1.00, 255.0, 254.0, 245.0],
    ],
    dtype=np.float32,
)

# Volumetric background glow palette (velvety deep molten amber beneath bright plasma;
# stays strictly pure pitch-black (0,0,0) in outer space & inside the event horizon abyss!)
BG_GLOW_STOPS = np.array(
    [
        [0.00, 0.0, 0.0, 0.0],
        [0.10, 0.0, 0.0, 0.0],
        [0.24, 16.0, 5.0, 0.0],
        [0.44, 44.0, 16.0, 1.0],
        [0.64, 82.0, 35.0, 4.0],
        [0.82, 128.0, 64.0, 11.0],
        [0.94, 174.0, 104.0, 26.0],
        [1.00, 210.0, 146.0, 52.0],
    ],
    dtype=np.float32,
)

# Precompute 2D (temperature x luminance) RGB lookup tables & ANSI escapes
TEMP_BINS = 8
LUM_BINS = 48
BG_BINS = 28

_lum_grid = np.linspace(0.0, 1.0, LUM_BINS, dtype=np.float32)
_cool_rgb = np.stack(
    [np.interp(_lum_grid, COOL_STOPS[:, 0], COOL_STOPS[:, c]) for c in (1, 2, 3)],
    axis=-1,
)
_hot_rgb = np.stack(
    [np.interp(_lum_grid, HOT_STOPS[:, 0], HOT_STOPS[:, c]) for c in (1, 2, 3)],
    axis=-1,
)

FG_RGB_LUT = np.zeros((TEMP_BINS, LUM_BINS, 3), dtype=np.uint8)
FG_ESCAPES: list[str] = []
for _ti in range(TEMP_BINS):
    _alpha = _ti / max(1, TEMP_BINS - 1)
    _rgb = np.clip((1.0 - _alpha) * _cool_rgb + _alpha * _hot_rgb, 0.0, 255.0).astype(np.uint8)
    FG_RGB_LUT[_ti] = _rgb
    for _li in range(LUM_BINS):
        r_, g_, b_ = int(_rgb[_li, 0]), int(_rgb[_li, 1]), int(_rgb[_li, 2])
        FG_ESCAPES.append(f"\x1b[38;2;{r_};{g_};{b_}m")

_bg_grid = np.linspace(0.0, 1.0, BG_BINS, dtype=np.float32)
BG_RGB_LUT = np.stack(
    [np.interp(_bg_grid, BG_GLOW_STOPS[:, 0], BG_GLOW_STOPS[:, c]) for c in (1, 2, 3)],
    axis=-1,
).astype(np.uint8)
BG_ESCAPES = [
    f"\x1b[48;2;{int(BG_RGB_LUT[i, 0])};{int(BG_RGB_LUT[i, 1])};{int(BG_RGB_LUT[i, 2])}m"
    for i in range(BG_BINS)
]

ANSI256_CODES = [
    0, 52, 94, 130, 136, 172, 178, 214, 215, 220, 221, 222, 226, 227, 228, 229, 231
]
ANSI256_ESCAPES = [f"\x1b[38;5;{c}m" for c in ANSI256_CODES]

STAR_ESCAPE_DIM = "\x1b[38;2;105;116;142m"
STAR_ESCAPE_WARM = "\x1b[38;2;185;176;162m"
STAR_ESCAPE_BRIGHT = "\x1b[38;2;226;232;248m"


@dataclass(frozen=True)
class CameraPreset:
    name: str
    distance: float
    disk_outer: float
    elevation_deg: float  # Camera elevation above equatorial disk plane
    roll_deg: float       # Dramatic diagonal tilt
    fov_deg: float        # Vertical field of view
    offset_x: float       # Screen framing offset X (-left, +right)
    offset_y: float       # Screen framing offset Y (-down, +up)


CAMERA_PRESETS = [
    # Preset 0: Majestic Tilted Gargantua — commanding scale, iconic Interstellar tilt & full silhouette
    CameraPreset(
        name="Majestic Tilted Gargantua",
        distance=13.2,
        disk_outer=8.0,
        elevation_deg=8.6,
        roll_deg=-23.5,
        fov_deg=39.0,
        offset_x=0.01,
        offset_y=-0.01,
    ),
    # Preset 1: Event Horizon Close-Up — dramatic IMAX poster perspective matching tight horizon view
    CameraPreset(
        name="Horizon Close-Up",
        distance=10.2,
        disk_outer=8.6,
        elevation_deg=10.8,
        roll_deg=-27.5,
        fov_deg=46.5,
        offset_x=0.10,
        offset_y=0.04,
    ),
    # Preset 2: Classic Wide Gargantua — balanced horizontal cinema view with upper & lower arches
    CameraPreset(
        name="Classic Gargantua",
        distance=13.6,
        disk_outer=8.1,
        elevation_deg=7.6,
        roll_deg=-5.0,
        fov_deg=37.0,
        offset_x=0.0,
        offset_y=0.0,
    ),
]


# ---------------------------------------------------------------------------
# Precomputed Geodesic Field + Flow & Lensing Metadata
# ---------------------------------------------------------------------------

@dataclass
class GeodesicMap:
    width: int
    height: int
    disk_outer: float
    # Equatorial disk hits across all supersampled rays
    hit_pixel_idx: np.ndarray     # Flat pixel index [0 .. width*height - 1]
    hit_r: np.ndarray             # Radius on disk
    hit_phi: np.ndarray           # Azimuthal angle on disk
    hit_weight: np.ndarray        # Radial + grazing + Doppler + transmittance + SS weight
    hit_temp: np.ndarray          # Local Doppler + thermal color-temperature [0..1]
    hit_log_r: np.ndarray         # Precomputed ln(r)
    # Crisp incandescent photon ring hugging the open pitch-black shadow boundary
    ring_pixel_idx: np.ndarray
    ring_phi: np.ndarray
    ring_weight: np.ndarray
    ring_temp: np.ndarray
    # Per-cell 2D flow orientation bin (0:-, 1:/, 2:|, 3:\) and shadow abyss mask
    flow_bin_2d: np.ndarray       # shape (H, W), int8 in 0..3
    shadow_mask_2d: np.ndarray    # shape (H, W), float32 [0..1]: 1 = pure pitch-black event horizon
    # Gravitationally lensed starfield in escaped sky
    star_pixel_idx: np.ndarray
    star_phase: np.ndarray
    star_strength: np.ndarray
    star_kind: np.ndarray         # 0=dim '.', 1=warm '.', 2=bright '+' / '*'


def build_geodesic_map(
    width: int,
    height: int,
    preset: CameraPreset,
    char_aspect: float = 2.0,
    supersample: int = 2,
) -> GeodesicMap:
    """
    Trace exact General Relativistic null geodesics for every terminal cell
    (2x2 supersampled), recording:
      - 3D front-to-back occluded accretion disk crossings
      - Relativistic Doppler beaming & blackbody temperature shifts
      - Projected 2D plasma flow tangents for directional ASCII glyphs
      - Exact pitch-black event horizon abyss mask (keeps shadow razor sharp under bloom)
      - Gravitationally lensed background celestial sphere starfield
    """
    ss = supersample
    sub_w = width * ss
    sub_h = height * ss
    r_disk_out = preset.disk_outer

    # Normalized screen coordinates compensated for terminal character cell aspect
    aspect = width / max(1.0, height * char_aspect)
    u = (np.arange(sub_w, dtype=np.float32) + 0.5) / sub_w * 2.0 - 1.0
    v = 1.0 - (np.arange(sub_h, dtype=np.float32) + 0.5) / sub_h * 2.0

    uu, vv = np.meshgrid(u, v)
    sx = uu * aspect - preset.offset_x * aspect
    sy = vv - preset.offset_y

    # Diagonal camera roll
    roll = math.radians(preset.roll_deg)
    cr, sr = math.cos(roll), math.sin(roll)
    rx = sx * cr - sy * sr
    ry = sx * sr + sy * cr

    # 3D camera basis vectors (black hole at origin, accretion disk at y=0)
    elev = math.radians(preset.elevation_deg)
    cam_pos = np.array(
        [0.0, preset.distance * math.sin(elev), preset.distance * math.cos(elev)],
        dtype=np.float32,
    )
    forward = -cam_pos / np.linalg.norm(cam_pos)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)

    # Rolled screen right/up axes in 3D world space (for projecting 2D flow tangents)
    screen_right_3d = cr * right + sr * up
    screen_up_3d = -sr * right + cr * up

    tan_half_fov = math.tan(math.radians(preset.fov_deg) * 0.5)

    num_rays = sub_w * sub_h
    rx_flat = (rx * tan_half_fov).ravel()
    ry_flat = (ry * tan_half_fov).ravel()

    vel = (
        forward[None, :]
        + rx_flat[:, None] * right[None, :]
        + ry_flat[:, None] * up[None, :]
    )
    vel /= np.linalg.norm(vel, axis=1, keepdims=True)
    pos = np.broadcast_to(cam_pos[None, :], (num_rays, 3)).copy()

    # Exact conserved angular momentum h = r x v
    h_vec = np.cross(pos, vel)
    h2 = np.sum(h_vec * h_vec, axis=1)
    h_norm = np.sqrt(h2) + 1e-6

    # Subtle Kerr spin asymmetry (conserved along every geodesic)
    spin_factor = np.clip(h_vec[:, 1] / h_norm, -1.0, 1.0)
    eff_rs = (RS * (1.0 + SPIN_ASYMMETRY * spin_factor)).astype(np.float32)
    gr_coeff = (-1.5 * eff_rs * h2).astype(np.float32)

    px_col = (np.arange(sub_w) // ss)[None, :]
    px_row = (np.arange(sub_h) // ss)[:, None]
    parent_pixel = (px_row * width + px_col).ravel().astype(np.int32)

    hit_pixels_list: list[np.ndarray] = []
    hit_r_list: list[np.ndarray] = []
    hit_phi_list: list[np.ndarray] = []
    hit_w_list: list[np.ndarray] = []
    hit_temp_list: list[np.ndarray] = []

    # Accumulate weighted 2D streamline tangent (cos(2*ang), sin(2*ang)) per terminal cell
    # Using double-angle averaging handles 180-degree line symmetry smoothly!
    total_pixels = width * height
    flow_cos2 = np.zeros(total_pixels, dtype=np.float32)
    flow_sin2 = np.zeros(total_pixels, dtype=np.float32)

    active = np.ones(num_rays, dtype=bool)
    captured = np.zeros(num_rays, dtype=bool)
    hit_counts = np.zeros(num_rays, dtype=np.int8)
    transmittance = np.ones(num_rays, dtype=np.float32)
    min_r = np.full(num_rays, preset.distance, dtype=np.float32)

    max_steps = 190
    escape_r2 = (preset.distance + 18.0) ** 2
    horizon_r2 = (R_HORIZON * eff_rs) ** 2
    ss_weight = 1.0 / (ss * ss)

    for _ in range(max_steps):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break

        p = pos[idx]
        v = vel[idx]
        gc = gr_coeff[idx]

        r2 = np.sum(p * p, axis=1)
        r = np.sqrt(r2)
        v_mag = np.sqrt(np.sum(v * v, axis=1)) + 1e-6

        closer = r < min_r[idx]
        if np.any(closer):
            min_r[idx[closer]] = r[closer]

        dlam = np.clip(0.060 * r / v_mag, 0.013, 0.44)

        # Midpoint (RK2) geodesic step
        inv_r5 = 1.0 / (r2 * r2 * r + 1e-9)
        a1 = (gc * inv_r5)[:, None] * p

        half_dt = (0.5 * dlam)[:, None]
        p_mid = p + v * half_dt
        v_mid = v + a1 * half_dt

        r2_mid = np.sum(p_mid * p_mid, axis=1)
        r_mid = np.sqrt(r2_mid)
        inv_r5_mid = 1.0 / (r2_mid * r2_mid * r_mid + 1e-9)
        a2 = (gc * inv_r5_mid)[:, None] * p_mid

        dt_col = dlam[:, None]
        p_next = p + v_mid * dt_col
        v_next = v + a2 * dt_col

        # Equatorial disk plane crossing (y changes sign)
        y0 = p[:, 1]
        y1 = p_next[:, 1]
        crossed = ((y0 > 0.0) & (y1 <= 0.0)) | ((y0 < 0.0) & (y1 >= 0.0))

        if np.any(crossed):
            ci = np.flatnonzero(crossed)
            denom = np.abs(y0[ci]) + np.abs(y1[ci]) + 1e-9
            frac = np.abs(y0[ci]) / denom
            hp = p[ci] + (p_next[ci] - p[ci]) * frac[:, None]
            hv = v_mid[ci]
            hv_norm = hv / (np.linalg.norm(hv, axis=1, keepdims=True) + 1e-9)

            hr = np.sqrt(hp[:, 0] ** 2 + hp[:, 2] ** 2)
            in_disk = (hr >= R_DISK_IN) & (hr <= r_disk_out)

            if np.any(in_disk):
                di = ci[in_disk]
                g_idx = idx[di]
                r_hit = hr[in_disk]
                p_hit = hp[in_disk]
                v_hit = hv_norm[in_disk]

                phi_hit = np.arctan2(p_hit[:, 2], p_hit[:, 0])

                # Orbital velocity tangent on equatorial disk: left (-x) approaches camera (+z)
                tx = p_hit[:, 2] / (r_hit + 1e-6)
                tz = -p_hit[:, 0] / (r_hit + 1e-6)
                v_orb = np.clip(
                    np.sqrt(0.50 * RS / np.maximum(r_hit - 0.44 * RS, 0.34)),
                    0.0,
                    0.56,
                )
                cos_angle = tx * (-v_hit[:, 0]) + tz * (-v_hit[:, 2])
                doppler = np.clip(1.0 + 0.58 * v_orb * cos_angle, 0.56, 1.62)
                doppler_boost = doppler ** 1.18

                # Relativistic color temperature [0..1]:
                # Hotter on approaching left side & close to ISCO; richer deep amber on receding right
                inner_heat = np.exp(-np.maximum(r_hit - R_DISK_IN, 0.0) / 2.2)
                temp_hit = np.clip(
                    0.34 + 0.42 * (doppler - 0.65) + 0.36 * inner_heat, 0.0, 1.0
                ).astype(np.float32)

                # Smooth radial emission profile
                inner_fade = np.clip((r_hit - R_DISK_IN) / 0.30, 0.0, 1.0)
                inner_fade = inner_fade * inner_fade * (3.0 - 2.0 * inner_fade)
                outer_fade = np.clip((r_disk_out - r_hit) / 2.35, 0.0, 1.0)
                outer_fade = outer_fade * outer_fade * (3.0 - 2.0 * outer_fade)

                radial_glow = (3.45 / (r_hit ** 0.72)) * inner_fade * outer_fade
                grazing = 1.0 + 0.32 / (np.abs(v_hit[:, 1]) + 0.42)

                order = hit_counts[g_idx].copy()
                order_att = np.where(order == 0, 1.0, np.where(order == 1, 0.96, 0.76))
                trans = transmittance[g_idx]

                weight = (
                    radial_glow * doppler_boost * grazing * order_att * trans * ss_weight
                ).astype(np.float32)

                # Front-to-back optical compositing: front disk cleanly occludes behind-hole layers
                disk_alpha = np.clip(0.92 * inner_fade * outer_fade, 0.0, 0.94)
                transmittance[g_idx] = trans * (1.0 - disk_alpha)

                keep_hit = weight > 0.004
                if np.any(keep_hit):
                    kpix = parent_pixel[g_idx[keep_hit]]
                    kw = weight[keep_hit]
                    hit_pixels_list.append(kpix)
                    hit_r_list.append(r_hit[keep_hit].astype(np.float32))
                    hit_phi_list.append(phi_hit[keep_hit].astype(np.float32))
                    hit_w_list.append(kw)
                    hit_temp_list.append(temp_hit[keep_hit])

                    # Compute apparent 2D streamline tangent on screen:
                    # For primary disk (order == 0): project 3D orbital velocity onto screen axes
                    # For lensed arches (order >= 1): streamlines curve tangentially around the shadow!
                    k_ord = order[keep_hit]
                    k_tx = tx[keep_hit]
                    k_tz = tz[keep_hit]
                    proj_x = k_tx * screen_right_3d[0] + k_tz * screen_right_3d[2]
                    proj_y = k_tx * screen_up_3d[0] + k_tz * screen_up_3d[2]

                    # On lensed upper/lower arch, apparent streaks hug circularly around black hole center
                    k_gidx = g_idx[keep_hit]
                    # Screen coords (sx, sy) relative to black hole center
                    sx_h = rx_flat[k_gidx] * cr + ry_flat[k_gidx] * sr
                    sy_h = -rx_flat[k_gidx] * sr + ry_flat[k_gidx] * cr
                    arch_tx = -sy_h
                    arch_ty = sx_h

                    use_arch = k_ord >= 1
                    fx = np.where(use_arch, arch_tx, proj_x)
                    fy = np.where(use_arch, arch_ty, proj_y)
                    # Compensate for ~2:1 tall monospace cells so '/' & '\' align with true ~60 deg curves
                    ang = np.arctan2(fy * 0.55, fx)
                    np.add.at(flow_cos2, kpix, kw * np.cos(2.0 * ang))
                    np.add.at(flow_sin2, kpix, kw * np.sin(2.0 * ang))

                hit_counts[g_idx] = np.minimum(hit_counts[g_idx] + 1, 3)

        pos[idx] = p_next
        vel[idx] = v_next

        r2_next = np.sum(p_next * p_next, axis=1)
        fell_in = r2_next <= horizon_r2[idx]
        escaped = (r2_next >= escape_r2) & (np.sum(p_next * v_next, axis=1) > 0.0)
        too_many = hit_counts[idx] >= 3
        opaque = transmittance[idx] < 0.03

        if np.any(fell_in):
            captured[idx[fell_in]] = True
        done = fell_in | escaped | too_many | opaque
        if np.any(done):
            active[idx[done]] = False

    if hit_pixels_list:
        hit_pixel_idx = np.concatenate(hit_pixels_list)
        hit_r = np.concatenate(hit_r_list)
        hit_phi = np.concatenate(hit_phi_list)
        hit_weight = np.concatenate(hit_w_list)
        hit_temp = np.concatenate(hit_temp_list)
        hit_log_r = np.log(np.maximum(hit_r, 0.5)).astype(np.float32)
    else:
        hit_pixel_idx = np.empty(0, dtype=np.int32)
        hit_r = np.empty(0, dtype=np.float32)
        hit_phi = np.empty(0, dtype=np.float32)
        hit_weight = np.empty(0, dtype=np.float32)
        hit_temp = np.empty(0, dtype=np.float32)
        hit_log_r = np.empty(0, dtype=np.float32)

    # Exact critical impact parameter b_crit = (3*sqrt(3)/2) * eff_rs -> razor-sharp photon ring
    b_crit = 2.598076 * eff_rs
    b_excess = h_norm - b_crit
    grazed = (
        (~captured)
        & (b_excess >= -0.05)
        & (b_excess < 0.44)
        & (min_r < 2.30 * eff_rs)
        & (transmittance > 0.08)
    )
    g_rays = np.flatnonzero(grazed)
    if g_rays.size > 0:
        be = np.maximum(b_excess[g_rays], 0.0)
        ring_w = (
            2.45 * np.exp(-((be / 0.14) ** 2)) * transmittance[g_rays] * ss_weight
        ).astype(np.float32)
        ring_doppler = 1.0 - 0.14 * spin_factor[g_rays]
        ring_w *= ring_doppler
        ring_t = np.clip(0.90 - 0.16 * spin_factor[g_rays], 0.68, 1.0).astype(np.float32)
        keep = ring_w > 0.02
        ring_pixel_idx = parent_pixel[g_rays[keep]]
        ring_phi = np.arctan2(ry_flat[g_rays[keep]], rx_flat[g_rays[keep]]).astype(np.float32)
        ring_weight = ring_w[keep]
        ring_temp = ring_t[keep]

        # Photon ring tangents hug circularly around the shadow (aspect-compensated)
        sx_r = rx_flat[g_rays[keep]] * cr + ry_flat[g_rays[keep]] * sr
        sy_r = -rx_flat[g_rays[keep]] * sr + ry_flat[g_rays[keep]] * cr
        r_ang = np.arctan2(sx_r * 0.55, -sy_r)
        np.add.at(flow_cos2, ring_pixel_idx, ring_weight * np.cos(2.0 * r_ang))
        np.add.at(flow_sin2, ring_pixel_idx, ring_weight * np.sin(2.0 * r_ang))
    else:
        ring_pixel_idx = np.empty(0, dtype=np.int32)
        ring_phi = np.empty(0, dtype=np.float32)
        ring_weight = np.empty(0, dtype=np.float32)
        ring_temp = np.empty(0, dtype=np.float32)

    # Quantize per-cell flow angle in [0, pi) into 4 directional bins:
    # 0 = horizontal (-), 1 = up-right (/), 2 = vertical (|), 3 = down-right (\)
    flow_ang = 0.5 * np.arctan2(flow_sin2, flow_cos2)  # [-pi/2, pi/2]
    flow_ang = np.mod(flow_ang + math.pi, math.pi)     # [0, pi)
    flow_bin = (np.floor((flow_ang + math.pi / 8.0) / (math.pi / 4.0)).astype(np.int8)) % 4
    flow_bin_2d = flow_bin.reshape(height, width)

    # Exact open event-horizon abyss mask: fraction of subrays that fell into the horizon
    # WITHOUT hitting the foreground disk first -> keeps the black hole center pitch-black!
    open_captured = captured & (transmittance > 0.5)
    shadow_accum = np.zeros(total_pixels, dtype=np.float32)
    np.add.at(shadow_accum, parent_pixel, open_captured.astype(np.float32) * ss_weight)
    shadow_mask_2d = shadow_accum.reshape(height, width)

    # Gravitationally lensed starfield sampled on the final escaped celestial sphere!
    # Rays bending near the black hole distort the background sky authentically.
    pixel_captured = np.zeros(total_pixels, dtype=bool)
    np.logical_or.at(pixel_captured, parent_pixel, captured)
    pixel_has_glow = np.zeros(total_pixels, dtype=bool)
    if hit_pixel_idx.size > 0:
        pixel_has_glow[hit_pixel_idx] = True
    if ring_pixel_idx.size > 0:
        pixel_has_glow[ring_pixel_idx] = True

    sky_pixels = np.flatnonzero((~pixel_captured) & (~pixel_has_glow))
    if sky_pixels.size > 0:
        # Take representative escaped direction per empty sky cell and hash with
        # fine cell-unique precision so stars are solitary, diamond-sharp pinpoints
        # (never clumped '+++' blobs!) while still respecting gravitational lensing.
        sy_idx = sky_pixels // width
        sx_idx = sky_pixels % width
        rep_ray = (sy_idx * ss) * sub_w + (sx_idx * ss)
        esc_v = vel[rep_ray]
        esc_v = esc_v / (np.linalg.norm(esc_v, axis=1, keepdims=True) + 1e-9)

        # Fine celestial grid + per-cell spatial deduplication
        sky_lon = np.floor((np.arctan2(esc_v[:, 0], -esc_v[:, 2]) + math.pi) * 260.0).astype(np.int64)
        sky_lat = np.floor((np.arcsin(np.clip(esc_v[:, 1], -1.0, 1.0)) + math.pi * 0.5) * 260.0).astype(np.int64)
        h_val = (sky_lon * 73856093) ^ (sky_lat * 19349663) ^ (sx_idx.astype(np.int64) * 83492791) ^ (sy_idx.astype(np.int64) * 2971215073)
        h_val = ((h_val ^ (h_val >> 13)) * 1274126177) & 0x7FFFFFFF
        star_rand = (h_val % 10000) / 10000.0

        # Select ~1.3% of sky cells, then enforce minimum 2-cell spacing so zero stars clump
        cand_mask = star_rand < 0.015
        cand_pixels = sky_pixels[cand_mask]
        cand_h = h_val[cand_mask]
        cand_sr = star_rand[cand_mask] / 0.015

        occupied = np.zeros((height, width), dtype=bool)
        kept_idx: list[int] = []
        for k_i in range(cand_pixels.size):
            px_i = int(cand_pixels[k_i])
            r_i, c_i = px_i // width, px_i % width
            r0, r1 = max(0, r_i - 1), min(height, r_i + 2)
            c0, c1 = max(0, c_i - 2), min(width, c_i + 3)
            if not np.any(occupied[r0:r1, c0:c1]):
                occupied[r_i, c_i] = True
                kept_idx.append(k_i)

        if kept_idx:
            ki = np.array(kept_idx, dtype=np.int32)
            chosen = cand_pixels[ki].astype(np.int32)
            sr_sub = cand_sr[ki]
            ch_h = cand_h[ki]
            star_phase = (((ch_h >> 7) % 6283) / 1000.0).astype(np.float32)
            star_strength = (0.35 + 0.65 * sr_sub).astype(np.float32)
            star_kind = np.where(sr_sub > 0.82, 2, np.where(sr_sub > 0.44, 1, 0)).astype(np.int8)
        else:
            chosen = np.empty(0, dtype=np.int32)
            star_phase = np.empty(0, dtype=np.float32)
            star_strength = np.empty(0, dtype=np.float32)
            star_kind = np.empty(0, dtype=np.int8)
    else:
        chosen = np.empty(0, dtype=np.int32)
        star_phase = np.empty(0, dtype=np.float32)
        star_strength = np.empty(0, dtype=np.float32)
        star_kind = np.empty(0, dtype=np.int8)

    return GeodesicMap(
        width=width,
        height=height,
        disk_outer=r_disk_out,
        hit_pixel_idx=hit_pixel_idx,
        hit_r=hit_r,
        hit_phi=hit_phi,
        hit_weight=hit_weight,
        hit_temp=hit_temp,
        hit_log_r=hit_log_r,
        ring_pixel_idx=ring_pixel_idx,
        ring_phi=ring_phi,
        ring_weight=ring_weight,
        ring_temp=ring_temp,
        flow_bin_2d=flow_bin_2d,
        shadow_mask_2d=shadow_mask_2d,
        star_pixel_idx=chosen,
        star_phase=star_phase,
        star_strength=star_strength,
        star_kind=star_kind,
    )


# ---------------------------------------------------------------------------
# Fast Separable 2D Optical Gaussian Bloom (Sub-Millisecond in NumPy)
# ---------------------------------------------------------------------------

def apply_optical_bloom(img: np.ndarray) -> np.ndarray:
    """
    Lightweight separable 2D bloom filter that mimics IMAX lens halation around
    blazing golden plasma cores and the incandescent photon ring.
    """
    # Horizontal 7-tap kernel (wider horizontally because terminal cells are ~2:1 tall)
    kx = np.array([0.04, 0.11, 0.21, 0.28, 0.21, 0.11, 0.04], dtype=np.float32)
    # Vertical 5-tap kernel
    ky = np.array([0.08, 0.23, 0.38, 0.23, 0.08], dtype=np.float32)

    pad_x = np.pad(img, ((0, 0), (3, 3)), mode="constant")
    tmp = (
        kx[0] * pad_x[:, 0:-6]
        + kx[1] * pad_x[:, 1:-5]
        + kx[2] * pad_x[:, 2:-4]
        + kx[3] * pad_x[:, 3:-3]
        + kx[4] * pad_x[:, 4:-2]
        + kx[5] * pad_x[:, 5:-1]
        + kx[6] * pad_x[:, 6:]
    )

    pad_y = np.pad(tmp, ((2, 2), (0, 0)), mode="constant")
    out = (
        ky[0] * pad_y[0:-4, :]
        + ky[1] * pad_y[1:-3, :]
        + ky[2] * pad_y[2:-2, :]
        + ky[3] * pad_y[3:-1, :]
        + ky[4] * pad_y[4:, :]
    )
    return out


# ---------------------------------------------------------------------------
# Domain-Warped Swirling Plasma & Flare Shader (Exact 2*pi Periodic Loop)
# ---------------------------------------------------------------------------

def evaluate_frame(
    gmap: GeodesicMap, phase: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate three 2D buffers (height, width) in [0..1] for loop phase in [0, 2*pi):
      - lum_2d  : Filmic HDR intensity with optical bloom (for character & fg brightness)
      - temp_2d : Blackbody color temperature (hot pale gold <-> deep molten amber)
      - glow_2d : Soft volumetric bloom map (for subtle glowing background haze)

    Every time-dependent angle uses STRICT INTEGER multiples of `phase` ->
    100% seamless loop with zero spiral windup over infinite runtime.
    """
    h, w = gmap.height, gmap.width
    total_pixels = h * w
    hdr = np.zeros(total_pixels, dtype=np.float32)
    temp_num = np.zeros(total_pixels, dtype=np.float32)

    if gmap.hit_pixel_idx.size > 0:
        r = gmap.hit_r
        phi = gmap.hit_phi
        log_r = gmap.hit_log_r

        # 5 smoothly overlapping Keplerian orbital bands (fast inner -> majestic outer)
        band_specs = (
            # (center_r, sigma_r, revs_per_loop, spiral_twist, groove_freq)
            (1.85, 0.68, 6, 3.2, 20.0),
            (2.85, 1.00, 4, 2.8, 16.5),
            (4.15, 1.35, 3, 2.5, 14.0),
            (5.85, 1.75, 2, 2.2, 12.0),
            (7.55, 2.15, 1, 2.0, 10.0),
        )

        plasma_sum = np.zeros_like(r)
        flare_sum = np.zeros_like(r)
        env_sum = np.full_like(r, 1e-5)

        for idx_b, (rc, sr, n_rev, twist, gfreq) in enumerate(band_specs):
            dr = (r - rc) / sr
            env = np.exp(-0.5 * dr * dr)

            theta = phi - n_rev * phase
            spiral = theta + twist * log_r

            # Domain warp: organic turbulent swirling eddies (strictly 2*pi periodic!)
            warp1 = 0.55 * np.sin(2.0 * spiral + idx_b * 1.3)
            warp2 = 0.30 * np.cos(4.0 * theta + 3.2 * log_r - idx_b * 0.9)
            w_spiral = spiral + warp1 + warp2

            # Sweeping multi-scale luminous plasma rivers
            river1 = np.sin(2.0 * w_spiral + idx_b * 1.1)
            river2 = np.sin(3.0 * w_spiral - 1.0 * theta + idx_b * 2.1)
            river3 = np.sin(5.0 * theta + 4.0 * log_r + 0.8 * river1)

            # Razor-fine Interstellar concentric glowing ribbons & dark lanes
            grooves = np.sin(gfreq * log_r + 1.0 * theta + 0.85 * river1)

            # High-energy glowing plasma flares / bright knots racing around the black hole
            flare = np.sin(2.0 * theta + 2.6 * log_r + 0.9 * river2)
            flare = np.maximum(flare, 0.0) ** 2.1

            # High-contrast fiery plasma rivers carved by deep molten amber canyons!
            filament = (
                0.38
                + 0.34 * river1
                + 0.22 * river2
                + 0.16 * river3
                + 0.32 * grooves
                + 0.68 * flare
            )
            filament = np.clip(filament, 0.04, 2.45) ** 1.28

            plasma_sum += env * filament
            flare_sum += env * flare
            env_sum += env

        plasma = plasma_sum / env_sum
        flares = flare_sum / env_sum

        # Subtle fast turbulent shimmer across the hot disk
        shimmer = 0.90 + 0.15 * np.sin(7.0 * phi - 7.0 * phase + 5.5 * log_r) * np.cos(
            3.5 * log_r - 2.0 * phase
        )

        # Incandescent inner rim right outside the event horizon
        inner_core = 1.0 + 1.35 * np.exp(-(((r - (R_DISK_IN + 0.22)) / 0.46) ** 2))

        contrib = gmap.hit_weight * plasma * shimmer * inner_core
        # Hot flares push local color temperature higher toward blazing pale gold-white
        local_temp = np.clip(gmap.hit_temp + 0.32 * flares, 0.0, 1.0)

        np.add.at(hdr, gmap.hit_pixel_idx, contrib)
        np.add.at(temp_num, gmap.hit_pixel_idx, contrib * local_temp)

    # Shimmering blazing photon ring hugging the edge of the pitch-black shadow
    if gmap.ring_pixel_idx.size > 0:
        ring_wave = (
            0.92
            + 0.24 * np.sin(2.0 * gmap.ring_phi - 6.0 * phase)
            + 0.16 * np.sin(4.0 * gmap.ring_phi - 5.0 * phase + 1.1)
            + 0.10 * np.sin(6.0 * gmap.ring_phi - 7.0 * phase + 2.4)
        )
        r_contrib = gmap.ring_weight * ring_wave
        np.add.at(hdr, gmap.ring_pixel_idx, r_contrib)
        np.add.at(temp_num, gmap.ring_pixel_idx, r_contrib * gmap.ring_temp)

    # Per-pixel color temperature
    temp_2d = np.where(hdr > 1e-4, temp_num / (hdr + 1e-5), 0.45).reshape(h, w)
    hdr_2d = hdr.reshape(h, w)

    # Real 2D optical bloom around blazing highlights (masked cleanly outside the black abyss!)
    bright_extract = np.maximum(hdr_2d - 0.48, 0.0)
    bloom_2d = apply_optical_bloom(bright_extract)

    # Keep the open event horizon shadow razor-sharp & pitch black (no bloom fogging the abyss!)
    abyss_guard = np.clip(1.0 - gmap.shadow_mask_2d * 1.20, 0.0, 1.0)
    bloom_2d *= abyss_guard

    # Combine crisp HDR signal + cinema optical halation
    hdr_final = hdr_2d + 0.38 * bloom_2d

    # Filmic tone curve tuned for awe-inspiring golden contrast on black
    lum_2d = 1.0 - np.exp(-hdr_final * 1.04)
    lum_2d = np.power(np.clip(lum_2d, 0.0, 1.0), 0.84)

    # Smooth volumetric background glow buffer (pure 0 in space & inside event horizon abyss)
    glow_src = np.clip(hdr_2d * 0.62 + bloom_2d * 0.92, 0.0, 3.2)
    glow_2d = (1.0 - np.exp(-glow_src * 0.78)) * abyss_guard
    # Smooth glow gently so background bloom has silky cinema gradients
    glow_2d = apply_optical_bloom(glow_2d) * abyss_guard
    glow_2d = np.clip(glow_2d, 0.0, 1.0)

    # Gently diffuse temperature into optical bloom edges so outer halation stays warm amber
    temp_bloom = apply_optical_bloom(temp_2d * np.clip(hdr_2d, 0.0, 1.5))
    temp_2d = np.where(
        hdr_2d > 0.04,
        temp_2d,
        np.clip(temp_bloom * 0.65, 0.15, 0.75),
    )

    return lum_2d, np.clip(temp_2d, 0.0, 1.0), glow_2d


# ---------------------------------------------------------------------------
# Flow-Aligned + Cinematic Bloom ANSI Renderer
# ---------------------------------------------------------------------------

def select_ascii_grid(
    gmap: GeodesicMap, lum_2d: np.ndarray, phase: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """
    Build the character grid using flow-aligned directional ASCII in mid-to-outer
    streamlines and luminous dense ASCII glyphs in the fiery core.
    Returns (chars, visible_mask, star_mask, star_kind_grid).
    """
    h, w = gmap.height, gmap.width
    fb = gmap.flow_bin_2d

    chars = np.full((h, w), " ", dtype="<U1")
    visible = lum_2d > 0.042

    # Tiered flow-aligned ASCII mapping -> curved streamlines along the arch & tilted disk!
    m1 = (lum_2d > 0.042) & (lum_2d <= 0.11)
    m2 = (lum_2d > 0.11) & (lum_2d <= 0.20)
    m3 = (lum_2d > 0.20) & (lum_2d <= 0.30)
    m4 = (lum_2d > 0.30) & (lum_2d <= 0.42)
    m5 = (lum_2d > 0.42) & (lum_2d <= 0.54)
    m6 = (lum_2d > 0.54) & (lum_2d <= 0.67)
    m7 = (lum_2d > 0.67) & (lum_2d <= 0.79)
    m8 = (lum_2d > 0.79) & (lum_2d <= 0.90)
    m9 = lum_2d > 0.90

    chars[m1] = FLOW_GLYPHS_DIM[fb[m1]]
    chars[m2] = ":"
    chars[m3] = FLOW_GLYPHS_SOFT[fb[m3]]
    chars[m4] = FLOW_GLYPHS_MED[fb[m4]]
    chars[m5] = FLOW_GLYPHS_BOLD[fb[m5]]
    chars[m6] = "+"
    chars[m7] = "*"
    chars[m8] = "#"
    chars[m9] = np.where(lum_2d[m9] > 0.955, "@", "%")

    # Overlay gravitationally lensed twinkling deep-space stars on dark sky cells
    star_mask = None
    star_kind_grid = None
    if gmap.star_pixel_idx.size > 0:
        twinkle = 0.55 + 0.45 * np.sin(gmap.star_phase + 2.0 * phase)
        s_val = gmap.star_strength * twinkle
        sr = gmap.star_pixel_idx // w
        sc = gmap.star_pixel_idx % w
        empty_cell = ~visible[sr, sc]
        sr = sr[empty_cell]
        sc = sc[empty_cell]
        s_val = s_val[empty_cell]
        s_kind = gmap.star_kind[empty_cell]
        if sr.size > 0:
            star_mask = np.zeros((h, w), dtype=bool)
            star_mask[sr, sc] = True
            star_kind_grid = np.zeros((h, w), dtype=np.int8)
            star_kind_grid[sr, sc] = s_kind
            chars[sr, sc] = np.where(
                (s_kind == 2) & (s_val > 0.72),
                "+",
                ".",
            )

    return chars, visible, star_mask, star_kind_grid


def render_ansi_frame(
    gmap: GeodesicMap,
    lum_2d: np.ndarray,
    temp_2d: np.ndarray,
    glow_2d: np.ndarray,
    phase: float,
    color_mode: int = 0,
) -> str:
    """
    Assemble a single tear-free ANSI frame string.

    color_mode:
      0 = Cinema Bloom TrueColor Gold (foreground ASCII + subtle volumetric plasma bloom bg)
      1 = Pure Black-BG TrueColor Gold (crisp golden ASCII on pure pitch-black)
      2 = 256-color Warm Gold
      3 = Pure Monochrome ASCII
    """
    h, w = gmap.height, gmap.width
    chars, visible, star_mask, star_kind_grid = select_ascii_grid(gmap, lum_2d, phase)

    if color_mode == 3:
        rows = ["".join(chars[y]) for y in range(h)]
        return "\x1b[?2026h\x1b[H\x1b[0m" + "\r\n".join(rows) + "\x1b[?2026l"

    use_bg_bloom = color_mode == 0

    if color_mode in (0, 1):
        t_idx = np.clip((temp_2d * (TEMP_BINS - 1) + 0.5).astype(np.int16), 0, TEMP_BINS - 1)
        l_idx = np.clip((lum_2d * (LUM_BINS - 1) + 0.5).astype(np.int16), 0, LUM_BINS - 1)
        fg_id = (t_idx * LUM_BINS + l_idx).astype(np.int16)
        fg_escapes = FG_ESCAPES
    else:
        n256 = len(ANSI256_ESCAPES)
        fg_id = np.clip((lum_2d * (n256 - 1) + 0.5).astype(np.int16), 0, n256 - 1)
        fg_escapes = ANSI256_ESCAPES

    if use_bg_bloom:
        bg_id = np.clip((glow_2d * (BG_BINS - 1) + 0.5).astype(np.int16), 0, BG_BINS - 1)
    else:
        bg_id = None

    out_lines: list[str] = []
    star_esc = (STAR_ESCAPE_DIM, STAR_ESCAPE_WARM, STAR_ESCAPE_BRIGHT)

    for y in range(h):
        row_chars = chars[y].tolist()
        row_vis = visible[y].tolist()
        row_fg = fg_id[y].tolist()
        row_bg = bg_id[y].tolist() if bg_id is not None else None
        row_stars = star_mask[y].tolist() if star_mask is not None else None
        row_sk = star_kind_grid[y].tolist() if star_kind_grid is not None else None

        buf: list[str] = []
        last_fg = -999
        last_bg = -999

        for x in range(w):
            # Update volumetric background bloom if active
            if row_bg is not None:
                bid = row_bg[x]
                if bid != last_bg:
                    buf.append(BG_ESCAPES[bid])
                    last_bg = bid

            ch = row_chars[x]
            if not row_vis[x]:
                if row_stars is not None and row_stars[x]:
                    sk = row_sk[x]
                    fid = -10 - sk
                    if fid != last_fg:
                        buf.append(star_esc[sk])
                        last_fg = fid
                    buf.append(ch)
                else:
                    buf.append(" ")
            else:
                fid = row_fg[x]
                if fid != last_fg:
                    buf.append(fg_escapes[fid])
                    last_fg = fid
                buf.append(ch)

        if row_bg is not None and last_bg != 0:
            buf.append(BG_ESCAPES[0])
        out_lines.append("".join(buf))

    return "\x1b[?2026h\x1b[H" + "\r\n".join(out_lines) + "\x1b[0m\x1b[?2026l"


# ---------------------------------------------------------------------------
# Terminal Utilities (Windows VT100 + Non-blocking Key Input)
# ---------------------------------------------------------------------------

def enable_windows_vt_mode() -> None:
    """Enable ANSI Virtual Terminal escape sequences on Windows consoles."""
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        STD_OUTPUT_HANDLE = -11
        ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
        handle = kernel32.GetStdHandle(STD_OUTPUT_HANDLE)
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING)
    except Exception:
        pass


class KeyReader:
    """Non-blocking single-key reader for Windows and POSIX terminals."""

    def __init__(self) -> None:
        self._old_settings = None

    def __enter__(self) -> "KeyReader":
        if os.name != "nt" and sys.stdin.isatty():
            self._old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        return self

    def __exit__(self, *args: object) -> None:
        if self._old_settings is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._old_settings)

    def read_key(self) -> str | None:
        if os.name == "nt":
            if msvcrt.kbhit():
                ch = msvcrt.getch()
                try:
                    return ch.decode("utf-8", errors="ignore")
                except Exception:
                    return None
            return None
        else:
            if sys.stdin.isatty():
                r, _, _ = select.select([sys.stdin], [], [], 0)
                if r:
                    return sys.stdin.read(1)
            return None


def get_canvas_size() -> tuple[int, int]:
    size = shutil.get_terminal_size(fallback=(120, 36))
    # Leave 1 column & 1 row margin so legacy Windows consoles never auto-wrap or scroll
    w = max(40, size.columns - 1)
    h = max(18, size.lines - 1)
    return w, h


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cinematic real-time relativistic ASCII black hole animation (seamless loop)."
    )
    parser.add_argument(
        "--view",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="Camera preset: 0=Majestic Tilted (default), 1=Horizon Close-Up, 2=Classic Wide",
    )
    parser.add_argument(
        "--color",
        type=str,
        default="bloom",
        choices=["bloom", "truecolor", "256", "mono"],
        help="Render style (default: bloom — TrueColor gold ASCII + volumetric glow)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Swirl speed multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=TARGET_FPS,
        help=f"Target frames per second (default: {int(TARGET_FPS)})",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main Animation Loop
# ---------------------------------------------------------------------------

def run_animation() -> None:
    args = parse_args()
    enable_windows_vt_mode()

    color_map = {"bloom": 0, "truecolor": 1, "256": 2, "mono": 3}
    preset_idx = args.view
    color_mode = color_map[args.color]
    speed = max(0.2, min(3.5, args.speed))
    target_fps = max(10.0, min(60.0, args.fps))
    paused = False

    w, h = get_canvas_size()
    gmap = build_geodesic_map(w, h, CAMERA_PRESETS[preset_idx])

    # Enter alternate screen buffer, disable auto-wrap, pure obsidian background, hide cursor
    sys.stdout.write("\x1b[?1049h\x1b[?7l\x1b[?25l\x1b[48;2;0;0;0m\x1b[2J\x1b[H")
    sys.stdout.flush()

    sim_time = 0.0
    last_wall = time.perf_counter()
    frame_interval = 1.0 / target_fps

    try:
        with KeyReader() as keys:
            while True:
                now = time.perf_counter()
                dt = now - last_wall
                last_wall = now

                # Adapt smoothly if user resizes terminal window
                new_w, new_h = get_canvas_size()
                if new_w != w or new_h != h:
                    w, h = new_w, new_h
                    gmap = build_geodesic_map(w, h, CAMERA_PRESETS[preset_idx])
                    sys.stdout.write("\x1b[48;2;0;0;0m\x1b[2J\x1b[H")

                # Handle interactive controls
                key = keys.read_key()
                while key is not None:
                    if key in ("q", "Q", "\x1b", "\x03"):
                        return
                    elif key == " ":
                        paused = not paused
                    elif key in ("c", "C"):
                        color_mode = (color_mode + 1) % 4
                        sys.stdout.write("\x1b[48;2;0;0;0m\x1b[2J\x1b[H")
                    elif key in ("b", "B"):
                        color_mode = 1 if color_mode == 0 else 0
                        sys.stdout.write("\x1b[48;2;0;0;0m\x1b[2J\x1b[H")
                    elif key in ("v", "V"):
                        preset_idx = (preset_idx + 1) % len(CAMERA_PRESETS)
                        gmap = build_geodesic_map(w, h, CAMERA_PRESETS[preset_idx])
                        sys.stdout.write("\x1b[48;2;0;0;0m\x1b[2J\x1b[H")
                    elif key in ("+", "="):
                        speed = min(3.5, speed * 1.25)
                    elif key in ("-", "_"):
                        speed = max(0.2, speed / 1.25)
                    key = keys.read_key()

                if not paused:
                    sim_time = (sim_time + dt * speed) % LOOP_SECONDS

                phase = (2.0 * math.pi) * (sim_time / LOOP_SECONDS)
                lum, temp, glow = evaluate_frame(gmap, phase)
                frame = render_ansi_frame(
                    gmap, lum, temp, glow, phase, color_mode=color_mode
                )

                sys.stdout.write(frame)
                sys.stdout.flush()

                elapsed = time.perf_counter() - now
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
    except KeyboardInterrupt:
        pass
    finally:
        # Always restore auto-wrap, colors, cursor, and main screen buffer cleanly
        sys.stdout.write("\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()


if __name__ == "__main__":
    run_animation()
