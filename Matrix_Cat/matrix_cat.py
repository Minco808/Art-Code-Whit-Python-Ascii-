"""
Matrix Walking Cat — Photo-Faithful 3D Sculpted Feline + Live Mouse Head Tracking
=================================================================================
An infinite seamless loop of a sculpted 3D prowling Matrix cat inspired directly
by the reference glowing emerald Matrix-dot feline, built in Python (Pygame + NumPy):
  - Compact, athletic-plump feline anatomy (NO sausage torso, NO hunchback):
    broad sculpted shoulders seamlessly flowing into sturdy plush front legs,
    muscular curved hindquarters, sculpted 4-toed cat paws, and a lush fluffy tail
  - Live interactive mouse head-tracking: move your mouse anywhere in the window
    and the cat smoothly turns its head, neck, and ears to follow your cursor!
  - Dual-layer Matrix surface (~18,000 ultra-fine structured emerald bead-columns
    hugging a solid pitch-black 3D cat body + thousands of live cascading Matrix
    Katakana/binary glyphs flowing downward inside the cat's body!)
  - Deep velvet-black interior with razor-crisp Fresnel mint-emerald rim glow,
    recessed dark almond cat eyes, curved glowing whiskers & glossy Matrix floor

Controls:
  - Move Mouse      : Cat smoothly turns its head & neck to follow your cursor!
  - Drag Left Mouse : Orbit 3D camera around the walking cat (360 deg)
  - Mouse Wheel     : Zoom in / out
  - Space           : Pause / Resume walking
  - Up / Down       : Increase / Decrease walking speed
  - R               : Reset camera to iconic reference 3/4 prowling angle
  - Esc / Q         : Quit

Optional headless export:
  python matrix_cat.py --export-frame preview.png --phase 0.04
  python matrix_cat.py --export-gif matrix_cat_loop.gif --frames 40 --fps 22
"""

from __future__ import annotations

import argparse
import math
import os
import numpy as np


# ---------------------------------------------------------------------------
# Helpers: Vectorized Smooth Catmull-Rom Spline & Cross-Section Frames
# ---------------------------------------------------------------------------
def _eval_catmull_rom(ctrl: np.ndarray, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = len(ctrl)
    p_start = 2.0 * ctrl[0] - ctrl[1]
    p_end = 2.0 * ctrl[-1] - ctrl[-2]
    ext = np.vstack([p_start[None, :], ctrl, p_end[None, :]])

    u = np.clip(ts, 0.0, 0.999999) * (m - 1)
    seg = np.floor(u).astype(np.int32)
    f = (u - seg)[:, None]
    f2 = f * f
    f3 = f2 * f

    p0 = ext[seg]
    p1 = ext[seg + 1]
    p2 = ext[seg + 2]
    p3 = ext[seg + 3]

    pos = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * f
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f3
    )
    tan = 0.5 * (
        (-p0 + p2)
        + 2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f
        + 3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f2
    )
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-8
    return pos.astype(np.float32), tan.astype(np.float32)


def _frames_along_curve(tangents: np.ndarray, up_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uh = np.broadcast_to(up_hint[None, :], tangents.shape) if up_hint.ndim == 1 else up_hint
    right = np.cross(tangents, uh)
    rlen = np.linalg.norm(right, axis=1, keepdims=True)
    bad = rlen[:, 0] < 1e-4
    if np.any(bad):
        alt = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right[bad] = np.cross(tangents[bad], alt)
        rlen = np.linalg.norm(right, axis=1, keepdims=True)
    right = right / (rlen + 1e-8)
    up = np.cross(right, tangents)
    up = up / (np.linalg.norm(up, axis=1, keepdims=True) + 1e-8)
    return right.astype(np.float32), up.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Photo-Faithful Sculpted 3D Matrix Cat Model (~18,500 Structured Nodes!)
# ---------------------------------------------------------------------------
class MatrixCatModel:
    """
    High-density structured 3D feline surface arranged in razor-clean vertical
    Matrix bead-and-glyph streams matching the reference photo's exact aesthetic:
      - Compact, sculpted feline torso (NO horizontal sausage tube!)
      - Plush muscular shoulders blending smoothly into sturdy front legs
      - Sculpted 4-toed feline paws resting solidly on the reflective Matrix floor
      - Dense sculpted cat skull with recessed dark almond eyes & crisp ears
      - Lush, cohesive fluffy DLH cat tail swaying naturally behind the haunches
      - Full neck + head + ear mouse-tracking articulation!
    """

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

        self._build_torso_neck_topology()
        self._build_head_and_ears_topology()
        self._build_limbs_topology()
        self._build_fluffy_tail_topology()
        self._init_matrix_streams()

    # ----- Compact, Sculpted, Athletic-Plump Feline Torso + Muscular Neck -----
    def _build_torso_neck_topology(self):
        # High-resolution structured vertical bead-stream rings (76 rings x 76 perimeter columns!)
        self.n_body_s = 76
        self.n_body_th = 76
        s = np.linspace(0.015, 0.988, self.n_body_s, dtype=np.float32)
        th = np.linspace(0.0, 2.0 * np.pi, self.n_body_th, endpoint=False, dtype=np.float32)

        # Compact, sculptural feline profile (NO sausage! Strong curved haunches,
        # sleek athletic flank, deep sculpted chest & broad muscular shoulders):
        # s=0.00 rump | 0.18 hips | 0.40 flank | 0.62 ribcage | 0.76 shoulders/chest | 0.90 neck | 1.00 skull base
        s_k   = np.array([0.00, 0.07, 0.18, 0.34, 0.50, 0.66, 0.78, 0.88, 0.96, 1.00], dtype=np.float32)
        r_top = np.array([0.07, 0.16, 0.195, 0.185, 0.190, 0.205, 0.185, 0.135, 0.112, 0.098], dtype=np.float32)
        r_bot = np.array([0.07, 0.16, 0.210, 0.195, 0.225, 0.258, 0.242, 0.168, 0.125, 0.105], dtype=np.float32)
        r_lat = np.array([0.07, 0.165, 0.215, 0.198, 0.212, 0.232, 0.215, 0.158, 0.126, 0.108], dtype=np.float32)

        self.body_s = s
        self.body_r_top = np.interp(s, s_k, r_top).astype(np.float32)
        self.body_r_bot = np.interp(s, s_k, r_bot).astype(np.float32)
        self.body_r_lat = np.interp(s, s_k, r_lat).astype(np.float32)

        S, TH = np.meshgrid(s, th, indexing="ij")
        self.body_S = S
        self.body_TH = TH
        self.body_sin = np.sin(TH).astype(np.float32)
        self.body_cos = np.cos(TH).astype(np.float32)

        # Subtle organic plush-coat sculpting (soft chest ruff & rounded haunches, clean silhouette!)
        mane = np.exp(-((S - 0.80) / 0.10) ** 2) * np.maximum(0.0, -self.body_sin) ** 1.3
        self.body_plush = (0.018 * mane + 0.005 * np.sin(TH * 10.0 + S * 22.0)).astype(np.float32)

        # Clean vertical Matrix streams flowing downward from back ridge to belly
        self.body_rain_v = (0.5 - 0.5 * self.body_sin).ravel()
        self.body_col_id = (np.broadcast_to(np.arange(self.n_body_s)[:, None], S.shape) * 100 + np.arange(self.n_body_th)[None, :] // 2).ravel()
        self.body_rim_boost = (np.maximum(0.0, self.body_sin) ** 3.4 * 0.16).ravel().astype(np.float32)
        # Mark ~1 in 4.5 points as crisp readable Matrix character slots (rest are ultra-fine glowing Matrix beads!)
        self.body_is_char = (((np.arange(self.n_body_s)[:, None] % 2 == 0) & (np.arange(self.n_body_th)[None, :] % 3 == 0))).ravel()

    # ----- Ultra-Detailed Sculpted Cat Head, Dark Almond Eyes & Pointed Ears -----
    def _build_head_and_ears_topology(self):
        # Ultra-fine vertical meridian bead-lines flowing smoothly down forehead, nose bridge & plump cheeks!
        n_lat, n_lon = 50, 74
        lat = np.linspace(-0.46 * np.pi, 0.48 * np.pi, n_lat, dtype=np.float32)
        lon = np.linspace(-np.pi, np.pi, n_lon, endpoint=False, dtype=np.float32)
        LAT, LON = np.meshgrid(lat, lon, indexing="ij")

        ux = np.cos(LAT) * np.cos(LON)
        uy = np.sin(LAT)
        uz = np.cos(LAT) * np.sin(LON)

        # Sculpted realistic domestic cat cranium (matches reference photo's exact lovable feline face!)
        hx = ux * 0.172
        hy = uy * 0.148
        hz = uz * 0.168

        # Gentle flat brow top between ears
        crown_flat = np.maximum(0.0, uy - 0.48) ** 1.5
        hy = hy - 0.018 * crown_flat

        # Plush rounded feline cheeks tapering smoothly into delicate feline chin (soft round curve from every angle!)
        cheek = np.exp(-((ux - 0.08) / 0.56) ** 2 - ((uy + 0.14) / 0.44) ** 2) * (np.abs(uz) ** 1.05)
        jaw_taper = (np.maximum(0.0, -uy - 0.18) ** 1.45) * (0.20 + 0.18 * np.maximum(0.0, ux))
        hz = hz * (1.0 + 0.18 * cheek - jaw_taper)

        # Sculpted feline muzzle & nose bridge extending smoothly forward
        muzzle = np.exp(-((uy + 0.24) / 0.33) ** 2 - (uz / 0.38) ** 2) * (np.maximum(0.0, ux) ** 1.6)
        hx = hx + 0.082 * muzzle
        hy = hy - 0.020 * muzzle

        # Rounded whisker pads flanking the nose
        wpad = np.exp(-((ux - 0.85) / 0.28) ** 2 - ((uy + 0.31) / 0.21) ** 2 - ((np.abs(uz) - 0.21) / 0.17) ** 2)
        hz = hz + np.sign(uz) * 0.020 * wpad
        hx = hx + 0.015 * wpad

        # Cute triangular cat nose tip
        nose_tip = np.exp(-((ux - 0.96) / 0.15) ** 2 - ((uy + 0.22) / 0.14) ** 2 - (uz / 0.14) ** 2)
        hx = hx + 0.011 * nose_tip

        # Gentle bridge stop right between eyes
        stop = np.exp(-((ux - 0.86) / 0.22) ** 2 - ((uy - 0.13) / 0.16) ** 2 - (uz / 0.20) ** 2)
        hx = hx - 0.015 * stop

        # Sculpted Deep Velvet-Black Almond Cat Eyes (Left & Right, just like reference photo!)
        eye_mask = np.zeros_like(ux, dtype=np.float32)
        eye_rim = np.zeros_like(ux, dtype=np.float32)
        for side in (-1.0, 1.0):
            ex, ey, ez = 0.81, 0.05, side * 0.44
            elen = math.sqrt(ex * ex + ey * ey + ez * ez)
            ex, ey, ez = ex / elen, ey / elen, ez / elen

            dot = ux * ex + uy * ey + uz * ez
            eu = (uz * ex - ux * ez) * side
            ev = uy - dot * ey
            ang = 0.34
            su = eu * math.cos(ang) + ev * math.sin(ang)
            sv = -eu * math.sin(ang) + ev * math.cos(ang)

            almond = (su / 0.220) ** 2 + (sv / (0.118 * np.maximum(0.20, 1.0 - 0.44 * np.abs(su / 0.220)))) ** 2
            front_ok = dot > 0.62
            in_eye = front_ok & (almond < 1.0)
            on_rim = front_ok & (almond >= 0.95) & (almond < 1.38)
            eye_mask = np.where(in_eye, 1.0, eye_mask)
            eye_rim = np.where(on_rim, 1.0, eye_rim)

        # Recess eye sockets cleanly into skull
        hx = hx - 0.015 * eye_mask * ux
        hy = hy - 0.015 * eye_mask * uy
        hz = hz - 0.015 * eye_mask * uz

        nx = ux / 0.172
        ny = uy / 0.148
        nz = uz / 0.168
        nlen = np.sqrt(nx ** 2 + ny ** 2 + nz ** 2) + 1e-6

        head_pts = np.stack([hx, hy, hz], axis=-1).reshape(-1, 3)
        head_nrm = np.stack([nx / nlen, ny / nlen, nz / nlen], axis=-1).reshape(-1, 3)
        head_rain = (0.5 - 0.5 * uy).ravel()
        head_col = (20000 + np.broadcast_to(np.arange(n_lon)[None, :], LAT.shape)).ravel()
        head_eye_dark = eye_mask.ravel()
        # Subtle chin/muzzle & orbital rim clarity (matching the photo's gorgeous dark-forehead + bright-chin lighting!)
        chin_glow = (np.maximum(0.0, -uy - 0.25) * np.maximum(0.0, ux) * 0.24).ravel().astype(np.float32)
        face_clarity = (np.maximum(0.0, ux) ** 1.6 * (1.0 - eye_mask) * 0.12).ravel().astype(np.float32)
        head_boost = (eye_rim.ravel() * 0.40 + chin_glow + face_clarity).astype(np.float32)
        head_is_char = ((np.arange(n_lat)[:, None] % 3 == 0) & (np.arange(n_lon)[None, :] % 4 == 0)).ravel()

        # Subtle almond eye socket mask polygons (for solid velvety dark cat eyes!)
        self.eye_rims_local = []
        for side in (-1.0, 1.0):
            ex, ey, ez = 0.81, 0.05, side * 0.44
            elen = math.sqrt(ex * ex + ey * ey + ez * ez)
            e_dir = np.array([ex / elen, ey / elen, ez / elen], dtype=np.float32)
            t_u = np.array([-e_dir[2] * side, 0.0, e_dir[0] * side], dtype=np.float32)
            t_u /= np.linalg.norm(t_u) + 1e-8
            t_v = np.cross(e_dir, t_u) * side
            t_v /= np.linalg.norm(t_v) + 1e-8
            if t_v[1] < 0:
                t_v = -t_v

            ang = 0.34
            su_ax = t_u * math.cos(ang) + t_v * math.sin(ang)
            sv_ax = -t_u * math.sin(ang) + t_v * math.cos(ang)

            ths = np.linspace(0.0, 2.0 * np.pi, 26, dtype=np.float32)
            cu = np.cos(ths) * 0.215
            cv = np.sin(ths) * 0.114 * np.maximum(0.20, 1.0 - 0.44 * np.abs(np.cos(ths)))
            dirs = e_dir[None, :] + su_ax[None, :] * cu[:, None] + sv_ax[None, :] * cv[:, None]
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8
            rim_pts = np.stack([dirs[:, 0] * 0.174, dirs[:, 1] * 0.149, dirs[:, 2] * 0.169], axis=1)
            self.eye_rims_local.append(rim_pts.astype(np.float32))

        # ---- High-Density Sculpted Triangular Cat Ears (Per-Ear Subtle Tracking Ready!) ----
        ear_pts_list, ear_nrm_list, ear_rain_list, ear_col_list, ear_boost_list, ear_char_list = [], [], [], [], [], []
        n_h, n_w = 22, 32
        u_h = np.linspace(0.0, 1.0, n_h, dtype=np.float32)
        u_w = np.linspace(-1.0, 1.0, n_w, dtype=np.float32)
        UH, UW = np.meshgrid(u_h, u_w, indexing="ij")

        for idx_s, side in enumerate((-1.0, 1.0)):
            width_prof = ((1.0 - UH) ** 0.86) * 0.092 + 0.008 * (1.0 - UH)
            arc_ang = UW * 2.18
            local_fwd = -np.cos(arc_ang) * width_prof * 0.72 + 0.014 * (1.0 - UH)
            local_lat = np.sin(arc_ang) * width_prof * 0.96
            local_up = UH * 0.148

            yaw_e = side * 0.46
            cye, sye = math.cos(yaw_e), math.sin(yaw_e)
            ex_0 = local_fwd * cye + local_lat * sye
            ez_0 = -local_fwd * sye + local_lat * cye
            ey_0 = local_up

            tilt_out = side * 0.28
            tilt_fwd = -0.18
            ct, st = math.cos(tilt_out), math.sin(tilt_out)
            cf, sf = math.cos(tilt_fwd), math.sin(tilt_fwd)

            ey_1 = ey_0 * ct - ez_0 * st
            ez_1 = ey_0 * st + ez_0 * ct
            ex_2 = ex_0 * cf - ey_1 * sf
            ey_2 = ex_0 * sf + ey_1 * cf
            ez_2 = ez_1

            ex = -0.006 + ex_2
            ey = 0.088 + ey_2
            ez = side * 0.092 + ez_2

            enx = -np.cos(arc_ang) * 0.55 + 0.25
            eny = np.full_like(enx, 0.30)
            enz = np.sin(arc_ang) * 0.85 + side * 0.20
            elen = np.sqrt(enx ** 2 + eny ** 2 + enz ** 2) + 1e-6

            ear_pts_list.append(np.stack([ex, ey, ez], axis=-1).reshape(-1, 3))
            ear_nrm_list.append(np.stack([enx / elen, eny / elen, enz / elen], axis=-1).reshape(-1, 3))
            ear_rain_list.append((1.0 - UH).ravel())
            ear_col_list.append((25000 + idx_s * 500 + np.broadcast_to(np.arange(n_w)[None, :], UH.shape)).ravel())
            rim_edge = ((np.abs(UW) > 0.76) | (UH > 0.82)).astype(np.float32) * 0.32
            ear_boost_list.append(rim_edge.ravel())
            ear_char_list.append(((np.arange(n_h)[:, None] % 3 == 0) & (np.arange(n_w)[None, :] % 4 == 0)).ravel())

        self.head_local = np.concatenate([head_pts] + ear_pts_list, axis=0).astype(np.float32)
        self.head_nrm_local = np.concatenate([head_nrm] + ear_nrm_list, axis=0).astype(np.float32)
        self.head_rain_v = np.concatenate([head_rain] + ear_rain_list, axis=0).astype(np.float32)
        self.head_col_id = np.concatenate([head_col] + ear_col_list, axis=0)
        self.head_eye_dark = np.concatenate(
            [head_eye_dark, np.zeros(sum(len(x) for x in ear_rain_list), dtype=np.float32)], axis=0
        )
        self.head_boost = np.concatenate([head_boost] + ear_boost_list, axis=0).astype(np.float32)
        self.head_is_char = np.concatenate([head_is_char] + ear_char_list, axis=0)

        # ---- Iconic Fan of Glowing Curved Feline Whiskers (Matches Reference Photo!) ----
        self.whiskers_local = []
        for side in (-1.0, 1.0):
            specs = [
                (0.014, 0.24,  0.07, -0.05),
                (0.006, 0.28,  0.06, -0.10),
                (-0.002, 0.29, 0.04, -0.15),
                (-0.010, 0.28, 0.02, -0.20),
                (-0.018, 0.25, 0.00, -0.24),
                (-0.025, 0.20, -0.02, -0.26),
                (-0.030, 0.15, -0.03, -0.27),
                (0.012, 0.19,  0.09, -0.03),
            ]
            for dy0, reach_z, reach_x, droop_y in specs:
                ts = np.linspace(0.0, 1.0, 11, dtype=np.float32)
                wx = 0.192 + reach_x * ts - 0.028 * (ts ** 2)
                wy = -0.052 + dy0 + droop_y * (ts ** 1.55)
                wz = side * (0.052 + reach_z * ts)
                self.whiskers_local.append(np.stack([wx, wy, wz], axis=1))

    # ----- Bold Plush Muscular Legs & Sculpted 4-Toed Cat Paws -----
    def _build_limbs_topology(self):
        # High-density vertical Matrix bead-columns running continuously straight down each sturdy leg!
        self.n_fl_s, self.n_fl_c = 68, 30
        fl_t = np.linspace(0.02, 0.99, self.n_fl_s, dtype=np.float32)
        fl_th = np.linspace(0.0, 2.0 * np.pi, self.n_fl_c, endpoint=False, dtype=np.float32)
        # Bold plush muscular front leg like the hero foreground leg in the reference image!
        fl_k  = np.array([0.00, 0.14, 0.34, 0.56, 0.78, 0.92, 1.00], dtype=np.float32)
        fl_rx = np.array([0.095, 0.122, 0.098, 0.082, 0.066, 0.055, 0.052], dtype=np.float32)
        fl_rz = np.array([0.068, 0.096, 0.084, 0.072, 0.060, 0.052, 0.049], dtype=np.float32)
        self.fl_t = fl_t
        self.fl_rx = np.interp(fl_t, fl_k, fl_rx).astype(np.float32)
        self.fl_rz = np.interp(fl_t, fl_k, fl_rz).astype(np.float32)
        self.fl_cos = np.cos(fl_th).astype(np.float32)
        self.fl_sin = np.sin(fl_th).astype(np.float32)
        self.fl_col = np.broadcast_to(np.arange(self.n_fl_c)[None, :], (self.n_fl_s, self.n_fl_c)).ravel()
        self.fl_rain = np.broadcast_to(fl_t[:, None], (self.n_fl_s, self.n_fl_c)).ravel() * 0.90
        self.fl_is_char = ((np.arange(self.n_fl_s)[:, None] % 3 == 0) & (np.arange(self.n_fl_c)[None, :] % 3 == 0)).ravel()

        # Muscular feline hindlimb (broad plush haunch/thigh -> crisp hock -> sturdy ankle!)
        self.n_hl_s, self.n_hl_c = 68, 30
        hl_t = np.linspace(0.02, 0.99, self.n_hl_s, dtype=np.float32)
        hl_th = np.linspace(0.0, 2.0 * np.pi, self.n_hl_c, endpoint=False, dtype=np.float32)
        hl_k  = np.array([0.00, 0.16, 0.36, 0.56, 0.72, 0.86, 1.00], dtype=np.float32)
        hl_rx = np.array([0.120, 0.152, 0.118, 0.086, 0.064, 0.054, 0.050], dtype=np.float32)
        hl_rz = np.array([0.082, 0.102, 0.086, 0.070, 0.056, 0.050, 0.046], dtype=np.float32)
        self.hl_t = hl_t
        self.hl_rx = np.interp(hl_t, hl_k, hl_rx).astype(np.float32)
        self.hl_rz = np.interp(hl_t, hl_k, hl_rz).astype(np.float32)
        self.hl_cos = np.cos(hl_th).astype(np.float32)
        self.hl_sin = np.sin(hl_th).astype(np.float32)
        self.hl_col = np.broadcast_to(np.arange(self.n_hl_c)[None, :], (self.n_hl_s, self.n_hl_c)).ravel()
        self.hl_rain = np.broadcast_to(hl_t[:, None], (self.n_hl_s, self.n_hl_c)).ravel() * 0.90
        self.hl_is_char = ((np.arange(self.n_hl_s)[:, None] % 3 == 0) & (np.arange(self.n_hl_c)[None, :] % 3 == 0)).ravel()

        # Sculpted Plump 4-Toed Cat Paw (Matches the iconic front paw in reference photo!)
        n_lat, n_lon = 16, 36
        lat = np.linspace(-0.20 * np.pi, 0.46 * np.pi, n_lat, dtype=np.float32)
        lon = np.linspace(-np.pi, np.pi, n_lon, endpoint=False, dtype=np.float32)
        LAT, LON = np.meshgrid(lat, lon, indexing="ij")
        ux = np.cos(LAT) * np.cos(LON)
        uy = np.sin(LAT)
        uz = np.cos(LAT) * np.sin(LON)
        # 4 distinct plump front feline toe cushions with realistic vertical knuckle grooves!
        front_arc = np.maximum(0.0, ux) ** 1.15
        toe_scallop = 1.0 + 0.125 * front_arc * np.cos(LON * 7.5)
        toe_groove = np.maximum(0.0, -np.cos(LON * 7.5)) * front_arc
        px = (0.032 + ux * 0.084) * toe_scallop
        py = np.maximum(-0.042, uy * 0.046 * (1.0 - 0.14 * toe_groove))
        pz = uz * 0.068 * toe_scallop
        nlen = np.sqrt(ux ** 2 + uy ** 2 + uz ** 2) + 1e-6
        self.paw_pts = np.stack([px, py, pz], axis=-1).reshape(-1, 3).astype(np.float32)
        self.paw_nrm = np.stack([ux / nlen, uy / nlen, uz / nlen], axis=-1).reshape(-1, 3).astype(np.float32)
        self.paw_rain = (0.5 - 0.5 * uy).ravel()
        self.paw_col = np.broadcast_to(np.arange(n_lon)[None, :], LAT.shape).ravel()
        # Subtle bright contour around toe knuckles + glowing floor contact rim
        self.paw_sole_rim = ((uy < -0.10).astype(np.float32) * 0.24 + (1.0 - toe_groove) * front_arc * 0.12).ravel().astype(np.float32)
        self.paw_is_char = ((np.arange(n_lat)[:, None] % 3 == 0) & (np.arange(n_lon)[None, :] % 4 == 0)).ravel()

    # ----- Lush Fluffy Plush DLH Cat Tail (Clean Cohesive Fur Silhouette, NO Rat Tail!) -----
    def _build_fluffy_tail_topology(self):
        self.n_tail_s, self.n_tail_c = 44, 26
        ts = np.linspace(0.02, 0.99, self.n_tail_s, dtype=np.float32)
        th = np.linspace(0.0, 2.0 * np.pi, self.n_tail_c, endpoint=False, dtype=np.float32)
        T, TH = np.meshgrid(ts, th, indexing="ij")

        # Thick lush DLH plume tail: full & plush all the way to a soft rounded brush tip!
        t_k = np.array([0.00, 0.10, 0.30, 0.62, 0.86, 0.95, 1.00], dtype=np.float32)
        t_r = np.array([0.064, 0.086, 0.100, 0.102, 0.092, 0.068, 0.028], dtype=np.float32)
        base_rad = np.interp(ts, t_k, t_r).astype(np.float32)

        fur_wave = 1.0 + 0.13 * np.sin(TH * 6.0 + T * 22.0) + 0.08 * self.rng.uniform(-1.0, 1.0, size=T.shape)
        self.tail_s = ts
        self.tail_rad_grid = (base_rad[:, None] * fur_wave).astype(np.float32)
        self.tail_cos = np.cos(th).astype(np.float32)
        self.tail_sin = np.sin(th).astype(np.float32)
        self.tail_rain_core = T.ravel()
        self.tail_col_core = (80000 + np.broadcast_to(np.arange(self.n_tail_c)[None, :], T.shape)).ravel()
        self.tail_core_char = ((np.arange(self.n_tail_s)[:, None] % 2 == 0) & (np.arange(self.n_tail_c)[None, :] % 3 == 0)).ravel()

        # Soft silky DLH tail fringe wisps (cohesive, feathery, draping softly downward!)
        self.n_fur_wisps = 620
        self.wisp_t = self.rng.uniform(0.05, 0.99, size=self.n_fur_wisps).astype(np.float32)
        self.wisp_th = self.rng.uniform(0.0, 2.0 * np.pi, size=self.n_fur_wisps).astype(np.float32)
        wisp_base_r = np.interp(self.wisp_t, t_k, t_r).astype(np.float32)
        self.wisp_rad = (wisp_base_r * self.rng.uniform(1.06, 1.38, size=self.n_fur_wisps)).astype(np.float32)
        self.wisp_sweep = self.rng.uniform(0.012, 0.045, size=self.n_fur_wisps).astype(np.float32)
        lower_f = np.clip(0.35 - 0.65 * np.sin(self.wisp_th), 0.0, 1.0)
        self.wisp_droop = (lower_f * self.rng.uniform(0.018, 0.062, size=self.n_fur_wisps) * np.sin(self.wisp_t * np.pi)).astype(np.float32)
        self.wisp_col = (85000 + (self.wisp_th * 6.0).astype(np.int32))
        self.wisp_rain = self.wisp_t
        self.wisp_char = (np.arange(self.n_fur_wisps) % 5 == 0)

    # ----- Matrix Code Stream Initialization -----
    def _init_matrix_streams(self):
        n_fl = self.n_fl_s * self.n_fl_c + len(self.paw_pts)
        n_hl = self.n_hl_s * self.n_hl_c + len(self.paw_pts)
        n_tail = self.n_tail_s * self.n_tail_c + self.n_fur_wisps
        self.total_pts = (self.n_body_s * self.n_body_th) + len(self.head_local) + 2 * n_fl + 2 * n_hl + n_tail

        col_parts = [self.body_col_id, self.head_col_id]
        char_parts = [self.body_is_char, self.head_is_char]
        base_id = 30000
        for leg_i in range(4):
            c_leg = self.fl_col if leg_i < 2 else self.hl_col
            ch_leg = self.fl_is_char if leg_i < 2 else self.hl_is_char
            col_parts.append(base_id + leg_i * 5000 + c_leg)
            col_parts.append(base_id + leg_i * 5000 + 3500 + self.paw_col)
            char_parts.append(ch_leg)
            char_parts.append(self.paw_is_char)
        col_parts.append(self.tail_col_core)
        col_parts.append(self.wisp_col)
        char_parts.append(self.tail_core_char)
        char_parts.append(self.wisp_char)

        all_cols = np.concatenate(col_parts)
        self.pt_is_char = np.concatenate(char_parts)

        uniq, inv = np.unique(all_cols, return_inverse=True)
        n_u = len(uniq)
        col_speed = self.rng.uniform(0.65, 1.45, size=n_u).astype(np.float32)
        col_phase1 = self.rng.uniform(0.0, 1.0, size=n_u).astype(np.float32)
        col_phase2 = self.rng.uniform(0.0, 1.0, size=n_u).astype(np.float32)
        col_bright = self.rng.uniform(0.75, 1.15, size=n_u).astype(np.float32)

        self.pt_speed = col_speed[inv]
        self.pt_phase1 = col_phase1[inv]
        self.pt_phase2 = col_phase2[inv]
        self.pt_col_bright = col_bright[inv]
        self.pt_char_seed = self.rng.integers(0, 10000, size=self.total_pts, dtype=np.int32)
        self.pt_char_rate = self.rng.uniform(4.5, 14.5, size=self.total_pts).astype(np.float32)

    @staticmethod
    def _solve_2bone_ik(root: np.ndarray, target: np.ndarray, l1: float, l2: float, bend_dir: np.ndarray) -> np.ndarray:
        diff = target - root
        dist = float(np.linalg.norm(diff))
        dist = max(0.08, min(l1 + l2 - 0.012, dist))
        u = diff / (np.linalg.norm(diff) + 1e-8)

        cos_a = (l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist)
        cos_a = max(-1.0, min(1.0, cos_a))
        sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))

        perp = bend_dir - np.dot(bend_dir, u) * u
        plen = float(np.linalg.norm(perp))
        perp = np.array([1.0, 0.0, 0.0], dtype=np.float32) if plen < 1e-6 else (perp / plen)
        return root + u * (l1 * cos_a) + perp * (l1 * sin_a)

    @staticmethod
    def _skin_limb_spline(
        ctrl_joints: np.ndarray,
        ts: np.ndarray,
        rx: np.ndarray,
        rz: np.ndarray,
        cos_th: np.ndarray,
        sin_th: np.ndarray,
    ):
        pos, tan = _eval_catmull_rom(ctrl_joints, ts)
        lat_hint = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        fore_ax = np.cross(lat_hint[None, :], tan)
        fore_ax /= np.linalg.norm(fore_ax, axis=1, keepdims=True) + 1e-8
        lat_ax = np.cross(tan, fore_ax)
        lat_ax /= np.linalg.norm(lat_ax, axis=1, keepdims=True) + 1e-8

        c_g = cos_th[None, :]
        s_g = sin_th[None, :]
        rx_g = rx[:, None]
        rz_g = rz[:, None]

        off = lat_ax[:, None, :] * (c_g * rz_g)[:, :, None] + fore_ax[:, None, :] * (s_g * rx_g)[:, :, None]
        pts = pos[:, None, :] + off
        nrm = (
            lat_ax[:, None, :] * (c_g / np.maximum(0.02, rz_g))[:, :, None]
            + fore_ax[:, None, :] * (s_g / np.maximum(0.02, rx_g))[:, :, None]
        )
        nrm /= np.linalg.norm(nrm, axis=2, keepdims=True) + 1e-8
        return pts.reshape(-1, 3).astype(np.float32), nrm.reshape(-1, 3).astype(np.float32)

    # ----- Evaluate Full Sculpted Walking Pose + Live Mouse Head/Neck Tracking! -----
    def evaluate(
        self,
        phase: float,
        time_s: float,
        head_yaw: float = 0.20,
        head_pitch: float = -0.18,
        head_roll: float = 0.0,
    ):
        w = 2.0 * math.pi * phase

        # Fluid feline spine motion
        hip_sway   = 0.044 * math.sin(w + 0.15)
        waist_sway = 0.030 * math.sin(w - 0.85)
        shld_sway  = -0.036 * math.sin(w + 0.15)

        hip_bob    = 0.025 * math.sin(2.0 * w - 0.35)
        waist_arch = 0.022 * math.sin(2.0 * w - 1.05)
        shld_bob   = 0.024 * math.sin(2.0 * w + 0.45)

        hip_roll   = 0.10 * math.sin(w)
        shld_roll  = -0.09 * math.sin(w + 0.45)

        fl_stance_wave = max(0.0, math.sin(2.0 * math.pi * ((phase + 0.25) % 1.0)))
        fr_stance_wave = max(0.0, math.sin(2.0 * math.pi * ((phase + 0.75) % 1.0)))
        bl_stance_wave = max(0.0, math.sin(2.0 * math.pi * ((phase + 0.00) % 1.0)))
        br_stance_wave = max(0.0, math.sin(2.0 * math.pi * ((phase + 0.50) % 1.0)))

        # Neck bends smoothly toward where the cat is looking (following the mouse cursor!)
        neck_lat = -math.sin(head_yaw) * 0.13
        neck_up  = math.sin(head_pitch) * 0.10

        # ---- 1. Compact, Sculpted 8-Joint Feline Spine (ZERO Sausage! Iconic Prowling Form!) ----
        spine_joints = np.array([
            [-0.50, 0.75 + hip_bob * 0.9,                      hip_sway * 1.15],           # J0 Sacrum / Tail root
            [-0.33, 0.79 + hip_bob,                            hip_sway],                  # J1 Pelvis / Haunch
            [-0.10, 0.81 + waist_arch * 0.6 + hip_bob * 0.5,   waist_sway],                # J2 Athletic Mid-Back
            [ 0.13, 0.79 + waist_arch * 0.4 + shld_bob * 0.5,  waist_sway * 0.25],         # J3 Deep Ribcage
            [ 0.31, 0.75 + shld_bob + 0.015 * (fl_stance_wave + fr_stance_wave), shld_sway],  # J4 Muscular Shoulders
            [ 0.42, 0.71 + shld_bob * 0.65 + neck_up * 0.25,   shld_sway * 0.55 + neck_lat * 0.28], # J5 Neck Base
            [ 0.51, 0.71 + shld_bob * 0.35 + neck_up * 0.65,   shld_sway * 0.25 + neck_lat * 0.68], # J6 Mid Neck
            [ 0.58, 0.72 + shld_bob * 0.18 + neck_up * 1.00,   shld_sway * 0.10 + neck_lat * 1.05], # J7 Skull Base
        ], dtype=np.float32)

        b_pos, b_tan = _eval_catmull_rom(spine_joints, self.body_s)
        roll_s = (
            hip_roll * np.exp(-((self.body_s - 0.18) / 0.24) ** 2)
            + shld_roll * np.exp(-((self.body_s - 0.72) / 0.24) ** 2)
        )
        up_hints = np.stack([np.zeros_like(roll_s), np.cos(roll_s), np.sin(roll_s)], axis=1).astype(np.float32)
        b_right, b_up = _frames_along_curve(b_tan, up_hints)

        S = self.body_S
        sin_t = self.body_sin
        cos_t = self.body_cos

        scap_s = np.exp(-((S - 0.72) / 0.10) ** 2)
        scap_up = np.maximum(0.0, sin_t - 0.22) ** 1.3
        scap_l = scap_s * scap_up * np.maximum(0.0, -cos_t) * (0.042 * fl_stance_wave + 0.012)
        scap_r = scap_s * scap_up * np.maximum(0.0,  cos_t) * (0.042 * fr_stance_wave + 0.012)

        haunch_s = np.exp(-((S - 0.18) / 0.12) ** 2)
        haunch_up = np.maximum(0.0, sin_t + 0.15)
        haunch_l = haunch_s * haunch_up * np.maximum(0.0, -cos_t) * (0.032 * bl_stance_wave + 0.012)
        haunch_r = haunch_s * haunch_up * np.maximum(0.0,  cos_t) * (0.032 * br_stance_wave + 0.012)

        ry = np.where(sin_t >= 0.0, self.body_r_top[:, None], self.body_r_bot[:, None])
        ry = ry + scap_l + scap_r + haunch_l + haunch_r + self.body_plush
        rz = self.body_r_lat[:, None] * (1.0 - 0.07 * np.maximum(0.0, sin_t) ** 2) + 0.45 * (haunch_l + haunch_r)

        body_pts = (
            b_pos[:, None, :]
            + b_up[:, None, :] * (sin_t * ry)[:, :, None]
            + b_right[:, None, :] * (cos_t * rz)[:, :, None]
        ).reshape(-1, 3).astype(np.float32)

        body_nrm = (
            b_up[:, None, :] * (sin_t / np.maximum(0.03, ry))[:, :, None]
            + b_right[:, None, :] * (cos_t / np.maximum(0.03, rz))[:, :, None]
        )
        body_nrm /= np.linalg.norm(body_nrm, axis=2, keepdims=True) + 1e-8
        body_nrm = body_nrm.reshape(-1, 3).astype(np.float32)

        # ---- 2. Live Mouse-Tracking Head, Ears & Whiskers ----
        head_center = spine_joints[7] + np.array([0.055, -0.005, 0.0], dtype=np.float32)
        pitch = head_pitch + 0.018 * math.sin(2.0 * w - 0.6)
        yaw   = head_yaw + 0.025 * math.sin(w - 0.4)
        roll  = head_roll + 0.018 * math.sin(w)

        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cr, sr = math.cos(roll), math.sin(roll)
        Rz = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float32)
        R_head = Ry @ Rz @ Rx

        head_pts = (self.head_local @ R_head.T) + head_center[None, :]
        head_nrm = self.head_nrm_local @ R_head.T

        whiskers = []
        w_flutter = 0.006 * math.sin(time_s * 4.2)
        for i, w_loc in enumerate(self.whiskers_local):
            w_anim = w_loc.copy()
            w_anim[:, 1] += w_flutter * np.linspace(0.0, 1.0, len(w_anim)) * (1.0 if i % 2 == 0 else -1.0)
            whiskers.append((w_anim @ R_head.T) + head_center[None, :])

        eye_rims = [(er @ R_head.T) + head_center[None, :] for er in self.eye_rims_local]

        # ---- 3. Four Bold Sculpted Legs & 4-Toed Paws (4-Beat Lateral Feline Gait!) ----
        stride_len = 0.44
        stance_frac = 0.64

        leg_configs = [
            (True,  -1.0, 0.25,  0.34, -0.155),  # Front-Left (hero foreground sturdy leg!)
            (True,  +1.0, 0.75,  0.34, +0.155),  # Front-Right
            (False, -1.0, 0.00, -0.34, -0.165),  # Back-Left
            (False, +1.0, 0.50, -0.34, +0.165),  # Back-Right
        ]

        leg_pts_all, leg_nrm_all, leg_rain_all, leg_boost_all = [], [], [], []
        paw_states = []

        for is_front, side_s, ph_off, neut_x, paw_z in leg_configs:
            lp = (phase + ph_off) % 1.0

            if lp < stance_frac:
                u = lp / stance_frac
                px = neut_x + stride_len * (0.5 - u)
                py = 0.042
                lift = 0.0
                stance_str = math.sin(u * math.pi) ** 0.42
                push_off = max(0.0, (u - 0.80) / 0.20)
                paw_pitch = -0.28 * push_off
                wrist_flex = 0.0
            else:
                u = (lp - stance_frac) / (1.0 - stance_frac)
                u_s = u * u * (3.0 - 2.0 * u)
                px = neut_x + stride_len * (-0.5 + u_s)
                lift = math.sin(u * math.pi) ** 1.15
                py = 0.042 + (0.132 if is_front else 0.120) * lift
                stance_str = 0.0
                wrist_flex = math.sin(u * math.pi) * (1.0 - 0.55 * u)
                paw_pitch = -0.52 * wrist_flex + 0.10 * max(0.0, u - 0.75)

            paw_pos = np.array([px, py, paw_z], dtype=np.float32)
            paw_states.append((paw_pos, stance_str))

            if is_front:
                scap_lift = 0.032 * (fl_stance_wave if side_s < 0 else fr_stance_wave)
                scap_top = spine_joints[4] + np.array([
                    -0.01 + 0.022 * math.cos(lp * 2.0 * math.pi),
                    0.02 + scap_lift,
                    side_s * 0.125,
                ], dtype=np.float32)
                shoulder = spine_joints[4] + np.array([
                    0.08 + 0.026 * math.sin(lp * 2.0 * math.pi),
                    -0.115 + scap_lift * 0.5,
                    side_s * 0.155,
                ], dtype=np.float32)
                wrist = np.array([
                    px - 0.012 + 0.038 * wrist_flex,
                    py + 0.078 + 0.022 * wrist_flex,
                    paw_z,
                ], dtype=np.float32)
                elbow = self._solve_2bone_ik(
                    shoulder, wrist, 0.285, 0.335,
                    np.array([-1.0, 0.06, side_s * 0.10], dtype=np.float32)
                )
                pastern = np.array([px - 0.004, py + 0.026, paw_z], dtype=np.float32)

                fl_ctrl = np.stack([scap_top, shoulder, elbow, wrist, pastern], axis=0)
                p_leg, n_leg = self._skin_limb_spline(
                    fl_ctrl, self.fl_t, self.fl_rx, self.fl_rz, self.fl_cos, self.fl_sin
                )
                leg_pts_all.append(p_leg)
                leg_nrm_all.append(n_leg)
                leg_rain_all.append(self.fl_rain)
                leg_boost_all.append(np.zeros(len(p_leg), dtype=np.float32))
            else:
                pelvis_anchor = spine_joints[1] + np.array([
                    0.02,
                    0.01 + side_s * (-hip_roll * 0.15),
                    side_s * 0.130,
                ], dtype=np.float32)
                hip = spine_joints[1] + np.array([
                    -0.01 + 0.022 * math.sin(lp * 2.0 * math.pi),
                    -0.055 + side_s * (-hip_roll * 0.25),
                    side_s * 0.162,
                ], dtype=np.float32)
                hock = np.array([
                    px - 0.115 - 0.038 * lift,
                    py + 0.245 + 0.040 * lift,
                    paw_z + side_s * 0.010,
                ], dtype=np.float32)
                knee = self._solve_2bone_ik(
                    hip, hock, 0.315, 0.310,
                    np.array([1.0, 0.10, side_s * 0.10], dtype=np.float32)
                )
                ankle_low = np.array([px - 0.012, py + 0.028, paw_z], dtype=np.float32)

                hl_ctrl = np.stack([pelvis_anchor, hip, knee, hock, ankle_low], axis=0)
                p_leg, n_leg = self._skin_limb_spline(
                    hl_ctrl, self.hl_t, self.hl_rx, self.hl_rz, self.hl_cos, self.hl_sin
                )
                leg_pts_all.append(p_leg)
                leg_nrm_all.append(n_leg)
                leg_rain_all.append(self.hl_rain)
                leg_boost_all.append(np.zeros(len(p_leg), dtype=np.float32))

            cpw, spw = math.cos(paw_pitch), math.sin(paw_pitch)
            Rp = np.array([[cpw, -spw, 0.0], [spw, cpw, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            p_paw = (self.paw_pts @ Rp.T) + paw_pos[None, :]
            n_paw = self.paw_nrm @ Rp.T
            leg_pts_all.append(p_paw)
            leg_nrm_all.append(n_paw)
            leg_rain_all.append(0.88 + 0.12 * self.paw_rain)
            leg_boost_all.append(self.paw_sole_rim * (0.55 + 0.45 * stance_str))

        # ---- 4. Lush Fluffy DLH Cat Tail (Sweeping Gracefully Behind Haunches!) ----
        n_tj = 10
        tj_u = np.linspace(0.0, 1.0, n_tj, dtype=np.float32)
        root_t = spine_joints[0]
        tx = root_t[0] - 0.58 * tj_u - 0.10 * np.sin(tj_u * np.pi)
        ty = (
            root_t[1]
            + 0.08 * np.sin(tj_u * np.pi * 1.1)
            - 0.14 * np.sin(tj_u * np.pi * 0.78) ** 1.4
            + 0.30 * (tj_u ** 1.75)
            + 0.040 * np.sin(2.0 * w - tj_u * 3.0) * (tj_u ** 1.1)
        )
        tz = (
            root_t[2]
            + 0.14 * np.sin(w - tj_u * 2.65) * (tj_u ** 1.2)
            + 0.12 * np.sin(tj_u * np.pi * 0.85)
        )
        tail_ctrl = np.stack([tx, ty, tz], axis=1).astype(np.float32)

        t_pos, t_tan = _eval_catmull_rom(tail_ctrl, self.tail_s)
        t_right, t_up = _frames_along_curve(t_tan, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        c_g = self.tail_cos[None, :]
        s_g = self.tail_sin[None, :]
        rad_g = self.tail_rad_grid

        tail_core_nrm = t_right[:, None, :] * c_g[:, :, None] + t_up[:, None, :] * s_g[:, :, None]
        tail_core_pts = (t_pos[:, None, :] + tail_core_nrm * rad_g[:, :, None]).reshape(-1, 3).astype(np.float32)
        tail_core_nrm = tail_core_nrm.reshape(-1, 3).astype(np.float32)

        w_pos, w_tan = _eval_catmull_rom(tail_ctrl, self.wisp_t)
        w_right, w_up = _frames_along_curve(w_tan, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        wc = np.cos(self.wisp_th)[:, None]
        ws = np.sin(self.wisp_th)[:, None]
        w_rad_dir = w_right * wc + w_up * ws
        wisp_pts = (w_pos + w_rad_dir * self.wisp_rad[:, None] + w_tan * self.wisp_sweep[:, None]).astype(np.float32)
        wisp_pts[:, 1] -= self.wisp_droop
        wisp_nrm = w_rad_dir.astype(np.float32)

        tail_pts = np.concatenate([tail_core_pts, wisp_pts], axis=0)
        tail_nrm = np.concatenate([tail_core_nrm, wisp_nrm], axis=0)
        tail_rain = np.concatenate([self.tail_rain_core, self.wisp_rain], axis=0)
        tail_boost = np.concatenate([
            np.full(len(tail_core_pts), 0.08, dtype=np.float32),
            np.full(len(wisp_pts), 0.18, dtype=np.float32),
        ], axis=0)

        # ---- Assemble All Surface Arrays ----
        all_pts = np.concatenate([body_pts, head_pts] + leg_pts_all + [tail_pts], axis=0)
        all_nrm = np.concatenate([body_nrm, head_nrm] + leg_nrm_all + [tail_nrm], axis=0)
        all_rain = np.concatenate([self.body_rain_v, self.head_rain_v] + leg_rain_all + [tail_rain], axis=0)

        n_body = len(body_pts)
        n_legs_tail = len(all_pts) - n_body - len(self.head_local)
        eye_dark = np.concatenate([
            np.zeros(n_body, dtype=np.float32),
            self.head_eye_dark,
            np.zeros(n_legs_tail, dtype=np.float32),
        ], axis=0)
        rim_boost = np.concatenate([
            self.body_rim_boost,
            self.head_boost,
        ] + leg_boost_all + [tail_boost], axis=0)

        return all_pts, all_nrm, all_rain, eye_dark, rim_boost, whiskers, eye_rims, paw_states, head_center


# ---------------------------------------------------------------------------
# 2. Lush Glittering Reflective Matrix Floor (Dense Horizon + Big Foreground Bokeh!)
# ---------------------------------------------------------------------------
class MatrixFloor:
    """Scrolling reflective Matrix light floor matching the reference photo's rich bokeh!"""

    def __init__(self, count: int = 4400, seed: int = 77):
        rng = np.random.default_rng(seed)
        self.x_min, self.x_max = -3.8, 3.8
        self.z_min, self.z_max = -3.4, 3.4
        self.span_x = self.x_max - self.x_min

        self.x = rng.uniform(self.x_min, self.x_max, size=count).astype(np.float32)
        self.z = rng.uniform(self.z_min, self.z_max, size=count).astype(np.float32)

        # Crisp Matrix perspective data tracks along floor plane
        grid_mask = rng.random(count) < 0.72
        self.z[grid_mask] = np.round(self.z[grid_mask] * 8.0) / 8.0 + rng.uniform(-0.018, 0.018, size=grid_mask.sum())

        self.bright = rng.uniform(0.30, 1.0, size=count).astype(np.float32)
        self.size = rng.uniform(0.80, 2.6, size=count).astype(np.float32)
        self.twinkle_phase = rng.uniform(0.0, 2.0 * np.pi, size=count).astype(np.float32)
        self.twinkle_speed = rng.uniform(2.0, 6.5, size=count).astype(np.float32)

    def advance(self, dx: float):
        self.x = self.x_min + ((self.x - dx - self.x_min) % self.span_x)


# ---------------------------------------------------------------------------
# 3. Hybrid NumPy-Surfarray + Pygame Glyph Renderer (50-65 FPS, Ultra-Fine Look!)
# ---------------------------------------------------------------------------
class MatrixCatRenderer:
    def __init__(self, width: int = 960, height: int = 680, headless: bool = False):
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
            pygame.display.set_caption("Matrix Walking Cat — گربه ماتریکسی با دنبال کردن ماوس")
            self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)

        self._init_surfaces(width, height)
        self._build_glyph_atlas()

        self.cat = MatrixCatModel(seed=42)
        self.floor = MatrixFloor(count=5200, seed=77)

        # Iconic Front-3/4 prowling camera directly matching the reference photo!
        self.cam_yaw = -0.52      # dramatic 3/4 front-left angle (NO sausage!)
        self.cam_pitch = 0.04     # heroic low feline eye-to-floor perspective
        self.cam_dist = 2.18
        self.target = np.array([0.04, 0.48, 0.0], dtype=np.float32)

        # Live spring-damped head tracking state (follows mouse cursor smoothly!)
        self.head_yaw = 0.22
        self.head_pitch = -0.18
        self.head_roll = -0.02
        self.target_head_yaw = 0.22
        self.target_head_pitch = -0.18
        self.target_head_roll = -0.02
        self.mouse_active = False
        self.mouse_pos = (width * 0.35, height * 0.45)
        self.last_head_screen = (width * 0.35, height * 0.42)

        self.phase = 0.04
        self.walk_cps = 0.52
        self.time_s = 0.0
        self.paused = False
        self.ground_per_cycle = 0.44 / 0.64

        self.hud_font = self._pick_font(14)

    def _init_surfaces(self, width: int, height: int):
        pg = self.pg
        self.W = width
        self.H = height
        self.cat_layer = pg.Surface((width, height))
        self.floor_layer = pg.Surface((width, height))
        self.bloom_w1 = max(64, width // 4)
        self.bloom_h1 = max(48, height // 4)
        self.bloom_w2 = max(32, width // 8)
        self.bloom_h2 = max(24, height // 8)
        # Fine Z-buffer grid for razor-sharp 3D body silhouette occlusion
        self.zb_div = 2
        self.zb_w = width // self.zb_div + 2
        self.zb_h = height // self.zb_div + 2

    def _pick_font(self, size: int, prefer_katakana: bool = False):
        pg = self.pg
        avail = set(pg.font.get_fonts())
        candidates = (
            ["msgothic", "yugothic", "consolas", "lucidaconsole", "couriernew"]
            if prefer_katakana
            else ["consolas", "lucidaconsole", "couriernew", "msgothic"]
        )
        for name in candidates:
            if name in avail:
                return pg.font.SysFont(name, size, bold=True)
        return pg.font.SysFont(None, size, bold=True)

    def _build_glyph_atlas(self):
        pg = self.pg
        avail = set(pg.font.get_fonts())
        has_jp = ("msgothic" in avail) or ("yugothic" in avail)

        if has_jp:
            chars = list("0123456789ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜﾝ:=*+<>")
        else:
            chars = list("0123456789ABCDEF010101:=*+<>/\\|#$%")

        self.n_chars = len(chars)
        self.n_levels = 12
        # Authentic Matrix emerald palette: deep dark-jade interior -> neon emerald -> mint-white rim
        self.palette_arr = np.array([
            [1, 14, 6],
            [2, 32, 14],
            [4, 56, 25],
            [6, 86, 38],
            [10, 124, 56],
            [16, 166, 78],
            [26, 206, 102],
            [48, 238, 128],
            [88, 255, 162],
            [144, 255, 198],
            [202, 255, 226],
            [242, 255, 248],
        ], dtype=np.uint8)

        # Ultra-crisp fine Matrix character sizes
        self.sizes = [6, 7, 9]
        self.atlas = []
        self.atlas_half = []

        for sz in self.sizes:
            font = self._pick_font(sz, prefer_katakana=True)
            lvl_list = []
            for col in self.palette_arr:
                c_tup = (int(col[0]), int(col[1]), int(col[2]))
                ch_list = []
                for ch in chars:
                    surf = font.render(ch, True, c_tup)
                    if not self.headless:
                        surf = surf.convert_alpha()
                    ch_list.append(surf)
                lvl_list.append(ch_list)
            self.atlas.append(lvl_list)
            sample = lvl_list[0][0]
            self.atlas_half.append((sample.get_width() // 2, sample.get_height() // 2))

        # Lush soft bokeh orbs for reflective Matrix floor & bright rim glints
        self.dot_sprites = []
        for r in (2, 3, 5, 8, 13):
            d = r * 2 + 1
            s = pg.Surface((d, d), pg.SRCALPHA)
            for rad in range(r, 0, -1):
                frac = rad / r
                alpha = int(218 * ((1.0 - frac * 0.70) ** 2.1))
                g_val = min(255, int(190 + 65 * (1.0 - frac)))
                r_val = int(165 * (1.0 - frac) ** 2.0)
                b_val = int(135 * (1.0 - frac) ** 1.3 + 52)
                pg.draw.circle(s, (r_val, g_val, b_val, alpha), (r, r), rad)
            self.dot_sprites.append((s, r))

    def _camera_basis(self):
        cp = math.cos(self.cam_pitch)
        sp = math.sin(self.cam_pitch)
        cam_pos = self.target + np.array([
            self.cam_dist * cp * math.cos(self.cam_yaw),
            self.cam_dist * sp,
            self.cam_dist * cp * math.sin(self.cam_yaw),
        ], dtype=np.float32)

        fwd = self.target - cam_pos
        fwd /= np.linalg.norm(fwd) + 1e-8
        up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, up_world)
        right /= np.linalg.norm(right) + 1e-8
        up = np.cross(right, fwd)
        return cam_pos, right, up, fwd

    def _project(self, pts: np.ndarray, cam_pos, right, up, fwd):
        rel = pts - cam_pos[None, :]
        cx = rel @ right
        cy = rel @ up
        cz = rel @ fwd
        focal = min(self.W, self.H) * 1.44
        inv_z = focal / np.maximum(0.25, cz)
        sx = self.W * 0.50 + cx * inv_z
        sy = self.H * 0.50 - cy * inv_z
        return sx, sy, cz, inv_z

    def _update_mouse_head_target(self):
        """Convert live mouse cursor position into natural 3D cat head yaw, pitch & tilt!"""
        if not self.mouse_active:
            return
        mx, my = self.mouse_pos
        hsx, hsy = self.last_head_screen
        cam_pos, right, up, fwd = self._camera_basis()

        dx = max(-1.2, min(1.2, (mx - hsx) / max(120.0, self.W * 0.42)))
        dy = max(-1.1, min(1.1, (hsy - my) / max(120.0, self.H * 0.42)))

        # 3D direction from cat's head toward the cursor in camera-relative space!
        look_vec = (-fwd * 1.15) + (right * (dx * 1.45)) + (up * (dy * 1.20))
        look_vec /= np.linalg.norm(look_vec) + 1e-8

        # Convert world look direction -> cat head Euler angles (natural feline neck range)
        # Note: Ry(yaw) rotates +X toward -Z for positive yaw, so yaw = atan2(-z, x)
        raw_yaw = math.atan2(-float(look_vec[2]), max(0.28, float(look_vec[0])))
        raw_pitch = math.asin(max(-0.75, min(0.75, float(look_vec[1]))))

        self.target_head_yaw = max(-0.78, min(0.84, raw_yaw))
        self.target_head_pitch = max(-0.48, min(0.42, raw_pitch))
        # Cute subtle feline head tilt when looking strongly sideways
        self.target_head_roll = max(-0.16, min(0.16, -dx * 0.12))

    def step(self, dt: float):
        self.time_s += dt
        if not self.paused:
            dphase = dt * self.walk_cps
            self.phase = (self.phase + dphase) % 1.0
            self.floor.advance(dphase * self.ground_per_cycle)

        # Silky spring-damped head tracking toward mouse cursor
        self._update_mouse_head_target()
        smooth = 1.0 - math.exp(-9.5 * dt)
        self.head_yaw += (self.target_head_yaw - self.head_yaw) * smooth
        self.head_pitch += (self.target_head_pitch - self.head_pitch) * smooth
        self.head_roll += (self.target_head_roll - self.head_roll) * smooth

    def render_frame(self, draw_hud: bool = True):
        pg = self.pg
        W, H = self.W, self.H
        cam_pos, right, up, fwd = self._camera_basis()

        self.screen.fill((2, 5, 3))
        self.cat_layer.fill((0, 0, 0))
        self.floor_layer.fill((0, 0, 0))

        # Evaluate 3D sculpted cat with live head tracking!
        (
            pts, nrm, rain_v, eye_dark, rim_boost,
            whiskers, eye_rims, paw_states, head_center
        ) = self.cat.evaluate(
            self.phase, self.time_s,
            head_yaw=self.head_yaw,
            head_pitch=self.head_pitch,
            head_roll=self.head_roll,
        )

        # Save head screen position for responsive cursor tracking
        hsx_a, hsy_a, _, _ = self._project(head_center[None, :], cam_pos, right, up, fwd)
        self.last_head_screen = (float(hsx_a[0]), float(hsy_a[0]))

        # ---- A. Lush Glittering Reflective Matrix Floor (Dense Horizon + Big Foreground Bokeh!) ----
        floor_far = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
        _, fy_mid, _, _ = self._project(floor_far, cam_pos, right, up, fwd)
        horizon_y = int(np.clip(fy_mid[0] - H * 0.06, int(H * 0.54), H - 55))

        # Luminous emerald digital horizon carpet band (matches photo's glowing floor line!)
        for dy in range(-12, 50, 2):
            yy = horizon_y + dy
            if 0 <= yy < H:
                band = math.exp(-((dy - 8) / 18.0) ** 2)
                g_c = int(68 * band)
                pg.draw.line(self.floor_layer, (8, g_c, int(g_c * 0.62)), (0, yy), (W, yy), 2)

        f_pts = np.stack([self.floor.x, np.zeros_like(self.floor.x), self.floor.z], axis=1)
        fsx, fsy, fcz, finvz = self._project(f_pts, cam_pos, right, up, fwd)

        tw = 0.48 + 0.52 * np.sin(self.time_s * self.floor.twinkle_speed + self.floor.twinkle_phase)
        dist_fade = np.clip(1.20 - (fcz - 0.9) / 4.8, 0.16, 1.0)
        f_vis = (fcz > 0.30) & (fsx >= -24) & (fsx <= W + 24) & (fsy >= horizon_y - 10) & (fsy <= H + 24)

        floor_blits = []
        vis_idx = np.flatnonzero(f_vis)
        for i in vis_idx:
            intensity = float(self.floor.bright[i] * tw[i] * dist_fade[i])
            if intensity < 0.10:
                continue
            sz_f = float(self.floor.size[i] * finvz[i] * 0.0040)
            if sz_f > 2.65:
                sp_idx = 4
            elif sz_f > 1.75:
                sp_idx = 3
            elif sz_f > 1.12:
                sp_idx = 2
            elif sz_f > 0.65:
                sp_idx = 1
            else:
                sp_idx = 0

            sp, rad = self.dot_sprites[sp_idx]
            ix, iy = int(fsx[i]), int(fsy[i])
            floor_blits.append((sp, (ix - rad, iy - rad)))

            # Glossy wet-mirror vertical reflection streaks on bright foreground floor orbs
            if fcz[i] < 2.60 and intensity > 0.38:
                streak_h = int(min(72, (2.60 - fcz[i]) * 30 * intensity))
                if streak_h > 6:
                    segs = 4
                    sh = streak_h / segs
                    lw = 1 if fcz[i] > 1.50 else 2
                    for s_i in range(segs):
                        f_seg = (1.0 - (s_i + 0.5) / segs) ** 1.4
                        g_v = int(min(255, (85 + 150 * intensity) * f_seg * 0.72))
                        if g_v > 6:
                            pg.draw.line(
                                self.floor_layer,
                                (int(g_v * 0.16), g_v, int(g_v * 0.56)),
                                (ix, iy + int(s_i * sh)),
                                (ix, iy + int((s_i + 1) * sh)),
                                lw,
                            )

        if floor_blits:
            self.floor_layer.blits(floor_blits)

        # Ultra-soft additive emerald contact glow under each planted paw
        for paw_pos, stance_str in paw_states:
            if stance_str > 0.08:
                p_floor = np.array([[paw_pos[0], 0.0, paw_pos[2]]], dtype=np.float32)
                psx, psy, pcz, pinv = self._project(p_floor, cam_pos, right, up, fwd)
                if pcz[0] > 0.35:
                    rx = max(18, int(0.165 * pinv[0] * (0.9 + 0.22 * stance_str)))
                    ry = max(6, int(rx * 0.26))
                    cx_p, cy_p = int(psx[0]), int(psy[0])
                    glow_s = pg.Surface((rx * 2 + 2, ry * 2 + 2))
                    glow_s.fill((0, 0, 0))
                    steps = 10
                    for k in range(steps, 0, -1):
                        frac = k / steps
                        rrx = max(2, int(rx * frac))
                        rry = max(1, int(ry * frac))
                        fall = ((1.0 - frac) ** 1.85) * stance_str
                        pg.draw.ellipse(
                            glow_s,
                            (int(44 * fall), int(162 * fall), int(98 * fall)),
                            (rx + 1 - rrx, ry + 1 - rry, rrx * 2, rry * 2),
                        )
                    self.floor_layer.blit(glow_s, (cx_p - rx - 1, cy_p - ry - 1), special_flags=pg.BLEND_RGB_ADD)

        # ---- B. Fine NumPy Z-Buffer + Solid Pitch-Black 3D Cat Body Occlusion ----
        sx, sy, cz, inv_z = self._project(pts, cam_pos, right, up, fwd)

        view_dir = cam_pos[None, :] - pts
        view_dir /= np.linalg.norm(view_dir, axis=1, keepdims=True) + 1e-8
        ndotv = np.sum(nrm * view_dir, axis=1)

        in_bounds = (cz > 0.32) & (sx >= 4) & (sx < W - 4) & (sy >= 4) & (sy < H - 4)
        front_mask = in_bounds & (ndotv > -0.22)

        zbuf = np.full((self.zb_h, self.zb_w), 1e9, dtype=np.float32)
        f_idx = np.flatnonzero(front_mask)
        gx = np.clip((sx[f_idx] / self.zb_div).astype(np.int32), 0, self.zb_w - 1)
        gy = np.clip((sy[f_idx] / self.zb_div).astype(np.int32), 0, self.zb_h - 1)
        np.minimum.at(zbuf, (gy, gx), cz[f_idx])

        # Dilate Z-buffer twice (5x5 watertight hull) so solid dark cat body cleanly blocks floor behind legs!
        z_pad = np.pad(zbuf, 1, mode="edge")
        z_d1 = np.minimum.reduce([
            z_pad[0:-2, 0:-2], z_pad[0:-2, 1:-1], z_pad[0:-2, 2:],
            z_pad[1:-1, 0:-2], z_pad[1:-1, 1:-1], z_pad[1:-1, 2:],
            z_pad[2:,   0:-2], z_pad[2:,   1:-1], z_pad[2:,   2:],
        ])
        z_pad2 = np.pad(z_d1, 1, mode="edge")
        z_dil = np.minimum.reduce([
            z_pad2[0:-2, 0:-2], z_pad2[0:-2, 1:-1], z_pad2[0:-2, 2:],
            z_pad2[1:-1, 0:-2], z_pad2[1:-1, 1:-1], z_pad2[1:-1, 2:],
            z_pad2[2:,   0:-2], z_pad2[2:,   1:-1], z_pad2[2:,   2:],
        ])

        # Punch crisp solid pitch-black 3D cat silhouette into floor_layer via fast NumPy surfarray!
        occ_mask_small = (z_d1[: H // self.zb_div, : W // self.zb_div] < 1e8)
        occ_full = np.repeat(np.repeat(occ_mask_small, self.zb_div, axis=0), self.zb_div, axis=1)
        oh, ow = occ_full.shape
        fl_arr = pg.surfarray.pixels3d(self.floor_layer)  # shape (W, H, 3)
        # Transpose mask to (ow, oh) matching Pygame's (x, y, rgb) memory layout
        fl_arr[:ow, :oh][occ_full.T] = (2, 5, 3)
        del fl_arr

        # Keep visible front-surface nodes (tight depth test for razor-clean 3D occlusion!)
        occ_depth = z_dil[gy, gx]
        not_occluded = cz[f_idx] <= occ_depth + 0.085
        vis_pts = f_idx[not_occluded]

        # ---- C. Lighting: Deep Velvet-Black Interior + Blazing Fresnel Mint Rim + Live Matrix Rain ----
        ndv_v = np.clip(ndotv[vis_pts], 0.0, 1.0)
        fresnel = (1.0 - ndv_v) ** 2.85

        rv = rain_v[vis_pts]
        spd = self.cat.pt_speed[vis_pts]
        d1 = (rv - (self.time_s * spd * 0.80 + self.cat.pt_phase1[vis_pts])) % 1.0
        d2 = (rv - (self.time_s * spd * 0.56 + self.cat.pt_phase2[vis_pts])) % 1.0
        trail1 = (np.maximum(0.0, d1 - 0.36) / 0.64) ** 2.7
        trail2 = (np.maximum(0.0, d2 - 0.48) / 0.52) ** 2.9
        head_flash = ((d1 > 0.942) | (d2 > 0.952)).astype(np.float32) * 0.55
        rain_glow = np.maximum(trail1, trail2 * 0.85) + head_flash

        # Authentic photo contrast: subtle dim emerald lines inside dark core, electric mint glow on rims!
        base_code = 0.075 + 0.42 * rain_glow
        intensity = (base_code + 0.86 * fresnel + rim_boost[vis_pts]) * self.cat.pt_col_bright[vis_pts]

        eye_d = eye_dark[vis_pts]
        intensity = np.where(eye_d > 0.5, 0.0, intensity)

        depth_fac = np.clip(1.18 - (cz[vis_pts] - 1.35) * 0.22, 0.36, 1.12)
        intensity = np.clip(intensity * depth_fac, 0.0, 1.0)

        # Sort back-to-front
        order = np.argsort(-cz[vis_pts])
        vis_sorted = vis_pts[order]
        int_sorted = intensity[order]
        sx_s = sx[vis_sorted].astype(np.int32)
        sy_s = sy[vis_sorted].astype(np.int32)
        cz_s = cz[vis_sorted]
        lvl_s = np.clip((int_sorted * (self.n_levels - 1)).astype(np.int32), 0, self.n_levels - 1)
        ed_s = eye_dark[vis_sorted]

        # 1) ULTRA-FAST Vectorized NumPy Micro-Bead Columns (10,000+ crisp glowing Matrix beads in <1ms!)
        # Creates that razor-sharp dotted 3D Matrix skin contour seen in the reference photo!
        bead_ok = (ed_s < 0.5) & (lvl_s > 0)
        bx = sx_s[bead_ok]
        by = sy_s[bead_ok]
        bcol = self.palette_arr[lvl_s[bead_ok]]
        b_bright = lvl_s[bead_ok] >= 6

        cat_arr = pg.surfarray.pixels3d(self.cat_layer)  # (W, H, 3)
        # 2x2 glowing micro-beads for every visible surface node
        cat_arr[bx, by] = np.maximum(cat_arr[bx, by], bcol)
        cat_arr[bx + 1, by] = np.maximum(cat_arr[bx + 1, by], bcol)
        cat_arr[bx, by + 1] = np.maximum(cat_arr[bx, by + 1], (bcol * 0.85).astype(np.uint8))
        cat_arr[bx + 1, by + 1] = np.maximum(cat_arr[bx + 1, by + 1], (bcol * 0.72).astype(np.uint8))

        # Brighter Fresnel/rain beads get a crisp 3x3 glow cross
        if np.any(b_bright):
            hx_b = bx[b_bright]
            hy_b = by[b_bright]
            hcol = (bcol[b_bright] * 0.65).astype(np.uint8)
            cat_arr[hx_b - 1, hy_b] = np.maximum(cat_arr[hx_b - 1, hy_b], hcol)
            cat_arr[hx_b + 2, hy_b] = np.maximum(cat_arr[hx_b + 2, hy_b], hcol)
            cat_arr[hx_b, hy_b - 1] = np.maximum(cat_arr[hx_b, hy_b - 1], hcol)
            cat_arr[hx_b, hy_b + 2] = np.maximum(cat_arr[hx_b, hy_b + 2], hcol)
        del cat_arr

        # 2) Live Flowing Matrix Code Characters riding right along the vertical streams!
        char_mask = self.cat.pt_is_char[vis_sorted] & (ed_s < 0.5) & (lvl_s >= 2)
        if np.any(char_mask):
            c_idx = np.flatnonzero(char_mask)
            csx = sx_s[c_idx].tolist()
            csy = sy_s[c_idx].tolist()
            clv = lvl_s[c_idx].tolist()
            ccz = cz_s[c_idx]
            cst = np.where(ccz < 1.80, 2, np.where(ccz < 2.35, 1, 0)).tolist()
            cch = (
                (
                    self.cat.pt_char_seed[vis_sorted[c_idx]]
                    + (self.time_s * self.cat.pt_char_rate[vis_sorted[c_idx]]).astype(np.int32)
                ) % self.n_chars
            ).tolist()

            atlas = self.atlas
            atlas_half = self.atlas_half
            cat_blits = []
            for x, y, st, lv, ch in zip(csx, csy, cst, clv, cch):
                hx, hy = atlas_half[st]
                cat_blits.append((atlas[st][lv][ch], (x - hx, y - hy)))
            if cat_blits:
                self.cat_layer.blits(cat_blits)

        # Pinpoint luminous Fresnel sparkle beads along sharpest glowing silhouette ridges
        bright_mask = int_sorted > 0.88
        if np.any(bright_mask):
            b_idx = np.flatnonzero(bright_mask)
            spark_blits = []
            sp_sm, r_sm = self.dot_sprites[1]
            for bi in b_idx[::3]:
                spark_blits.append((sp_sm, (int(sx_s[bi]) - r_sm, int(sy_s[bi]) - r_sm)))
            if spark_blits:
                self.cat_layer.blits(spark_blits)

        # ---- D. Recessed Velvet-Black Almond Cat Eyes & Curved Glowing Whiskers ----
        for er in eye_rims:
            esx, esy, ecz, _ = self._project(er, cam_pos, right, up, fwd)
            if np.all(ecz > 0.32):
                ecx_g = int(np.clip(np.mean(esx) / self.zb_div, 0, self.zb_w - 1))
                ecy_g = int(np.clip(np.mean(esy) / self.zb_div, 0, self.zb_h - 1))
                if float(np.mean(ecz)) <= float(z_dil[ecy_g, ecx_g]) + 0.11:
                    poly = [(int(x), int(y)) for x, y in zip(esx, esy)]
                    # Deep velvety dark almond cat eye
                    pg.draw.polygon(self.cat_layer, (1, 5, 2), poly)
                    # Delicate subtle emerald lid highlight (integrated naturally with the beads!)
                    for j in range(len(esx) - 1):
                        pg.draw.aaline(
                            self.cat_layer,
                            (54, 175, 108),
                            (float(esx[j]), float(esy[j])),
                            (float(esx[j + 1]), float(esy[j + 1])),
                        )

        # Bright sweeping curved whiskers fanning outward & downward (exact photo signature!)
        for w_curve in whiskers:
            wsx, wsy, wcz, _ = self._project(w_curve, cam_pos, right, up, fwd)
            if np.all(wcz > 0.30):
                for j in range(len(wsx) - 1):
                    fade = (1.0 - (j / (len(wsx) - 1)) * 0.72) ** 1.15
                    col = (int(175 * fade), int(255 * fade), int(212 * fade))
                    pg.draw.aaline(
                        self.cat_layer,
                        col,
                        (float(wsx[j]), float(wsy[j])),
                        (float(wsx[j + 1]), float(wsy[j + 1])),
                    )

        # ---- E. Glossy Mirrored Floor Reflection of the Walking Cat ----
        floor_mid = np.array([[0.12, 0.0, 0.0]], dtype=np.float32)
        _, floor_y_arr, _, _ = self._project(floor_mid, cam_pos, right, up, fwd)
        floor_y = int(np.clip(floor_y_arr[0], int(H * 0.52), H - 30))
        refl_h = H - floor_y
        if refl_h > 16:
            src_top = max(0, floor_y - refl_h)
            src_h = floor_y - src_top
            if src_h > 10:
                sub = self.cat_layer.subsurface((0, src_top, W, src_h))
                flipped = pg.transform.flip(sub, False, True)
                refl_small = pg.transform.smoothscale(flipped, (max(32, W // 5), max(12, refl_h // 4)))
                refl_blur = pg.transform.smoothscale(refl_small, (W, refl_h))
                refl_blur.set_alpha(105)
                self.floor_layer.blit(refl_blur, (0, floor_y), special_flags=pg.BLEND_RGBA_ADD)

        # ---- F. Balanced Multi-Scale Additive Neon Bloom Composite ----
        self.screen.blit(self.floor_layer, (0, 0))
        self.screen.blit(self.cat_layer, (0, 0), special_flags=pg.BLEND_RGB_ADD)

        b1 = pg.transform.smoothscale(self.cat_layer, (self.bloom_w1, self.bloom_h1))
        b2 = pg.transform.smoothscale(b1, (self.bloom_w2, self.bloom_h2))
        bloom_mid = pg.transform.smoothscale(b1, (W, H))
        bloom_wide = pg.transform.smoothscale(b2, (W, H))
        bloom_mid.set_alpha(86)
        bloom_wide.set_alpha(78)
        self.screen.blit(bloom_mid, (0, 0), special_flags=pg.BLEND_RGB_ADD)
        self.screen.blit(bloom_wide, (0, 0), special_flags=pg.BLEND_RGB_ADD)

        if draw_hud and not self.headless:
            # Subtle glowing green cursor target dot when tracking mouse
            if self.mouse_active:
                mx, my = int(self.mouse_pos[0]), int(self.mouse_pos[1])
                sp_cur, r_cur = self.dot_sprites[2]
                self.screen.blit(sp_cur, (mx - r_cur, my - r_cur), special_flags=pg.BLEND_RGBA_ADD)

            status = "PAUSED" if self.paused else f"LOOP  {self.walk_cps / 0.52:.1f}x"
            hud_text = f"MATRIX CAT  |  {status}  |  Move Mouse: Head Track   Drag: Orbit 3D   Space: Pause   R: Reset"
            txt = self.hud_font.render(hud_text, True, (75, 200, 130))
            self.screen.blit(txt, (16, H - 28))

        if not self.headless:
            pg.display.flip()

    def run_interactive(self):
        pg = self.pg
        clock = pg.time.Clock()
        dragging = False
        last_pos = (0, 0)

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
                    elif ev.key in (pg.K_UP, pg.K_PLUS, pg.K_EQUALS):
                        self.walk_cps = min(1.4, self.walk_cps + 0.10)
                    elif ev.key in (pg.K_DOWN, pg.K_MINUS):
                        self.walk_cps = max(0.15, self.walk_cps - 0.10)
                    elif ev.key == pg.K_r:
                        self.cam_yaw = -0.52
                        self.cam_pitch = 0.04
                        self.cam_dist = 2.18
                        self.mouse_active = False
                        self.target_head_yaw = 0.22
                        self.target_head_pitch = -0.18
                        self.target_head_roll = -0.02
                elif ev.type == pg.MOUSEBUTTONDOWN:
                    if ev.button == 1:
                        dragging = True
                        last_pos = ev.pos
                    elif ev.button == 4:
                        self.cam_dist = max(1.50, self.cam_dist - 0.14)
                    elif ev.button == 5:
                        self.cam_dist = min(4.2, self.cam_dist + 0.14)
                elif ev.type == pg.MOUSEBUTTONUP:
                    if ev.button == 1:
                        dragging = False
                elif ev.type == pg.MOUSEMOTION:
                    if dragging:
                        dx = ev.pos[0] - last_pos[0]
                        dy = ev.pos[1] - last_pos[1]
                        last_pos = ev.pos
                        self.cam_yaw -= dx * 0.008
                        self.cam_pitch = max(-0.08, min(0.75, self.cam_pitch + dy * 0.006))
                    else:
                        # Live cursor tracking: cat turns head & neck smoothly toward mouse!
                        self.mouse_active = True
                        self.mouse_pos = ev.pos

            self.step(dt)
            self.render_frame(draw_hud=True)

        pg.quit()

    def export_frame(
        self,
        path: str,
        phase: float = 0.04,
        yaw: float | None = None,
        head_yaw: float | None = None,
        head_pitch: float | None = None,
    ):
        from PIL import Image
        if yaw is not None:
            self.cam_yaw = yaw
        if head_yaw is not None:
            self.head_yaw = self.target_head_yaw = head_yaw
        if head_pitch is not None:
            self.head_pitch = self.target_head_pitch = head_pitch
        self.phase = phase % 1.0
        self.time_s = 1.8 + phase * 1.8
        self.render_frame(draw_hud=False)
        raw = self.pg.image.tobytes(self.screen, "RGB")
        Image.frombytes("RGB", (self.W, self.H), raw).save(path)

    def export_gif(self, path: str, n_frames: int = 40, fps: int = 22, demo_head_look: bool = False):
        from PIL import Image
        frames = []
        cycle_dur = 1.0 / self.walk_cps
        dt = cycle_dur / n_frames
        self.phase = 0.0
        self.time_s = 0.0
        for i in range(n_frames):
            if demo_head_look:
                ang = 2.0 * math.pi * (i / n_frames)
                self.head_yaw = 0.22 + 0.34 * math.sin(ang)
                self.head_pitch = -0.14 + 0.18 * math.cos(ang)
                self.head_roll = -0.06 * math.sin(ang)
                self.target_head_yaw = self.head_yaw
                self.target_head_pitch = self.head_pitch
                self.target_head_roll = self.head_roll
            self.render_frame(draw_hud=False)
            raw = self.pg.image.tobytes(self.screen, "RGB")
            im = Image.frombytes("RGB", (self.W, self.H), raw)
            frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=128))
            self.step(dt)
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / fps),
            loop=0,
            optimize=True,
        )


def parse_args():
    p = argparse.ArgumentParser(description="3D Matrix Walking Cat + Live Mouse Head Tracking (Pygame + NumPy)")
    p.add_argument("--size", default="960x680", help="Window/render size WxH (default: 960x680)")
    p.add_argument("--export-frame", default="", help="Headlessly export a single PNG frame and exit")
    p.add_argument("--phase", type=float, default=0.04, help="Walk cycle phase [0..1) for --export-frame")
    p.add_argument("--yaw", type=float, default=None, help="Optional camera yaw override")
    p.add_argument("--head-yaw", type=float, default=None, help="Optional head yaw radians override")
    p.add_argument("--head-pitch", type=float, default=None, help="Optional head pitch radians override")
    p.add_argument("--export-gif", default="", help="Headlessly export a seamless looping GIF and exit")
    p.add_argument("--demo-head", action="store_true", help="Animate smooth head-look motion inside --export-gif")
    p.add_argument("--frames", type=int, default=40, help="Number of frames for --export-gif")
    p.add_argument("--fps", type=int, default=22, help="FPS for --export-gif")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        w_str, h_str = args.size.lower().split("x")
        width, height = int(w_str), int(h_str)
    except ValueError:
        width, height = 960, 680

    headless = bool(args.export_frame or args.export_gif)
    app = MatrixCatRenderer(width=width, height=height, headless=headless)

    if args.export_frame:
        app.export_frame(
            args.export_frame,
            phase=args.phase,
            yaw=args.yaw,
            head_yaw=args.head_yaw,
            head_pitch=args.head_pitch,
        )
        print(f"Exported frame -> {args.export_frame}")
        return
    if args.export_gif:
        app.export_gif(args.export_gif, n_frames=args.frames, fps=args.fps, demo_head_look=args.demo_head)
        print(f"Exported looping GIF -> {args.export_gif}")
        return

    app.run_interactive()


if __name__ == "__main__":
    main()
