"""
Ethereal Botanical Specimen — 3D Beer-Lambert Volumetric Silk Growth Engine
===========================================================================
A museum-grade generative botanical simulation in pure Python (Pygame + NumPy)
recreating bioluminescent micro-CT / macro backlit floral photography:
  - Begins as a single finely sculpted dark-olive reticulated botanical seed on
    a whisper-soft dark soil plane, cracking open with a delicate emerald fissure
    and unfurling branching pearlescent taproots & hair-fine lateral rootlets
  - Elevates a 3D fluted mossy-emerald vascular stem woven from continuous
    translucent fibers, fine botanical trichomes, tiny pale-jade axillary buds &
    24 deeply serrated, razor-sharp feathery poppy-fern leaves sweeping upward
  - Swells into a tightly cupped sage-green sepaled teardrop bud seamlessly
    cradled atop the floral receptacle; textured sepals split & reflex cleanly
  - Unfolds whorl by whorl in 3D into 16 lush, broad fan-shaped frost-white,
    twilight-periwinkle, and smoky-sage crinkled silk petals with continuous
    radiating micro-veins, cellular cobweb lace & frothy frosted outer ruffles
  - Reveals a high-contrast golden-chartreuse Fibonacci (137.508 deg) pollen
    dome over a dark velvety olive bed, releasing drifting golden micro-spores
  - Vectorized Weighted-Blended Order-Independent Transparency (WBOIT) with
    Beer-Lambert radiative transfer: real 3D depth occlusion, silky continuity,
    zero polygon facets, zero white blowout & live scientific botanical HUD

Controls:
  - Move / Drag Mouse : Smoothly orbit & inspect the 3D botanical specimen
  - Click Bottom Bar  : Scrub growth timeline directly from 0% (Seed) to 100% (Bloom)
  - Space             : Pause / Resume growth
  - R                 : Replay growth from the single seed
  - L                 : Toggle Auto-Loop (continuous seed -> bloom cycle)
  - H                 : Toggle Scientific HUD overlay on / off
  - Up / Down         : Adjust growth speed
  - Esc / Q           : Quit

Optional headless export:
  python ethereal_flower.py --export-frame bloom.png --progress 1.0
  python ethereal_flower.py --export-gif flower_growth.gif --frames 64 --fps 20
"""

from __future__ import annotations

import argparse
import math
import os
import numpy as np


# ---------------------------------------------------------------------------
# Helpers: Smooth Math, Easing & Vectorized 3D Bezier
# ---------------------------------------------------------------------------
def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = _clamp((x - e0) / max(1e-6, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ease_out_cubic(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 3


def _ease_in_out_cubic(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def _cubic_bezier_np(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, t: np.ndarray):
    mt = 1.0 - t
    pos = (
        (mt ** 3)[:, None] * p0[None, :]
        + (3.0 * mt * mt * t)[:, None] * p1[None, :]
        + (3.0 * mt * t * t)[:, None] * p2[None, :]
        + (t ** 3)[:, None] * p3[None, :]
    )
    tan = (
        (3.0 * mt * mt)[:, None] * (p1 - p0)[None, :]
        + (6.0 * mt * t)[:, None] * (p2 - p1)[None, :]
        + (3.0 * t * t)[:, None] * (p3 - p2)[None, :]
    )
    tan /= np.linalg.norm(tan, axis=1, keepdims=True) + 1e-8
    return pos.astype(np.float32), tan.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Ultra-Dense Micro-Fibrous 3D Botanical Model (~115,000 Continuous Nodes!)
# ---------------------------------------------------------------------------
class EtherealBotanicalModel:
    """
    Every botanical sample stores:
      - 3D parametric position evaluated continuously for progress p in [0, 1]
      - True 3D-shaded albedo RGB in [0, 1] (deep indigo shadows -> frosted white ridges!)
      - Optical absorption density alpha (tau) for Beer-Lambert WBOIT compositing
    """

    def __init__(self, seed: int = 2026):
        self.rng = np.random.default_rng(seed)

        # Graceful diagonal stem rising from lower-left soil plane cleanly into blossom heart
        self.stem_p0 = np.array([-0.34, -0.94, -0.02], dtype=np.float32)
        self.stem_p1 = np.array([-0.28, -0.54,  0.02], dtype=np.float32)
        self.stem_p2 = np.array([-0.15, -0.10,  0.05], dtype=np.float32)
        self.stem_p3 = np.array([ 0.02,  0.22,  0.02], dtype=np.float32)

        # Iconic 3/4 macro specimen pose matching media_1797620605871_7da6be00.jpg!
        pitch = -0.54
        yaw   =  0.24
        roll  =  0.15
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        cr, sr = math.cos(roll), math.sin(roll)
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
        Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
        self.R_flower = (Ry @ Rx @ Rz).astype(np.float32)

        self._build_seed_and_roots()
        self._build_vascular_stem_and_buds()
        self._build_serrated_poppy_foliage()
        self._build_bud_sepals()
        self._build_ruffled_silk_petals()
        self._build_golden_pollen_dome()
        self._build_airborne_spores()

        self.total_nodes = (
            len(self.seed_pts)
            + len(self.soil_pts)
            + len(self.root_pts)
            + len(self.stem_s)
            + len(self.bud_pts)
            + len(self.leaf_base_s)
            + len(self.sep_u)
            + len(self.petal_u)
            + len(self.pol_pos)
            + len(self.spore_base)
        )

    # ----- 1) Realistic Dark Reticulated Botanical Seed, Soil Micro-Mist & Branching Roots -----
    def _build_seed_and_roots(self):
        rng = self.rng
        n_seed = 1800
        idx = np.arange(n_seed, dtype=np.float32)
        u = (idx + 0.5) / n_seed
        lat = np.arcsin(2.0 * u - 1.0)
        th = idx * 2.39996323
        taper = 1.0 - 0.38 * np.sin(lat)
        rx = 0.048 * np.cos(lat) * taper
        ry = 0.072 * np.sin(lat)

        dimple_w = np.sin(th * 8.0 + lat * 11.0) * np.cos(th * 6.0 - lat * 9.0)
        ridge = 0.94 + 0.08 * dimple_w
        sx = rx * np.cos(th) * ridge
        sz = rx * np.sin(th) * ridge
        sy = ry * ridge + 0.014
        self.seed_pts = np.stack([sx, sy, sz], axis=1).astype(np.float32)
        self.seed_u = u.astype(np.float32)
        self.seed_th = th.astype(np.float32)

        nx = np.cos(lat) * np.cos(th)
        ny = np.sin(lat)
        nz = np.cos(lat) * np.sin(th)
        ndotl = np.clip(-0.45 * nx + 0.65 * ny + 0.60 * nz, 0.0, 1.0)
        rim = np.clip(1.0 - np.abs(nz), 0.0, 1.0) ** 2.4
        ang_d = np.arctan2(np.sin(th - 1.25), np.cos(th - 1.25))
        self.seed_fissure = (np.exp(-((ang_d / 0.16) ** 2)) * np.clip(np.sin(lat) + 0.35, 0.0, 1.0)).astype(np.float32)

        lit = 0.20 + 0.80 * ndotl
        tex = 0.72 + 0.28 * np.clip(dimple_w * 0.5 + 0.5, 0.0, 1.0)
        r_c = np.clip((0.18 + 0.30 * lit) * tex + 0.15 * rim, 0.0, 1.0)
        g_c = np.clip((0.21 + 0.34 * lit) * tex + 0.24 * rim, 0.0, 1.0)
        b_c = np.clip((0.10 + 0.16 * lit) * tex + 0.11 * rim, 0.0, 1.0)
        self.seed_base_col = np.stack([r_c, g_c, b_c], axis=1).astype(np.float32)
        self.seed_tau = np.full(n_seed, 1.35, dtype=np.float32)

        # Subtle dark soil plane anchoring the seed
        n_soil = 380
        ang_s = rng.uniform(0, 6.283, size=n_soil).astype(np.float32)
        rad_s = (rng.random(n_soil).astype(np.float32) ** 0.52) * 0.42
        self.soil_pts = np.stack([
            np.cos(ang_s) * rad_s,
            -0.062 + rng.normal(0, 0.007, size=n_soil),
            np.sin(ang_s) * rad_s * 0.62,
        ], axis=1).astype(np.float32)
        fade_s = np.clip(1.0 - rad_s / 0.42, 0.0, 1.0)
        self.soil_col = np.repeat([[0.18, 0.38, 0.22]], n_soil, axis=0).astype(np.float32)
        self.soil_tau = (fade_s * 0.42).astype(np.float32)

        # Continuous fine branching pearlescent-emerald taproot & 12 lateral rootlets
        r_pts, r_t, r_col, r_tau = [], [], [], []
        nt = 110
        ts = np.linspace(0.0, 1.0, nt, dtype=np.float32)
        r_pts.append(np.stack([
            0.018 * np.sin(ts * 6.5),
            -0.042 - 0.24 * (ts ** 1.05),
            0.014 * np.cos(ts * 5.2),
        ], axis=1))
        r_t.append(ts * 0.72)
        fade = 1.0 - 0.52 * ts
        r_col.append(np.stack([0.52 * fade, 0.86 * fade, 0.56 * fade], axis=1))
        r_tau.append(1.05 * (1.0 - 0.45 * ts))

        for k in range(12):
            ang = (k / 12.0) * 2.0 * math.pi + rng.uniform(-0.20, 0.20)
            t0 = rng.uniform(0.06, 0.46)
            spread = rng.uniform(0.08, 0.24)
            depth = rng.uniform(0.08, 0.21)
            wph = rng.uniform(0, 6.28)
            ns = 95
            tr = np.linspace(0.0, 1.0, ns, dtype=np.float32)
            y0 = -0.050 - t0 * 0.14
            x0 = 0.014 * math.sin(t0 * 6.5)
            z0 = 0.012 * math.cos(t0 * 5.2)
            px = x0 + math.cos(ang) * spread * (tr ** 0.88) + 0.014 * np.sin(tr * 7.5 + wph) * tr
            pz = z0 + math.sin(ang) * spread * (tr ** 0.88) + 0.014 * np.cos(tr * 6.8 + wph) * tr
            py = y0 - depth * (tr ** 1.15)
            r_pts.append(np.stack([px, py, pz], axis=1))
            r_t.append(t0 * 0.5 + tr * rng.uniform(0.35, 0.55))
            fd = 1.0 - 0.55 * tr
            r_col.append(np.stack([0.38 * fd, 0.78 * fd, 0.46 * fd], axis=1))
            r_tau.append(0.76 * (1.0 - 0.50 * tr))

        self.root_pts = np.concatenate(r_pts, axis=0).astype(np.float32)
        self.root_t = np.concatenate(r_t, axis=0).astype(np.float32)
        self.root_col = np.concatenate(r_col, axis=0).astype(np.float32)
        self.root_tau = np.concatenate(r_tau, axis=0).astype(np.float32)

    # ----- 2) Slender Fibrous Moss-Emerald Stem + Swollen Receptacle + Trichomes + Tiny Buds -----
    def _build_vascular_stem_and_buds(self):
        rng = self.rng
        # Sleeker botanical stem woven from 38 twisted fibrous vascular bundles
        n_strands = 38
        n_steps = 185
        s_grid = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)
        str_ang0 = np.linspace(0.0, 2.0 * np.pi, n_strands, endpoint=False, dtype=np.float32)
        str_twist = rng.uniform(-0.62, 0.62, size=n_strands).astype(np.float32)
        str_flute = 0.84 + 0.18 * np.abs(np.cos(str_ang0 * 3.0)) + rng.uniform(-0.04, 0.06, size=n_strands)
        str_wave_ph = rng.uniform(0, 6.28, size=n_strands).astype(np.float32)

        S, _ = np.meshgrid(s_grid, np.arange(n_strands), indexing="ij")
        # Slender graceful poppy stem tapering smoothly into subtle green receptacle cup at s=1.0!
        receptacle_swell = 0.046 * np.exp(-(((S - 0.985) / 0.058) ** 2))
        base_rad = (0.052 * (1.0 - 0.28 * S) + receptacle_swell) * str_flute[None, :]
        ang = str_ang0[None, :] + S * str_twist[None, :] + 0.08 * np.sin(S * 12.0 + str_wave_ph[None, :])

        # Crisp wispy botanical trichome hairs catching backlight along stem edge
        n_hair = 1800
        hs = rng.uniform(0.02, 0.96, size=n_hair).astype(np.float32)
        hang = rng.uniform(0.0, 2.0 * np.pi, size=n_hair).astype(np.float32)
        h_swell = 0.042 * np.exp(-(((hs - 0.985) / 0.058) ** 2))
        hrad = (0.052 * (1.0 - 0.28 * hs) + h_swell) * rng.uniform(1.06, 1.65, size=n_hair).astype(np.float32)

        self.stem_s = np.concatenate([S.ravel(), hs]).astype(np.float32)
        self.stem_ang = np.concatenate([ang.ravel(), hang]).astype(np.float32)
        self.stem_rad = np.concatenate([base_rad.ravel(), hrad]).astype(np.float32)

        is_hair = np.concatenate([np.zeros(S.size, dtype=np.float32), np.ones(n_hair, dtype=np.float32)])
        ca = np.cos(self.stem_ang)
        sa = np.sin(self.stem_ang)
        left_lit = np.clip(-0.55 * ca + 0.65 * sa + 0.35, 0.08, 1.0)
        rim = (np.abs(ca) ** 2.2)
        flute_hi = 0.72 + 0.28 * np.cos(self.stem_ang * 6.0)

        r_c = np.clip((0.08 + 0.18 * left_lit + 0.26 * rim) * flute_hi + 0.18 * is_hair, 0.0, 1.0)
        g_c = np.clip((0.20 + 0.40 * left_lit + 0.38 * rim) * flute_hi + 0.24 * is_hair, 0.0, 1.0)
        b_c = np.clip((0.08 + 0.14 * left_lit + 0.22 * rim) * flute_hi + 0.16 * is_hair, 0.0, 1.0)
        self.stem_col = np.stack([r_c, g_c, b_c], axis=1).astype(np.float32)
        self.stem_tau = np.where(is_hair > 0.5, 0.26, 0.95 + 0.55 * rim).astype(np.float32)

        # 4 crisp pale-jade axillary micro-buds nestled right inside leaf forks (just like photo!)
        bud_specs = [(0.28, 0.78, 0.017), (0.43, -0.78, 0.019), (0.55, 0.48, 0.017), (0.67, -0.34, 0.016)]
        b_pts, b_s, b_col, b_tau = [], [], [], []
        pos_s, _ = _cubic_bezier_np(
            self.stem_p0, self.stem_p1, self.stem_p2, self.stem_p3,
            np.array([x[0] for x in bud_specs], dtype=np.float32),
        )
        for i, (bs, bang, brad) in enumerate(bud_specs):
            nb = 120
            bu = rng.uniform(-1, 1, size=nb).astype(np.float32)
            bth = rng.uniform(0, 6.283, size=nb).astype(np.float32)
            br = np.sqrt(np.maximum(0.0, 1.0 - bu * bu)) * brad * (1.0 - 0.30 * bu)
            offset_stem = np.array([math.cos(bang) * 0.068, 0.024, math.sin(bang) * 0.068], dtype=np.float32)
            center = pos_s[i] + offset_stem
            b_pts.append(center[None, :] + np.stack([br * np.cos(bth), bu * brad * 1.32, br * np.sin(bth)], axis=1))
            b_s.append(np.full(nb, bs, dtype=np.float32))
            lit_b = (0.50 + 0.50 * np.maximum(0.0, bu))[:, None]
            b_col.append(np.array([[0.64, 0.92, 0.56]], dtype=np.float32) * lit_b)
            b_tau.append(np.full(nb, 1.15, dtype=np.float32))
        self.bud_pts = np.concatenate(b_pts, axis=0).astype(np.float32)
        self.bud_s = np.concatenate(b_s, axis=0).astype(np.float32)
        self.bud_col = np.concatenate(b_col, axis=0).astype(np.float32)
        self.bud_tau = np.concatenate(b_tau, axis=0).astype(np.float32)

    # ----- 3) 24 Lush, Razor-Sharp Deeply Serrated Feathery Poppy-Fern Leaves -----
    def _build_serrated_poppy_foliage(self):
        rng = self.rng
        n_leaves = 24
        leaf_s_list = np.linspace(0.03, 0.78, n_leaves, dtype=np.float32)
        golden = 2.3999632

        all_s, all_loc, all_u, all_col, all_tau = [], [], [], [], []
        for i in range(n_leaves):
            s_node = float(leaf_s_list[i])
            az = (i * golden + 0.34 + rng.uniform(-0.20, 0.20)) % (2.0 * math.pi)
            # Lush dense feathery fern-poppy collar along lower & mid stem!
            leaf_len = (0.48 - 0.22 * s_node) * rng.uniform(0.78, 1.26)
            leaf_wid = leaf_len * rng.uniform(0.46, 0.62)
            pitch_up = rng.uniform(0.74, 1.18)
            droop = rng.uniform(0.24, 0.44)
            ca, sa = math.cos(az), math.sin(az)
            shade_leaf = rng.uniform(0.82, 1.16)

            pts_l, u_l, col_l, tau_l = [], [], [], []

            # Crisp continuous central rachis + flanking leaflet veins
            nr = 46
            tr = np.linspace(0.0, 1.0, nr, dtype=np.float32)
            rr = tr * leaf_len
            rx = rr * math.cos(pitch_up)
            ry = rr * math.sin(pitch_up) - droop * leaf_len * (tr ** 1.80)
            pts_l.append(np.stack([rx * ca, ry, rx * sa], axis=1))
            u_l.append(tr)
            col_l.append(np.stack([
                (0.20 + 0.30 * tr) * shade_leaf,
                (0.52 + 0.34 * tr) * shade_leaf,
                (0.22 + 0.26 * tr) * shade_leaf,
            ], axis=1))
            tau_l.append(np.full(nr, 0.95, dtype=np.float32))

            # 8 pairs of RAZOR-SHARP deeply dissected serrated poppy fronds (tight low jitter = crisp botanical spikes!)
            for p_i in range(8):
                u0 = 0.06 + (p_i / 8.0) * 0.82
                env = (math.sin(u0 * math.pi) ** 0.70) * rng.uniform(0.76, 1.26)
                plen = leaf_wid * env
                base_r = u0 * leaf_len
                bx = base_r * math.cos(pitch_up)
                by = base_r * math.sin(pitch_up) - droop * leaf_len * (u0 ** 1.80)

                for side in (-1.0, 1.0):
                    lx_dir, lz_dir = -sa * side, ca * side
                    # Main sharp spiked lobe + 2 flanking crisp serration teeth!
                    for sub_k, (ang_f, len_f, jit_s) in enumerate([(0.68, 1.00, 0.0024), (0.34, 0.64, 0.0020), (0.94, 0.58, 0.0020)]):
                        nv = 24 if sub_k == 0 else 14
                        tv = np.linspace(0.0, 1.0, nv, dtype=np.float32)
                        fwd_off = tv * plen * ang_f * len_f
                        lat_off = tv * plen * (0.86 * len_f + 0.10 * np.sin(tv * 7.0 + p_i))
                        up_off = tv * plen * (0.36 * len_f) - 0.14 * plen * (tv ** 2)
                        px = (bx + fwd_off) * ca + lat_off * lx_dir + rng.normal(0, jit_s, size=nv)
                        pz = (bx + fwd_off) * sa + lat_off * lz_dir + rng.normal(0, jit_s, size=nv)
                        py = by + up_off + rng.normal(0, jit_s, size=nv)
                        pts_l.append(np.stack([px, py, pz], axis=1).astype(np.float32))
                        u_l.append(np.clip(u0 + tv * 0.18, 0.0, 1.0))

                        tip = tv ** 1.3
                        col_l.append(np.stack([
                            np.clip((0.12 + 0.44 * tip) * shade_leaf, 0, 1),
                            np.clip((0.38 + 0.48 * tip) * shade_leaf, 0, 1),
                            np.clip((0.14 + 0.36 * tip) * shade_leaf, 0, 1),
                        ], axis=1))
                        tau_l.append(0.96 * (1.0 - 0.25 * tv))

            # Subtle dark chlorophyll lacy web nestled tightly inside lobes
            n_web = 110
            wu = rng.uniform(0.05, 0.92, size=n_web).astype(np.float32)
            wv = rng.uniform(-1.0, 1.0, size=n_web).astype(np.float32)
            wenv = (np.sin(wu * np.pi) ** 0.72) * (0.32 + 0.68 * np.abs(np.sin(wu * 22.0 + i)))
            wr = wu * leaf_len
            wxr = wr * math.cos(pitch_up)
            wy = wr * math.sin(pitch_up) - droop * leaf_len * (wu ** 1.80) + np.abs(wv) * leaf_wid * 0.14
            wlat = wv * leaf_wid * wenv * 0.85
            pts_l.append(np.stack([wxr * ca - sa * wlat, wy, wxr * sa + ca * wlat], axis=1))
            u_l.append(wu)
            ew = np.abs(wv) ** 1.2
            col_l.append(np.stack([
                (0.08 + 0.20 * ew) * shade_leaf,
                (0.28 + 0.34 * ew) * shade_leaf,
                (0.09 + 0.18 * ew) * shade_leaf,
            ], axis=1))
            tau_l.append(np.full(n_web, 0.56, dtype=np.float32))

            lp = np.concatenate(pts_l, axis=0)
            all_s.append(np.full(len(lp), s_node, dtype=np.float32))
            all_loc.append(lp)
            all_u.append(np.concatenate(u_l))
            all_col.append(np.concatenate(col_l, axis=0))
            all_tau.append(np.concatenate(tau_l))

        self.leaf_base_s = np.concatenate(all_s).astype(np.float32)
        self.leaf_local = np.concatenate(all_loc, axis=0).astype(np.float32)
        self.leaf_u = np.concatenate(all_u).astype(np.float32)
        self.leaf_col = np.clip(np.concatenate(all_col, axis=0), 0.0, 1.0).astype(np.float32)
        self.leaf_tau = np.concatenate(all_tau).astype(np.float32)

    # ----- 4) 3 Tightly Cupped Sage-Green Bud Sepals (Wrap Young Bud -> Reflex Cleanly BEHIND Calyx!) -----
    def _build_bud_sepals(self):
        rng = self.rng
        s_u, s_v, s_ang, s_col, s_tau = [], [], [], [], []
        for k in range(3):
            ang = (k / 3.0) * 2.0 * math.pi + 0.42
            nv, nu = 22, 48
            u1 = np.linspace(0.0, 1.0, nu, dtype=np.float32)
            v1 = np.linspace(-0.98, 0.98, nv, dtype=np.float32)
            V, U = np.meshgrid(v1, u1, indexing="ij")
            uv_u = U.ravel()
            uv_v = V.ravel()
            nh = 220
            hu = rng.uniform(0.05, 0.96, size=nh).astype(np.float32)
            hv = rng.uniform(-1.0, 1.0, size=nh).astype(np.float32)
            au = np.concatenate([uv_u, hu])
            av = np.concatenate([uv_v, hv])
            n_tot = len(au)

            rib = 0.50 + 0.50 * np.abs(np.cos(av * 7.5))
            edge = np.abs(av) ** 2.4
            r_c = np.clip(0.09 + 0.20 * rib + 0.22 * edge + 0.14 * (au ** 2), 0.0, 1.0)
            g_c = np.clip(0.28 + 0.34 * rib + 0.26 * edge + 0.14 * (au ** 1.5), 0.0, 1.0)
            b_c = np.clip(0.11 + 0.15 * rib + 0.22 * edge + 0.16 * (au ** 2), 0.0, 1.0)

            s_u.append(au)
            s_v.append(av)
            s_ang.append(np.full(n_tot, ang, dtype=np.float32))
            s_col.append(np.stack([r_c, g_c, b_c], axis=1))
            s_tau.append(np.full(n_tot, 0.85, dtype=np.float32))

        self.sep_u = np.concatenate(s_u).astype(np.float32)
        self.sep_v = np.concatenate(s_v).astype(np.float32)
        self.sep_ang = np.concatenate(s_ang).astype(np.float32)
        self.sep_cos_a = np.cos(self.sep_ang).astype(np.float32)
        self.sep_sin_a = np.sin(self.sep_ang).astype(np.float32)
        self.sep_wprof = (0.28 * (1.0 - self.sep_u) + 0.78 * (np.maximum(0.0, np.sin((self.sep_u ** 0.72) * np.pi)) ** 0.58)).astype(np.float32)
        self.sep_col = np.concatenate(s_col, axis=0).astype(np.float32)
        self.sep_tau = np.concatenate(s_tau).astype(np.float32)

    # ----- 5) 16 Broad Fan-Shaped Crinkled Frosted-Silk & Periwinkle Lace Petals (~68,000 Continuous Nodes!) -----
    def _build_ruffled_silk_petals(self):
        rng = self.rng
        whorl_specs = []

        # Whorl 0: 5 Smoky Sage-Emerald Cobwebby Translucent Outer Calyx Skirt Petals draping beneath blossom!
        for i in range(5):
            whorl_specs.append({
                "whorl": 0,
                "angle": (i / 5.0) * 2.0 * math.pi + 0.42 + rng.uniform(-0.10, 0.10),
                "length": rng.uniform(0.54, 0.64),
                "width": rng.uniform(0.55, 0.66),
                "open_elev": rng.uniform(-0.34, -0.08),
                "stagger": 0.00 + i * 0.022,
                "ruffle_amp": rng.uniform(0.085, 0.125),
                "phase": rng.uniform(0, 6.28),
                "n_veins": 34,
                "n_vpts": 56,
                "n_rim": 680,
                "n_web": 720,
            })

        # Whorl 1: 7 HUGE Broad Fan-Shaped Hero Frosted-Snow & Twilight Periwinkle Ruffled Poppy Silk Petals!
        for i in range(7):
            whorl_specs.append({
                "whorl": 1,
                "angle": (i / 7.0) * 2.0 * math.pi + 0.12 + rng.uniform(-0.08, 0.08),
                "length": rng.uniform(0.62, 0.73),
                "width": rng.uniform(0.65, 0.78),
                "open_elev": rng.uniform(0.08, 0.34),
                "stagger": 0.06 + i * 0.022,
                "ruffle_amp": rng.uniform(0.105, 0.155),
                "phase": rng.uniform(0, 6.28),
                "n_veins": 48,
                "n_vpts": 70,
                "n_rim": 1350,
                "n_web": 950,
            })

        # Whorl 2: 4 Radiant Luminous Snow-White & Pale-Cream Inner Ruffled Collar Petals hugging golden heart!
        for i in range(4):
            whorl_specs.append({
                "whorl": 2,
                "angle": (i / 4.0) * 2.0 * math.pi + 0.58 + rng.uniform(-0.12, 0.12),
                "length": rng.uniform(0.39, 0.47),
                "width": rng.uniform(0.48, 0.60),
                "open_elev": rng.uniform(0.38, 0.62),
                "stagger": 0.15 + i * 0.028,
                "ruffle_amp": rng.uniform(0.080, 0.120),
                "phase": rng.uniform(0, 6.28),
                "n_veins": 36,
                "n_vpts": 56,
                "n_rim": 850,
                "n_web": 620,
            })

        p_u, p_v, p_ang, p_len, p_wid, p_oe, p_stag, p_ramp, p_ph, p_col, p_tau, p_jitz = (
            [], [], [], [], [], [], [], [], [], [], [], []
        )

        for sp in whorl_specs:
            wh = sp["whorl"]
            ph = sp["phase"]

            # 1) Dense continuous sinuous radiating silk micro-veins (micro-jitter breaks any regular moire grid!)
            nv, np_v = sp["n_veins"], sp["n_vpts"]
            u_lin = np.linspace(0.04, 1.0, np_v, dtype=np.float32) ** 0.78
            v_roots = np.linspace(-0.99, 0.99, nv, dtype=np.float32)
            V_v, U_v = np.meshgrid(v_roots, u_lin, indexing="ij")
            U_v = np.clip(U_v + rng.uniform(-0.008, 0.008, size=U_v.shape).astype(np.float32), 0.02, 1.0)
            wob = 0.036 * np.sin(U_v * 11.0 + V_v * 7.5 + ph) * (U_v ** 0.9) + 0.015 * np.cos(U_v * 21.0 - V_v * 13.0) * U_v
            V_v = np.clip(V_v + wob + rng.uniform(-0.009, 0.009, size=V_v.shape).astype(np.float32), -1.02, 1.02)
            uv_u = U_v.ravel()
            uv_v = V_v.ravel()
            uv_kind = np.zeros(len(uv_u), dtype=np.int8)

            # 2) Thick, frothy, densely crinkled frost-lace outer ruffle crest!
            nr = sp["n_rim"]
            ru = 1.0 - (rng.random(nr).astype(np.float32) ** 2.2) * 0.25
            rv = rng.uniform(-1.0, 1.0, size=nr).astype(np.float32)
            r_kind = np.ones(nr, dtype=np.int8)

            # 3) Translucent cellular cobweb gossamer tissue membrane
            nw = sp["n_web"]
            wu = rng.uniform(0.06, 0.94, size=nw).astype(np.float32)
            wv = rng.uniform(-0.99, 0.99, size=nw).astype(np.float32)
            cell_f = np.sin(wu * 28.0 + np.sin(wv * 10.0 + ph) * 2.1) * np.cos(wv * 18.0 + ph)
            thresh = 0.02 if wh == 0 else -0.32
            keep = (cell_f > thresh) | (wu > 0.78)
            wu, wv = wu[keep], wv[keep]
            w_kind = np.full(len(wu), 2, dtype=np.int8)

            all_u = np.concatenate([uv_u, ru, wu])
            all_v = np.concatenate([uv_v, rv, wv])
            kind = np.concatenate([uv_kind, r_kind, w_kind])
            n_tot = len(all_u)

            frill = (
                1.0
                + 0.064 * np.sin(all_v * 7.0 + ph)
                + 0.036 * np.sin(all_v * 15.5 + ph * 1.6)
                + 0.018 * np.cos(all_v * 29.0 - ph)
            )
            eff_u = all_u * (1.0 + (frill - 1.0) * (all_u ** 1.3))
            u_c = np.clip(all_u, 0.0, 1.0)

            # Analytical 3D Crinkle Fold + Slope Normal Shading!
            crinkle = (
                0.50 * np.sin(all_v * 5.2 + ph)
                + 0.30 * np.sin(all_v * 12.2 + eff_u * 4.5 + ph * 1.3)
                + 0.20 * np.cos(all_v * 23.0 + eff_u * 8.5 - ph)
            )
            dcr_dv = (
                0.50 * 5.2 * np.cos(all_v * 5.2 + ph)
                + 0.30 * 12.2 * np.cos(all_v * 12.2 + eff_u * 4.5 + ph * 1.3)
                - 0.20 * 23.0 * np.sin(all_v * 23.0 + eff_u * 8.5 - ph)
            ) / 10.0
            fold_wall = np.clip(np.abs(dcr_dv) * 0.78, 0.0, 1.0)
            fold_lit = np.clip(0.52 + 0.36 * dcr_dv + 0.32 * crinkle, 0.14, 1.18)
            rim_crest = (u_c ** 3.0)

            jitz = np.where(kind == 1, rng.normal(0.0, 0.016, size=n_tot) * (u_c ** 1.4), 0.0).astype(np.float32)
            fib_var = rng.uniform(0.82, 1.16, size=n_tot).astype(np.float32)
            k_br = np.where(kind == 1, 1.22, np.where(kind == 0, 1.06, 0.74))

            if wh == 0:
                # Smoky sage-emerald lacy outer calyx skirt draping gracefully beneath blossom!
                frost_tip = (u_c ** 2.6) * 0.58
                lum = np.clip((0.36 + 0.54 * fold_lit + 0.36 * fold_wall + 0.32 * rim_crest) * k_br * fib_var, 0.16, 1.05)
                r_c = np.clip((0.16 + 0.38 * frost_tip + 0.22 * fold_wall) * lum, 0.0, 1.0)
                g_c = np.clip((0.54 + 0.30 * fold_lit + 0.22 * frost_tip) * lum, 0.0, 1.0)
                b_c = np.clip((0.24 + 0.42 * frost_tip + 0.24 * fold_wall) * lum, 0.0, 1.0)
                tau = np.where(kind == 1, 0.92, np.where(kind == 0, 0.68 + 0.42 * fold_wall, 0.38))
            elif wh == 1:
                # HERO Luminous Frosted-Snow, Ice-Blue & Twilight Periwinkle-Violet Crinkled Poppy Silk!
                # Upper-left carries rich twilight periwinkle-lavender; mid/right blazes crisp backlit frost-white!
                peri_side = 0.5 + 0.5 * math.sin(sp["angle"] - 0.55)
                sun_side = 0.80 + 0.34 * math.cos(sp["angle"] - 0.35)
                sage_base = np.exp(-((u_c / 0.24) ** 2))
                frost = np.clip(0.48 * fold_wall + 0.62 * rim_crest + 0.32 * np.maximum(0.0, crinkle), 0.0, 1.0)
                frost = np.where(kind == 1, np.clip(frost + 0.28, 0.0, 1.0), frost)

                # Rich periwinkle-indigo velvet valleys -> dazzling luminous snow-frost silk ridges!
                r_base = 0.34 + 0.18 * (1.0 - peri_side) - 0.08 * sage_base + 0.66 * frost
                g_base = 0.44 + 0.16 * (1.0 - peri_side) + 0.20 * sage_base + 0.56 * frost
                b_base = 0.76 + 0.18 * peri_side - 0.34 * sage_base + 0.26 * frost

                lum = np.clip((0.40 + 0.44 * fold_lit + 0.28 * fold_wall) * sun_side * k_br * fib_var, 0.18, 0.94)
                r_c = np.clip(r_base * lum, 0.0, 0.95)
                g_c = np.clip(g_base * lum, 0.0, 0.96)
                b_c = np.clip(b_base * lum, 0.0, 0.99)
                # Rich luminous silk coverage on veins & frothy outer crest; airy gossamer in thin valleys!
                tau = np.where(kind == 1, 1.25 + 0.55 * rim_crest, np.where(kind == 0, 0.68 + 0.62 * fold_wall + 0.42 * rim_crest, 0.38))
            else:
                # Radiant luminous snow-white & warm-chartreuse inner ruffled silk collar framing the golden heart!
                gold_bounce = np.exp(-((u_c / 0.36) ** 2))
                frost = np.clip(0.46 * fold_wall + 0.54 * rim_crest + 0.30 * np.maximum(0.0, crinkle), 0.0, 1.0)
                frost = np.where(kind == 1, np.clip(frost + 0.24, 0.0, 1.0), frost)
                r_base = 0.62 + 0.36 * frost + 0.18 * gold_bounce
                g_base = 0.68 + 0.30 * frost + 0.22 * gold_bounce
                b_base = 0.78 + 0.20 * frost - 0.30 * gold_bounce
                lum = np.clip((0.48 + 0.40 * fold_lit + 0.26 * fold_wall) * k_br * fib_var, 0.26, 0.93)
                r_c = np.clip(r_base * lum, 0.0, 0.94)
                g_c = np.clip(g_base * lum, 0.0, 0.95)
                b_c = np.clip(b_base * lum, 0.0, 0.98)
                tau = np.where(kind == 1, 1.35, np.where(kind == 0, 0.74 + 0.56 * fold_wall, 0.44))

            p_u.append(eff_u.astype(np.float32))
            p_v.append(all_v.astype(np.float32))
            p_ang.append(np.full(n_tot, sp["angle"], dtype=np.float32))
            p_len.append(np.full(n_tot, sp["length"], dtype=np.float32))
            p_wid.append(np.full(n_tot, sp["width"], dtype=np.float32))
            p_oe.append(np.full(n_tot, sp["open_elev"], dtype=np.float32))
            p_stag.append(np.full(n_tot, sp["stagger"], dtype=np.float32))
            p_ramp.append(np.full(n_tot, sp["ruffle_amp"], dtype=np.float32))
            p_ph.append(np.full(n_tot, ph, dtype=np.float32))
            p_col.append(np.stack([r_c, g_c, b_c], axis=1).astype(np.float32))
            p_tau.append(tau.astype(np.float32))
            p_jitz.append(jitz)

        self.petal_u = np.concatenate(p_u)
        self.petal_v = np.concatenate(p_v)
        self.petal_ang = np.concatenate(p_ang)
        self.petal_len = np.concatenate(p_len)
        self.petal_wid = np.concatenate(p_wid)
        self.petal_oe = np.concatenate(p_oe)
        self.petal_stag = np.concatenate(p_stag)
        self.petal_ramp = np.concatenate(p_ramp)
        self.petal_ph = np.concatenate(p_ph)
        self.petal_col = np.concatenate(p_col, axis=0)
        self.petal_tau = np.concatenate(p_tau)
        self.petal_jitz = np.concatenate(p_jitz)

        u_c = np.clip(self.petal_u, 0.0, 1.0)
        self.petal_w_prof = (0.16 * (1.0 - u_c) + 0.95 * (np.maximum(0.0, np.sin((u_c ** 0.62) * np.pi * 0.91)) ** 0.54)).astype(np.float32)
        self.petal_crinkle = (
            0.50 * np.sin(self.petal_v * 5.2 + self.petal_ph)
            + 0.30 * np.sin(self.petal_v * 12.2 + self.petal_u * 4.5 + self.petal_ph * 1.3)
            + 0.20 * np.cos(self.petal_v * 23.0 + self.petal_u * 8.5 - self.petal_ph)
        ).astype(np.float32)
        self.petal_cos_a = np.cos(self.petal_ang).astype(np.float32)
        self.petal_sin_a = np.sin(self.petal_ang).astype(np.float32)

    # ----- 6) High-Contrast Sparkling Golden-Chartreuse Fibonacci Pollen Dome (~8,200 Nodes!) -----
    def _build_golden_pollen_dome(self):
        rng = self.rng
        pos_l, col_l, tau_l, t_l = [], [], [], []

        # Deep velvety dark-olive moss dome cushion (creates rich macro contrast behind golden pollen!)
        n_bed = 2000
        idx_b = np.arange(n_bed, dtype=np.float32)
        rn_b = np.sqrt((idx_b + 0.5) / n_bed)
        ang_b = idx_b * 2.39996323
        rb = rn_b * 0.222
        hb = 0.098 * np.cos(rn_b * np.pi * 0.48)
        pos_l.append(np.stack([rb * np.cos(ang_b), rb * np.sin(ang_b), hb], axis=1))
        shade_b = (0.55 + 0.45 * (1.0 - 0.5 * rn_b))[:, None]
        col_l.append(np.array([[0.15, 0.24, 0.06]], dtype=np.float32) * shade_b)
        tau_l.append(np.full(n_bed, 1.55, dtype=np.float32))
        t_l.append(np.zeros(n_bed, dtype=np.float32))

        # 390 Golden-Angle (137.508 deg) Fibonacci stamens + sparkling golden-lemon & cream pollen heads!
        n_st = 390
        idx = np.arange(n_st, dtype=np.float32)
        rn = np.sqrt((idx + 0.5) / n_st)
        ang = idx * 2.39996323
        r_max = 0.226

        for k in range(n_st):
            rnk = float(rn[k])
            ak = float(ang[k])
            ca, sa = math.cos(ak), math.sin(ak)
            base_r = rnk * r_max
            dome_h = 0.098 * math.cos(rnk * math.pi * 0.48)
            stalk_h = 0.048 + 0.070 * rnk + rng.uniform(-0.010, 0.016)
            flare = rnk * 0.056

            ts = np.linspace(0.0, 1.0, 5, dtype=np.float32)
            sr = base_r + flare * (ts ** 1.4)
            pos_l.append(np.stack([sr * ca, sr * sa, dome_h + stalk_h * ts], axis=1))
            col_l.append(np.stack([0.28 + 0.28 * ts, 0.44 + 0.30 * ts, 0.10 + 0.12 * ts], axis=1))
            tau_l.append(np.full(5, 0.72, dtype=np.float32))
            t_l.append(ts)

            n_g = 11
            tip_x = (base_r + flare) * ca + rng.normal(0.0, 0.0085, size=n_g).astype(np.float32)
            tip_y = (base_r + flare) * sa + rng.normal(0.0, 0.0085, size=n_g).astype(np.float32)
            tip_z = dome_h + stalk_h + rng.normal(0.0, 0.0085, size=n_g).astype(np.float32)
            pos_l.append(np.stack([tip_x, tip_y, tip_z], axis=1))

            warm = rng.uniform(0.0, 1.0, size=n_g).astype(np.float32)
            lit_g = (0.56 + 0.38 * (1.0 - 0.26 * rnk) * (0.55 + 0.45 * math.sin(ak + 0.9)))
            glint = (warm > 0.84).astype(np.float32)
            cr = np.clip((0.82 + 0.16 * warm) * lit_g + 0.14 * glint, 0.0, 0.96)
            cg = np.clip((0.86 + 0.12 * warm) * lit_g + 0.12 * glint, 0.0, 0.96)
            cb = np.clip((0.18 + 0.32 * (warm ** 2.2)) * lit_g + 0.38 * glint, 0.0, 0.88)
            col_l.append(np.stack([cr, cg, cb], axis=1))
            tau_l.append(np.full(n_g, 1.20, dtype=np.float32))
            t_l.append(np.ones(n_g, dtype=np.float32))

        self.pol_pos = np.concatenate(pos_l, axis=0).astype(np.float32)
        self.pol_col = np.concatenate(col_l, axis=0).astype(np.float32)
        self.pol_tau = np.concatenate(tau_l, axis=0).astype(np.float32)
        self.pol_t = np.concatenate(t_l, axis=0).astype(np.float32)

    # ----- 7) Drifting Luminous Golden Pollen & Frost Micro-Spores -----
    def _build_airborne_spores(self):
        rng = self.rng
        n = 240
        self.spore_base = np.stack([
            rng.uniform(-0.86, 0.86, size=n),
            rng.uniform(-0.35, 0.92, size=n),
            rng.uniform(-0.50, 0.50, size=n),
        ], axis=1).astype(np.float32)
        self.spore_spd = rng.uniform(0.032, 0.10, size=n).astype(np.float32)
        self.spore_ph = rng.uniform(0.0, 6.283, size=n).astype(np.float32)
        warm = rng.random(n) < 0.55
        self.spore_col = np.where(
            warm[:, None],
            np.array([[0.98, 0.92, 0.46]], dtype=np.float32),
            np.array([[0.78, 0.90, 1.00]], dtype=np.float32),
        )
        self.spore_tau = rng.uniform(0.50, 0.95, size=n).astype(np.float32)

    def evaluate(self, progress: float, time_s: float):
        p = _clamp(progress, 0.0, 1.0)

        root_grow   = _ease_out_cubic(_smoothstep(0.03, 0.22, p))
        seed_crack  = _smoothstep(0.04, 0.20, p)
        seed_vis    = 1.0 - _smoothstep(0.32, 0.64, p) * 0.42
        stem_grow   = _ease_in_out_cubic(_smoothstep(0.08, 0.45, p))
        leaf_phase  = _smoothstep(0.15, 0.58, p)
        sepal_grow  = _ease_out_cubic(_smoothstep(0.29, 0.48, p))
        sepal_peel  = _ease_in_out_cubic(_smoothstep(0.45, 0.72, p))
        # In true poppies (Papaver), bud sepals shed/tuck cleanly away as the ruffled silk blooms open!
        sepal_vis   = sepal_grow * (1.0 - _smoothstep(0.56, 0.82, p))
        bud_scale   = (
            _ease_out_cubic(_smoothstep(0.31, 0.52, p)) * 0.27
            + _ease_out_cubic(_smoothstep(0.47, 0.90, p)) * 0.73
        )
        bloom_open  = _smoothstep(0.46, 0.91, p)
        pollen_grow = _ease_out_cubic(_smoothstep(0.56, 0.92, p))
        spore_vis   = _smoothstep(0.70, 0.98, p)

        breeze_x = 0.015 * math.sin(time_s * 1.15) * (0.15 + 0.85 * stem_grow)
        breeze_z = 0.011 * math.cos(time_s * 0.88) * (0.15 + 0.85 * stem_grow)

        p0 = self.stem_p0
        p1 = self.stem_p1 + np.array([breeze_x * 0.25, 0.0, breeze_z * 0.25], dtype=np.float32)
        p2 = self.stem_p2 + np.array([breeze_x * 0.65, 0.0, breeze_z * 0.65], dtype=np.float32)
        p3 = self.stem_p3 + np.array([breeze_x,        0.0, breeze_z], dtype=np.float32)

        pts_l, col_l, tau_l = [], [], []

        # 1) Sculpted Dark Botanical Seed, Subtle Soil Plane & Branching Roots
        if seed_vis > 0.02:
            pulse = 1.0 + 0.03 * math.sin(time_s * 2.8) * (1.0 - stem_grow)
            s_pts = self.seed_pts * pulse
            if seed_crack > 0.01:
                s_pts = s_pts.copy()
                s_pts[:, 0] += np.sign(np.cos(self.seed_th)) * (seed_crack * 0.012 * np.clip(self.seed_u - 0.35, 0.0, 1.0))
            pts_l.append(s_pts + p0[None, :])

            fg = (self.seed_fissure * (0.18 + 0.82 * seed_crack))[:, None]
            s_col = self.seed_base_col * (1.0 - 0.35 * fg) + np.array([[0.58, 0.92, 0.42]], dtype=np.float32) * fg
            col_l.append(np.clip(s_col, 0.0, 1.0))
            tau_l.append(self.seed_tau * seed_vis)

            pts_l.append(self.soil_pts + p0[None, :])
            col_l.append(self.soil_col)
            tau_l.append(self.soil_tau * seed_vis)

        if root_grow > 0.01 and seed_vis > 0.05:
            rmask = self.root_t <= root_grow
            if np.any(rmask):
                pts_l.append(self.root_pts[rmask] + p0[None, :])
                col_l.append(self.root_col[rmask])
                tau_l.append(self.root_tau[rmask] * seed_vis)

        # 2) Slender Fibrous Emerald Stem + Swollen Receptacle + Tiny Axillary Buds
        if stem_grow > 0.006:
            smask = self.stem_s <= stem_grow
            if np.any(smask):
                sv = self.stem_s[smask]
                s_pos, s_tan = _cubic_bezier_np(p0, p1, p2, p3, sv)
                ref = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
                e1 = np.cross(s_tan, ref)
                e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-8
                e2 = np.cross(s_tan, e1)
                tip_taper = np.clip((stem_grow - sv) / 0.075, 0.22, 1.0) if stem_grow < 0.97 else 1.0
                thick_g = 0.60 + 0.40 * _smoothstep(0.08, 0.42, p)
                rad = (self.stem_rad[smask] * thick_g * tip_taper)[:, None]
                st_pts = s_pos + (e1 * np.cos(self.stem_ang[smask])[:, None] + e2 * np.sin(self.stem_ang[smask])[:, None]) * rad
                pts_l.append(st_pts)
                col_l.append(self.stem_col[smask])
                tau_l.append(self.stem_tau[smask])

            bmask = self.bud_s < (stem_grow - 0.05)
            if np.any(bmask):
                b_pop = np.clip((stem_grow - self.bud_s[bmask] - 0.05) / 0.14, 0.0, 1.0)
                pts_l.append(self.bud_pts[bmask] + np.array([[breeze_x * 0.4, 0.0, breeze_z * 0.4]], dtype=np.float32))
                col_l.append(self.bud_col[bmask])
                tau_l.append(self.bud_tau[bmask] * b_pop)

        # 3) 24 Razor-Sharp Serrated Feathery Poppy Leaves
        if leaf_phase > 0.01 and stem_grow > 0.08:
            l_local_g = np.clip((leaf_phase * 1.18 - self.leaf_base_s * 0.72) / 0.34, 0.0, 1.0)
            l_local_g = l_local_g * (self.leaf_base_s < stem_grow - 0.02)
            lmask = l_local_g > 0.02
            if np.any(lmask):
                lg = 1.0 - (1.0 - l_local_g[lmask]) ** 3
                anchor_pos, _ = _cubic_bezier_np(p0, p1, p2, p3, self.leaf_base_s[lmask])
                loc = self.leaf_local[lmask]
                fan = 0.26 + 0.74 * lg
                l_pts = anchor_pos + np.stack([
                    loc[:, 0] * lg * fan,
                    loc[:, 1] * lg + (1.0 - lg) * 0.08 * self.leaf_u[lmask],
                    loc[:, 2] * lg * fan,
                ], axis=1)
                pts_l.append(l_pts)
                col_l.append(self.leaf_col[lmask])
                tau_l.append(self.leaf_tau[lmask] * np.clip(lg * 1.25, 0.0, 1.0))

        # Exact seamless floral receptacle apex at stem tip
        apex_arr, _ = _cubic_bezier_np(p0, p1, p2, p3, np.array([max(0.001, stem_grow)], dtype=np.float32))
        apex = apex_arr[0]

        # 4) Tightly Cupped Sage-Green Bud Sepals (Hug Bud Smoothly -> Reflex Cleanly Away Under Calyx!)
        if sepal_vis > 0.015:
            su = self.sep_u
            sv = self.sep_v
            # Closed: hugs teardrop bud snugly (elev=1.42, inward cup). Open: reflexes down behind receptacle (elev=-1.25)!
            elev = 1.42 * (1.0 - sepal_peel) + (-1.25) * sepal_peel
            r_dist = 0.036 * sepal_grow + su * 0.25 * sepal_grow
            arch = ((-0.075 * np.sin(su * np.pi) + 0.13 * (su ** 2.1)) * (1.0 - sepal_peel) - 0.12 * (su ** 1.6) * sepal_peel) * sepal_grow
            ce, se = math.cos(elev), math.sin(elev)
            along = r_dist * ce - arch * se
            up = r_dist * se + arch * ce + 0.030 * (sv * sv) * sepal_grow - 0.045 * sepal_peel
            side = sv * self.sep_wprof * 0.14 * sepal_grow * (0.82 + 0.22 * sepal_peel)
            fx = along * self.sep_cos_a - side * self.sep_sin_a
            fy = along * self.sep_sin_a + side * self.sep_cos_a
            sep_world = (np.stack([fx, fy, up], axis=1) @ self.R_flower.T) + apex[None, :]
            pts_l.append(sep_world)
            col_l.append(self.sep_col)
            tau_l.append(self.sep_tau * sepal_vis)

        # 5) 16 Broad Fan-Shaped Ruffled Frosted-Silk & Periwinkle Lace Petals
        if bud_scale > 0.008:
            u = self.petal_u
            v = self.petal_v
            loc_b = np.clip((bloom_open - self.petal_stag) / np.maximum(0.20, 1.0 - self.petal_stag), 0.0, 1.0)
            open_b = 1.0 - (1.0 - loc_b) ** 3

            flutter = 0.020 * np.sin(time_s * 1.45 + self.petal_ph + v * 2.3) * open_b * u
            elev = (1.36 * (1.0 - open_b) + self.petal_oe * open_b) + flutter

            closed_arch = (-0.14 * np.sin(np.clip(u, 0, 1) * np.pi) + 0.28 * (u ** 2.0)) * bud_scale
            open_arch = (0.18 * np.sin(np.clip(u, 0, 1) * np.pi) - 0.13 * (u ** 2.3)) * bud_scale
            arch = closed_arch * (1.0 - open_b) + open_arch * open_b

            ruffle = self.petal_crinkle * self.petal_ramp * (u ** 1.25) * (0.24 + 0.76 * open_b) * bud_scale
            cup = (0.19 - 0.06 * open_b) * (v * v) * bud_scale

            r0 = 0.058 * bud_scale
            r_dist = r0 + u * self.petal_len * bud_scale
            ce, se = np.cos(elev), np.sin(elev)

            along = r_dist * ce - arch * se
            up = r_dist * se + arch * ce + cup + ruffle + self.petal_jitz * bud_scale
            pleat_spread = 0.36 + 0.64 * open_b
            side = v * self.petal_w_prof * self.petal_wid * bud_scale * pleat_spread

            fx = along * self.petal_cos_a - side * self.petal_sin_a
            fy = along * self.petal_sin_a + side * self.petal_cos_a
            petal_world = (np.stack([fx, fy, up], axis=1) @ self.R_flower.T) + apex[None, :]

            pts_l.append(petal_world)
            col_l.append(self.petal_col * (0.74 + 0.26 * open_b)[:, None])
            tau_l.append(self.petal_tau * (0.55 + 0.45 * open_b))

        # 6) High-Contrast Golden-Chartreuse Fibonacci Pollen Dome
        if pollen_grow > 0.01 and bud_scale > 0.05:
            pg_s = pollen_grow
            sc_p = bud_scale * (0.36 + 0.64 * pg_s)
            pp = self.pol_pos * sc_p
            pp = pp.copy()
            pp[:, 0] += 0.006 * math.sin(time_s * 2.2) * self.pol_t
            pp[:, 2] += 0.036 * bud_scale
            pol_world = (pp @ self.R_flower.T) + apex[None, :]
            pts_l.append(pol_world)
            col_l.append(self.pol_col)
            tau_l.append(self.pol_tau * pg_s)

        # 7) Drifting Luminous Pollen & Frost Spores
        if spore_vis > 0.01:
            lift = ((time_s * self.spore_spd + self.spore_ph) % 1.8) - 0.45
            fade = np.sin(np.clip((lift + 0.45) / 1.8, 0.0, 1.0) * np.pi)
            sx = self.spore_base[:, 0] + 0.068 * np.sin(time_s * 0.9 + self.spore_ph)
            sy = apex[1] + lift * 0.88
            sz = self.spore_base[:, 2] + 0.050 * np.cos(time_s * 0.7 + self.spore_ph)
            pts_l.append(np.stack([sx, sy, sz], axis=1))
            col_l.append(self.spore_col)
            tau_l.append(self.spore_tau * fade * spore_vis)

        if not pts_l:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        return np.concatenate(pts_l, axis=0), np.concatenate(col_l, axis=0), np.concatenate(tau_l, axis=0)


# ---------------------------------------------------------------------------
# 2. Exquisite Procedural Botanical Macro Inset Thumbnails (Museum Poster HUD)
# ---------------------------------------------------------------------------
def _bake_botanical_inset(pg, w: int, h: int, style: str, seed: int):
    rng = np.random.default_rng(seed)
    hdr = np.zeros((h, w, 3), dtype=np.float32)

    if style == "violet_cluster":
        for cx_f, cy_f, rad_f, col in [
            (0.48, 0.40, 0.36, np.array([0.46, 0.56, 1.00])),
            (0.56, 0.66, 0.29, np.array([0.70, 0.84, 1.00])),
            (0.28, 0.64, 0.22, np.array([0.38, 0.48, 0.92])),
        ]:
            n = 3600
            r = (rng.random(n) ** 0.52) * rad_f * min(w, h)
            th = rng.uniform(0, 6.283, size=n)
            ruff = 1.0 + 0.16 * np.sin(th * 8.0) + 0.08 * np.sin(th * 19.0)
            xs = np.clip((cx_f * w + np.cos(th) * r * ruff).astype(np.int32), 0, w - 1)
            ys = np.clip((cy_f * h + np.sin(th) * r * 0.82 * ruff).astype(np.int32), 0, h - 1)
            br = (0.16 + 0.54 * (r / max(1.0, rad_f * min(w, h))))[:, None]
            np.add.at(hdr, (ys, xs), col[None, :] * br * 0.34)
        for k in range(20):
            ts = np.linspace(0, 1, 32)
            xs = np.clip((w * (0.22 + 0.56 * k / 20.0) + np.sin(ts * 4 + k) * 4).astype(np.int32), 0, w - 1)
            ys = np.clip((h * (0.64 + 0.36 * ts)).astype(np.int32), 0, h - 1)
            hdr[ys, xs] += np.array([0.10, 0.30, 0.14], dtype=np.float32)

    elif style == "magenta_flora":
        n = 4200
        r = (rng.random(n) ** 0.48) * 0.36 * min(w, h)
        th = rng.uniform(0, 6.283, size=n)
        xs = np.clip((w * 0.52 + np.cos(th) * r * 1.25).astype(np.int32), 0, w - 1)
        ys = np.clip((h * 0.45 + np.sin(th) * r * 0.85).astype(np.int32), 0, h - 1)
        tint = rng.uniform(0.0, 1.0, size=n)[:, None]
        col = np.array([[0.82, 0.24, 0.66]]) * (1.0 - tint) + np.array([[1.0, 0.66, 0.90]]) * tint
        np.add.at(hdr, (ys, xs), col * 0.28)
        nf = 2200
        fx = np.clip(rng.normal(w * 0.5, w * 0.28, size=nf).astype(np.int32), 0, w - 1)
        fy = np.clip(rng.uniform(h * 0.56, h * 0.96, size=nf).astype(np.int32), 0, h - 1)
        np.add.at(hdr, (fy, fx), np.array([[0.16, 0.44, 0.20]], dtype=np.float32) * 0.26)

    elif style == "white_blossoms":
        nf = 3000
        fx = rng.integers(0, w, size=nf)
        fy = rng.integers(0, h, size=nf)
        np.add.at(hdr, (fy, fx), np.array([[0.10, 0.32, 0.13]], dtype=np.float32) * 0.28)
        for bx, by, br in [(0.30, 0.60, 14), (0.68, 0.42, 12), (0.48, 0.30, 10), (0.76, 0.72, 11), (0.20, 0.32, 9)]:
            n_bp = 520
            th = rng.uniform(0, 6.283, size=n_bp)
            petal_r = br * (0.35 + 0.65 * np.abs(np.cos(th * 2.5)) ** 0.7) * (rng.random(n_bp) ** 0.45)
            xs = np.clip((bx * w + np.cos(th) * petal_r).astype(np.int32), 0, w - 1)
            ys = np.clip((by * h + np.sin(th) * petal_r * 0.85).astype(np.int32), 0, h - 1)
            np.add.at(hdr, (ys, xs), np.array([[0.58, 0.62, 0.66]], dtype=np.float32) * 0.32)
            nc = 110
            cr = rng.uniform(0, br * 0.24, size=nc)
            cth = rng.uniform(0, 6.283, size=nc)
            cxs = np.clip((bx * w + np.cos(cth) * cr).astype(np.int32), 0, w - 1)
            cys = np.clip((by * h + np.sin(cth) * cr).astype(np.int32), 0, h - 1)
            np.add.at(hdr, (cys, cxs), np.array([[0.96, 0.84, 0.30]], dtype=np.float32) * 0.55)

    else:
        n = 4200
        for cx_f, cy_f, rx_f, ry_f, col in [
            (0.32, 0.62, 0.28, 0.26, np.array([0.74, 0.46, 0.22])),
            (0.68, 0.48, 0.32, 0.30, np.array([0.52, 0.64, 0.28])),
            (0.54, 0.72, 0.30, 0.24, np.array([0.86, 0.56, 0.34])),
        ]:
            xs = np.clip(rng.normal(cx_f * w, rx_f * w * 0.45, size=n // 3).astype(np.int32), 0, w - 1)
            ys = np.clip(rng.normal(cy_f * h, ry_f * h * 0.45, size=n // 3).astype(np.int32), 0, h - 1)
            np.add.at(hdr, (ys, xs), col[None, :] * 0.26)

    p = np.pad(hdr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    hdr_s = (hdr * 2.0 + p[0:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, 0:-2] + p[1:-1, 2:]) / 6.0
    img = np.clip((1.0 - np.exp(-hdr_s * 1.45)) * 255.0, 0, 255).astype(np.uint8)
    surf = pg.surfarray.make_surface(np.transpose(img, (1, 0, 2)))
    pg.draw.rect(surf, (130, 148, 140), (0, 0, w, h), 1)
    return surf


# ---------------------------------------------------------------------------
# 3. Fast Weighted-Blended OIT (Beer-Lambert) Micro-CT Silk Renderer
# ---------------------------------------------------------------------------
class EtherealFlowerApp:
    def __init__(self, width: int = 860, height: int = 1040, headless: bool = False):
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
            pygame.display.set_caption("BOTANICA // 3D Volumetric Micro-CT Flower Growth — Python")
            self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)

        self.model = EtherealBotanicalModel(seed=2026)

        self.progress = 0.0
        self.growth_dur = 12.0
        self.speed_mult = 1.0
        self.time_s = 0.0
        self.paused = False
        self.auto_loop = False
        self.show_hud = True
        self.scrubbing = False

        # Clean museum framing: entire majestic ruffled blossom sits cleanly clear of all HUD panels!
        self.cam_yaw = 0.0
        self.cam_pitch = 0.0
        self.target_yaw = 0.0
        self.target_pitch = 0.0
        self.cam_dist = 3.82
        self.target = np.array([-0.02, -0.05, 0.0], dtype=np.float32)

        self._init_render_buffers(width, height)
        self._init_hud_assets()

    def _init_render_buffers(self, width: int, height: int):
        pg = self.pg
        self.W = width
        self.H = height
        # Sweet-spot 0.56x Beer-Lambert WBOIT canvas -> seamless spun-silk fibers & responsive interactive FPS!
        self.hw = max(240, int(width * 0.56))
        self.hh = max(280, int(height * 0.56))
        self.hdr_surf = pg.Surface((self.hw, self.hh))
        self.bloom_w1 = max(64, width // 4)
        self.bloom_h1 = max(64, height // 4)
        self.bloom_w2 = max(32, width // 8)
        self.bloom_h2 = max(32, height // 8)
        self.bloom_surf1 = pg.Surface((self.bloom_w1, self.bloom_h1))

    def _pick_font(self, size: int, bold: bool = False):
        pg = self.pg
        avail = set(pg.font.get_fonts())
        for name in ("consolas", "cascadiamono", "lucidaconsole", "couriernew"):
            if name in avail:
                return pg.font.SysFont(name, size, bold=bold)
        return pg.font.SysFont(None, size, bold=bold)

    def _init_hud_assets(self):
        self.f_xs = self._pick_font(10, bold=False)
        self.f_md = self._pick_font(12, bold=True)

        self.inset_violet  = _bake_botanical_inset(self.pg, 114, 136, "violet_cluster", seed=11)
        self.inset_magenta = _bake_botanical_inset(self.pg, 158, 86,  "magenta_flora",  seed=22)
        self.inset_moss    = _bake_botanical_inset(self.pg, 102, 62,  "golden_moss",    seed=33)
        self.inset_white   = _bake_botanical_inset(self.pg, 102, 62,  "white_blossoms", seed=44)

    def _camera_matrix(self):
        cy, sy = math.cos(self.cam_yaw), math.sin(self.cam_yaw)
        cp, sp = math.cos(self.cam_pitch), math.sin(self.cam_pitch)
        cam_pos = self.target + np.array([
            self.cam_dist * cp * sy,
            self.cam_dist * sp,
            self.cam_dist * cp * cy,
        ], dtype=np.float32)

        fwd = self.target - cam_pos
        fwd /= np.linalg.norm(fwd) + 1e-8
        up_w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, up_w)
        right /= np.linalg.norm(right) + 1e-8
        up = np.cross(right, fwd)
        return cam_pos, right, up, fwd

    def step(self, dt: float):
        self.time_s += dt
        if not self.paused and not self.scrubbing:
            if self.progress < 1.0:
                self.progress = min(1.0, self.progress + (dt * self.speed_mult) / self.growth_dur)
            elif self.auto_loop:
                self.progress = 0.0

        sm = 1.0 - math.exp(-7.5 * dt)
        self.cam_yaw += (self.target_yaw - self.cam_yaw) * sm
        self.cam_pitch += (self.target_pitch - self.cam_pitch) * sm

    def _draw_scientific_hud(self, surf, active_nodes: int):
        pg = self.pg
        W, H = self.W, self.H
        p = self.progress

        dim_c = (70, 82, 78)
        txt_hi = (224, 238, 232)
        txt_md = (158, 174, 166)
        acc_c = (152, 232, 168)

        m = 16
        pg.draw.rect(surf, dim_c, (m, m, W - 2 * m, H - 2 * m), 1)

        top_h = 62
        pg.draw.line(surf, dim_c, (m, m + top_h), (W - m, m + top_h), 1)
        col_x1 = m + 185
        col_x2 = W - m - 246
        col_x3 = W - m - 122
        pg.draw.line(surf, dim_c, (col_x1, m), (col_x1, m + top_h), 1)
        pg.draw.line(surf, dim_c, (col_x2, m), (col_x2, m + top_h), 1)
        pg.draw.line(surf, dim_c, (col_x3, m), (col_x3, m + top_h), 1)

        if p < 0.14:
            stg_code, stg_name = "01 // SEED", "GERMINATION"
        elif p < 0.36:
            stg_code, stg_name = "02 // STEM", "VASCULAR ELONGATION"
        elif p < 0.54:
            stg_code, stg_name = "03 // BUD", "CALYX & SEPAL SPLIT"
        elif p < 0.89:
            stg_code, stg_name = "04 // BLOOM", "SILK ANTHESIS"
        else:
            stg_code, stg_name = "05 // MATURE", "FULL FLUORESCENCE"

        surf.blit(self.f_md.render("PAPAVER // LACE.09", True, txt_hi), (m + 10, m + 7))
        surf.blit(self.f_xs.render(f"PHASE: {stg_code}", True, acc_c), (m + 10, m + 24))
        surf.blit(self.f_xs.render(f"STATE: {stg_name}", True, txt_md), (m + 10, m + 40))

        stem_mm = 148.0 * _ease_in_out_cubic(_smoothstep(0.08, 0.45, p))
        span_mm = 118.0 * _ease_out_cubic(_smoothstep(0.32, 0.90, p))
        chl_pct = 96.4 * _smoothstep(0.08, 0.65, p)
        lux_val = 45.0 + 860.0 * _smoothstep(0.15, 0.92, p) + 12.0 * math.sin(self.time_s * 2.5)

        surf.blit(self.f_xs.render("MORPHOLOGY", True, txt_hi), (col_x2 + 10, m + 7))
        surf.blit(self.f_xs.render(f"STEM   {stem_mm:6.1f} mm", True, txt_md), (col_x2 + 10, m + 23))
        surf.blit(self.f_xs.render(f"SPAN   {span_mm:6.1f} mm", True, txt_md), (col_x2 + 10, m + 39))

        surf.blit(self.f_xs.render("OPTICAL CT", True, txt_hi), (col_x3 + 10, m + 7))
        surf.blit(self.f_xs.render(f"NODES {active_nodes:7d}", True, acc_c), (col_x3 + 10, m + 23))
        surf.blit(self.f_xs.render(f"FLUX   {lux_val:5.0f} lm", True, txt_md), (col_x3 + 10, m + 39))

        desc_lines = [
            "VOLUMETRIC MICRO-CT SCAN",
            f"GROWTH INDEX: {p * 100:5.1f} %",
            f"CHLOROPHYLL : {chl_pct:5.1f} %",
            "WHORLS: 3  |  PHYLLOTAXIS: 137.5°",
        ]
        for idx_l, dl in enumerate(desc_lines):
            surf.blit(self.f_xs.render(dl, True, dim_c if idx_l > 1 else txt_md), (m + 10, m + top_h + 10 + idx_l * 14))

        if W >= 680 and H >= 700:
            lx = m + 10
            ly = int(H * 0.50)
            bw = 118
            pg.draw.rect(surf, dim_c, (lx, ly, bw, 52), 1)
            surf.blit(self.f_xs.render("CELLULAR GROWTH", True, txt_md), (lx + 6, ly + 5))
            pts_g = []
            for k in range(28):
                u = k / 27.0
                val = _ease_out_cubic(_smoothstep(0.05, 0.92, u))
                pts_g.append((lx + 6 + int(u * (bw - 12)), ly + 44 - int(val * 24)))
            pg.draw.aalines(surf, (78, 108, 92), False, pts_g)
            cur_i = min(len(pts_g) - 1, int(p * (len(pts_g) - 1)))
            pg.draw.circle(surf, acc_c, pts_g[cur_i], 3)

            iy = ly + 68
            if iy + self.inset_violet.get_height() < H - 80:
                surf.blit(self.f_xs.render("FIG.01 // FROST PETAL", True, txt_md), (lx, iy - 14))
                surf.blit(self.inset_violet, (lx, iy))

        if W >= 700 and H >= 720:
            rx = W - m - 112
            ry = int(H * 0.48)
            bars = [
                ("GERM", _smoothstep(0.02, 0.22, p)),
                ("STEM", _smoothstep(0.08, 0.45, p)),
                ("FOLI", _smoothstep(0.16, 0.58, p)),
                ("SILK", _smoothstep(0.44, 0.90, p)),
                ("POLL", _smoothstep(0.56, 0.94, p)),
            ]
            surf.blit(self.f_xs.render("STAGE TELEMETRY", True, txt_hi), (rx, ry - 16))
            for idx_b, (b_lbl, b_v) in enumerate(bars):
                by = ry + idx_b * 16
                surf.blit(self.f_xs.render(b_lbl, True, txt_md), (rx, by))
                bar_x, bar_w = rx + 34, 68
                pg.draw.rect(surf, dim_c, (bar_x, by + 3, bar_w, 6), 1)
                fw = int((bar_w - 2) * b_v)
                if fw > 0:
                    pg.draw.rect(surf, acc_c if b_v > 0.95 else (175, 205, 225), (bar_x + 1, by + 4, fw, 4))

            my = ry + 98
            if my + 136 < H - 80:
                surf.blit(self.inset_moss, (rx, my))
                surf.blit(self.inset_white, (rx, my + 72))

            if W >= 740 and H >= 820:
                mx_c = W - m - 284
                my_c = H - m - 154
                surf.blit(self.f_xs.render("FIG.02 // SPECTRAL FLORA", True, txt_md), (mx_c, my_c - 14))
                surf.blit(self.inset_magenta, (mx_c, my_c))

        # Bottom Interactive Growth Timeline Scrubber
        bar_y = H - m - 38
        pg.draw.line(surf, dim_c, (m, bar_y - 10), (W - m, bar_y - 10), 1)
        self.scrub_rect = pg.Rect(m + 14, bar_y + 12, W - 2 * m - 28, 12)

        status = "PAUSED" if self.paused else ("LOOP" if self.auto_loop else "LIVE")
        info = f"TIMELINE  [{p * 100:5.1f}%]   {status}   |   Drag: Orbit 3D   Click Bar: Scrub   R: Replay   H: HUD"
        surf.blit(self.f_xs.render(info, True, txt_md), (self.scrub_rect.x, bar_y - 3))

        pg.draw.rect(surf, (20, 26, 24), self.scrub_rect)
        pg.draw.rect(surf, dim_c, self.scrub_rect, 1)
        fill_w = int((self.scrub_rect.w - 2) * p)
        if fill_w > 0:
            pg.draw.rect(surf, (130, 215, 165), (self.scrub_rect.x + 1, self.scrub_rect.y + 1, fill_w, self.scrub_rect.h - 2))
        knob_x = self.scrub_rect.x + int(self.scrub_rect.w * p)
        pg.draw.circle(surf, (240, 250, 255), (knob_x, self.scrub_rect.centery), 5)

    @staticmethod
    def _silk_weave_tap(arr: np.ndarray) -> np.ndarray:
        """
        Zero-pad-copy 3x3 silky continuity micro-weave kernel:
        Fuses adjacent sub-pixel fiber samples into continuous luminous spun-silk strands
        while preserving razor-sharp micro-lace filigree, serrated leaves & pollen beads!
        """
        out = arr * 0.48
        out[1:-1, 1:-1] += (
            arr[0:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, 0:-2] + arr[1:-1, 2:]
        ) * 0.115
        out[1:-1, 1:-1] += (
            arr[0:-2, 0:-2] + arr[0:-2, 2:] + arr[2:, 0:-2] + arr[2:, 2:]
        ) * 0.045
        return out

    def render_frame(self, draw_hud: bool = True):
        pg = self.pg
        W, H = self.W, self.H
        hw, hh = self.hw, self.hh

        pts, cols, taus = self.model.evaluate(self.progress, self.time_s)
        n_active = len(pts)

        # ---- Fast Weighted-Blended OIT (Beer-Lambert Radiative Transfer) ----
        if n_active > 0:
            cam_pos, right, up, fwd = self._camera_matrix()
            rel = pts - cam_pos[None, :]
            cx = rel @ right
            cy = rel @ up
            cz = rel @ fwd

            focal_h = min(hw, hh) * 1.48
            inv_z = focal_h / np.maximum(0.35, cz)
            sx = np.rint(hw * 0.50 + cx * inv_z).astype(np.int32)
            sy = np.rint(hh * 0.49 - cy * inv_z).astype(np.int32)

            vis = (cz > 0.35) & (sx >= 1) & (sx < hw - 1) & (sy >= 1) & (sy < hh - 1)
            if np.any(vis):
                vx = sx[vis]
                vy = sy[vis]
                vz = cz[vis]
                vc = cols[vis]
                vt = taus[vis]

                # Exponential camera-depth priority: closer ruffled silk cleanly veils & occludes rear layers!
                z_min = float(vz.min())
                w = vt * np.exp(-5.4 * (vz - z_min))

                n_pix = hw * hh
                idx = vy * hw + vx

                tau_b  = np.bincount(idx, weights=vt, minlength=n_pix).astype(np.float32).reshape(hh, hw)
                wsum_b = np.bincount(idx, weights=w, minlength=n_pix).astype(np.float32).reshape(hh, hw)
                wr_b   = np.bincount(idx, weights=w * vc[:, 0], minlength=n_pix).astype(np.float32).reshape(hh, hw)
                wg_b   = np.bincount(idx, weights=w * vc[:, 1], minlength=n_pix).astype(np.float32).reshape(hh, hw)
                wb_b   = np.bincount(idx, weights=w * vc[:, 2], minlength=n_pix).astype(np.float32).reshape(hh, hw)

                # Continuous spun-silk micro-weave continuity tap
                tap = self._silk_weave_tap
                tau_b  = tap(tau_b)
                wsum_b = tap(wsum_b)
                wr_b   = tap(wr_b)
                wg_b   = tap(wg_b)
                wb_b   = tap(wb_b)

                # Sparse-mask Beer-Lambert radiative transfer:
                # Final = (Sum(w_i * C_i) / Sum(w_i)) * (1 - exp(-tau * 1.45)) -> ZERO blowout, luminous silk!
                nz = tau_b > 0.014
                rgb = np.full((hh, hw, 3), (2, 3, 4), dtype=np.uint8)
                if np.any(nz):
                    t_nz = tau_b[nz]
                    cov = 1.0 - np.exp(-t_nz * 1.45)
                    inv_w = cov / (wsum_b[nz] + 1e-6)
                    # Crisp gentle contrast curve preserves deep indigo valleys & luminous frost crests!
                    r_out = np.clip(wr_b[nz] * inv_w, 0.0, 1.0) ** 0.90
                    g_out = np.clip(wg_b[nz] * inv_w, 0.0, 1.0) ** 0.90
                    b_out = np.clip(wb_b[nz] * inv_w, 0.0, 1.0) ** 0.90

                    rgb[nz, 0] = np.clip(2.0 + r_out * 253.0, 0, 255).astype(np.uint8)
                    rgb[nz, 1] = np.clip(3.0 + g_out * 252.0, 0, 255).astype(np.uint8)
                    rgb[nz, 2] = np.clip(4.0 + b_out * 251.0, 0, 255).astype(np.uint8)

                pg.surfarray.blit_array(self.hdr_surf, np.transpose(rgb, (1, 0, 2)))
                pg.transform.smoothscale(self.hdr_surf, (W, H), self.screen)
            else:
                self.screen.fill((2, 3, 4))
        else:
            self.screen.fill((2, 3, 4))

        # ---- Delicate Selective Thresholded Optical Bloom (Preserves 100% Micro-Vein Texture!) ----
        pg.transform.smoothscale(self.screen, (self.bloom_w1, self.bloom_h1), self.bloom_surf1)
        b_px = pg.surfarray.pixels3d(self.bloom_surf1)
        b_hi = np.maximum(0, b_px.astype(np.int16) - 128)
        b_px[:] = np.minimum(255, (b_hi * 5) >> 2).astype(np.uint8)
        del b_px

        b2 = pg.transform.smoothscale(self.bloom_surf1, (self.bloom_w2, self.bloom_h2))
        bloom_mid = pg.transform.smoothscale(self.bloom_surf1, (W, H))
        bloom_wide = pg.transform.smoothscale(b2, (W, H))
        bloom_mid.set_alpha(32)
        bloom_wide.set_alpha(24)
        self.screen.blit(bloom_mid, (0, 0), special_flags=pg.BLEND_RGB_ADD)
        self.screen.blit(bloom_wide, (0, 0), special_flags=pg.BLEND_RGB_ADD)

        # ---- Crisp Scientific Botanical HUD Frame ----
        if draw_hud and self.show_hud:
            self._draw_scientific_hud(self.screen, n_active)

        if not self.headless:
            pg.display.flip()

    def run_interactive(self):
        pg = self.pg
        clock = pg.time.Clock()
        dragging_cam = False
        last_pos = (0, 0)
        self.scrub_rect = pg.Rect(30, self.H - 42, self.W - 60, 12)

        running = True
        while running:
            dt = min(0.05, clock.tick(60) / 1000.0)
            for ev in pg.event.get():
                if ev.type == pg.QUIT:
                    running = False
                elif ev.type == pg.VIDEORESIZE:
                    self.screen = pg.display.set_mode((ev.w, ev.h), pg.RESIZABLE)
                    self._init_render_buffers(ev.w, ev.h)
                elif ev.type == pg.KEYDOWN:
                    if ev.key in (pg.K_ESCAPE, pg.K_q):
                        running = False
                    elif ev.key == pg.K_SPACE:
                        if self.paused and self.progress >= 0.999:
                            self.progress = 0.0
                        self.paused = not self.paused
                    elif ev.key == pg.K_r:
                        self.progress = 0.0
                        self.paused = False
                        self.target_yaw = 0.0
                        self.target_pitch = 0.0
                    elif ev.key == pg.K_l:
                        self.auto_loop = not self.auto_loop
                    elif ev.key == pg.K_h:
                        self.show_hud = not self.show_hud
                    elif ev.key in (pg.K_UP, pg.K_PLUS, pg.K_EQUALS):
                        self.speed_mult = min(2.6, self.speed_mult + 0.25)
                    elif ev.key in (pg.K_DOWN, pg.K_MINUS):
                        self.speed_mult = max(0.25, self.speed_mult - 0.25)
                elif ev.type == pg.MOUSEBUTTONDOWN and ev.button == 1:
                    if self.show_hud and self.scrub_rect.inflate(0, 16).collidepoint(ev.pos):
                        self.scrubbing = True
                        self.progress = _clamp((ev.pos[0] - self.scrub_rect.x) / max(1, self.scrub_rect.w))
                    else:
                        dragging_cam = True
                        last_pos = ev.pos
                elif ev.type == pg.MOUSEBUTTONUP and ev.button == 1:
                    dragging_cam = False
                    self.scrubbing = False
                elif ev.type == pg.MOUSEMOTION:
                    if self.scrubbing:
                        self.progress = _clamp((ev.pos[0] - self.scrub_rect.x) / max(1, self.scrub_rect.w))
                    elif dragging_cam:
                        dx = ev.pos[0] - last_pos[0]
                        dy = ev.pos[1] - last_pos[1]
                        last_pos = ev.pos
                        self.target_yaw = _clamp(self.target_yaw - dx * 0.007, -1.25, 1.25)
                        self.target_pitch = _clamp(self.target_pitch + dy * 0.006, -0.65, 0.75)
                    else:
                        nx = (ev.pos[0] / max(1, self.W) - 0.5) * 2.0
                        ny = (ev.pos[1] / max(1, self.H) - 0.5) * 2.0
                        self.target_yaw = -nx * 0.20
                        self.target_pitch = ny * 0.12

            self.step(dt)
            self.render_frame(draw_hud=True)

        pg.quit()

    def export_frame(self, path: str, progress: float = 1.0, hud: bool = True):
        from PIL import Image
        self.show_hud = hud
        self.progress = _clamp(progress)
        self.time_s = 1.5 + progress * 6.0
        self.render_frame(draw_hud=hud)
        raw = self.pg.image.tobytes(self.screen, "RGB")
        Image.frombytes("RGB", (self.W, self.H), raw).save(path)

    def export_gif(self, path: str, n_frames: int = 64, fps: int = 20, hud: bool = True):
        from PIL import Image
        self.show_hud = hud
        frames = []
        grow_frames = int(n_frames * 0.76)

        for i in range(n_frames):
            self.progress = (i / max(1, grow_frames - 1)) if i < grow_frames else 1.0
            self.time_s = i / float(fps)
            self.cam_yaw = math.sin((i / n_frames) * math.pi) * 0.16
            self.render_frame(draw_hud=hud)
            raw = self.pg.image.tobytes(self.screen, "RGB")
            im = Image.frombytes("RGB", (self.W, self.H), raw)
            frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=224))

        durations = [int(1000 / fps)] * n_frames
        durations[0] = 350
        durations[-1] = 1300
        frames[0].save(
            path,
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )


def parse_args():
    p = argparse.ArgumentParser(description="3D Beer-Lambert Volumetric Botanical Flower Growth (Pygame + NumPy)")
    p.add_argument("--size", default="860x1040", help="Window/render size WxH (default: 860x1040)")
    p.add_argument("--export-frame", default="", help="Headlessly export a PNG frame and exit")
    p.add_argument("--progress", type=float, default=1.0, help="Growth progress [0..1] for --export-frame")
    p.add_argument("--no-hud", action="store_true", help="Hide scientific telemetry HUD")
    p.add_argument("--export-gif", default="", help="Headlessly export full seed-to-bloom GIF")
    p.add_argument("--frames", type=int, default=64, help="Number of frames for --export-gif")
    p.add_argument("--fps", type=int, default=20, help="FPS for --export-gif")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        w_str, h_str = args.size.lower().split("x")
        width, height = int(w_str), int(h_str)
    except ValueError:
        width, height = 860, 1040

    headless = bool(args.export_frame or args.export_gif)
    app = EtherealFlowerApp(width=width, height=height, headless=headless)
    if args.no_hud:
        app.show_hud = False

    if args.export_frame:
        app.export_frame(args.export_frame, progress=args.progress, hud=not args.no_hud)
        print(f"Exported frame -> {args.export_frame}")
        return
    if args.export_gif:
        app.export_gif(args.export_gif, n_frames=args.frames, fps=args.fps, hud=not args.no_hud)
        print(f"Exported growth GIF -> {args.export_gif}")
        return

    app.run_interactive()


if __name__ == "__main__":
    main()
