"""
Anatomically faithful 3D sitting Matrix Cat geometry generator (True Feline Edition).

Key feline anatomical features (faithfully matching a real sitting cat — zero bunny look!):
  - Broad-based, equilateral triangular cat ears set wide on the outer temples,
    tilted outward with a clean gently-curved crown bridge between them
  - Wide cheekbone / wedge-shaped domestic cat skull (wider than tall!)
  - Distinct feline nose bridge, glowing inverted-triangle cat nose (▼),
    crisp philtrum + feline mouth (ω), plump whisker pads, and tidy chin
  - Deep-set almond feline eye sockets positioned wide and slightly below the brow
  - Bold arching superciliary eyebrow whiskers + graceful downward-curved cheek whiskers
    built as true tapered 3D camera-facing glowing ribbons (not thin 1px lines!)
  - Clearly separated straight front legs with sculpted multi-toed glowing paws &
    tucked sitting hind thigh/foot
  - Long, plush, unmistakable S-curved feline tail sweeping out to the left side
    with smooth progressive wave weights for continuous living tail wagging/swaying!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
import numpy as np


HEAD_PIVOT = np.array([0.0, 1.41, 0.13], dtype=np.float32)

# Sleek, wide-set, forward-angled feline eye centers (tucked cleanly beneath the brow!)
EYE_LEFT_CENTER = np.array([-0.128, 1.605, 0.348], dtype=np.float32)
EYE_RIGHT_CENTER = np.array([0.128, 1.605, 0.348], dtype=np.float32)
EYE_YAW_DEG = 26.0
EYE_TILT_DEG = 12.0


# Part IDs for authentic Matrix lighting & anatomical highlights
PART_BODY = 0.0
PART_CHEST = 1.0
PART_HEAD = 2.0
PART_MUZZLE = 3.0
PART_EAR_OUTER = 4.0
PART_EAR_INNER = 5.0
PART_PAW = 6.0
PART_TAIL = 7.0
PART_NOSE = 8.0
PART_LEG_FRONT = 9.0


@dataclass
class CatGeometryData:
    # Glyph instances: (N, 12) float32
    # [px, py, pz, nx, ny, nz, col_id, stream_v, size, head_w, breath_or_tail_w, part_id]
    glyphs: np.ndarray
    # Occlusion shell mesh: (M, 9) float32
    # [px, py, pz, nx, ny, nz, head_w, breath_or_tail_w, part_id]
    shell_verts: np.ndarray
    shell_indices: np.ndarray
    # Tapered 3D glowing ribbons (whiskers, bold eyebrow vibrissae, cat nose & mouth contour)
    # verts: (R, 12) float32 -> [px, py, pz, tx, ty, tz, side_sign, t, width, phase, kind, head_w]
    ribbon_verts: np.ndarray
    ribbon_indices: np.ndarray
    # Floor sparkling micro-droplets, bokeh & vertical reflection streaks: (F, 7) float32
    # [px, py, pz, size, phase, brightness, is_streak]
    floor_particles: np.ndarray


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    return -_smin(-a, -b, k)


def _sd_ellipsoid(p: np.ndarray, center: tuple[float, float, float], radii: tuple[float, float, float]) -> np.ndarray:
    c = np.asarray(center, dtype=np.float32)
    r = np.asarray(radii, dtype=np.float32)
    q = (p - c) / r
    k0 = np.linalg.norm(q, axis=-1)
    k1 = np.linalg.norm(q / r, axis=-1)
    return np.where(k1 > 1e-7, k0 * (k0 - 1.0) / k1, -float(np.min(r)))


def _sd_capsule(
    p: np.ndarray,
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    r0: float,
    r1: float | None = None,
) -> np.ndarray:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    pa = p - va
    ba = vb - va
    denom = float(np.dot(ba, ba)) + 1e-8
    h = np.clip(np.sum(pa * ba, axis=-1) / denom, 0.0, 1.0)
    r = r0 if r1 is None else (r0 + (r1 - r0) * h)
    return np.linalg.norm(pa - ba * h[..., None], axis=-1) - r


def _sd_sym_ellipsoid(p: np.ndarray, cx: float, cy: float, cz: float, rx: float, ry: float, rz: float) -> np.ndarray:
    ps = p.copy()
    ps[..., 0] = np.abs(ps[..., 0])
    return _sd_ellipsoid(ps, (cx, cy, cz), (rx, ry, rz))


def _sd_sym_capsule(
    p: np.ndarray,
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    r0: float,
    r1: float | None = None,
) -> np.ndarray:
    ps = p.copy()
    ps[..., 0] = np.abs(ps[..., 0])
    return _sd_capsule(ps, a, b, r0, r1)


def sdf_torso_and_head(p: np.ndarray) -> np.ndarray:
    """Unified anatomical SDF for sitting feline torso, tucked hind legs, compact neck, and true cat skull."""
    # --- SITTING FELINE TORSO, CHEST & HAUNCHES ---
    # Proud curving upper chest (sternum)
    d_chest = _sd_ellipsoid(p, (0.0, 0.96, 0.19), (0.265, 0.34, 0.270))
    # Sleek tapered ribcage
    d_ribs = _sd_ellipsoid(p, (0.0, 0.66, 0.01), (0.295, 0.41, 0.325))
    d_torso = _smin(d_chest, d_ribs, 0.14)

    # Graceful S-curved spine sloping down over sitting back
    d_spine_upper = _sd_capsule(p, (0.0, 1.16, 0.01), (0.0, 0.80, -0.19), 0.205, 0.265)
    d_spine_lower = _sd_capsule(p, (0.0, 0.80, -0.19), (0.0, 0.32, -0.35), 0.265, 0.305)
    d_back = _smin(d_spine_upper, d_spine_lower, 0.16)
    d_torso = _smin(d_torso, d_back, 0.15)

    # Clearly articulated sitting hind thighs (haunches) folded cleanly & flat on the floor
    d_haunch = _sd_sym_ellipsoid(p, 0.220, 0.37, -0.22, 0.245, 0.38, 0.335)
    d_hind_foot = _sd_sym_ellipsoid(p, 0.275, 0.072, -0.02, 0.115, 0.078, 0.185)
    d_hind = _smin(d_haunch, d_hind_foot, 0.11)
    d_torso = _smin(d_torso, d_hind, 0.13)

    # Feline shoulders merging cleanly into chest & upper arms
    d_shoulders = _sd_sym_ellipsoid(p, 0.178, 1.04, 0.14, 0.152, 0.205, 0.182)
    d_torso = _smin(d_torso, d_shoulders, 0.12)

    # --- COMPACT STURDY NECK ---
    d_neck = _sd_capsule(p, (0.0, 1.15, 0.12), (0.0, 1.44, 0.13), 0.220, 0.192)
    d_throat = _sd_ellipsoid(p, (0.0, 1.32, 0.20), (0.170, 0.160, 0.175))
    d_neck = _smin(d_neck, d_throat, 0.085)
    d_body = _smin(d_torso, d_neck, 0.12)

    # --- TRUE DOMESTIC CAT SKULL & FACE (Wide cheekbones, flat crown, crisp feline wedge!) ---
    # Wider, slightly flatter-crowned cranium (NOT tall egg/rabbit head!)
    d_cranium = _sd_ellipsoid(p, (0.0, 1.625, 0.105), (0.292, 0.218, 0.272))
    # Prominent furry feline cheekbones / jowl ruff widening the mid-face
    d_cheeks = _sd_sym_ellipsoid(p, 0.188, 1.528, 0.172, 0.156, 0.122, 0.165)
    d_head = _smin(d_cranium, d_cheeks, 0.095)

    # Expressive feline brow arches overhanging the eye sockets
    d_brow = _sd_sym_ellipsoid(p, 0.112, 1.682, 0.295, 0.105, 0.062, 0.095)
    d_head = _smin(d_head, d_brow, 0.070)

    # Crisp straight feline nose bridge (short & refined, with subtle forehead stop!)
    d_bridge = _sd_capsule(p, (0.0, 1.635, 0.318), (0.0, 1.535, 0.455), 0.064, 0.044)
    d_head = _smin(d_head, d_bridge, 0.052)

    # Plump, clearly defined twin feline whisker pads (creating the iconic cat muzzle!)
    d_wpad = _sd_sym_ellipsoid(p, 0.072, 1.482, 0.422, 0.086, 0.062, 0.086)
    d_head = _smin(d_head, d_wpad, 0.042)

    # Distinct angular cat nose tip
    d_nose = _sd_ellipsoid(p, (0.0, 1.538, 0.474), (0.042, 0.026, 0.030))
    d_head = _smin(d_head, d_nose, 0.018)

    # Compact neat cat chin under the whisker pads
    d_chin = _sd_ellipsoid(p, (0.0, 1.425, 0.392), (0.068, 0.044, 0.075))
    d_head = _smin(d_head, d_chin, 0.036)

    # Sculpted recessed feline orbital eye sockets
    d_socket = _sd_sym_ellipsoid(p, 0.130, 1.605, 0.372, 0.080, 0.055, 0.062)
    d_head = _smax(d_head, -d_socket, 0.024)

    # Blend head smoothly onto compact neck
    d_all = _smin(d_body, d_head, 0.082)
    return _smax(d_all, -p[..., 1] + 0.004, 0.030)


def sdf_single_front_leg(p: np.ndarray, side: float) -> np.ndarray:
    """One distinctly sculpted straight sitting front leg + prominent multi-toed feline paw."""
    # Straight muscular upper arm tapering gracefully to wrist/ankle
    d_arm = _sd_capsule(p, (0.160 * side, 1.02, 0.235), (0.148 * side, 0.105, 0.295), 0.122, 0.076)
    d_elbow = _sd_ellipsoid(p, (0.162 * side, 1.04, 0.215), (0.132, 0.155, 0.138))
    d_leg = _smin(d_arm, d_elbow, 0.065)

    # Prominent rounded feline front paw extending cleanly forward on Y = 0!
    d_paw_body = _sd_ellipsoid(p, (0.148 * side, 0.070, 0.382), (0.105, 0.072, 0.148))
    # 4 crisp feline toes fanned subtly across the front of the paw
    d_t1 = _sd_ellipsoid(p, (0.086 * side, 0.052, 0.468), (0.034, 0.044, 0.058))
    d_t2 = _sd_ellipsoid(p, (0.128 * side, 0.056, 0.494), (0.036, 0.048, 0.064))
    d_t3 = _sd_ellipsoid(p, (0.170 * side, 0.055, 0.490), (0.036, 0.046, 0.062))
    d_t4 = _sd_ellipsoid(p, (0.208 * side, 0.048, 0.460), (0.033, 0.040, 0.054))
    d_toes = _smin(_smin(d_t1, d_t2, 0.018), _smin(d_t3, d_t4, 0.018), 0.018)
    d_paw = _smin(d_paw_body, d_toes, 0.022)

    d_all = _smin(d_leg, d_paw, 0.040)
    return _smax(d_all, -p[..., 1] + 0.002, 0.015)


def sdf_front_legs(p: np.ndarray) -> np.ndarray:
    """Both distinct straight front legs + multi-toed paws (with clear gap between legs!)."""
    return np.minimum(sdf_single_front_leg(p, -1.0), sdf_single_front_leg(p, 1.0))


def sdf_full_cat(p: np.ndarray) -> np.ndarray:
    return _smin(sdf_torso_and_head(p), sdf_front_legs(p), 0.045)


def compute_normals(sdf_fn, pts: np.ndarray, eps: float = 0.004) -> np.ndarray:
    dx = np.array([eps, 0.0, 0.0], dtype=np.float32)
    dy = np.array([0.0, eps, 0.0], dtype=np.float32)
    dz = np.array([0.0, 0.0, eps], dtype=np.float32)
    nx = sdf_fn(pts + dx) - sdf_fn(pts - dx)
    ny = sdf_fn(pts + dy) - sdf_fn(pts - dy)
    nz = sdf_fn(pts + dz) - sdf_fn(pts - dz)
    n = np.stack([nx, ny, nz], axis=-1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-7)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_skinning(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = pts[..., 1]
    z = pts[..., 2]
    head_w = _smoothstep(1.06, 1.40, y)
    chin_mask = _smoothstep(1.30, 1.41, y) * _smoothstep(0.24, 0.35, z)
    head_w = np.maximum(head_w, chin_mask)

    breath_y = np.exp(-((y - 0.80) / 0.30) ** 2) * _smoothstep(0.22, 0.50, y) * (1.0 - _smoothstep(1.12, 1.36, y))
    return head_w.astype(np.float32), breath_y.astype(np.float32)


def classify_part(pts: np.ndarray, is_front_leg: bool = False) -> np.ndarray:
    y = pts[..., 1]
    z = pts[..., 2]
    x = np.abs(pts[..., 0])
    part = np.full(y.shape, PART_LEG_FRONT if is_front_leg else PART_BODY, dtype=np.float32)
    # Front paws & tucked hind paws brightly accented near floor!
    part = np.where((y < 0.15) & ((z > 0.22) | (x > 0.23)), PART_PAW, part)
    if not is_front_leg:
        part = np.where((y > 0.65) & (y < 1.36) & (z > 0.22) & (x < 0.24), PART_CHEST, part)
        part = np.where(y >= 1.38, PART_HEAD, part)
        part = np.where((y >= 1.40) & (y <= 1.60) & (z > 0.34) & (x < 0.17), PART_MUZZLE, part)
        part = np.where((y >= 1.50) & (y <= 1.57) & (z > 0.44) & (x < 0.055), PART_NOSE, part)
    return part


def _raymarch_cylindrical_grid(
    sdf_fn,
    y_vals: np.ndarray,
    thetas: np.ndarray,
    center_fn,
    r_max: float = 0.85,
    n_steps: int = 44,
    y_stagger: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n_th = len(thetas)
    n_y = len(y_vals)
    y_mat = np.broadcast_to(y_vals[None, :], (n_th, n_y)).copy()
    if y_stagger is not None:
        y_mat = np.clip(y_mat + y_stagger[:, None], float(y_vals[0]), float(y_vals[-1]))

    centers = center_fn(y_mat.reshape(-1)).reshape(n_th, n_y, 3)
    th_grid = thetas[:, None]
    dirs = np.stack(
        [
            np.broadcast_to(np.sin(th_grid), (n_th, n_y)),
            np.zeros((n_th, n_y), dtype=np.float32),
            np.broadcast_to(np.cos(th_grid), (n_th, n_y)),
        ],
        axis=-1,
    ).astype(np.float32)

    radii = np.linspace(r_max, 0.01, n_steps, dtype=np.float32)
    hit_r = np.full((n_th, n_y), -1.0, dtype=np.float32)
    prev_r = np.full((n_th, n_y), r_max, dtype=np.float32)
    prev_d = sdf_fn(centers + dirs * r_max)
    found = np.zeros((n_th, n_y), dtype=bool)

    for r in radii[1:]:
        p = centers + dirs * r
        d = sdf_fn(p)
        crossed = (~found) & (d <= 0.0)
        if np.any(crossed):
            denom = np.maximum(prev_d - d, 1e-6)
            t = np.clip(prev_d / denom, 0.0, 1.0)
            hit_r = np.where(crossed, prev_r + t * (r - prev_r), hit_r)
            found |= crossed
        prev_r = np.where(~found, r, prev_r)
        prev_d = np.where(~found, d, prev_d)

    lo = np.maximum(hit_r - (r_max / n_steps), 0.0)
    hi = np.minimum(hit_r + (r_max / n_steps), r_max)
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        dm = sdf_fn(centers + dirs * mid[..., None])
        hi = np.where(dm > 0.0, mid, hi)
        lo = np.where(dm <= 0.0, mid, lo)
    hit_r = 0.5 * (lo + hi)

    pts = centers + dirs * hit_r[..., None]
    valid = found & (np.abs(sdf_fn(pts)) < 0.025)
    return pts, valid


def _grid_to_mesh(
    pts: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    wrap_u: bool = True,
    shrink: float = 0.014,
    part_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    nu, nv, _ = pts.shape
    shrunk = pts - normals * shrink
    head_w, breath_w = compute_skinning(shrunk)
    part = (
        np.full((nu, nv), part_override, dtype=np.float32)
        if part_override is not None
        else classify_part(shrunk)
    )
    verts = np.concatenate(
        [shrunk, normals, head_w[..., None], breath_w[..., None], part[..., None]],
        axis=-1,
    ).reshape(-1, 9).astype(np.float32)

    u_max = nu if wrap_u else nu - 1
    u_idx = np.arange(u_max, dtype=np.int32)[:, None]
    v_idx = np.arange(nv - 1, dtype=np.int32)[None, :]
    u_next = (u_idx + 1) % nu

    quad_ok = valid[u_idx, v_idx] & valid[u_next, v_idx] & valid[u_idx, v_idx + 1] & valid[u_next, v_idx + 1]
    p00 = shrunk[u_idx, v_idx]
    p10 = shrunk[u_next, v_idx]
    p01 = shrunk[u_idx, v_idx + 1]
    p11 = shrunk[u_next, v_idx + 1]
    max_edge = np.maximum(
        np.maximum(np.linalg.norm(p10 - p00, axis=-1), np.linalg.norm(p01 - p00, axis=-1)),
        np.maximum(np.linalg.norm(p11 - p10, axis=-1), np.linalg.norm(p11 - p01, axis=-1)),
    )
    quad_ok &= max_edge < 0.18

    i00 = (u_idx * nv + v_idx)[quad_ok]
    i10 = (u_next * nv + v_idx)[quad_ok]
    i01 = (u_idx * nv + (v_idx + 1))[quad_ok]
    i11 = (u_next * nv + (v_idx + 1))[quad_ok]

    tris = np.stack([i00, i10, i11, i00, i11, i01], axis=-1).reshape(-1).astype(np.uint32)
    return verts, tris


def _build_ear(side: float, col_offset: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    True feline equilateral-triangular cat ear!
    Broad base, shorter crisp pointed apex, angled outward on outer temple
    so the crown between the ears is wide & feline (ZERO tall bunny-ear silhouette!).
    """
    nu = 24
    nv = 24
    u_lin = np.linspace(-1.0, 1.0, nu, dtype=np.float32)
    v_lin = np.linspace(0.0, 1.0, nv, dtype=np.float32)
    U, V = np.meshgrid(u_lin, v_lin, indexing="ij")

    # Broad equilateral feline triangle seamlessly tucked into the skull temples
    base_half_w = 0.168
    taper = np.power(np.clip(1.0 - V, 0.0, 1.0), 0.86)
    # Smoothly tuck bottom outer base into skull so zero corner tab pokes out!
    base_tuck = 0.72 + 0.28 * _smoothstep(0.0, 0.24, V)
    outer_bow = 0.022 * np.sin(np.pi * V) * np.maximum(U, 0.0)
    half_w = base_half_w * taper * base_tuck + 0.008 * (1.0 - V)
    x_e = (U * half_w + outer_bow) * side
    y_e = V * 0.318
    tip_sweep = -0.018 * (V ** 2)

    cup = (1.0 - U * U) * (1.0 - 0.65 * V)
    z_front = -0.046 * cup + tip_sweep + 0.012 * (1.0 - V)
    z_back = -0.046 * cup - 0.030 * (1.0 - U * U) * (1.0 - 0.55 * V) - 0.016 * (1.0 - 0.8 * V) + tip_sweep

    yaw = math.radians(22.0 * side)
    roll = math.radians(-23.0 * side)
    pitch = math.radians(6.5)

    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], dtype=np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=np.float32)
    R = Ry @ Rz @ Rx
    # Nestled deep and organically into the upper feline temples
    base_pos = np.array([0.146 * side, 1.690, 0.076], dtype=np.float32)

    def _xform_surface(z_arr: np.ndarray, flip_norm: bool):
        local = np.stack([x_e, y_e, z_arr], axis=-1)
        world = local @ R.T + base_pos
        du = np.gradient(world, axis=0)
        dv = np.gradient(world, axis=1)
        n = np.cross(du, dv)
        if side < 0:
            n = -n
        if flip_norm:
            n = -n
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        return world, n

    pts_in, norm_in = _xform_surface(z_front, flip_norm=False)
    pts_out, norm_out = _xform_surface(z_back, flip_norm=True)

    glyph_blocks = []
    cur_col = col_offset

    for pts_s, norm_s, is_inner in [(pts_in, norm_in, True), (pts_out, norm_out, False)]:
        for iu in range(0, nu, 1 if is_inner else 2):
            u_val = float(u_lin[iu])
            for iv in range(nv):
                v_val = float(v_lin[iv])
                if v_val > 0.72 and (iu % 2 == 1):
                    continue
                if v_val > 0.88 and (iu % 3 != 0):
                    continue
                p = pts_s[iu, iv]
                n = norm_s[iu, iv]
                is_rim = (abs(u_val) > 0.80) or (v_val > 0.90)
                if is_inner and not is_rim:
                    part_id = PART_EAR_INNER
                    g_size = 0.022
                else:
                    part_id = PART_EAR_OUTER
                    g_size = 0.020 if is_rim else 0.018
                glyph_blocks.append(
                    [
                        p[0], p[1], p[2],
                        n[0], n[1], n[2],
                        float(cur_col),
                        float(p[1]),
                        g_size,
                        1.0,
                        0.0,
                        part_id,
                    ]
                )
            cur_col += 1

    valid_all = np.ones((nu, nv), dtype=bool)
    mid_pts = 0.5 * (pts_in + pts_out)
    v_shell, i_shell = _grid_to_mesh(mid_pts, norm_out, valid_all, wrap_u=False, shrink=0.0, part_override=PART_EAR_OUTER)
    i_shell = np.concatenate([i_shell, i_shell[::-1]])
    return np.asarray(glyph_blocks, dtype=np.float32), v_shell, i_shell, cur_col


def _build_tail(col_offset: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Long, plush, unmistakably visible sitting cat tail!
    Sweeps gracefully out from behind the rump to the left side and curls upward
    into an expressive feline S-curve, encoded with normalized t in [0..1]
    so the shader animates a continuous hypnotic wagging/swishing S-wave!
    """
    n_len = 66
    n_rad = 16
    t = np.linspace(0.0, 1.0, n_len, dtype=np.float32)

    # Graceful long feline tail emerging clearly to the left & curving smoothly upward!
    # Anchored cleanly into the lower rump at (0.0, 0.16, -0.44)
    cx = -0.18 * t - 0.64 * np.sin(t * 2.15) - 0.16 * np.sin(t * 3.8) * t
    cy = 0.16 * (1.0 - t) ** 1.8 + 0.075 + 0.52 * (np.clip((t - 0.30) / 0.70, 0.0, 1.0) ** 1.55)
    cz = -0.44 - 0.10 * np.sin(t * 1.8) + 0.42 * (t ** 1.4)
    centerline = np.stack([cx, cy, cz], axis=-1)

    tangents = np.gradient(centerline, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=-1, keepdims=True), 1e-6)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    side_v = np.cross(tangents, up)
    side_v /= np.maximum(np.linalg.norm(side_v, axis=-1, keepdims=True), 1e-6)
    up_v = np.cross(side_v, tangents)

    # Plush full domestic cat tail radius tapering neatly at the rounded tip
    tip_taper = 1.0 - 0.58 * np.clip((t - 0.84) / 0.16, 0.0, 1.0) ** 1.5
    radii = (0.072 - 0.014 * t) * tip_taper
    angles = np.linspace(0.0, 2.0 * np.pi, n_rad, endpoint=False, dtype=np.float32)

    pts = np.zeros((n_rad, n_len, 3), dtype=np.float32)
    norms = np.zeros((n_rad, n_len, 3), dtype=np.float32)
    for ia, ang in enumerate(angles):
        ca, sa = math.cos(ang), math.sin(ang)
        n = ca * side_v + sa * up_v
        norms[ia] = n
        pts[ia] = centerline + n * radii[:, None]
    pts[..., 1] = np.maximum(pts[..., 1], 0.015)

    glyphs = []
    cur_col = col_offset
    for il in range(n_len):
        t_val = float(t[il])
        for ia in range(n_rad):
            p = pts[ia, il]
            n = norms[ia, il]
            glyphs.append(
                [
                    p[0], p[1], p[2],
                    n[0], n[1], n[2],
                    float(cur_col),
                    float(p[1] + 0.45 * t_val),
                    0.024,
                    0.0,
                    t_val,  # exact normalized position along tail [0..1] for continuous S-wave wagging!
                    PART_TAIL,
                ]
            )
        cur_col += 1

    valid = np.ones((n_rad, n_len), dtype=bool)
    v_shell, i_shell = _grid_to_mesh(pts, norms, valid, wrap_u=True, shrink=0.010, part_override=PART_TAIL)
    t_grid = np.broadcast_to(t[None, :], (n_rad, n_len)).reshape(-1)
    v_shell[:, 7] = t_grid
    return np.asarray(glyphs, dtype=np.float32), v_shell, i_shell, cur_col


def _curve_to_ribbon(
    pts: np.ndarray,
    w_start: float,
    w_end: float,
    phase: float,
    kind: float,
    head_w: float = 1.0,
    vert_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 3D polyline into a camera-facing tapered triangle-strip ribbon."""
    n = len(pts)
    tangents = np.gradient(pts, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=-1, keepdims=True), 1e-6)
    t_vals = np.linspace(0.0, 1.0, n, dtype=np.float32)

    verts = []
    for i in range(n):
        ti = float(t_vals[i])
        # Smooth organic taper from root to needle-fine tip
        wi = w_start * ((1.0 - ti) ** 0.72) + w_end * ti
        p = pts[i]
        tg = tangents[i]
        for sgn in (-1.0, 1.0):
            verts.append(
                [
                    float(p[0]), float(p[1]), float(p[2]),
                    float(tg[0]), float(tg[1]), float(tg[2]),
                    sgn, ti, wi, phase, kind, head_w,
                ]
            )
    indices = []
    for i in range(n - 1):
        b = vert_offset + i * 2
        indices.extend([b, b + 1, b + 3, b, b + 3, b + 2])
    return np.asarray(verts, dtype=np.float32), np.asarray(indices, dtype=np.uint32)


def _build_facial_ribbons() -> tuple[np.ndarray, np.ndarray]:
    """
    Build all crisp glowing 3D tapered feline facial ribbons:
      - Kind 0: Lush curved cheek whiskers emerging cleanly from the whisker pads
      - Kind 1: Bold, dramatic arching superciliary eyebrow whiskers (matching the reference photo!)
      - Kind 2: Crisp glowing feline triangular nose outline (▼), vertical philtrum & cute 'ω' mouth!
      - Kind 3: Subtle expressive eyebrow arch accents hugging above each eye
    """
    all_v = []
    all_i = []
    v_off = 0
    rng = np.random.default_rng(42)

    def _add(pts: np.ndarray, w0: float, w1: float, phase: float, kind: float):
        nonlocal v_off
        v, idx = _curve_to_ribbon(pts, w0, w1, phase, kind, head_w=1.0, vert_offset=v_off)
        all_v.append(v)
        all_i.append(idx)
        v_off += len(v)

    t_lin = np.linspace(0.0, 1.0, 22, dtype=np.float32)

    def _quad_bezier(p0, p1, p2) -> np.ndarray:
        p0 = np.asarray(p0, dtype=np.float32)
        p1 = np.asarray(p1, dtype=np.float32)
        p2 = np.asarray(p2, dtype=np.float32)
        omt = (1.0 - t_lin)[:, None]
        tt = t_lin[:, None]
        return omt * omt * p0 + 2.0 * omt * tt * p1 + tt * tt * p2

    for side in (-1.0, 1.0):
        # 1. Lush curved cheek whiskers (starting cleanly at outer whisker pad, curving forward-outward & gracefully down!)
        whisker_specs = [
            # (x0, y0, z0, length, y_drop, z_sweep, arch_lift)
            (0.112, 1.505, 0.435, 0.36, -0.070, -0.05, 0.14),
            (0.116, 1.498, 0.425, 0.44, -0.105, -0.07, 0.10),
            (0.110, 1.490, 0.442, 0.41, -0.125, -0.03, 0.06),
            (0.118, 1.483, 0.418, 0.47, -0.150, -0.09, 0.03),
            (0.112, 1.475, 0.434, 0.42, -0.165, -0.04, -0.01),
            (0.115, 1.468, 0.415, 0.37, -0.180, -0.08, -0.05),
            (0.108, 1.460, 0.426, 0.32, -0.188, -0.04, -0.09),
            (0.120, 1.492, 0.402, 0.38, -0.115, -0.12, 0.06),
            (0.114, 1.478, 0.400, 0.34, -0.155, -0.12, -0.02),
        ]
        for x0, y0, z0, length, y_drop, z_sweep, arch_lift in whisker_specs:
            p0 = (x0 * side, y0, z0)
            p1 = ((x0 + 0.52 * length) * side, y0 + 0.25 * arch_lift * length + 0.015, z0 + 0.04 + 0.30 * z_sweep)
            p2 = ((x0 + length) * side, y0 + y_drop, z0 + z_sweep)
            _add(_quad_bezier(p0, p1, p2), w0=0.0052, w1=0.0010, phase=float(rng.uniform(0, 6.28)), kind=0.0)

        # 2. BOLD, ICONIC ARCHING EYEBROW WHISKERS (just like the reference photo top-right!)
        brow_whiskers = [
            # (x0, y0, z0, length, y_lift, z_forward, z_end)
            (0.092, 1.678, 0.348, 0.32, 0.24, 0.04, -0.02),
            (0.108, 1.686, 0.338, 0.39, 0.27, 0.04, -0.05),
            (0.122, 1.680, 0.326, 0.37, 0.22, 0.03, -0.07),
            (0.136, 1.670, 0.314, 0.33, 0.17, 0.02, -0.09),
            (0.148, 1.658, 0.302, 0.27, 0.12, 0.01, -0.10),
        ]
        for x0, y0, z0, length, y_lift, z_fwd, z_end in brow_whiskers:
            p0 = (x0 * side, y0, z0)
            p1 = ((x0 + 0.48 * length) * side, y0 + 0.92 * y_lift, z0 + z_fwd)
            p2 = ((x0 + length) * side, y0 + 0.72 * y_lift, z0 + z_end)
            _add(_quad_bezier(p0, p1, p2), w0=0.0062, w1=0.0012, phase=float(rng.uniform(0, 6.28)), kind=1.0)

        # 3. Expressive feline eyebrow ridge arch (gives clear feline brow attitude!)
        brow_arch = _quad_bezier(
            (0.068 * side, 1.662, 0.368),
            (0.135 * side, 1.692, 0.354),
            (0.202 * side, 1.666, 0.302),
        )
        _add(brow_arch, w0=0.0055, w1=0.0020, phase=1.2, kind=3.0)

    # 4. CRISP GLOWING FELINE INVERTED-TRIANGLE CAT NOSE (▼) + PHILTRUM + CUTE 'ω' MOUTH!
    # Top bridge of triangular cat nose
    nose_top = _quad_bezier((-0.034, 1.548, 0.494), (0.0, 1.552, 0.506), (0.034, 1.548, 0.494))
    _add(nose_top, w0=0.0052, w1=0.0052, phase=0.4, kind=2.0)
    # Left & right tapered sides of triangular cat nose meeting at bottom point
    for side in (-1.0, 1.0):
        nose_side = _quad_bezier(
            (0.034 * side, 1.548, 0.494),
            (0.022 * side, 1.531, 0.500),
            (0.0, 1.519, 0.502),
        )
        _add(nose_side, w0=0.0052, w1=0.0044, phase=0.8, kind=2.0)
        # Cute subtle 'ω' feline upper lip curving down and outward under each whisker pad!
        lip = _quad_bezier(
            (0.0, 1.494, 0.486),
            (0.038 * side, 1.472, 0.486),
            (0.088 * side, 1.480, 0.464),
        )
        _add(lip, w0=0.0046, w1=0.0022, phase=1.5, kind=2.0)
    # Short crisp vertical philtrum line connecting bottom of nose to 'ω' mouth!
    philtrum = _quad_bezier((0.0, 1.519, 0.502), (0.0, 1.506, 0.496), (0.0, 1.494, 0.486))
    _add(philtrum, w0=0.0048, w1=0.0044, phase=1.1, kind=2.0)

    return np.vstack(all_v).astype(np.float32), np.concatenate(all_i).astype(np.uint32)


def _build_floor_particles() -> np.ndarray:
    """
    Lush dazzling Matrix reflective floor (matching the bright glowing bottom of the reference photo!):
      - Dense sparkling glowing micro-droplets & bokeh light beads across the wet floor
      - Intense bright glowing halo rim hugging the cat's paws, haunches & tail
      - Vivid bright vertical neon emerald mirror-reflection drips descending below Y = 0
    """
    rng = np.random.default_rng(1337)

    # 1. Dense luminous sparkling micro-droplets carpeting the wet floor
    n_dots = 2200
    radii = np.power(rng.uniform(0.0, 1.0, n_dots), 0.72) * 2.10
    angles = rng.uniform(0.0, 2.0 * np.pi, n_dots)
    x1 = radii * np.cos(angles) * 1.25
    z1 = radii * np.sin(angles) * 0.90 + 0.08
    y1 = rng.uniform(-0.005, 0.020, n_dots)
    dist1 = np.sqrt(x1 * x1 + (z1 - 0.10) ** 2)
    size1 = rng.uniform(0.007, 0.022, n_dots) * (1.25 - 0.35 * np.clip(dist1 / 2.2, 0.0, 1.0))
    phase1 = rng.uniform(0.0, 6.283, n_dots)
    bright1 = np.exp(-dist1 * 0.78) * rng.uniform(0.95, 2.35, n_dots)
    is_streak1 = np.zeros(n_dots, dtype=np.float32)

    # 2. Intense glowing neon puddle rim right beneath the paws & sitting silhouette
    n_rim = 820
    a_r = rng.uniform(0.0, 2.0 * np.pi, n_rim)
    r_r = np.clip(rng.normal(0.45, 0.16, n_rim), 0.05, 1.05)
    x2 = r_r * np.cos(a_r) * 1.05
    z2 = r_r * np.sin(a_r) * 0.92 + 0.14
    y2 = rng.uniform(-0.002, 0.016, n_rim)
    size2 = rng.uniform(0.009, 0.022, n_rim)
    phase2 = rng.uniform(0.0, 6.283, n_rim)
    bright2 = rng.uniform(1.45, 2.85, n_rim)
    is_streak2 = np.zeros(n_rim, dtype=np.float32)

    # 3. Vivid vertical dripping neon mirror-reflection pillars beneath Y = 0 (like the photo bottom!)
    n_streaks = 460
    sx = rng.uniform(-1.15, 1.15, n_streaks)
    sz = rng.uniform(-0.45, 0.82, n_streaks)
    sy = -rng.uniform(0.06, 0.44, n_streaks)
    sdist = np.sqrt(sx * sx + (sz - 0.16) ** 2)
    ssize = rng.uniform(0.012, 0.024, n_streaks)
    sphase = rng.uniform(0.0, 6.283, n_streaks)
    sbright = np.exp(-sdist * 0.85) * rng.uniform(1.45, 3.10, n_streaks)
    is_streak3 = np.ones(n_streaks, dtype=np.float32)

    x = np.concatenate([x1, x2, sx])
    y = np.concatenate([y1, y2, sy])
    z = np.concatenate([z1, z2, sz])
    size = np.concatenate([size1, size2, ssize])
    phase = np.concatenate([phase1, phase2, sphase])
    bright = np.concatenate([bright1, bright2, sbright])
    streak = np.concatenate([is_streak1, is_streak2, is_streak3])
    return np.stack([x, y, z, size, phase, bright, streak], axis=-1).astype(np.float32)


def generate_cat_geometry() -> CatGeometryData:
    """Generate the complete refined True-Feline 3D Matrix cat dataset."""
    all_glyphs = []
    shell_v_list = []
    shell_i_list = []
    vert_offset = 0
    col_cursor = 0
    rng = np.random.default_rng(777)

    def _append_shell(v: np.ndarray, idx: np.ndarray):
        nonlocal vert_offset
        shell_v_list.append(v)
        shell_i_list.append(idx + vert_offset)
        vert_offset += len(v)

    # ------------------------------------------------------------------
    # 1. TORSO + COMPACT NECK + TRUE FELINE HEAD
    # ------------------------------------------------------------------
    def body_center_fn(y_arr: np.ndarray) -> np.ndarray:
        z_c = np.interp(
            y_arr,
            [0.0, 0.32, 0.72, 1.05, 1.32, 1.60, 1.85],
            [-0.16, -0.15, -0.05, 0.12, 0.15, 0.16, 0.12],
        )
        return np.stack([np.zeros_like(y_arr), y_arr, z_c], axis=-1).astype(np.float32)

    y_body = np.linspace(0.022, 1.32, 68, dtype=np.float32)
    y_head = np.linspace(1.335, 1.845, 38, dtype=np.float32)
    y_all = np.concatenate([y_body, y_head])
    n_th_main = 116
    thetas_main = np.linspace(0.0, 2.0 * np.pi, n_th_main, endpoint=False, dtype=np.float32)
    y_stagger_main = rng.uniform(-0.008, 0.008, n_th_main).astype(np.float32)

    # Clean torso+neck+head occlusion shell (separate from front legs so leg gap is razor-clean!)
    pts_shell_main, valid_shell_main = _raymarch_cylindrical_grid(
        sdf_torso_and_head, y_all, thetas_main, body_center_fn, r_max=0.80, n_steps=44
    )
    norm_shell_main = compute_normals(sdf_torso_and_head, pts_shell_main)
    v_main, i_main = _grid_to_mesh(pts_shell_main, norm_shell_main, valid_shell_main, wrap_u=True, shrink=0.015)
    _append_shell(v_main, i_main)

    # Surface Matrix streams on torso + neck + head
    pts_main, valid_main = _raymarch_cylindrical_grid(
        sdf_torso_and_head, y_all, thetas_main, body_center_fn, r_max=0.80, n_steps=46, y_stagger=y_stagger_main
    )
    norm_main = compute_normals(sdf_torso_and_head, pts_main)

    d_legs_at_main = sdf_front_legs(pts_main)
    eye_dist_l = np.linalg.norm((pts_main - EYE_LEFT_CENTER) / np.array([0.080, 0.050, 0.078], dtype=np.float32), axis=-1)
    eye_dist_r = np.linalg.norm((pts_main - EYE_RIGHT_CENTER) / np.array([0.080, 0.050, 0.078], dtype=np.float32), axis=-1)
    not_eye_hole = (eye_dist_l > 0.90) & (eye_dist_r > 0.90)
    # Keep torso streams cleanly behind the front legs so front arms & paws stand out distinctly!
    keep_main = valid_main & not_eye_hole & (d_legs_at_main > -0.004)

    top_rows = y_all[None, :] > 1.77
    odd_cols = (np.arange(n_th_main)[:, None] % 2) == 1
    keep_main &= ~(top_rows & odd_cols)

    head_w_m, breath_w_m = compute_skinning(pts_main)
    part_m = classify_part(pts_main, is_front_leg=False)
    col_ids_m = np.broadcast_to((np.arange(n_th_main, dtype=np.float32) + col_cursor)[:, None], pts_main.shape[:2])
    col_cursor += n_th_main

    is_face = (pts_main[..., 1] > 1.34) & (pts_main[..., 2] > 0.14)
    gsize_m = np.where(is_face, 0.020, 0.027).astype(np.float32)
    gsize_m = np.where(part_m == PART_MUZZLE, 0.0175, gsize_m)
    gsize_m = np.where(part_m == PART_NOSE, 0.0155, gsize_m)

    p_emit = pts_main[keep_main] + norm_main[keep_main] * 0.004
    n_emit = norm_main[keep_main]
    all_glyphs.append(
        np.column_stack(
            [
                p_emit,
                n_emit,
                col_ids_m[keep_main],
                p_emit[:, 1],
                gsize_m[keep_main],
                head_w_m[keep_main],
                breath_w_m[keep_main],
                part_m[keep_main],
            ]
        ).astype(np.float32)
    )

    # ------------------------------------------------------------------
    # 2. DISTINCT STRAIGHT FRONT LEGS & PROMINENT SCULPTED PAWS
    # ------------------------------------------------------------------
    y_leg = np.linspace(0.010, 1.06, 56, dtype=np.float32)
    n_th_leg = 40
    thetas_leg = np.linspace(0.0, 2.0 * np.pi, n_th_leg, endpoint=False, dtype=np.float32)
    y_stagger_leg = rng.uniform(-0.0065, 0.0065, n_th_leg).astype(np.float32)

    for side in (-1.0, 1.0):
        def leg_center_fn(y_arr: np.ndarray, s: float = side) -> np.ndarray:
            x_c = np.full_like(y_arr, 0.152 * s)
            z_c = np.interp(y_arr, [0.0, 0.11, 1.06], [0.382, 0.295, 0.235])
            return np.stack([x_c, y_arr, z_c], axis=-1).astype(np.float32)

        def single_leg(p: np.ndarray, s: float = side) -> np.ndarray:
            return sdf_single_front_leg(p, s)

        pts_l, valid_l = _raymarch_cylindrical_grid(
            single_leg, y_leg, thetas_leg, leg_center_fn, r_max=0.32, n_steps=38, y_stagger=y_stagger_leg
        )
        norm_l = compute_normals(single_leg, pts_l)

        pts_l_clean, valid_l_clean = _raymarch_cylindrical_grid(
            single_leg, y_leg, thetas_leg, leg_center_fn, r_max=0.32, n_steps=34
        )
        norm_l_clean = compute_normals(single_leg, pts_l_clean)
        v_l, i_l = _grid_to_mesh(pts_l_clean, norm_l_clean, valid_l_clean, wrap_u=True, shrink=0.011, part_override=PART_LEG_FRONT)
        _append_shell(v_l, i_l)

        # Keep entire front arm & paw surface cleanly visible right up to the chest merge!
        d_torso_at_leg = sdf_torso_and_head(pts_l)
        keep_l = valid_l & (d_torso_at_leg > -0.028)

        hw_l, bw_l = compute_skinning(pts_l)
        part_l = classify_part(pts_l, is_front_leg=True)
        col_l = np.broadcast_to((np.arange(n_th_leg, dtype=np.float32) + col_cursor)[:, None], pts_l.shape[:2])
        col_cursor += n_th_leg

        p_emit = pts_l[keep_l] + norm_l[keep_l] * 0.004
        n_emit = norm_l[keep_l]
        gsize_l = np.where(part_l[keep_l] == PART_PAW, 0.0235, 0.0260).astype(np.float32)

        all_glyphs.append(
            np.column_stack(
                [
                    p_emit,
                    n_emit,
                    col_l[keep_l],
                    p_emit[:, 1],
                    gsize_l,
                    hw_l[keep_l],
                    bw_l[keep_l],
                    part_l[keep_l],
                ]
            ).astype(np.float32)
        )

    # ------------------------------------------------------------------
    # 3. TRUE FELINE TRIANGULAR EARS & LONG SWAYING S-CURVED TAIL
    # ------------------------------------------------------------------
    for side in (-1.0, 1.0):
        g_ear, v_ear, i_ear, col_cursor = _build_ear(side, col_cursor)
        all_glyphs.append(g_ear)
        _append_shell(v_ear, i_ear)

    g_tail, v_tail, i_tail, col_cursor = _build_tail(col_cursor)
    all_glyphs.append(g_tail)
    _append_shell(v_tail, i_tail)

    # ------------------------------------------------------------------
    # 4. CRISP FRONTAL MUZZLE/NOSE & SCULPTED MULTI-TOE PAW TOP DETAILS
    # ------------------------------------------------------------------
    mx_vals = np.linspace(-0.15, 0.15, 22, dtype=np.float32)
    my_vals = np.linspace(1.40, 1.66, 22, dtype=np.float32)
    MX, MY = np.meshgrid(mx_vals, my_vals, indexing="ij")
    z_scan = np.linspace(0.56, 0.28, 30, dtype=np.float32)
    hit_z = np.full_like(MX, -1.0)
    prev_z = np.full_like(MX, 0.56)
    prev_dm = sdf_torso_and_head(np.stack([MX, MY, prev_z], axis=-1))
    found_m = np.zeros(MX.shape, dtype=bool)
    for zv in z_scan[1:]:
        pm = np.stack([MX, MY, np.full_like(MX, zv)], axis=-1)
        dm = sdf_torso_and_head(pm)
        cr = (~found_m) & (dm <= 0.0)
        if np.any(cr):
            t = np.clip(prev_dm / np.maximum(prev_dm - dm, 1e-6), 0.0, 1.0)
            hit_z = np.where(cr, prev_z + t * (zv - prev_z), hit_z)
            found_m |= cr
        prev_z = np.where(~found_m, zv, prev_z)
        prev_dm = np.where(~found_m, dm, prev_dm)

    pts_muz = np.stack([MX, MY, hit_z], axis=-1)
    eye_dl = np.linalg.norm((pts_muz - EYE_LEFT_CENTER) / np.array([0.082, 0.054, 0.08], dtype=np.float32), axis=-1)
    eye_dr = np.linalg.norm((pts_muz - EYE_RIGHT_CENTER) / np.array([0.082, 0.054, 0.08], dtype=np.float32), axis=-1)
    ok_muz = found_m & (hit_z > 0.35) & (eye_dl > 1.0) & (eye_dr > 1.0)
    if np.any(ok_muz):
        pm_v = pts_muz[ok_muz]
        nm_v = compute_normals(sdf_torso_and_head, pm_v)
        pm_v = pm_v + nm_v * 0.004
        hw_mz, bw_mz = compute_skinning(pm_v)
        part_mz = classify_part(pm_v)
        col_mz = np.broadcast_to((np.arange(len(mx_vals), dtype=np.float32) + col_cursor)[:, None], MX.shape)[ok_muz]
        col_cursor += len(mx_vals)
        sz_mz = np.where(part_mz == PART_NOSE, 0.015, 0.017).astype(np.float32)
        all_glyphs.append(
            np.column_stack([pm_v, nm_v, col_mz, pm_v[:, 1], sz_mz, hw_mz, bw_mz, part_mz]).astype(np.float32)
        )

    # Dense glowing Matrix detail wrapping over the top & toes of BOTH front paws!
    for side in (-1.0, 1.0):
        px_vals = np.linspace(0.148 * side - 0.115, 0.148 * side + 0.115, 16, dtype=np.float32)
        pz_vals = np.linspace(0.29, 0.54, 16, dtype=np.float32)
        PX, PZ = np.meshgrid(px_vals, pz_vals, indexing="ij")
        y_scan = np.linspace(0.18, 0.008, 24, dtype=np.float32)
        hit_y = np.full_like(PX, -1.0)
        prev_y = np.full_like(PX, 0.18)
        prev_dp = sdf_single_front_leg(np.stack([PX, prev_y, PZ], axis=-1), side)
        found_p = np.zeros(PX.shape, dtype=bool)
        for yv in y_scan[1:]:
            pp = np.stack([PX, np.full_like(PX, yv), PZ], axis=-1)
            dp = sdf_single_front_leg(pp, side)
            cr = (~found_p) & (dp <= 0.0)
            if np.any(cr):
                t = np.clip(prev_dp / np.maximum(prev_dp - dp, 1e-6), 0.0, 1.0)
                hit_y = np.where(cr, prev_y + t * (yv - prev_y), hit_y)
                found_p |= cr
            prev_y = np.where(~found_p, yv, prev_y)
            prev_dp = np.where(~found_p, dp, prev_dp)
        pts_paw = np.stack([PX, hit_y, PZ], axis=-1)
        ok_paw = found_p & (hit_y > 0.014) & (hit_y < 0.155)
        if np.any(ok_paw):
            pp_v = pts_paw[ok_paw]
            np_v = compute_normals(lambda q, s=side: sdf_single_front_leg(q, s), pp_v)
            pp_v = pp_v + np_v * 0.004
            col_p = np.broadcast_to((np.arange(len(px_vals), dtype=np.float32) + col_cursor)[:, None], PX.shape)[ok_paw]
            col_cursor += len(px_vals)
            all_glyphs.append(
                np.column_stack(
                    [
                        pp_v,
                        np_v,
                        col_p,
                        pp_v[:, 1] + pp_v[:, 2] * 0.55,
                        np.full(len(pp_v), 0.021, dtype=np.float32),
                        np.zeros(len(pp_v), dtype=np.float32),
                        np.zeros(len(pp_v), dtype=np.float32),
                        np.full(len(pp_v), PART_PAW, dtype=np.float32),
                    ]
                ).astype(np.float32)
            )

    ribbon_verts, ribbon_indices = _build_facial_ribbons()
    floor_particles = _build_floor_particles()

    return CatGeometryData(
        glyphs=np.vstack(all_glyphs).astype(np.float32),
        shell_verts=np.vstack(shell_v_list).astype(np.float32),
        shell_indices=np.concatenate(shell_i_list).astype(np.uint32),
        ribbon_verts=ribbon_verts,
        ribbon_indices=ribbon_indices,
        floor_particles=floor_particles,
    )
