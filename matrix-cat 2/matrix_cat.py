"""
Interactive 3D Matrix Cat — Python + ModernGL + Pygame.

A sitting holographic feline sculpted from living Matrix digital rain:
  - True domestic cat anatomy: broad equilateral triangular ears, wide cheekbones,
    crisp glowing feline nose (▼) & mouth (ω), predatory almond eyes with tall
    vertical slit pupils, bold arching eyebrow whiskers & lush cheek whiskers.
  - Distinct straight front legs with multi-toed glowing paws, tucked hind legs,
    and a long plush S-curved tail continuously swaying in an endless wave.
  - Blazing illuminated reflective Matrix floor with neon paw-contact puddles,
    sparkling droplets, and vivid vertical mirror-reflection streaks.
  - Responsive, DPI-aware centered startup window that always fits comfortably
    inside the desktop work area so the title bar & close button are always reachable.

Controls:
  - Move mouse : Cat's eyes & head smoothly turn to follow your cursor
  - Left Click : Trigger a playful blink + pupil dilation
  - Space      : Toggle autonomous gaze-roam demo mode
  - C          : Cycle Matrix color tint (Emerald-Cyan / Pure Matrix / Cyber Aqua)
  - F          : Toggle Fullscreen
  - Esc / Q    : Quit
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import random
import sys
import time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import moderngl
import pygame

import cat_geometry as geo
import shaders as sh


MATRIX_CHARS = (
    "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀ"
    "ﾁﾂﾃﾄﾅﾆﾇﾈﾉﾊﾋﾌﾍﾎﾏﾐ"
    "ﾑﾒﾓﾔﾕﾖﾗﾘﾙﾚﾛﾜﾝｦｧｨ"
    "0123456789:=*+-<"
)


def _enable_dpi_awareness():
    """Ensure crisp native coordinates on Windows HiDPI displays so windows don't scale off-screen."""
    if sys.platform != "win32":
        return
    try:
        # Per-monitor DPI aware v2 (-4) or v1 (-3) fallback to SetProcessDPIAware
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _compute_responsive_window_size() -> tuple[int, int]:
    """
    Query the usable screen work area (excluding taskbar) and size the startup
    window comfortably (~76% of usable height) so the title bar & X close button
    are ALWAYS easily reachable on any monitor or DPI scaling!
    """
    work_w, work_h = 1280, 900
    if sys.platform == "win32":
        try:
            class RECT(ctypes.Structure):
                _fields_ = [
                    ("left", ctypes.c_long),
                    ("top", ctypes.c_long),
                    ("right", ctypes.c_long),
                    ("bottom", ctypes.c_long),
                ]

            rect = RECT()
            SPI_GETWORKAREA = 0x0030
            if ctypes.windll.user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(rect), 0):
                work_w = max(640, rect.right - rect.left)
                work_h = max(480, rect.bottom - rect.top)
        except Exception:
            pass
    else:
        try:
            info = pygame.display.Info()
            if info.current_w > 0 and info.current_h > 0:
                work_w, work_h = info.current_w, info.current_h
        except Exception:
            pass

    # Comfortable portrait-ish frame leaving ~12% margin above & below (title bar always reachable!)
    target_h = int(min(max(520, work_h * 0.76), 780))
    target_w = int(min(target_h * 0.86, work_w * 0.82))
    return max(440, target_w), max(500, target_h)


def _find_matrix_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\YuGothB.ttc",
        r"C:\Windows\Fonts\msgothic.ttc",
        r"C:\Windows\Fonts\YuGothM.ttc",
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\consolab.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default()


def build_glyph_atlas(cell_px: int = 64) -> np.ndarray:
    grid = 8
    size = grid * cell_px
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    font = _find_matrix_font(int(cell_px * 0.76))

    for i, ch in enumerate(MATRIX_CHARS[:64]):
        gx = i % grid
        gy = i // grid
        cx = gx * cell_px + cell_px * 0.5
        cy = gy * cell_px + cell_px * 0.5
        try:
            bbox = draw.textbbox((0, 0), ch, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            draw.text((cx - tw * 0.5 - bbox[0], cy - th * 0.5 - bbox[1]), ch, fill=255, font=font)
        except Exception:
            draw.text((gx * cell_px + 8, gy * cell_px + 8), ch, fill=255, font=font)

    return np.asarray(img, dtype=np.uint8)[::-1, :].copy()


def _mat_perspective(fov_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _mat_look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = target - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, up)
    r = r / np.linalg.norm(r)
    u = np.cross(r, f)

    m = np.eye(4, dtype=np.float32)
    m[0, :3] = r
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(r, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m, r.astype(np.float32), u.astype(np.float32)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]], dtype=np.float32)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)


def _build_background_rain(n_cols: int = 86, rows_per_col: int = 20) -> np.ndarray:
    rng = np.random.default_rng(2026)
    instances = []
    for i in range(n_cols):
        x = float(rng.uniform(-2.6, 2.6))
        z = float(rng.uniform(-3.6, 0.10))
        if abs(x) < 0.98 and z > -1.05:
            z = float(rng.uniform(-3.4, -1.25))
        y_off = float(rng.uniform(0.0, 4.6))
        speed = float(rng.uniform(0.50, 1.35))
        scale = float(rng.uniform(0.036, 0.058)) * (1.0 + max(0.0, -z) * 0.07)
        seed = float(i * 1.731 + rng.uniform(0.0, 10.0))
        for r in range(rows_per_col):
            instances.append([x, y_off, z, speed, float(r), seed, scale])
    return np.asarray(instances, dtype=np.float32)


def _get_global_mouse_norm(window_w: int, window_h: int) -> tuple[float, float, bool]:
    """Track cursor seamlessly both inside the window and across the desktop on Windows."""
    if sys.platform == "win32":
        try:
            wm_info = pygame.display.get_wm_info()
            hwnd = wm_info.get("window")
            if hwnd:
                class POINT(ctypes.Structure):
                    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

                class RECT(ctypes.Structure):
                    _fields_ = [
                        ("left", ctypes.c_long),
                        ("top", ctypes.c_long),
                        ("right", ctypes.c_long),
                        ("bottom", ctypes.c_long),
                    ]

                pt = POINT()
                rect = RECT()
                ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
                ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect))
                rw = max(1, rect.right - rect.left)
                rh = max(1, rect.bottom - rect.top)
                cx = rect.left + rw * 0.5
                cy = rect.top + rh * 0.36
                mx = (pt.x - cx) / (rw * 0.5)
                my = -(pt.y - cy) / (rh * 0.5)
                inside = (rect.left <= pt.x <= rect.right) and (rect.top <= pt.y <= rect.bottom)
                return float(np.clip(mx, -1.6, 1.6)), float(np.clip(my, -1.4, 1.4)), inside
        except Exception:
            pass

    px, py = pygame.mouse.get_pos()
    mx = (px - window_w * 0.5) / max(1.0, window_w * 0.5)
    my = -(py - window_h * 0.36) / max(1.0, window_h * 0.5)
    inside = pygame.mouse.get_focused() != 0
    return float(np.clip(mx, -1.2, 1.2)), float(np.clip(my, -1.2, 1.2)), inside


class MatrixCatRenderer:
    """High-FPS ModernGL HDR renderer for the 3D interactive True-Feline Matrix Cat."""

    def __init__(self, ctx: moderngl.Context, width: int, height: int):
        self.ctx = ctx
        self.width = width
        self.height = height
        self.palette = 0

        # Base camera anchor (dynamically adapts to any window aspect ratio!)
        self.cam_pos = np.array([-0.06, 1.06, 4.05], dtype=np.float32)
        self.cam_target = np.array([-0.06, 0.90, 0.06], dtype=np.float32)
        self.cam_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.body_base_yaw = math.radians(24.0)
        self.body_rot = _rot_y(self.body_base_yaw)

        self.cat_data = geo.generate_cat_geometry()
        atlas_arr = build_glyph_atlas(64)
        self.atlas_tex = ctx.texture(atlas_arr.shape[::-1], 1, atlas_arr.tobytes())
        self.atlas_tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.atlas_tex.build_mipmaps()

        # Compile shaders
        self.prog_shell = ctx.program(vertex_shader=sh.SHELL_VERT, fragment_shader=sh.SHELL_FRAG)
        self.prog_glyph = ctx.program(vertex_shader=sh.GLYPH_VERT, fragment_shader=sh.GLYPH_FRAG)
        self.prog_eye = ctx.program(vertex_shader=sh.EYE_VERT, fragment_shader=sh.EYE_FRAG)
        self.prog_ribbon = ctx.program(vertex_shader=sh.RIBBON_VERT, fragment_shader=sh.RIBBON_FRAG)
        self.prog_floor_plane = ctx.program(vertex_shader=sh.FLOOR_PLANE_VERT, fragment_shader=sh.FLOOR_PLANE_FRAG)
        self.prog_floor = ctx.program(vertex_shader=sh.FLOOR_VERT, fragment_shader=sh.FLOOR_FRAG)
        self.prog_rain = ctx.program(vertex_shader=sh.RAIN_VERT, fragment_shader=sh.RAIN_FRAG)
        self.prog_cursor = ctx.program(vertex_shader=sh.CURSOR_VERT, fragment_shader=sh.CURSOR_FRAG)
        self.prog_bright = ctx.program(vertex_shader=sh.FULLSCREEN_VERT, fragment_shader=sh.BRIGHT_FRAG)
        self.prog_blur = ctx.program(vertex_shader=sh.FULLSCREEN_VERT, fragment_shader=sh.BLUR_FRAG)
        self.prog_comp = ctx.program(vertex_shader=sh.FULLSCREEN_VERT, fragment_shader=sh.COMPOSITE_FRAG)

        quad_centered = np.array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        quad_ndc = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.vbo_quad_c = ctx.buffer(quad_centered.tobytes())
        self.vbo_quad_ndc = ctx.buffer(quad_ndc.tobytes())

        # 1. Dark inner occlusion shell VAO
        self.vbo_shell = ctx.buffer(self.cat_data.shell_verts.tobytes())
        self.ibo_shell = ctx.buffer(self.cat_data.shell_indices.tobytes())
        self.vao_shell = ctx.vertex_array(
            self.prog_shell,
            [(self.vbo_shell, "3f 3f 1f 1f 1f", "in_pos", "in_norm", "in_head_w", "in_breath_w", "in_part_id")],
            index_buffer=self.ibo_shell,
        )

        # 2. Instanced 3D Matrix Cat Glyph Stream VAO
        self.num_glyphs = len(self.cat_data.glyphs)
        self.vbo_glyphs = ctx.buffer(self.cat_data.glyphs.tobytes())
        self.vao_glyphs = ctx.vertex_array(
            self.prog_glyph,
            [
                (self.vbo_quad_c, "2f", "in_quad"),
                (
                    self.vbo_glyphs,
                    "3f 3f 1f 1f 1f 1f 1f 1f /i",
                    "in_pos",
                    "in_norm",
                    "in_col_id",
                    "in_stream_v",
                    "in_size",
                    "in_head_w",
                    "in_breath_w",
                    "in_part_id",
                ),
            ],
        )

        # 3. Expressive predatory feline almond eyes VAO
        self.vao_eye = ctx.vertex_array(self.prog_eye, [(self.vbo_quad_ndc, "2f", "in_quad")])
        self.eye_frames = []
        for side, center in [(-1.0, geo.EYE_LEFT_CENTER), (1.0, geo.EYE_RIGHT_CENTER)]:
            ry = _rot_y(math.radians(geo.EYE_YAW_DEG * side))
            rz = _rot_z(math.radians(-geo.EYE_TILT_DEG * side))
            self.eye_frames.append((side, center, (ry @ rz).astype(np.float32)))

        # 4. Tapered 3D glowing ribbons VAO (cheek whiskers, bold eyebrows, nose ▼ & mouth ω!)
        self.vbo_ribbons = ctx.buffer(self.cat_data.ribbon_verts.tobytes())
        self.ibo_ribbons = ctx.buffer(self.cat_data.ribbon_indices.tobytes())
        self.vao_ribbons = ctx.vertex_array(
            self.prog_ribbon,
            [
                (
                    self.vbo_ribbons,
                    "3f 3f 1f 1f 1f 1f 1f 1f",
                    "in_pos",
                    "in_tangent",
                    "in_side_sign",
                    "in_t",
                    "in_width",
                    "in_phase",
                    "in_kind",
                    "in_head_w",
                )
            ],
            index_buffer=self.ibo_ribbons,
        )

        # 5A. Blazing Luminous Matrix Floor Plane VAO
        self.vao_floor_plane = ctx.vertex_array(self.prog_floor_plane, [(self.vbo_quad_ndc, "2f", "in_pos")])

        # 5B. Sparkling Floor Droplets & Vertical Mirror Reflection Streaks VAO
        self.num_floor = len(self.cat_data.floor_particles)
        self.vbo_floor = ctx.buffer(self.cat_data.floor_particles.tobytes())
        self.vao_floor = ctx.vertex_array(
            self.prog_floor,
            [
                (self.vbo_quad_c, "2f", "in_quad"),
                (
                    self.vbo_floor,
                    "3f 1f 1f 1f 1f /i",
                    "in_pos",
                    "in_size",
                    "in_phase",
                    "in_bright",
                    "in_is_streak",
                ),
            ],
        )

        # 6. 3D Background Matrix Rain VAO
        rain_data = _build_background_rain()
        self.num_rain = len(rain_data)
        self.vbo_rain = ctx.buffer(rain_data.tobytes())
        self.vao_rain = ctx.vertex_array(
            self.prog_rain,
            [
                (self.vbo_quad_c, "2f", "in_quad"),
                (
                    self.vbo_rain,
                    "3f 1f 1f 1f 1f /i",
                    "in_col_pos",
                    "in_speed",
                    "in_row",
                    "in_seed",
                    "in_scale",
                ),
            ],
        )

        # 7. Cursor Firefly & Post-Processing VAOs
        self.vao_cursor = ctx.vertex_array(self.prog_cursor, [(self.vbo_quad_ndc, "2f", "in_pos")])
        self.vao_bright = ctx.vertex_array(self.prog_bright, [(self.vbo_quad_ndc, "2f", "in_pos")])
        self.vao_blur = ctx.vertex_array(self.prog_blur, [(self.vbo_quad_ndc, "2f", "in_pos")])
        self.vao_comp = ctx.vertex_array(self.prog_comp, [(self.vbo_quad_ndc, "2f", "in_pos")])

        self._init_framebuffers(width, height)

        # Kinematics & Living Idle State
        self.head_yaw = 0.25
        self.head_pitch = 0.0
        self.head_roll = 0.0
        self.eye_gaze_x = 0.0
        self.eye_gaze_y = 0.0
        self.pupil_dilation = 0.22

        self.blink_timer = 2.8
        self.blink_phase = -1.0
        self.blink_value = 0.0
        self.auto_roam = False
        self.prev_mouse = (0.0, 0.0)
        self.mouse_energy = 0.0

    def _init_framebuffers(self, w: int, h: int):
        w = max(16, w)
        h = max(16, h)
        self.width = w
        self.height = h

        for name in (
            "fbo_scene", "tex_scene", "rb_depth",
            "fbo_b1a", "tex_b1a", "fbo_b1b", "tex_b1b",
            "fbo_b2a", "tex_b2a", "fbo_b2b", "tex_b2b",
        ):
            obj = getattr(self, name, None)
            if obj is not None:
                obj.release()

        self.tex_scene = self.ctx.texture((w, h), 4, dtype="f2")
        self.tex_scene.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.tex_scene.repeat_x = False
        self.tex_scene.repeat_y = False
        self.rb_depth = self.ctx.depth_renderbuffer((w, h))
        self.fbo_scene = self.ctx.framebuffer([self.tex_scene], self.rb_depth)

        w1, h1 = max(8, w // 2), max(8, h // 2)
        self.tex_b1a = self.ctx.texture((w1, h1), 4, dtype="f2")
        self.tex_b1b = self.ctx.texture((w1, h1), 4, dtype="f2")
        for t in (self.tex_b1a, self.tex_b1b):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = False
            t.repeat_y = False
        self.fbo_b1a = self.ctx.framebuffer([self.tex_b1a])
        self.fbo_b1b = self.ctx.framebuffer([self.tex_b1b])

        w2, h2 = max(8, w // 6), max(8, h // 6)
        self.tex_b2a = self.ctx.texture((w2, h2), 4, dtype="f2")
        self.tex_b2b = self.ctx.texture((w2, h2), 4, dtype="f2")
        for t in (self.tex_b2a, self.tex_b2b):
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = False
            t.repeat_y = False
        self.fbo_b2a = self.ctx.framebuffer([self.tex_b2a])
        self.fbo_b2b = self.ctx.framebuffer([self.tex_b2b])

    def resize(self, width: int, height: int):
        if width > 0 and height > 0 and (width != self.width or height != self.height):
            self._init_framebuffers(width, height)

    def trigger_blink(self):
        if self.blink_phase < 0.0:
            self.blink_phase = 0.0
        self.mouse_energy = min(1.0, self.mouse_energy + 0.65)

    def update(self, dt: float, elapsed: float, mx: float, my: float, snap: bool = False):
        dt = min(dt, 0.05)

        if self.auto_roam:
            mx = math.sin(elapsed * 0.72) * 0.85 + 0.18 * math.sin(elapsed * 1.9)
            my = math.sin(elapsed * 0.51 + 0.6) * 0.55

        speed = math.hypot(mx - self.prev_mouse[0], my - self.prev_mouse[1]) / max(dt, 1e-3)
        self.prev_mouse = (mx, my)
        self.mouse_energy = max(0.0, self.mouse_energy - dt * 0.9)
        self.mouse_energy = min(1.0, self.mouse_energy + min(speed * 0.12, 0.5) * dt * 3.0)

        target_world_yaw = math.radians(np.clip(mx * 48.0, -52.0, 56.0))
        target_pitch = math.radians(np.clip(my * 30.0, -25.0, 32.0))
        target_rel_yaw = float(np.clip(
            target_world_yaw - self.body_base_yaw,
            math.radians(-68.0),
            math.radians(52.0),
        ))

        idle_sway_yaw = math.sin(elapsed * 0.65) * 0.025
        idle_sway_pitch = math.sin(elapsed * 0.92 + 1.1) * 0.020
        target_roll = -mx * math.radians(8.0) + math.sin(elapsed * 0.55) * math.radians(1.8)

        if snap:
            self.head_yaw = target_rel_yaw
            self.head_pitch = target_pitch
            self.head_roll = target_roll
        else:
            k_head = 1.0 - math.exp(-7.5 * dt)
            self.head_yaw += (target_rel_yaw + idle_sway_yaw - self.head_yaw) * k_head
            self.head_pitch += (target_pitch + idle_sway_pitch - self.head_pitch) * k_head
            self.head_roll += (target_roll - self.head_roll) * (1.0 - math.exp(-5.5 * dt))

        yaw_lead = (target_rel_yaw - self.head_yaw) * 2.1 + mx * 0.36
        pitch_lead = (target_pitch - self.head_pitch) * 2.2 + my * 0.32
        target_ex = float(np.clip(yaw_lead, -0.82, 0.82))
        target_ey = float(np.clip(pitch_lead, -0.68, 0.68))

        if snap:
            self.eye_gaze_x = target_ex
            self.eye_gaze_y = target_ey
        else:
            k_eye = 1.0 - math.exp(-18.0 * dt)
            self.eye_gaze_x += (target_ex - self.eye_gaze_x) * k_eye
            self.eye_gaze_y += (target_ey - self.eye_gaze_y) * k_eye

        dist_face = math.hypot(mx, my)
        proximity = max(0.0, 1.0 - dist_face * 0.9)
        target_dil = 0.16 + 0.15 * proximity + 0.08 * self.mouse_energy
        self.pupil_dilation += (target_dil - self.pupil_dilation) * (1.0 - math.exp(-4.5 * dt))

        if not snap:
            if self.blink_phase >= 0.0:
                self.blink_phase += dt / 0.24
                if self.blink_phase >= 1.0:
                    self.blink_phase = -1.0
                    self.blink_value = 0.0
                    self.blink_timer = random.uniform(2.8, 5.8)
                else:
                    self.blink_value = math.sin(self.blink_phase * math.pi) ** 1.4
            else:
                self.blink_timer -= dt
                if self.blink_timer <= 0.0:
                    self.blink_phase = 0.0
        else:
            self.blink_value = 0.0

    def _compute_responsive_camera(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Keep the entire cat (tail, ears, whiskers, glowing floor) cleanly framed at ANY window size/aspect."""
        aspect = self.width / max(1.0, float(self.height))
        # Pull camera slightly back if the user drags the window very narrow so tail & whiskers never clip!
        narrow_boost = max(0.0, (0.82 - aspect) * 2.2)
        cam_pos = np.array([-0.08, 1.04, 4.18 + narrow_boost], dtype=np.float32)
        cam_target = np.array([-0.08, 0.88, 0.05], dtype=np.float32)
        proj = _mat_perspective(35.0, aspect, 0.1, 30.0)
        view, cam_right, cam_up = _mat_look_at(cam_pos, cam_target, self.cam_up)
        return cam_pos, proj, view, cam_right, cam_up

    def _set_common_skin_uniforms(
        self, prog: moderngl.Program, cam_pos: np.ndarray, view: np.ndarray, proj: np.ndarray, elapsed: float, reflect: float
    ):
        head_rot = (_rot_y(self.head_yaw) @ _rot_x(self.head_pitch) @ _rot_z(self.head_roll)).astype(np.float32)
        if "u_view" in prog:
            prog["u_view"].write(view.T.astype(np.float32).tobytes())
        if "u_proj" in prog:
            prog["u_proj"].write(proj.T.astype(np.float32).tobytes())
        if "u_cam_pos" in prog:
            prog["u_cam_pos"].value = tuple(cam_pos.tolist())
        if "u_head_pivot" in prog:
            prog["u_head_pivot"].value = tuple(geo.HEAD_PIVOT.tolist())
        if "u_head_rot" in prog:
            prog["u_head_rot"].write(head_rot.T.tobytes())
        if "u_body_rot" in prog:
            prog["u_body_rot"].write(self.body_rot.T.tobytes())
        if "u_torso_yaw" in prog:
            prog["u_torso_yaw"].value = float(self.head_yaw)
        if "u_time" in prog:
            prog["u_time"].value = float(elapsed)
        if "u_reflect" in prog:
            prog["u_reflect"].value = float(reflect)

    def render(
        self,
        elapsed: float,
        cursor_ndc: tuple[float, float] = (0.0, 0.0),
        cursor_active: float = 0.0,
        target_fbo: moderngl.Framebuffer | None = None,
    ):
        ctx = self.ctx
        aspect = self.width / max(1.0, float(self.height))
        cam_pos, proj, view, cam_right, cam_up = self._compute_responsive_camera()

        self.atlas_tex.use(location=0)

        # =====================================================================
        # PASS 1: Render HDR 3D Scene into fbo_scene
        # =====================================================================
        self.fbo_scene.use()
        self.fbo_scene.depth_mask = True
        ctx.viewport = (0, 0, self.width, self.height)
        ctx.clear(0.0, 0.002, 0.001, 1.0)
        ctx.enable(moderngl.DEPTH_TEST)

        # 1A. 3D Background Matrix Digital Rain (Depth Write OFF)
        self.fbo_scene.depth_mask = False
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        self.prog_rain["u_view"].write(view.T.tobytes())
        self.prog_rain["u_proj"].write(proj.T.tobytes())
        self.prog_rain["u_cam_right"].value = tuple(cam_right.tolist())
        self.prog_rain["u_cam_up"].value = tuple(cam_up.tolist())
        self.prog_rain["u_time"].value = float(elapsed)
        self.prog_rain["u_palette"].value = self.palette
        self.prog_rain["u_atlas"].value = 0
        self.vao_rain.render(moderngl.TRIANGLE_STRIP, instances=self.num_rain)

        # 1B. Dark Obsidian Holographic Inner Occlusion Shell (Depth Write ON!)
        ctx.disable(moderngl.BLEND)
        self.fbo_scene.depth_mask = True
        self._set_common_skin_uniforms(self.prog_shell, cam_pos, view, proj, elapsed, reflect=0.0)
        if "u_palette" in self.prog_shell:
            self.prog_shell["u_palette"].value = self.palette
        self.vao_shell.render(moderngl.TRIANGLES)

        # 1C. Blazing Illuminated Reflective Matrix Floor Plane (Additive, Depth Write OFF!)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        self.fbo_scene.depth_mask = False
        self.prog_floor_plane["u_view"].write(view.T.tobytes())
        self.prog_floor_plane["u_proj"].write(proj.T.tobytes())
        self.prog_floor_plane["u_time"].value = float(elapsed)
        self.prog_floor_plane["u_body_rot"].write(self.body_rot.T.tobytes())
        self.prog_floor_plane["u_palette"].value = self.palette
        self.vao_floor_plane.render(moderngl.TRIANGLE_STRIP)

        # 1D. Predatory Feline Almond Eyes + Vertical Slit Pupils
        ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self._set_common_skin_uniforms(self.prog_eye, cam_pos, view, proj, elapsed, reflect=0.0)
        self.prog_eye["u_gaze"].value = (float(self.eye_gaze_x), float(self.eye_gaze_y))
        self.prog_eye["u_blink"].value = float(self.blink_value)
        self.prog_eye["u_dilation"].value = float(self.pupil_dilation)
        self.prog_eye["u_palette"].value = self.palette
        for side, center, frame in self.eye_frames:
            self.prog_eye["u_eye_center"].value = tuple(center.tolist())
            self.prog_eye["u_eye_frame"].write(frame.T.tobytes())
            self.prog_eye["u_eye_side"].value = float(side)
            self.vao_eye.render(moderngl.TRIANGLE_STRIP)

        # 1E. Living Matrix Glyph Streams Flowing Down the Cat's 3D Surface
        ctx.blend_func = (moderngl.ONE, moderngl.ONE)
        self._set_common_skin_uniforms(self.prog_glyph, cam_pos, view, proj, elapsed, reflect=0.0)
        self.prog_glyph["u_cam_right"].value = tuple(cam_right.tolist())
        self.prog_glyph["u_cam_up"].value = tuple(cam_up.tolist())
        self.prog_glyph["u_palette"].value = self.palette
        self.prog_glyph["u_atlas"].value = 0
        self.vao_glyphs.render(moderngl.TRIANGLE_STRIP, instances=self.num_glyphs)

        # 1F. Vivid Mirrored Reflection Below Floor (Paws, Legs & Lower Tail mirrored across Y=0!)
        self._set_common_skin_uniforms(self.prog_glyph, cam_pos, view, proj, elapsed, reflect=1.0)
        self.vao_glyphs.render(moderngl.TRIANGLE_STRIP, instances=self.num_glyphs)

        # 1G. Dense Sparkling Floor Droplets & Bright Vertical Reflection Pillars
        self.prog_floor["u_view"].write(view.T.tobytes())
        self.prog_floor["u_proj"].write(proj.T.tobytes())
        self.prog_floor["u_cam_right"].value = tuple(cam_right.tolist())
        self.prog_floor["u_cam_up"].value = tuple(cam_up.tolist())
        self.prog_floor["u_time"].value = float(elapsed)
        self.prog_floor["u_palette"].value = self.palette
        self.vao_floor.render(moderngl.TRIANGLE_STRIP, instances=self.num_floor)

        # 1H. Tapered 3D Glowing Ribbons (Cheek Whiskers, Bold Eyebrows, Cat Nose ▼ & Mouth ω!)
        self._set_common_skin_uniforms(self.prog_ribbon, cam_pos, view, proj, elapsed, reflect=0.0)
        self.prog_ribbon["u_palette"].value = self.palette
        self.vao_ribbons.render(moderngl.TRIANGLES)

        # 1I. Subtle Digital Mouse Cursor Firefly Wisp
        if cursor_active > 0.01:
            ctx.disable(moderngl.DEPTH_TEST)
            self.prog_cursor["u_cursor_ndc"].value = cursor_ndc
            radius_y = 0.042
            self.prog_cursor["u_aspect_scale"].value = (radius_y / aspect, radius_y)
            self.prog_cursor["u_time"].value = float(elapsed)
            self.prog_cursor["u_active"].value = float(cursor_active)
            self.prog_cursor["u_palette"].value = self.palette
            self.vao_cursor.render(moderngl.TRIANGLE_STRIP)

        # =====================================================================
        # PASS 2: Multi-Tier Separable HDR Gaussian Bloom
        # =====================================================================
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)

        self.fbo_b1a.use()
        ctx.viewport = (0, 0, self.tex_b1a.width, self.tex_b1a.height)
        self.tex_scene.use(location=0)
        self.prog_bright["u_scene"].value = 0
        self.vao_bright.render(moderngl.TRIANGLE_STRIP)
        self._run_blur_pass(self.fbo_b1a, self.tex_b1a, self.fbo_b1b, self.tex_b1b, passes=2, step_scale=1.15)

        self.fbo_b2a.use()
        ctx.viewport = (0, 0, self.tex_b2a.width, self.tex_b2a.height)
        self.tex_b1a.use(location=0)
        self.prog_blur["u_tex"].value = 0
        self.prog_blur["u_dir"].value = (1.0 / self.tex_b2a.width, 0.0)
        self.vao_blur.render(moderngl.TRIANGLE_STRIP)
        self._run_blur_pass(self.fbo_b2a, self.tex_b2a, self.fbo_b2b, self.tex_b2b, passes=3, step_scale=1.5)

        # =====================================================================
        # PASS 3: Saturation-Preserving Filmic Composite
        # =====================================================================
        if target_fbo is None:
            ctx.screen.use()
        else:
            target_fbo.use()
        ctx.viewport = (0, 0, self.width, self.height)
        self.tex_scene.use(location=0)
        self.tex_b1a.use(location=1)
        self.tex_b2a.use(location=2)
        self.prog_comp["u_scene"].value = 0
        self.prog_comp["u_bloom_tight"].value = 1
        self.prog_comp["u_bloom_wide"].value = 2
        self.vao_comp.render(moderngl.TRIANGLE_STRIP)

        self.fbo_scene.depth_mask = True

    def _run_blur_pass(self, fbo_a, tex_a, fbo_b, tex_b, passes: int = 2, step_scale: float = 1.0):
        w, h = tex_a.width, tex_a.height
        self.ctx.viewport = (0, 0, w, h)
        self.prog_blur["u_tex"].value = 0
        for _ in range(passes):
            fbo_b.use()
            tex_a.use(location=0)
            self.prog_blur["u_dir"].value = (step_scale / w, 0.0)
            self.vao_blur.render(moderngl.TRIANGLE_STRIP)
            fbo_a.use()
            tex_b.use(location=0)
            self.prog_blur["u_dir"].value = (0.0, step_scale / h)
            self.vao_blur.render(moderngl.TRIANGLE_STRIP)


def render_preview_image(out_path: str, width: int, height: int, mx: float, my: float, elapsed: float):
    ctx = moderngl.create_standalone_context()
    renderer = MatrixCatRenderer(ctx, width, height)
    renderer.update(0.016, elapsed, mx, my, snap=True)

    out_tex = ctx.texture((width, height), 4)
    out_fbo = ctx.framebuffer([out_tex])
    renderer.render(elapsed, cursor_ndc=(mx * 0.8, my * 0.8), cursor_active=0.0, target_fbo=out_fbo)

    raw = out_fbo.read(components=3, alignment=1)
    img = Image.frombytes("RGB", (width, height), raw).transpose(Image.FLIP_TOP_BOTTOM)
    img.save(out_path)
    out_fbo.release()
    out_tex.release()
    ctx.release()
    print(f"Saved preview to {out_path} ({renderer.num_glyphs} cat glyphs)")


def run_interactive(width: int | None = None, height: int | None = None):
    """Launch the live responsive interactive 3D Matrix Cat window centered on screen."""
    _enable_dpi_awareness()
    os.environ["SDL_VIDEO_CENTERED"] = "1"
    pygame.init()

    auto_w, auto_h = _compute_responsive_window_size()
    win_w = width if (width is not None and width > 0) else auto_w
    win_h = height if (height is not None and height > 0) else auto_h

    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)

    flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
    pygame.display.set_mode((win_w, win_h), flags)
    pygame.display.set_caption("Matrix Cat — Move Your Mouse!  [Space: Auto | C: Tint | F: Fullscreen | Esc: Quit]")

    ctx = moderngl.create_context()
    renderer = MatrixCatRenderer(ctx, win_w, win_h)

    clock = pygame.time.Clock()
    start_t = time.perf_counter()
    fullscreen = False
    windowed_size = (win_w, win_h)
    running = True

    while running:
        dt = clock.tick(60) / 1000.0
        elapsed = time.perf_counter() - start_t

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE and not fullscreen:
                windowed_size = (max(320, event.w), max(320, event.h))
                pygame.display.set_mode(windowed_size, flags)
                renderer.resize(*windowed_size)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                renderer.trigger_blink()
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_SPACE:
                    renderer.auto_roam = not renderer.auto_roam
                elif event.key == pygame.K_c:
                    renderer.palette = (renderer.palette + 1) % 3
                elif event.key == pygame.K_f:
                    fullscreen = not fullscreen
                    if fullscreen:
                        info = pygame.display.Info()
                        pygame.display.set_mode((info.current_w, info.current_h), pygame.OPENGL | pygame.DOUBLEBUF | pygame.FULLSCREEN)
                        renderer.resize(info.current_w, info.current_h)
                    else:
                        pygame.display.set_mode(windowed_size, flags)
                        renderer.resize(*windowed_size)

        w, h = pygame.display.get_surface().get_size()
        renderer.resize(w, h)

        mx, my, inside = _get_global_mouse_norm(w, h)
        renderer.update(dt, elapsed, mx, my, snap=False)

        px, py = pygame.mouse.get_pos()
        c_ndc_x = (px / max(1.0, float(w))) * 2.0 - 1.0
        c_ndc_y = 1.0 - (py / max(1.0, float(h))) * 2.0
        c_active = 0.72 if (inside and not renderer.auto_roam) else 0.0

        renderer.render(elapsed, cursor_ndc=(c_ndc_x, c_ndc_y), cursor_active=c_active)
        pygame.display.flip()

    ctx.release()
    pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="Interactive 3D Matrix Cat")
    parser.add_argument("--width", type=int, default=0, help="Window width (0 = responsive auto)")
    parser.add_argument("--height", type=int, default=0, help="Window height (0 = responsive auto)")
    parser.add_argument("--preview", type=str, default="", help="Render a single PNG preview and exit")
    parser.add_argument("--mx", type=float, default=0.55, help="Preview normalized mouse X (-1..1)")
    parser.add_argument("--my", type=float, default=0.05, help="Preview normalized mouse Y (-1..1)")
    parser.add_argument("--time", type=float, default=2.4, help="Preview animation timestamp")
    args = parser.parse_args()

    if args.preview:
        pw = args.width if args.width > 0 else 640
        ph = args.height if args.height > 0 else 760
        render_preview_image(args.preview, pw, ph, args.mx, args.my, args.time)
    else:
        run_interactive(args.width if args.width > 0 else None, args.height if args.height > 0 else None)


if __name__ == "__main__":
    main()
