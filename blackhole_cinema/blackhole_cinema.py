#!/usr/bin/env python3
"""
Controls:
  1        Ultra-HD Cinema Micro-ASCII (180x192, 3x5 crisp glyphs + atmospheric glow)
  2        Pure Black Micro-ASCII (180x192, 100% pure floating ASCII chars on black)
  3        HD Consolas ASCII (135x160, 4x6 bold Consolas font + glow)
  4        Classic White Monochrome HD ASCII (180x192)
  5        Matrix Emerald Green HD ASCII (180x192)
  6        Pure Pixel-Exact HD Video Animation
  B        Toggle Split-Screen Compare (move mouse left/right to wipe Original vs ASCII)
  Space    Pause / Resume (synced with audio)
  Left/Right  Step frame-by-frame while paused (or seek +/- 1s while playing)
  Click bottom bar  Scrub/seek directly to any timestamp
  M        Mute / Unmute stereo soundtrack
  L        Toggle Loop ON / OFF
  R        Restart from frame 0
  F        Toggle Fullscreen
  H        Toggle HUD overlay (auto-hides after 3s of mouse inactivity)
  S        Save current frame as a crisp PNG screenshot
  Q / Esc  Quit cleanly
"""

from __future__ import annotations

import argparse
import ctypes
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Enable crisp native-pixel rendering on Windows high-DPI displays BEFORE pygame init
if os.name == "nt":
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
import pygame

# 16-level strictly monotonic ASCII density ramp
ASCII_RAMP = " .'`:-~=+*oO#%$@"

# Hand-tuned razor-sharp 3x5 bitmap ASCII glyphs (zero blur, 34,560 chars at 540x960!)
MICRO_3X5: dict[str, list[str]] = {
    " ": ["000", "000", "000", "000", "000"],
    ".": ["000", "000", "000", "000", "010"],
    "'": ["010", "010", "000", "000", "000"],
    "`": ["100", "010", "000", "000", "000"],
    ":": ["000", "010", "000", "010", "000"],
    "-": ["000", "000", "111", "000", "000"],
    "~": ["000", "010", "101", "000", "000"],
    "=": ["000", "111", "000", "111", "000"],
    "+": ["000", "010", "111", "010", "000"],
    "*": ["101", "010", "101", "000", "000"],
    "o": ["000", "111", "101", "111", "000"],
    "O": ["111", "101", "101", "101", "111"],
    "#": ["101", "111", "101", "111", "101"],
    "%": ["101", "001", "010", "100", "101"],
    "$": ["111", "110", "111", "011", "111"],
    "@": ["111", "101", "111", "100", "111"],
}

MODE_INFO = [
    ("1", "Cinema Micro-ASCII", "micro_glow"),
    ("2", "Pure Black Micro-ASCII", "micro_pure"),
    ("3", "HD Consolas ASCII", "consolas_glow"),
    ("4", "Classic White ASCII", "micro_mono"),
    ("5", "Matrix Green ASCII", "micro_matrix"),
    ("6", "Pure HD Animation", "original"),
]


def get_work_area() -> tuple[int, int]:
    """Return usable desktop (width, height) excluding Windows taskbar."""
    if os.name == "nt":
        try:
            class RECT(ctypes.Structure):
                _fields_ = [
                    ("left", ctypes.c_long),
                    ("top", ctypes.c_long),
                    ("right", ctypes.c_long),
                    ("bottom", ctypes.c_long),
                ]

            rect = RECT()
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                return int(rect.right - rect.left), int(rect.bottom - rect.top)
        except Exception:
            pass
    return 1920, 1040


def probe_video(video_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(video_path),
    ]
    info = json.loads(subprocess.check_output(cmd))
    vs = next(s for s in info["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in info["streams"])
    num, den = vs.get("avg_frame_rate", "30/1").split("/")
    fps = float(num) / float(den) if float(den) else 30.0
    return {
        "width": int(vs["width"]),
        "height": int(vs["height"]),
        "fps": fps,
        "has_audio": has_audio,
    }


def compute_canvas_size(src_w: int, src_h: int) -> tuple[int, int]:
    """
    Choose an HD render canvas (W, H) preserving exact aspect ratio and divisible
    by both 12 (LCM of cell widths 3, 4) and 30 (LCM of cell heights 5, 6).
    For 9:16 portrait video, returns exact 540x960!
    """
    aspect = src_w / src_h
    if aspect < 1.0:
        # Portrait video -> target height 960
        h = 960
        w = max(120, int(round(h * aspect / 12.0)) * 12)
    else:
        # Landscape / square video -> target width 960
        w = 960
        h = max(120, int(round((w / aspect) / 30.0)) * 30)
    return w, h


def load_video_frames(video_path: Path, rw: int, rh: int) -> np.ndarray:
    """Decode all frames at exact render resolution (N, rh, rw, 3) uint8 via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"scale={rw}:{rh}:flags=lanczos",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, rh, rw, 3)


def load_audio_pcm(video_path: Path, sample_rate: int = 44100) -> bytes:
    """Decode full stereo 16-bit PCM audio track via ffmpeg."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "-",
    ]
    return subprocess.check_output(cmd)


def make_wav_from_pcm(pcm: bytes, sample_rate: int = 44100, start_sec: float = 0.0) -> bytes:
    """Slice stereo 16-bit PCM starting at start_sec and wrap in a WAV header."""
    frame_bytes = 4  # 2 channels * 2 bytes
    offset = max(0, int(start_sec * sample_rate)) * frame_bytes
    if offset >= len(pcm):
        return b""
    data = pcm[offset:]
    n = len(data)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + n,
        b"WAVE",
        b"fmt ",
        16,
        1,
        2,
        sample_rate,
        sample_rate * frame_bytes,
        frame_bytes,
        16,
        b"data",
        n,
    )
    return header + data


def build_micro_bool_atlas() -> np.ndarray:
    """Return boolean mask atlas (16, 5, 3) for ultra-fast zero-multiply 3x5 ASCII blitting."""
    atlas = np.zeros((len(ASCII_RAMP), 5, 3), dtype=bool)
    for i, c in enumerate(ASCII_RAMP):
        rows = MICRO_3X5[c]
        for y in range(5):
            for x in range(3):
                atlas[i, y, x] = rows[y][x] == "1"
    return atlas


def build_consolas_u16_atlas() -> tuple[np.ndarray, np.ndarray]:
    """Return uint16 (0..256) glyph mask & inverse mask atlases of shape (16, 6, 4)."""
    cw, ch = 4, 6
    font_candidates = [
        "C:/Windows/Fonts/consolab.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/lucon.ttf",
    ]
    font = None
    for fp in font_candidates:
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, 7)
            break
    if font is None:
        font = ImageFont.load_default()

    atlas = np.zeros((len(ASCII_RAMP), ch, cw), dtype=np.uint16)
    for i, ch_str in enumerate(ASCII_RAMP):
        if ch_str == " ":
            continue
        im = Image.new("L", (cw * 3, ch * 3), 0)
        d = ImageDraw.Draw(im)
        bbox = d.textbbox((0, 0), ch_str, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ox = (cw - tw) // 2 - bbox[0]
        oy = (ch - th) // 2 - bbox[1]
        im2 = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(im2).text((ox, oy), ch_str, fill=255, font=font)
        arr = np.clip(np.array(im2, dtype=np.float32) * (1.55 / 255.0), 0.0, 1.0)
        atlas[i] = np.round(arr * 256.0).astype(np.uint16)
    return atlas, (256 - atlas).astype(np.uint16)


class AsciiRenderer:
    """
    Ultra-fast vectorized NumPy renderer that converts (H, W, 3) frames into
    pixel-exact HD ASCII art at 150-300 FPS while preserving stars, dark vehicle/
    house silhouettes, glowing windows, and smooth atmospheric lighting.
    """

    def __init__(self, rw: int, rh: int) -> None:
        self.rw = rw
        self.rh = rh
        self.micro_atlas = build_micro_bool_atlas()  # (16, 5, 3) bool
        self.cons_atlas, self.cons_inv = build_consolas_u16_atlas()  # (16, 6, 4) u16
        self._grid_cache: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}

        # Precompute 256-entry fast integer lookup tables (eliminates per-frame pow())
        x = np.arange(256, dtype=np.float32) / 255.0
        dens = np.power(np.clip((x - 0.009) / 0.991, 0.0, 1.0), 0.65)
        self.luma_to_char = np.clip((dens * (len(ASCII_RAMP) - 0.001)).astype(np.int32), 0, len(ASCII_RAMP) - 1).astype(np.uint8)
        self.luma_to_char[:3] = 0

        # Color value gain tables indexed by luma (0..255)
        self.fg_val_lut = np.clip(np.power(x, 0.46) * 270.0, 0.0, 255.0).astype(np.float32)
        self.bg_val_lut = np.clip(np.power(x, 0.78) * 255.0, 0.0, 255.0).astype(np.float32)
        self.mono_val_lut = np.clip(np.power(x, 0.50) * 260.0, 0.0, 255.0).astype(np.uint8)

    def _downsample_features(
        self, frame: np.ndarray, cw: int, ch: int, cache_key: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Ultra-fast 5-tap representative block reduction (~1.8ms) preserving:
          - Pinpoint stars and bright glowing farmhouse windows (max blend in dark blocks)
          - Sharp dark silhouettes like the pickup truck and roofline (min blend on bright horizon)
        Returns (cell_rgb float32, cell_luma uint8) of shape (gh, gw, 3) and (gh, gw).
        """
        if cache_key is not None:
            cached = self._grid_cache.get((cache_key, cw, ch))
            if cached is not None:
                return cached

        # Sample 5 representative taps per cell (center + 4 corners) directly via strided slices!
        cy, cx = ch // 2, cw // 2
        p0 = frame[cy::ch, cx::cw]
        p1 = frame[0::ch, 0::cw]
        p2 = frame[0::ch, (cw - 1)::cw]
        p3 = frame[(ch - 1)::ch, 0::cw]
        p4 = frame[(ch - 1)::ch, (cw - 1)::cw]

        # Fast integer average (weight center 2x + 4 corners = /6 -> ~0.7ms!)
        sum_u16 = (
            p0.astype(np.uint16) * 2
            + p1.astype(np.uint16)
            + p2.astype(np.uint16)
            + p3.astype(np.uint16)
            + p4.astype(np.uint16)
        )
        mean_rgb = (sum_u16 * (1.0 / 6.0)).astype(np.float32)

        max_u8 = np.maximum(np.maximum(np.maximum(p0, p1), np.maximum(p2, p3)), p4)
        min_u8 = np.minimum(np.minimum(np.minimum(p0, p1), np.minimum(p2, p3)), p4)
        max_rgb = max_u8.astype(np.float32)
        min_rgb = min_u8.astype(np.float32)

        mean_l = 0.299 * mean_rgb[..., 0] + 0.587 * mean_rgb[..., 1] + 0.114 * mean_rgb[..., 2]
        max_l = 0.299 * max_rgb[..., 0] + 0.587 * max_rgb[..., 1] + 0.114 * max_rgb[..., 2]
        min_l = 0.299 * min_rgb[..., 0] + 0.587 * min_rgb[..., 1] + 0.114 * min_rgb[..., 2]

        # Preserve pinpoint stars & glowing house windows
        star_w = (
            np.clip((max_l - mean_l - 10.0) * (1.0 / 45.0), 0.0, 1.0)
            * np.clip((40.0 - mean_l) * (1.0 / 40.0), 0.0, 1.0)
        )
        w_star = (0.78 * star_w)[..., None]
        rgb = mean_rgb * (1.0 - w_star) + max_rgb * w_star

        # Preserve sharp dark silhouettes (truck & house roof against blazing horizon)
        sil = (max_l - min_l > 60.0) & (mean_l > 42.0) & (min_l < 35.0)
        if sil.any():
            rgb = np.where(sil[..., None], mean_rgb * 0.40 + min_rgb * 0.60, rgb)

        rgb_u8 = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
        luma_u8 = np.clip(
            0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2], 0.0, 255.0
        ).astype(np.uint8)

        if cache_key is not None and len(self._grid_cache) < 700:
            self._grid_cache[(cache_key, cw, ch)] = (rgb_u8, luma_u8)
        return rgb_u8, luma_u8

    def render(self, frame: np.ndarray, style: str, frame_id: int | None = None) -> np.ndarray:
        """Render frame (rh, rw, 3) uint8 in the selected HD ASCII or Animation style."""
        if style == "original":
            return frame

        if style == "consolas_glow":
            cw, ch = 4, 6
            rgb_u8, luma_u8 = self._downsample_features(frame, cw, ch, frame_id)
            rgb = rgb_u8.astype(np.float32)
            idx = self.luma_to_char[luma_u8]

            max_c = np.maximum(rgb.max(axis=-1, keepdims=True), 1.0)
            inv_max = 1.0 / max_c
            fg = np.clip(rgb * (inv_max * self.fg_val_lut[luma_u8][..., None]), 0.0, 255.0).astype(np.uint16)
            bg = np.clip(rgb * (inv_max * (self.bg_val_lut[luma_u8] * 0.48)[..., None]), 0.0, 255.0).astype(np.uint16)

            m = self.cons_atlas[idx].transpose(0, 2, 1, 3).reshape(self.rh, self.rw, 1)
            im = self.cons_inv[idx].transpose(0, 2, 1, 3).reshape(self.rh, self.rw, 1)
            fg2d = np.repeat(np.repeat(fg, ch, axis=0), cw, axis=1)
            bg2d = np.repeat(np.repeat(bg, ch, axis=0), cw, axis=1)
            return ((bg2d * im + fg2d * m) >> 8).astype(np.uint8)

        # Ultra-HD 3x5 Micro-ASCII modes (fast 2D boolean mask blitting!)
        cw, ch = 3, 5
        rgb_u8, luma_u8 = self._downsample_features(frame, cw, ch, frame_id)
        idx = self.luma_to_char[luma_u8]
        mask2d = self.micro_atlas[idx].transpose(0, 2, 1, 3).reshape(self.rh, self.rw, 1)

        if style == "micro_mono":
            v = self.mono_val_lut[luma_u8]
            fg = np.stack([v, v, v], axis=-1)
            bg = fg >> 3
            fg2d = np.repeat(np.repeat(fg, ch, axis=0), cw, axis=1)
            bg2d = np.repeat(np.repeat(bg, ch, axis=0), cw, axis=1)
            return np.where(mask2d, fg2d, bg2d)
        elif style == "micro_matrix":
            v = self.mono_val_lut[luma_u8]
            fg = np.stack([(v >> 2), v, (v >> 1) - (v >> 3)], axis=-1)
            bg = fg >> 3
            fg2d = np.repeat(np.repeat(fg, ch, axis=0), cw, axis=1)
            bg2d = np.repeat(np.repeat(bg, ch, axis=0), cw, axis=1)
            return np.where(mask2d, fg2d, bg2d)
        else:
            rgb = rgb_u8.astype(np.float32)
            max_c = np.maximum(rgb.max(axis=-1, keepdims=True), 1.0)
            inv_max = 1.0 / max_c
            fg = np.clip(rgb * (inv_max * self.fg_val_lut[luma_u8][..., None]), 0.0, 255.0).astype(np.uint8)
            fg2d = np.repeat(np.repeat(fg, ch, axis=0), cw, axis=1)
            if style == "micro_pure":
                return np.where(mask2d, fg2d, np.uint8(0))
            else:  # micro_glow (default Cinema Micro-ASCII!)
                bg = np.clip(
                    rgb * (inv_max * (self.bg_val_lut[luma_u8] * 0.45)[..., None]), 0.0, 255.0
                ).astype(np.uint8)
                bg2d = np.repeat(np.repeat(bg, ch, axis=0), cw, axis=1)
                return np.where(mask2d, fg2d, bg2d)


class SyncedAudio:
    """Stereo 44.1 kHz soundtrack synchronized via pygame.mixer.Sound."""

    def __init__(self, pcm: bytes, sample_rate: int = 44100, enabled: bool = True) -> None:
        self.pcm = pcm
        self.rate = sample_rate
        self.available = False
        self.enabled = False
        self._channel: pygame.mixer.Channel | None = None
        self._sound: pygame.mixer.Sound | None = None

        if pcm:
            try:
                pygame.mixer.init(frequency=sample_rate, size=-16, channels=2, buffer=1024)
                self.available = True
                self.enabled = enabled
            except Exception:
                self.available = False

    def play_from(self, seconds: float = 0.0) -> None:
        if not self.available or not self.enabled:
            return
        self.stop()
        wav = make_wav_from_pcm(self.pcm, self.rate, seconds)
        if not wav:
            return
        try:
            self._sound = pygame.mixer.Sound(file=io.BytesIO(wav))
            self._channel = self._sound.play()
        except Exception:
            pass

    def stop(self) -> None:
        if self._channel is not None:
            try:
                self._channel.stop()
            except Exception:
                pass
        self._channel = None
        self._sound = None

    def close(self) -> None:
        self.stop()
        if self.available:
            try:
                pygame.mixer.quit()
            except Exception:
                pass


def draw_hud_overlay(
    surface: pygame.Surface,
    font_sm: pygame.font.Font,
    font_title: pygame.font.Font,
    mode_idx: int,
    elapsed: float,
    duration: float,
    paused: bool,
    muted: bool,
    looping: bool,
    split_mode: bool,
    split_ratio: float,
    toast_text: str,
    toast_alpha: float,
) -> pygame.Rect:
    """Draw sleek translucent cinema HUD + clickable timeline scrubber."""
    w, h = surface.get_size()

    # Top sleek translucent header pill
    top_bar = pygame.Surface((w, 34), pygame.SRCALPHA)
    top_bar.fill((8, 8, 12, 165))
    surface.blit(top_bar, (0, 0))

    key_lbl, name_lbl, _ = MODE_INFO[mode_idx]
    status_tag = "PAUSED" if paused else "30 FPS"
    snd_tag = "MUTE" if muted else "AUDIO ON"
    title_str = f"[{key_lbl}] {name_lbl}   |   {status_tag}   |   {snd_tag}"
    if split_mode:
        title_str += "   |   SPLIT COMPARE"
    txt = font_title.render(title_str, True, (255, 225, 165))
    surface.blit(txt, (12, 8))

    # Bottom sleek controls + timeline bar
    bot_h = 54
    bot_bar = pygame.Surface((w, bot_h), pygame.SRCALPHA)
    bot_bar.fill((8, 8, 12, 175))
    surface.blit(bot_bar, (0, h - bot_h))

    # Timeline progress bar (clickable)
    bar_rect = pygame.Rect(14, h - 42, w - 28, 8)
    pygame.draw.rect(surface, (65, 55, 45), bar_rect, border_radius=4)
    frac = max(0.0, min(1.0, elapsed / max(0.001, duration)))
    fill_w = max(4, int(bar_rect.width * frac))
    pygame.draw.rect(
        surface,
        (255, 185, 75),
        pygame.Rect(bar_rect.x, bar_rect.y, fill_w, bar_rect.height),
        border_radius=4,
    )
    knob_x = bar_rect.x + int(bar_rect.width * frac)
    pygame.draw.circle(surface, (255, 245, 220), (knob_x, bar_rect.centery), 6)

    # Controls hint + timestamp
    time_str = f"{elapsed:04.1f}s / {duration:04.1f}s"
    lp_str = "Loop:ON" if looping else "Loop:OFF"
    hint = f"1-6:Style  B:Split  Space:Pause  M:Audio  F:Full  S:Snap  {lp_str}   {time_str}"
    hint_surf = font_sm.render(hint, True, (215, 205, 190))
    surface.blit(hint_surf, (14, h - 24))

    # Split-screen divider line
    if split_mode:
        sx = int(w * split_ratio)
        pygame.draw.line(surface, (255, 215, 120), (sx, 0), (sx, h), 2)
        lbl_l = font_sm.render("ORIGINAL", True, (255, 235, 190))
        lbl_r = font_sm.render("ASCII", True, (255, 235, 190))
        surface.blit(lbl_l, (max(8, sx - lbl_l.get_width() - 10), 42))
        surface.blit(lbl_r, (min(w - lbl_r.get_width() - 8, sx + 10), 42))

    # Optional center-bottom toast (e.g., "Saved screenshot!")
    if toast_text and toast_alpha > 0.0:
        t_surf = font_title.render(toast_text, True, (255, 240, 200))
        pad_x, pad_y = 14, 7
        box = pygame.Surface((t_surf.get_width() + pad_x * 2, t_surf.get_height() + pad_y * 2), pygame.SRCALPHA)
        box.fill((20, 16, 12, int(210 * toast_alpha)))
        pygame.draw.rect(box, (255, 190, 85, int(220 * toast_alpha)), box.get_rect(), 1, border_radius=6)
        box.blit(t_surf, (pad_x, pad_y))
        surface.blit(box, ((w - box.get_width()) // 2, h - bot_h - 46))

    return bar_rect


def main() -> None:
    default_video = Path(__file__).with_name("interstellar_blackhole.mp4")

    parser = argparse.ArgumentParser(
        description="Ultra-HD Pixel-Exact Python ASCII Cinema Player (Pygame + NumPy)."
    )
    parser.add_argument(
        "video",
        nargs="?",
        type=Path,
        default=default_video,
        help="Path to video file (defaults to interstellar_blackhole.mp4)",
    )
    parser.add_argument(
        "--mode",
        type=int,
        choices=range(1, len(MODE_INFO) + 1),
        default=1,
        help="Initial mode 1..6 (default: 1 = Cinema Micro-ASCII 180x192)",
    )
    parser.add_argument("--no-audio", action="store_true", help="Disable soundtrack")
    parser.add_argument("--once", action="store_true", help="Play once instead of looping")
    parser.add_argument("--fullscreen", action="store_true", help="Start in fullscreen mode")
    parser.add_argument(
        "--save-preview",
        type=Path,
        default=None,
        help="Headless verification mode: render all modes & benchmark FPS to this directory, then exit",
    )
    args = parser.parse_args()

    if not args.video.exists():
        sys.exit(f"Error: Video file not found: {args.video}")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        sys.exit("Error: ffmpeg and ffprobe must be on PATH.")

    meta = probe_video(args.video)
    fps = meta["fps"]
    rw, rh = compute_canvas_size(meta["width"], meta["height"])

    # Headless verification & screenshot export mode (no GUI window needed)
    if args.save_preview is not None:
        args.save_preview.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        frames = load_video_frames(args.video, rw, rh)
        t1 = time.perf_counter()
        pcm = load_audio_pcm(args.video) if meta["has_audio"] else b""
        t2 = time.perf_counter()
        renderer = AsciiRenderer(rw, rh)
        print(
            f"Decoded {len(frames)} frames ({rw}x{rh}) in {(t1-t0)*1000:.0f}ms | "
            f"Audio PCM ({len(pcm)/1024:.0f}KB) in {(t2-t1)*1000:.0f}ms"
        )
        for key_lbl, name_lbl, style in MODE_INFO:
            rt0 = time.perf_counter()
            img_arr = None
            for i in range(min(30, len(frames))):
                img_arr = renderer.render(frames[i], style, frame_id=i)
            rt1 = time.perf_counter()
            ms = (rt1 - rt0) / min(30, len(frames)) * 1000.0
            f0 = renderer.render(frames[0], style, frame_id=0)
            out_file = args.save_preview / f"mode_{key_lbl}_{style}.png"
            Image.fromarray(f0, "RGB").save(out_file)
            print(f"  Mode {key_lbl} ({name_lbl}): {ms:.2f} ms/frame ({1000.0/ms:.0f} FPS) -> {out_file.name}")
        return

    # Interactive Pygame Cinema Window
    pygame.init()
    work_w, work_h = get_work_area()
    max_win_h = max(360, work_h - 68)
    max_win_w = max(360, work_w - 40)
    scale = min(1.0, max_win_h / rh, max_win_w / rw)
    win_w, win_h = int(round(rw * scale)), int(round(rh * scale))

    fullscreen = args.fullscreen
    if fullscreen:
        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN | pygame.DOUBLEBUF)
    else:
        screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE | pygame.DOUBLEBUF)
    pygame.display.set_caption("Interstellar Black Hole — Ultra-HD ASCII Cinema")

    font_title = pygame.font.SysFont("Consolas", 14, bold=True)
    font_sm = pygame.font.SysFont("Consolas", 12)
    font_load = pygame.font.SysFont("Consolas", 18, bold=True)

    # Instant sleek loading screen while ffmpeg decodes frames (~0.4s)
    screen.fill((5, 5, 8))
    msg = font_load.render("Loading Ultra-HD ASCII Cinema...", True, (255, 200, 105))
    sub = font_sm.render("Decoding pixel-exact 30 FPS frames & stereo audio", True, (170, 155, 135))
    screen.blit(msg, ((screen.get_width() - msg.get_width()) // 2, screen.get_height() // 2 - 20))
    screen.blit(sub, ((screen.get_width() - sub.get_width()) // 2, screen.get_height() // 2 + 12))
    pygame.display.flip()

    frames = load_video_frames(args.video, rw, rh)
    n_frames = len(frames)
    duration = n_frames / fps
    pcm = load_audio_pcm(args.video) if (meta["has_audio"] and not args.no_audio) else b""
    audio = SyncedAudio(pcm, 44100, enabled=not args.no_audio)
    renderer = AsciiRenderer(rw, rh)

    # Reusable offscreen surface matching exact render resolution (rw, rh)
    render_surf = pygame.Surface((rw, rh))

    mode_idx = args.mode - 1
    looping = not args.once
    paused = False
    split_mode = False
    split_ratio = 0.5
    hud_forced: bool | None = None  # None = auto-hide after 3s
    last_activity = time.perf_counter()
    toast_text = ""
    toast_until = 0.0

    elapsed = 0.0
    last_tick = time.perf_counter()
    last_frame_idx = -1
    last_rendered_key: tuple = ()
    cached_arr: np.ndarray | None = None
    bar_rect = pygame.Rect(0, 0, 1, 1)
    dragging_bar = False
    clock = pygame.time.Clock()

    audio.play_from(0.0)

    def show_toast(text: str, secs: float = 1.8) -> None:
        nonlocal toast_text, toast_until
        toast_text = text
        toast_until = time.perf_counter() + secs

    def seek_to(new_elapsed: float) -> None:
        nonlocal elapsed
        elapsed = max(0.0, min(duration - 1.0 / fps, new_elapsed))
        if not paused:
            audio.play_from(elapsed)

    try:
        running = True
        while running:
            now = time.perf_counter()
            dt = min(0.1, now - last_tick)
            last_tick = now

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.MOUSEMOTION:
                    last_activity = now
                    mx, _ = event.pos
                    if dragging_bar and bar_rect.width > 0:
                        rel = max(0.0, min(1.0, (mx - bar_rect.x) / bar_rect.width))
                        seek_to(rel * duration)
                    elif split_mode:
                        # Map mouse X into destination image rect for smooth interactive wipe
                        sw, sh = screen.get_size()
                        split_ratio = max(0.02, min(0.98, mx / max(1, sw)))

                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    last_activity = now
                    if bar_rect.inflate(0, 14).collidepoint(event.pos):
                        dragging_bar = True
                        rel = max(0.0, min(1.0, (event.pos[0] - bar_rect.x) / max(1, bar_rect.width)))
                        seek_to(rel * duration)

                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    dragging_bar = False

                elif event.type == pygame.KEYDOWN:
                    last_activity = now
                    k = event.key

                    if k in (pygame.K_q, pygame.K_ESCAPE):
                        if fullscreen and k == pygame.K_ESCAPE:
                            fullscreen = False
                            screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE | pygame.DOUBLEBUF)
                        else:
                            running = False

                    elif pygame.K_1 <= k <= pygame.K_6:
                        mode_idx = k - pygame.K_1
                        show_toast(f"Style {MODE_INFO[mode_idx][0]}: {MODE_INFO[mode_idx][1]}")

                    elif k == pygame.K_c:
                        mode_idx = (mode_idx + 1) % len(MODE_INFO)
                        show_toast(f"Style {MODE_INFO[mode_idx][0]}: {MODE_INFO[mode_idx][1]}")

                    elif k == pygame.K_SPACE:
                        paused = not paused
                        if paused:
                            audio.stop()
                            show_toast("Paused")
                        else:
                            audio.play_from(elapsed)
                            show_toast("Playing")

                    elif k == pygame.K_b:
                        split_mode = not split_mode
                        show_toast("Split Compare ON (move mouse)" if split_mode else "Split Compare OFF")

                    elif k == pygame.K_m:
                        if audio.available:
                            audio.enabled = not audio.enabled
                            if audio.enabled and not paused:
                                audio.play_from(elapsed)
                            else:
                                audio.stop()
                            show_toast("Audio ON" if audio.enabled else "Audio Muted")

                    elif k == pygame.K_l:
                        looping = not looping
                        show_toast("Loop ON" if looping else "Loop OFF")

                    elif k == pygame.K_r:
                        elapsed = 0.0
                        if not paused:
                            audio.play_from(0.0)
                        show_toast("Restarted")

                    elif k == pygame.K_f:
                        fullscreen = not fullscreen
                        if fullscreen:
                            screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN | pygame.DOUBLEBUF)
                        else:
                            screen = pygame.display.set_mode((win_w, win_h), pygame.RESIZABLE | pygame.DOUBLEBUF)

                    elif k == pygame.K_h:
                        hud_forced = False if (hud_forced is True or (hud_forced is None and (now - last_activity < 3.0))) else True

                    elif k == pygame.K_RIGHT:
                        step = (1.0 / fps) if paused else 1.0
                        seek_to((elapsed + step) % duration)

                    elif k == pygame.K_LEFT:
                        step = (1.0 / fps) if paused else 1.0
                        seek_to((elapsed - step) % duration)

                    elif k == pygame.K_s:
                        if cached_arr is not None:
                            snap_name = args.video.parent / f"ascii_snap_f{last_frame_idx:03d}_{MODE_INFO[mode_idx][2]}.png"
                            Image.fromarray(cached_arr, "RGB").save(snap_name)
                            show_toast(f"Saved {snap_name.name}", 2.2)

            if not paused and not dragging_bar:
                elapsed += dt
                if elapsed >= duration:
                    if looping:
                        elapsed %= duration
                        audio.play_from(elapsed)
                    else:
                        elapsed = duration - 1.0 / fps
                        paused = True
                        audio.stop()

            frame_idx = min(n_frames - 1, int(elapsed * fps))
            style = MODE_INFO[mode_idx][2]
            render_key = (frame_idx, style, split_mode, round(split_ratio, 3) if split_mode else 0.0)

            if render_key != last_rendered_key:
                ascii_arr = renderer.render(frames[frame_idx], style, frame_id=frame_idx)
                if split_mode:
                    sx = max(0, min(rw, int(rw * split_ratio)))
                    composed = ascii_arr.copy()
                    composed[:, :sx] = frames[frame_idx][:, :sx]
                    cached_arr = composed
                else:
                    cached_arr = ascii_arr
                # Fast direct NumPy -> Pygame surface blit (width, height, 3)
                pygame.surfarray.blit_array(render_surf, cached_arr.swapaxes(0, 1))
                last_rendered_key = render_key
                last_frame_idx = frame_idx

            # Present centered with crisp aspect preservation
            sw, sh = screen.get_size()
            if sw == rw and sh == rh:
                screen.blit(render_surf, (0, 0))
            else:
                screen.fill((0, 0, 0))
                s_fit = min(sw / rw, sh / rh)
                dw, dh = int(round(rw * s_fit)), int(round(rh * s_fit))
                scaled = pygame.transform.smoothscale(render_surf, (dw, dh))
                screen.blit(scaled, ((sw - dw) // 2, (sh - dh) // 2))

            # Draw auto-hiding HUD overlay
            show_hud = hud_forced if hud_forced is not None else ((now - last_activity) < 3.0 or paused or split_mode)
            toast_alpha = max(0.0, min(1.0, toast_until - now)) if toast_until > now else 0.0
            if show_hud:
                bar_rect = draw_hud_overlay(
                    screen,
                    font_sm,
                    font_title,
                    mode_idx,
                    elapsed,
                    duration,
                    paused,
                    not audio.enabled,
                    looping,
                    split_mode,
                    split_ratio,
                    toast_text,
                    toast_alpha,
                )
            elif toast_alpha > 0.0:
                t_surf = font_title.render(toast_text, True, (255, 240, 200))
                pad_x, pad_y = 14, 7
                box = pygame.Surface((t_surf.get_width() + pad_x * 2, t_surf.get_height() + pad_y * 2), pygame.SRCALPHA)
                box.fill((20, 16, 12, int(210 * toast_alpha)))
                box.blit(t_surf, (pad_x, pad_y))
                screen.blit(box, ((sw - box.get_width()) // 2, sh - 60))

            pygame.display.flip()
            clock.tick(60)  # Smooth 60Hz UI/mouse responsiveness while pacing exact 30 FPS frames

    finally:
        audio.close()
        pygame.quit()


if __name__ == "__main__":
    main()
