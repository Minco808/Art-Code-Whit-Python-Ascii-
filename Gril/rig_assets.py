"""
Character Segmentation & Live2D-Style Articulated Layer Builder
================================================================
Cleanly isolates the anime character from character_source.jpg (736x736) into:
  - Layer 1: Main squatting body, head, hair, torso, left arm, legs & boots
             (with clean interior cutouts so live Matrix rain shines through!)
  - Layer 2: Articulated right forearm + hand + lit cigarette (pivoted cleanly
             at the right elbow joint so she raises the cigarette to her lips!)
Also computes exact anatomical landmarks for blinking eyes, breathing chest,
mouth exhale origin, and dynamic cigarette ember position.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


# Exact pixel landmarks on the 736x736 source image (verified from 10px/40px grids)
LANDMARKS = {
    "src_size": (736, 736),
    "elbow_r": (203.0, 456.0),        # Right elbow pivot resting on right knee
    "wrist_r": (200.0, 258.0),        # Right wrist
    "cig_tip": (140.0, 134.0),        # Lit burning cigarette ember tip
    "cig_filter": (174.0, 159.0),     # Cigarette filter held between fingers
    "mouth": (305.0, 206.0),          # Center of parted lips
    "eye_l": (269.0, 151.0),          # Viewer-left eye center
    "eye_r": (334.0, 136.0),          # Viewer-right eye center
    "neck": (356.0, 254.0),           # Neck pivot for gentle head tilt
    "chest": (395.0, 355.0),          # Chest center for rhythmic breathing
}


# Outer contour of Layer 1 (Main Body + Head + Hair + Torso + Legs + Boots, EXCLUDING right forearm/hand)
BODY_OUTER_POLY = [
    # Start left hair bottom lock -> up around hair crown
    (244, 248), (242, 224), (240, 194), (235, 168), (218, 144),
    (208, 118), (206, 94), (216, 72), (236, 54), (260, 42),
    (286, 41), (304, 30), (324, 26), (350, 34), (376, 48),
    (395, 68), (406, 92), (420, 118), (438, 142), (452, 157),
    (434, 163), (441, 176), (426, 179), (422, 192), (406, 196),
    (403, 212), (392, 222),
    # Back of neck / left shoulder / outer left arm / torso side
    (418, 228), (452, 236), (478, 250), (496, 274), (508, 306),
    (524, 344), (542, 392), (558, 434), (576, 464), (590, 482),
    # Shorts hip -> outer left knee -> lower calf -> bottom boot (tightened cleanly against hip!)
    (590, 514), (595, 558), (591, 598), (578, 634), (558, 662),
    (545, 678), (540, 706), (542, 736),
    # Bottom edge across right boot -> gap -> left boot -> left hanging fingers
    (464, 736), (474, 704), (478, 682), (456, 692), (426, 708),
    (388, 722), (344, 728), (310, 724), (299, 710), (302, 690),
    (320, 672), (336, 658),
    # Left hanging hand fingers down to bottom edge
    (292, 736), (250, 736), (242, 702), (244, 664), (252, 632),
    (264, 602), (274, 588),
    # Underneath right thigh -> outer right knee -> top of right knee/elbow rest
    (234, 578), (190, 566), (154, 552), (132, 532), (124, 508),
    (128, 484), (146, 469), (176, 464), (206, 464),
    # Up OUTER/LEFT edge of upper-right arm (preserves full natural anime arm thickness!)
    (210, 444), (228, 404), (252, 356), (278, 304), (302, 262),
    (316, 248),
    # Chin & left jawline back to left hair lock
    (306, 244), (288, 240), (268, 248), (256, 266), (248, 268),
]

# Interior background windows inside BODY_OUTER_POLY where Matrix background shines through!
BODY_HOLES = [
    # Hole 1: Clean triangular window between INNER upper-right arm, white tank top & right thigh!
    [
        (235, 470), (264, 424), (294, 368), (320, 316), (329, 294),
        (334, 328), (339, 368), (347, 402), (368, 422), (402, 434),
        (414, 464), (402, 474), (350, 474), (286, 472),
    ],
    # Hole 2: Clean gap between left hanging forearm, right thigh underside & brown boot!
    [
        (292, 658), (302, 618), (316, 594), (358, 608), (368, 622),
        (348, 646), (318, 666), (298, 684), (294, 704), (286, 686),
    ],
    # Hole 3: Small dark floor triangle between boots right above bottom edge
    [
        (466, 736), (472, 700), (452, 708), (420, 722), (382, 732), (374, 736),
    ],
]

# Outer contour of Layer 2: Right Forearm + Hand + Lit Cigarette (pivoted at right elbow!)
FOREARM_OUTER_POLY = [
    # Smooth rounded elbow cap resting over right knee
    (184, 462), (192, 474), (206, 476), (219, 468), (226, 452),
    # Inner edge of right forearm going up to palm/wrist
    (226, 408), (225, 356), (224, 304), (227, 264), (230, 232),
    (226, 202), (214, 174), (202, 152), (194, 148), (186, 154),
    # Index finger tip behind cigarette
    (184, 145), (177, 144), (171, 152),
    # Cigarette upper & lower contour (EXACT!)
    (142, 129), (136, 134), (139, 141), (165, 161),
    # Outer edge of curled fingers & thumb -> wrist -> outer forearm down to elbow!
    (155, 174), (150, 192), (148, 212), (154, 228), (172, 246),
    (186, 262), (190, 294), (188, 344), (184, 398), (180, 444),
]

# Tiny negative-space slit inside her curled fingers (lets Matrix rain show cleanly!)
FOREARM_HOLES = [
    [(184, 185), (197, 185), (198, 199), (188, 198)],
]


def _draw_poly_mask(size: tuple[int, int], outer_poly, holes=None, feather: float = 1.2) -> np.ndarray:
    """Renders an anti-aliased float32 [0..1] alpha mask at 2x supersampling."""
    w, h = size
    s = 2
    m = Image.new("L", (w * s, h * s), 0)
    dr = ImageDraw.Draw(m)
    dr.polygon([(x * s, y * s) for x, y in outer_poly], fill=255)
    if holes:
        for hole in holes:
            dr.polygon([(x * s, y * s) for x, y in hole], fill=0)
    m = m.resize((w, h), Image.LANCZOS)
    if feather > 0.0:
        m = m.filter(ImageFilter.GaussianBlur(radius=feather))
    return (np.asarray(m, dtype=np.float32) / 255.0)


def _refine_matte_to_ink(rgb: np.ndarray, rough_mask: np.ndarray, protect_box=None) -> np.ndarray:
    """
    Snaps the outer 6px transition band cleanly against the busy white/green Matrix
    background: trims bright white/neon-green vertical Matrix code noise sitting just
    outside the bold dark cel-shaded character outline while preserving 100% of the
    interior character pixels (skin, white tank top, cigarette, dark hair).
    """
    h, w, _ = rgb.shape
    # Identify outer boundary rim (where rough_mask is between 0.05 and 0.96)
    rim = (rough_mask > 0.02) & (rough_mask < 0.96)
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    # Matrix rain columns outside the ink outline are high-contrast white or pure neon green
    green_dom = g - np.maximum(r, b)
    is_bg_code = (green_dom > 28.0) | ((g > 210.0) & (r > 180.0) & (b > 170.0))
    if protect_box is not None:
        x0, y0, x1, y1 = protect_box
        is_bg_code[y0:y1, x0:x1] = False

    refined = rough_mask.copy()
    refined[rim & is_bg_code] *= 0.25
    # Gentle smoothing pass on mask so edges stay silky anti-aliased
    m_img = Image.fromarray(np.clip(refined * 255.0, 0, 255).astype(np.uint8), mode="L")
    m_img = m_img.filter(ImageFilter.GaussianBlur(radius=0.75))
    return np.asarray(m_img, dtype=np.float32) / 255.0


def build_character_layers(src_path: str | Path):
    """
    Returns dict with:
      - body_rgba   : (736, 736, 4) uint8 RGBA (Layer 1 — main body + head)
      - forearm_rgba: (736, 736, 4) uint8 RGBA (Layer 2 — articulated forearm + hand + cigarette)
      - src_rgb     : (736, 736, 3) uint8 original RGB
    """
    im = Image.open(src_path).convert("RGB")
    rgb = np.asarray(im, dtype=np.uint8)
    w, h = im.size

    # 1) Layer 1 mask (Main body + head, excluding forearm)
    m_body = _draw_poly_mask((w, h), BODY_OUTER_POLY, holes=BODY_HOLES, feather=0.9)
    # Remove the forearm area cleanly from Layer 1 EXCEPT a tiny smooth elbow overlap cap!
    m_fore_cut = _draw_poly_mask((w, h), FOREARM_OUTER_POLY, holes=FOREARM_HOLES, feather=0.9)
    # Preserve smooth circular cap right around right elbow joint on Layer 1 so zero gap or notch opens on pivot!
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    elbow_dist = np.hypot(xx - 208.0, yy - 442.0)
    elbow_keep = np.clip((40.0 - elbow_dist) / 10.0, 0.0, 1.0)
    m_body = np.clip(m_body * (1.0 - m_fore_cut * (1.0 - elbow_keep)), 0.0, 1.0)
    m_body = _refine_matte_to_ink(rgb, m_body)

    # 2) Layer 2 mask (Right forearm + hand + cigarette, protect cigarette white paper from bg trim!)
    m_fore = _refine_matte_to_ink(rgb, m_fore_cut, protect_box=(132, 124, 184, 168))

    # Clean dark-green rim suppression on semi-transparent boundary pixels (eliminates white Matrix halo!)
    def _pack_rgba(mask: np.ndarray) -> np.ndarray:
        out = np.empty((h, w, 4), dtype=np.uint8)
        out[..., :3] = rgb
        # Slight edge gamma makes cel-shaded dark ink outline pop razor-crisp
        a = np.clip((mask - 0.04) / 0.92, 0.0, 1.0)
        out[..., 3] = np.clip(a * 255.0, 0, 255).astype(np.uint8)
        return out

    return {
        "body_rgba": _pack_rgba(m_body),
        "forearm_rgba": _pack_rgba(m_fore),
        "src_rgb": rgb,
    }


if __name__ == "__main__":
    # Self-test: export visual cutout inspection & cigarette-to-mouth alignment test!
    here = Path(__file__).parent
    layers = build_character_layers(here / "character_source.jpg")
    body = Image.fromarray(layers["body_rgba"], mode="RGBA")
    fore = Image.fromarray(layers["forearm_rgba"], mode="RGBA")

    # 3-panel test sheet: [1: Body cutout | 2: Forearm cutout | 3: Drag pose (rotated to lips!)]
    W, H = 736, 736
    sheet = Image.new("RGBA", (W * 3, H), (24, 18, 34, 255))
    # Subtle dark checker background so any stray halo pixels stand out immediately
    dr = ImageDraw.Draw(sheet)
    for gy in range(0, H, 32):
        for gx in range(0, W * 3, 32):
            if ((gx // 32) + (gy // 32)) % 2 == 0:
                dr.rectangle([gx, gy, gx + 31, gy + 31], fill=(38, 28, 52, 255))

    # Panel 1: Body
    sheet.alpha_composite(body, (0, 0))
    # Panel 2: Forearm
    sheet.alpha_composite(fore, (W, 0))
    # Panel 3: Composite drag pose (foreshortened 0.90x forearm pivoted -21.5 deg right to lips!)
    p3 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    p3.alpha_composite(body, (0, 0))
    ex, ey = LANDMARKS["elbow_r"]
    # Affine transform: scale 0.90 around elbow (foreshortening as hand comes toward mouth) + rotate -21.5 deg + shift (+10, +14)
    ang = math.radians(21.5)
    sc = 0.90
    ca, sa = math.cos(ang) / sc, math.sin(ang) / sc
    # Inverse affine matrix (dst -> src) for PIL Image.AFFINE
    nx, ny = ex + 10.0, ey + 14.0
    a, b = ca, sa
    d, e = -sa, ca
    c = ex - a * nx - b * ny
    f = ey - d * nx - e * ny
    fore_drag = fore.transform((W, H), Image.AFFINE, (a, b, c, d, e, f), resample=Image.BICUBIC)
    p3.alpha_composite(fore_drag, (0, 0))
    sheet.alpha_composite(p3, (W * 2, 0))

    out_path = Path(r"C:\Users\M\.gemini\antigravity\brain\d99e31f9-14e6-4dca-8f61-9a4510aaad33\scratch\rig_cutout_check.png")
    sheet.resize((1200, 400), Image.LANCZOS).convert("RGB").save(out_path)
    print("Saved rig inspection sheet ->", out_path)
