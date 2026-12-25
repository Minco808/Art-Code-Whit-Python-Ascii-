"""
GLSL 330 Shaders for the 3D Interactive Matrix Cat (True Feline + Brilliant Floor Edition).

Upgrades:
  - Continuous, lively S-wave wagging/swishing on the long feline tail in SKINNING_GLSL
  - Sleek photorealistic feline almond eyes (pointed inner tear duct, deep glossy dark emerald
    orb, razor-sharp tall vertical slit pupil, crisp neon emerald contour — matching the photo!)
  - Camera-facing tapered 3D glowing ribbons for bold eyebrow whiskers, lush curved cheek
    whiskers, and crisp glowing triangular cat nose + 'ω' mouth!
  - Dedicated blazing luminous reflective Matrix floor plane (Y = 0) with neon paw-contact
    puddles, concentric Matrix ripples, bright sparkling droplets, and vivid vertical mirror drips!
"""

SKINNING_GLSL = """
uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_cam_pos;
uniform vec3 u_head_pivot;
uniform mat3 u_head_rot;
uniform mat3 u_body_rot;
uniform float u_torso_yaw;
uniform float u_time;
uniform float u_reflect;

mat3 rot_y(float a) {
    float c = cos(a);
    float s = sin(a);
    // Column-major: +a rotates +Z toward +X (screen right)
    return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c);
}

mat3 slerp_identity(mat3 target, float w) {
    if (w <= 0.001) return mat3(1.0);
    if (w >= 0.999) return target;
    mat3 m = mat3(1.0) * (1.0 - w) + target * w;
    vec3 c0 = normalize(m[0]);
    vec3 c1 = normalize(m[1] - c0 * dot(c0, m[1]));
    vec3 c2 = cross(c0, c1);
    return mat3(c0, c1, c2);
}

void skin_cat_vertex(
    vec3 local_pos,
    vec3 local_norm,
    float head_w,
    float breath_w,
    float part_id,
    out vec3 world_pos,
    out vec3 world_norm
) {
    vec3 p = local_pos;
    vec3 n = normalize(local_norm);

    // 1. Rhythmic living feline breathing on chest & ribs
    if (part_id < 6.5 || part_id > 7.5) {
        float breath = sin(u_time * 2.05) * 0.5 + 0.5;
        float expand = (breath - 0.35) * 0.018 * breath_w;
        p += vec3(n.x * expand * 1.1, expand * 0.45, n.z * expand * 1.35);
    } else if (part_id > 6.5 && part_id < 7.5) {
        // 2. Continuous graceful feline S-wave tail wagging/swishing (breath_w stores tail t in [0..1])
        float t = clamp(breath_w, 0.0, 1.0);
        float amp = pow(t, 1.35);
        // Traveling wave propagating smoothly from tail base to curled tip!
        float wave1 = sin(u_time * 2.15 - t * 3.1) * 0.165 * amp;
        float wave2 = sin(u_time * 4.30 - t * 5.2) * 0.032 * (t * t);
        float lift  = cos(u_time * 2.15 - t * 2.4) * 0.068 * amp;
        p.x += wave1 + wave2;
        p.z += (wave1 * 0.65) + cos(u_time * 2.15 - t * 3.1) * 0.045 * amp;
        p.y = max(0.018, p.y + lift);
    }

    // 3. Smooth articulated 3D head + compact neck tracking
    if (head_w > 0.001) {
        mat3 rh = slerp_identity(u_head_rot, head_w);
        p = u_head_pivot + rh * (p - u_head_pivot);
        n = rh * n;
    }

    // 4. Subtle upper-chest anticipation when head turns far left/right
    float chest_follow = smoothstep(0.50, 1.22, local_pos.y) * (1.0 - head_w) * 0.14;
    if (chest_follow > 0.001 && (part_id < 6.5 || part_id > 7.5)) {
        mat3 rt = rot_y(u_torso_yaw * chest_follow);
        vec3 shoulder_piv = vec3(0.0, 0.78, 0.02);
        p = shoulder_piv + rt * (p - shoulder_piv);
        n = rt * n;
    }

    // 5. Graceful 3/4 sitting stance
    world_pos = u_body_rot * p;
    world_norm = normalize(u_body_rot * n);

    // 6. Mirrored reflection below Y = 0
    if (u_reflect > 0.5) {
        world_pos.y = -world_pos.y * 0.88;
        world_norm.y = -world_norm.y;
    }
}
"""


# ---------------------------------------------------------------------------
# 1. DARK OBSIDIAN HOLOGRAPHIC INNER SHELL (Depth Occlusion + Subtle Rim)
# ---------------------------------------------------------------------------
SHELL_VERT = (
    "#version 330 core\n"
    + SKINNING_GLSL
    + """
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_norm;
layout(location = 2) in float in_head_w;
layout(location = 3) in float in_breath_w;
layout(location = 4) in float in_part_id;

out vec3 v_world_pos;
out vec3 v_world_norm;
out float v_part_id;

void main() {
    vec3 wp, wn;
    skin_cat_vertex(in_pos, in_norm, in_head_w, in_breath_w, in_part_id, wp, wn);
    v_world_pos = wp;
    v_world_norm = wn;
    v_part_id = in_part_id;
    gl_Position = u_proj * u_view * vec4(wp, 1.0);
}
"""
)

SHELL_FRAG = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_world_norm;
in float v_part_id;

uniform vec3 u_cam_pos;
uniform int u_palette;

out vec4 fragColor;

void main() {
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 N = normalize(v_world_norm);
    float ndotv = max(dot(N, V), 0.0);
    float fresnel = pow(1.0 - ndotv, 3.0);

    float back_left = pow(clamp(-N.x * 0.90 + 0.10, 0.0, 1.0), 1.8);
    vec3 rim_em = vec3(0.01, 0.36, 0.08);
    vec3 rim_cy = vec3(0.04, 0.45, 0.36);
    if (u_palette == 1) rim_cy = vec3(0.02, 0.40, 0.10);
    else if (u_palette == 2) {
        rim_em = vec3(0.01, 0.30, 0.42);
        rim_cy = vec3(0.05, 0.46, 0.52);
    }

    vec3 rim_col = mix(rim_em, rim_cy, back_left * 0.78);
    vec3 core_col = vec3(0.0005, 0.0045, 0.001) + rim_col * fresnel * 0.34;

    if (v_part_id > 3.5 && v_part_id < 5.5) {
        core_col += vec3(0.002, 0.024, 0.005) * (0.25 + 0.75 * fresnel);
    }

    // Subtle upward emerald bounce from the blazing illuminated Matrix floor onto the paws!
    float floor_bounce = exp(-max(v_world_pos.y, 0.0) * 11.0);
    core_col += vec3(0.008, 0.16, 0.04) * floor_bounce * 0.45;

    fragColor = vec4(core_col, 1.0);
}
"""


# ---------------------------------------------------------------------------
# 2. INSTANCED 3D LIVING MATRIX CODE STREAM SHADER
# ---------------------------------------------------------------------------
GLYPH_VERT = (
    "#version 330 core\n"
    + SKINNING_GLSL
    + """
layout(location = 0) in vec2 in_quad;
layout(location = 1) in vec3 in_pos;
layout(location = 2) in vec3 in_norm;
layout(location = 3) in float in_col_id;
layout(location = 4) in float in_stream_v;
layout(location = 5) in float in_size;
layout(location = 6) in float in_head_w;
layout(location = 7) in float in_breath_w;
layout(location = 8) in float in_part_id;

uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
uniform int u_palette;

out vec2 v_uv;
out vec3 v_color;
out float v_alpha;
out float v_is_dot;

float hash11(float p) {
    p = fract(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

void main() {
    vec3 wp, wn;
    skin_cat_vertex(in_pos, in_norm, in_head_w, in_breath_w, in_part_id, wp, wn);

    // Vivid mirrored reflection below floor
    float reflect_fade = 1.0;
    if (u_reflect > 0.5) {
        if (in_pos.y > 0.82) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            v_alpha = 0.0;
            v_color = vec3(0.0);
            v_uv = vec2(0.0);
            v_is_dot = 0.0;
            return;
        }
        reflect_fade = exp(-in_pos.y * 3.0) * 0.92;
        wp.x += sin(u_time * 2.2 + wp.y * 14.0 + in_col_id * 0.7) * 0.005 * (-wp.y);
    }

    vec3 V = normalize(u_cam_pos - wp);
    float ndotv = dot(wn, V);
    float facing = smoothstep(-0.20, 0.20, ndotv);

    // --- CASCADING MATRIX CODE FLOW INSIDE THE CAT'S BODY ---
    float h0 = hash11(in_col_id * 1.37 + 0.13);
    float h1 = hash11(in_col_id * 4.91 + 7.21);
    float h2 = hash11(in_col_id * 9.13 + in_stream_v * 17.3);

    float speed1 = 0.45 + h0 * 0.65;
    float speed2 = 0.28 + h1 * 0.42;
    float wave1 = fract(in_stream_v * (0.68 + 0.42 * h1) + u_time * speed1 + h0);
    float wave2 = fract(in_stream_v * (1.28 + 0.35 * h0) + u_time * speed2 + h1 * 3.7);

    float tail1 = pow(1.0 - wave1, 2.5);
    float head1 = 1.0 - smoothstep(0.0, 0.068, wave1);
    float tail2 = pow(1.0 - wave2, 3.1) * 0.55;
    float head2 = (1.0 - smoothstep(0.0, 0.048, wave2)) * 0.50;

    float rain_energy = 0.18 + 0.94 * max(tail1, tail2) + 1.25 * max(head1, head2);

    float tick = floor(u_time * (5.2 + h0 * 6.0) + in_stream_v * 16.0 + h1 * 21.0);
    float flicker = 0.78 + 0.32 * hash11(tick + in_col_id * 3.1);

    float fresnel = pow(1.0 - clamp(ndotv, 0.0, 1.0), 2.2);
    float cyan_rim = pow(clamp(-wn.x * 0.92 - wn.z * 0.10 + 0.08, 0.0, 1.0), 2.0) * (0.25 + 0.75 * fresnel);
    float front_sculpt = clamp(wn.z * 0.72 + wn.y * 0.28, 0.0, 1.0);

    vec3 col_deep  = vec3(0.00, 0.38, 0.04);
    vec3 col_neon  = vec3(0.03, 1.00, 0.18);
    vec3 col_cyan  = vec3(0.05, 0.94, 0.76);
    vec3 col_white = vec3(0.72, 1.00, 0.78);

    if (u_palette == 1) {
        col_cyan = vec3(0.08, 1.00, 0.26);
    } else if (u_palette == 2) {
        col_deep  = vec3(0.00, 0.32, 0.44);
        col_neon  = vec3(0.06, 0.88, 1.00);
        col_cyan  = vec3(0.24, 1.00, 0.86);
        col_white = vec3(0.80, 0.98, 1.00);
    }

    vec3 base_col = mix(col_deep, col_neon, clamp(0.28 + 0.72 * clamp(rain_energy * 0.65, 0.0, 1.0), 0.0, 1.0));
    base_col = mix(base_col, col_cyan, cyan_rim * 0.68);

    float intensity = rain_energy * flicker * (0.64 + 0.88 * fresnel + 0.46 * front_sculpt);

    // Anatomical highlights:
    // 1. Inner ear cavities (vivid neon emerald!)
    if (in_part_id > 4.5 && in_part_id < 5.5) {
        float ear_cup_grad = 1.0 - smoothstep(1.70, 2.04, in_pos.y);
        intensity *= (1.05 + 0.95 * ear_cup_grad);
        base_col = mix(col_neon, col_deep, 0.06);
    }
    // 2. Outer ear silhouette
    else if (in_part_id > 3.5 && in_part_id < 4.5) {
        intensity *= 1.05;
    }
    // 3. Nose tip crisp highlight
    else if (in_part_id > 7.5 && in_part_id < 8.5) {
        intensity *= 1.55;
        base_col = mix(col_neon, col_white, 0.32);
    }
    // 4. Sculpted front legs (extra clarity so legs stand out cleanly from the torso!)
    else if (in_part_id > 8.5) {
        intensity *= 1.32;
    }
    // 5. Muzzle & whisker pads
    else if (in_part_id > 2.5 && in_part_id < 3.5) {
        intensity *= 1.35;
    }
    // 6. Proud glowing chest/throat waterfall
    else if (in_part_id > 0.5 && in_part_id < 1.5) {
        intensity *= 1.44;
    }
    // 7. Prominent blazing glowing paws resting on the bright Matrix floor!
    else if (in_part_id > 5.5 && in_part_id < 6.5) {
        float paw_rim = exp(-max(in_pos.y, 0.0) * 11.0);
        intensity *= (1.45 + 1.15 * paw_rim);
        base_col = mix(base_col, col_white, paw_rim * 0.32);
    }
    // 8. Expressive swaying tail brightly lit so it stands out unmistakably!
    else if (in_part_id > 6.5 && in_part_id < 7.5) {
        intensity *= 1.38;
        base_col = mix(base_col, col_cyan, 0.25 * fresnel);
    }

    float spark = max(head1, head2);
    vec3 final_col = mix(base_col, col_white, clamp(spark * 0.58, 0.0, 0.65)) * intensity;

    float sz = in_size * (0.88 + 0.30 * spark);
    vec2 quad_scaled = in_quad * sz;
    if (u_reflect > 0.5) {
        quad_scaled.x *= 0.80;
        quad_scaled.y *= 3.0;
    }

    vec3 bill_pos = wp + u_cam_right * quad_scaled.x + u_cam_up * quad_scaled.y;
    gl_Position = u_proj * u_view * vec4(bill_pos, 1.0);

    float glyph_idx = floor(mod(hash11(tick * 0.73 + in_col_id * 11.7 + in_stream_v * 31.1) * 64.0, 64.0));
    float gx = mod(glyph_idx, 8.0);
    float gy = floor(glyph_idx / 8.0);
    vec2 local_uv = in_quad + 0.5;
    v_uv = (vec2(gx, gy) + local_uv) / 8.0;

    v_is_dot = step(0.84, h2) * (1.0 - step(0.35, spark));
    v_color = final_col * reflect_fade;
    v_alpha = clamp(facing * (0.30 + 0.70 * clamp(rain_energy * 0.72, 0.0, 1.0)) * reflect_fade, 0.0, 1.0);
}
"""
)

GLYPH_FRAG = """
#version 330 core
in vec2 v_uv;
in vec3 v_color;
in float v_alpha;
in float v_is_dot;

uniform sampler2D u_atlas;

out vec4 fragColor;

void main() {
    if (v_alpha < 0.02) discard;

    float mask;
    if (v_is_dot > 0.5) {
        vec2 cell_uv = fract(v_uv * 8.0) - 0.5;
        float r = length(cell_uv) * 2.0;
        mask = exp(-r * r * 5.2);
    } else {
        float g = texture(u_atlas, v_uv).r;
        float crisp = smoothstep(0.18, 0.62, g);
        vec2 cell_uv = fract(v_uv * 8.0) - 0.5;
        float glow = exp(-dot(cell_uv, cell_uv) * 18.0) * 0.14;
        mask = clamp(crisp * 1.18 + glow, 0.0, 1.25);
    }

    if (mask < 0.04) discard;
    fragColor = vec4(v_color * mask * v_alpha, 1.0);
}
"""


# ---------------------------------------------------------------------------
# 3. REALISTIC PREDATORY FELINE ALMOND EYES (Pointed Inner Corner + Deep Slit Pupil)
# ---------------------------------------------------------------------------
EYE_VERT = (
    "#version 330 core\n"
    + SKINNING_GLSL
    + """
layout(location = 0) in vec2 in_quad;  // [-1, 1]

uniform vec3 u_eye_center;
uniform mat3 u_eye_frame;
uniform float u_eye_side;

out vec2 v_uv;
out float v_side;

void main() {
    vec2 q = in_quad;
    // Larger, sleeker true feline almond eye (wider & deeper set than rabbit eyes!)
    float rx = 0.082;
    float ry = 0.052;
    vec3 local_eye = vec3(q.x * rx, q.y * ry, 0.018 * (1.0 - 0.55 * dot(q, q)) + 0.006);
    vec3 local_pos = u_eye_center + u_eye_frame * local_eye;
    vec3 local_norm = u_eye_frame * vec3(0.0, 0.0, 1.0);

    vec3 wp, wn;
    skin_cat_vertex(local_pos, local_norm, 1.0, 0.0, 2.0, wp, wn);
    gl_Position = u_proj * u_view * vec4(wp, 1.0);
    v_uv = q;
    v_side = u_eye_side;
}
"""
)

EYE_FRAG = """
#version 330 core
in vec2 v_uv;
in float v_side;

uniform vec2 u_gaze;
uniform float u_blink;
uniform float u_dilation;
uniform float u_time;
uniform int u_palette;

out vec4 fragColor;

void main() {
    // Flip horizontal coordinate so u = -1 is ALWAYS inner tear-duct (nose side), +1 is outer corner!
    float u = v_uv.x * v_side;
    float y = v_uv.y;
    if (abs(u) >= 0.995) discard;

    // Classic pointed feline almond curve:
    //  - Sharp downward-dipping inner tear-duct corner (u = -1)
    //  - High graceful cat-eye upper lid cresting slightly toward outer-center
    //  - Sweeping upturned outer corner (u = +1)
    float t = u * 0.5 + 0.5; // 0 = inner tear duct, 1 = outer corner
    float corner_slope = mix(-0.18, 0.14, t);
    float open_amt = max(0.02, 1.0 - u_blink);

    // Sharp pointed inner & outer corners via pow(sin(pi*t), p)
    float sin_t = max(0.0, sin(3.14159265 * t));
    float upper_arch = 0.92 * pow(sin_t, 0.78) * (0.90 + 0.18 * t);
    float lower_arch = 0.76 * pow(sin_t, 0.88) * (1.08 - 0.14 * t);

    float upper_y = corner_slope + upper_arch * open_amt;
    float lower_y = corner_slope - lower_arch * open_amt;

    float d_up = upper_y - y;
    float d_lo = y - lower_y;
    float inside = min(d_up, d_lo);

    if (inside < -0.18) discard;

    // Vivid sculpted neon emerald feline eyeliner contour (matches the iconic eyes in the photo!)
    float rim_dist = abs(inside);
    // Slightly bolder bright emerald corner accent at inner tear duct & lower lid like the reference photo
    float inner_boost = 1.0 + 0.55 * exp(-pow((t - 0.12) * 4.5, 2.0));
    float rim_glow = exp(-rim_dist * rim_dist * 145.0) * 1.25 * inner_boost;

    vec3 col_rim = (u_palette == 2) ? vec3(0.10, 0.92, 1.00) : vec3(0.08, 1.00, 0.24);

    if (inside < 0.0) {
        float a = smoothstep(-0.18, 0.0, inside) * rim_glow;
        if (a < 0.02) discard;
        fragColor = vec4(col_rim * a, clamp(a, 0.0, 1.0));
        return;
    }

    // Gaze-tracking iris & tall vertical cat slit pupil (in world-aligned X so both eyes move together!)
    vec2 gaze_shift = vec2(u_gaze.x * 0.34, u_gaze.y * 0.24);
    vec2 ip = v_uv - gaze_shift;
    vec2 ic = vec2(ip.x * 1.38, ip.y * 0.92);
    float r = length(ic);
    float ang = atan(ic.y, ic.x);

    // Glossy deep dark-emerald translucent cat iris (less cartoonish bright rings, more photorealistic!)
    float iris_mask = 1.0 - smoothstep(0.76, 0.95, r);
    float fibers = 0.45 + 0.55 * sin(ang * 24.0 + sin(r * 10.0 - u_time * 1.2));
    // Rich translucent crescent light wrapping inside the glass eye (exactly like the reference photo!)
    float side_glow = smoothstep(0.18, 0.72, abs(ic.x)) * (1.0 - smoothstep(0.55, 0.92, r));

    // Tall, sleek, razor-sharp obsidian vertical feline slit pupil!
    float slit_w = u_dilation * 0.92;
    float slit_h = 0.78;
    float py_norm = clamp(ic.y / slit_h, -1.0, 1.0);
    float slit_half_x = slit_w * pow(max(0.0, 1.0 - py_norm * py_norm), 0.80);
    float pupil_dist = max(abs(ic.x) - slit_half_x, abs(ic.y) - slit_h);
    float is_pupil = 1.0 - smoothstep(-0.02, 0.04, pupil_dist);

    vec3 col_iris_dark = vec3(0.002, 0.08, 0.015);
    vec3 col_iris_mid  = vec3(0.03, 0.68, 0.14);
    vec3 col_iris_hot  = vec3(0.28, 1.00, 0.38);
    if (u_palette == 2) {
        col_iris_dark = vec3(0.002, 0.06, 0.10);
        col_iris_mid  = vec3(0.04, 0.68, 0.90);
        col_iris_hot  = vec3(0.36, 0.96, 1.00);
    }

    vec3 iris_col = mix(col_iris_dark, col_iris_mid, (0.35 + 0.65 * side_glow) * (0.55 + 0.45 * fibers));
    iris_col += col_iris_hot * side_glow * 0.38;

    vec3 col = mix(vec3(0.001, 0.018, 0.004), iris_col, iris_mask);
    // Razor-crisp glowing emerald edge flanking the vertical slit pupil (matches reference photo!)
    float pupil_edge = (1.0 - smoothstep(0.015, 0.11, abs(pupil_dist))) * (1.0 - is_pupil * 0.92);
    col += col_iris_hot * pupil_edge * 0.68;
    // Deep pitch-black glossy feline vertical slit pupil
    col = mix(col, vec3(0.0005, 0.003, 0.001), is_pupil * 0.99);

    // Deep upper eyelid cast shadow for authentic 3D feline stare
    float lid_shadow = smoothstep(0.0, 0.36, d_up);
    col *= (0.34 + 0.66 * lid_shadow);

    // Subtle crisp glass catchlight on the cornea
    vec2 spec_p = ic - vec2(-0.24 * v_side + 0.16, 0.28);
    float spec = exp(-dot(spec_p, spec_p) * 95.0);
    col += vec3(0.74, 1.00, 0.80) * spec * 1.10;

    // Luminous emerald cat-eye contour
    col += col_rim * rim_glow;

    fragColor = vec4(col, 1.0);
}
"""


# ---------------------------------------------------------------------------
# 4. TAPERED 3D GLOWING RIBBONS (Cheek Whiskers, Bold Eyebrows, Nose & Mouth!)
# ---------------------------------------------------------------------------
RIBBON_VERT = (
    "#version 330 core\n"
    + SKINNING_GLSL
    + """
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_tangent;
layout(location = 2) in float in_side_sign;
layout(location = 3) in float in_t;
layout(location = 4) in float in_width;
layout(location = 5) in float in_phase;
layout(location = 6) in float in_kind;
layout(location = 7) in float in_head_w;

out float v_across;
out float v_t;
out float v_phase;
out float v_kind;

void main() {
    vec3 p = in_pos;
    // Gentle organic tip sway for whiskers (kind 0) and eyebrow whiskers (kind 1)
    if (in_kind < 1.5) {
        float tip = in_t * in_t;
        p.y += sin(u_time * 2.1 + in_phase) * 0.009 * tip;
        p.z += cos(u_time * 1.7 + in_phase * 1.3) * 0.007 * tip;
    }

    vec3 wp, wt;
    skin_cat_vertex(p, in_tangent, in_head_w, 0.0, 2.0, wp, wt);

    // Expand smoothly perpendicular to camera view ray for crisp resolution-independent ribbon width!
    vec3 V = normalize(u_cam_pos - wp);
    vec3 perp = normalize(cross(wt, V) + vec3(0.0001, 0.0001, 0.0));
    vec3 final_pos = wp + perp * (in_side_sign * in_width);

    gl_Position = u_proj * u_view * vec4(final_pos, 1.0);
    v_across = in_side_sign;
    v_t = in_t;
    v_phase = in_phase;
    v_kind = in_kind;
}
"""
)

RIBBON_FRAG = """
#version 330 core
in float v_across;
in float v_t;
in float v_phase;
in float v_kind;

uniform float u_time;
uniform int u_palette;

out vec4 fragColor;

void main() {
    // Smooth anti-aliased glowing core across ribbon width
    float profile = exp(-v_across * v_across * 5.2);
    if (profile < 0.03) discard;

    vec3 c_main = (u_palette == 2) ? vec3(0.14, 0.92, 1.00) : vec3(0.10, 1.00, 0.30);
    vec3 c_hot  = vec3(0.78, 1.00, 0.84);

    if (v_kind > 1.5 && v_kind < 2.5) {
        // Kind 2: Crisp glowing triangular cat nose (▼), philtrum & subtle 'ω' mouth!
        float shimmer = 0.85 + 0.15 * sin(u_time * 3.5 + v_t * 14.0 + v_phase);
        vec3 col = mix(c_main, c_hot, 0.38) * 1.25 * shimmer * profile;
        fragColor = vec4(col, 1.0);
        return;
    }

    if (v_kind > 2.5) {
        // Kind 3: Subtle glowing feline eyebrow ridge arch
        float fade = sin(v_t * 3.14159265);
        vec3 col = c_main * 0.72 * fade * profile;
        fragColor = vec4(col, 1.0);
        return;
    }

    // Kind 0 (cheek whiskers) & Kind 1 (bold arching eyebrow whiskers!)
    float is_brow = step(0.5, v_kind);
    float pulse = pow(1.0 - fract(v_t * 1.25 - u_time * 0.80 + v_phase), 3.0);
    float fade = smoothstep(0.0, 0.08, v_t) * pow(1.0 - v_t, 0.62);
    // Subtle beaded Matrix sparkle along each whisker strand (like the reference photo!)
    float beads = 0.70 + 0.30 * sin(v_t * 42.0 - u_time * 5.5 + v_phase);
    float boost = mix(0.95, 1.35, is_brow);

    vec3 col = mix(c_main, c_hot, 0.25 + 0.55 * pulse) * (0.65 + 0.85 * pulse) * beads * fade * profile * boost;
    fragColor = vec4(col, 1.0);
}
"""


# ---------------------------------------------------------------------------
# 5A. BLAZING LUMINOUS REFLECTIVE MATRIX FLOOR PLANE (Y = 0)
# ---------------------------------------------------------------------------
FLOOR_PLANE_VERT = """
#version 330 core
layout(location = 0) in vec2 in_pos;  // [-1, 1]

uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_world_pos;

void main() {
    // Large floor quad right at Y = 0.001
    vec3 wp = vec3(in_pos.x * 3.8, 0.001, in_pos.y * 3.2 + 0.15);
    v_world_pos = wp;
    gl_Position = u_proj * u_view * vec4(wp, 1.0);
}
"""

FLOOR_PLANE_FRAG = """
#version 330 core
in vec3 v_world_pos;

uniform float u_time;
uniform mat3 u_body_rot;
uniform int u_palette;

out vec4 fragColor;

void main() {
    // Transform floor coords into body-local space so paw-contact pools hug the exact paws!
    vec3 lp = transpose(u_body_rot) * v_world_pos;
    vec2 p = lp.xz;

    // 1. Crisp luminous Matrix emerald halo tightly hugging both front paws!
    float d_paw_l = length((p - vec2(-0.15, 0.40)) * vec2(1.55, 1.25));
    float d_paw_r = length((p - vec2( 0.15, 0.40)) * vec2(1.55, 1.25));
    float paw_glow = exp(-d_paw_l * d_paw_l * 14.0) + exp(-d_paw_r * d_paw_r * 14.0);

    // 2. Crisp neon floor shoreline hugging the sitting haunches & base (like the photo!)
    float d_base = length((p - vec2(0.0, -0.02)) * vec2(0.95, 0.85));
    float base_rim = exp(-pow((d_base - 0.44) * 4.5, 2.0)) * 0.72 + exp(-d_base * d_base * 4.2) * 0.36;

    // 3. Soft emerald glow beneath the swaying left tail
    float d_tail = length((p - vec2(-0.55, -0.18)) * vec2(1.1, 1.4));
    float tail_glow = exp(-d_tail * d_tail * 5.8) * 0.34;

    // 4. Shimmering animated radial Matrix ripples fading smoothly to pure black well before edges
    float r_all = length(p - vec2(0.0, 0.12));
    float ripple1 = 0.5 + 0.5 * sin(r_all * 18.0 - u_time * 3.0);
    float ripple2 = 0.5 + 0.5 * sin(r_all * 10.0 - u_time * 1.8);
    float outer_fade = exp(-r_all * r_all * 1.45) * (1.0 - smoothstep(0.9, 2.35, r_all));

    float shimmer = (0.18 + 0.32 * ripple1 * ripple2) * outer_fade;

    float total = paw_glow * 0.82 + base_rim * 0.62 + tail_glow + shimmer * 0.42;

    // Saturated rich Matrix emerald floor (never washes into flat white fog!)
    vec3 c_deep = vec3(0.00, 0.42, 0.06);
    vec3 c_neon = vec3(0.03, 1.00, 0.20);
    vec3 c_hot  = vec3(0.32, 1.00, 0.48);
    if (u_palette == 2) {
        c_deep = vec3(0.00, 0.36, 0.50);
        c_neon = vec3(0.06, 0.88, 1.00);
        c_hot  = vec3(0.45, 0.98, 1.00);
    }

    vec3 col = mix(c_deep, c_neon, clamp(total * 0.75, 0.0, 1.0));
    col = mix(col, c_hot, clamp((paw_glow + base_rim * 0.35) * 0.25, 0.0, 0.48));
    col *= total * 0.78;

    if (dot(col, vec3(1.0)) < 0.006) discard;
    fragColor = vec4(col, 1.0);
}
"""


# ---------------------------------------------------------------------------
# 5B. BRIGHT SPARKLING FLOOR MICRO-DROPLETS & VIVID VERTICAL REFLECTION STREAKS
# ---------------------------------------------------------------------------
FLOOR_VERT = """
#version 330 core
layout(location = 0) in vec2 in_quad;
layout(location = 1) in vec3 in_pos;
layout(location = 2) in float in_size;
layout(location = 3) in float in_phase;
layout(location = 4) in float in_bright;
layout(location = 5) in float in_is_streak;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
uniform float u_time;
uniform int u_palette;

out vec2 v_quad;
out vec3 v_color;
out float v_alpha;
out float v_streak;

void main() {
    vec3 p = in_pos;
    float dist = length(p.xz - vec2(0.0, 0.12));
    float ripple = 0.5 + 0.5 * sin(dist * 8.0 - u_time * 2.2 + in_phase);
    float twinkle = 0.52 + 0.48 * sin(u_time * 3.4 + in_phase * 2.7);

    vec2 q = in_quad * in_size * (0.90 + 0.42 * ripple);
    if (in_is_streak > 0.5) {
        // Vivid vertical mirror reflection light pillars pouring down below Y = 0!
        q.x *= 0.44;
        q.y *= 11.5;
    }

    vec3 wp = p + u_cam_right * q.x + u_cam_up * q.y;
    gl_Position = u_proj * u_view * vec4(wp, 1.0);

    vec3 c_em = vec3(0.05, 1.00, 0.24);
    vec3 c_cy = vec3(0.20, 1.00, 0.58);
    if (u_palette == 1) {
        c_cy = vec3(0.18, 1.00, 0.34);
    } else if (u_palette == 2) {
        c_em = vec3(0.06, 0.88, 1.00);
        c_cy = vec3(0.38, 1.00, 0.94);
    }

    v_quad = in_quad * 2.0;
    v_streak = in_is_streak;
    v_color = mix(c_em, c_cy, 0.28 + 0.38 * ripple) * in_bright * (0.68 + 0.72 * twinkle);
    v_alpha = clamp(in_bright * 0.95, 0.0, 1.0);
}
"""

FLOOR_FRAG = """
#version 330 core
in vec2 v_quad;
in vec3 v_color;
in float v_alpha;
in float v_streak;

out vec4 fragColor;

void main() {
    if (v_streak > 0.5) {
        float ax = exp(-v_quad.x * v_quad.x * 6.5);
        float ay = smoothstep(-1.0, 0.35, v_quad.y) * (1.0 - smoothstep(0.45, 1.0, v_quad.y));
        float m = ax * ay * 0.72;
        if (m < 0.02) discard;
        fragColor = vec4(v_color * m * v_alpha, 1.0);
        return;
    }
    float r2 = dot(v_quad, v_quad);
    if (r2 > 1.0) discard;
    float core = exp(-r2 * 6.5);
    float bokeh = (1.0 - smoothstep(0.55, 1.0, r2)) * 0.16;
    fragColor = vec4(v_color * (core + bokeh) * v_alpha, 1.0);
}
"""


# ---------------------------------------------------------------------------
# 6. 3D BACKGROUND MATRIX DIGITAL RAIN
# ---------------------------------------------------------------------------
RAIN_VERT = """
#version 330 core
layout(location = 0) in vec2 in_quad;
layout(location = 1) in vec3 in_col_pos;
layout(location = 2) in float in_speed;
layout(location = 3) in float in_row;
layout(location = 4) in float in_seed;
layout(location = 5) in float in_scale;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
uniform float u_time;
uniform int u_palette;

out vec2 v_uv;
out vec3 v_color;
out float v_alpha;

float hash11(float p) {
    p = fract(p * 0.1031);
    p *= p + 33.33;
    p *= p + p;
    return fract(p);
}

void main() {
    float span = 4.6;
    float y_head = 3.1 - mod(u_time * in_speed + in_col_pos.y, span);
    float y = y_head + in_row * (in_scale * 1.22);

    float y_fade = smoothstep(-0.95, 0.0, y) * (1.0 - smoothstep(2.20, 3.05, y));
    float trail_t = in_row / 20.0;
    float trail = pow(max(0.0, 1.0 - trail_t), 2.1);
    float is_head = step(in_row, 0.5);

    vec3 wp = vec3(in_col_pos.x, y, in_col_pos.z);
    float depth_fade = clamp(1.0 - (-wp.z - 0.5) * 0.20, 0.14, 0.90);

    vec3 bill = wp + u_cam_right * (in_quad.x * in_scale) + u_cam_up * (in_quad.y * in_scale);
    gl_Position = u_proj * u_view * vec4(bill, 1.0);

    float tick = floor(u_time * (3.8 + in_speed * 2.0) + in_row * 1.7 + in_seed * 19.0);
    float gidx = floor(mod(hash11(tick + in_seed * 7.3) * 64.0, 64.0));
    vec2 cell = vec2(mod(gidx, 8.0), floor(gidx / 8.0));
    v_uv = (cell + (in_quad + 0.5)) / 8.0;

    vec3 c_main = (u_palette == 2) ? vec3(0.05, 0.78, 0.96) : vec3(0.03, 0.92, 0.18);
    vec3 c_head = vec3(0.68, 1.00, 0.74);
    v_color = mix(c_main, c_head, is_head * 0.70) * (0.28 + 0.75 * is_head + 0.52 * trail) * depth_fade;
    v_alpha = trail * y_fade * depth_fade * 0.65;
}
"""

RAIN_FRAG = """
#version 330 core
in vec2 v_uv;
in vec3 v_color;
in float v_alpha;

uniform sampler2D u_atlas;

out vec4 fragColor;

void main() {
    if (v_alpha < 0.02) discard;
    float g = texture(u_atlas, v_uv).r;
    if (g < 0.06) discard;
    fragColor = vec4(v_color * g * v_alpha, 1.0);
}
"""


# ---------------------------------------------------------------------------
# 7. SUBTLE DIGITAL MOUSE CURSOR FIREFLY WISP
# ---------------------------------------------------------------------------
CURSOR_VERT = """
#version 330 core
layout(location = 0) in vec2 in_pos;
uniform vec2 u_cursor_ndc;
uniform vec2 u_aspect_scale;
out vec2 v_uv;
void main() {
    v_uv = in_pos;
    gl_Position = vec4(u_cursor_ndc + in_pos * u_aspect_scale, 0.0, 1.0);
}
"""

CURSOR_FRAG = """
#version 330 core
in vec2 v_uv;
uniform float u_time;
uniform float u_active;
uniform int u_palette;
out vec4 fragColor;
void main() {
    if (u_active < 0.01) discard;
    float r = length(v_uv);
    if (r > 1.0) discard;
    float core = exp(-r * r * 30.0);
    float ring_r = 0.50 + 0.07 * sin(u_time * 4.5);
    float ring = exp(-pow((r - ring_r) * 15.0, 2.0)) * 0.45;
    vec3 c = (u_palette == 2) ? vec3(0.20, 0.94, 1.00) : vec3(0.10, 1.00, 0.30);
    vec3 col = mix(c, vec3(0.82, 1.00, 0.86), core * 0.75) * (core * 1.25 + ring) * u_active;
    fragColor = vec4(col, 1.0);
}
"""


# ---------------------------------------------------------------------------
# 8. POST-PROCESSING: TWO-TIER HDR BLOOM + SATURATION-PRESERVING TONE MAPPING
# ---------------------------------------------------------------------------
FULLSCREEN_VERT = """
#version 330 core
layout(location = 0) in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BRIGHT_FRAG = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
out vec4 fragColor;
void main() {
    vec3 c = texture(u_scene, v_uv).rgb;
    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float soft = smoothstep(0.24, 0.90, lum);
    fragColor = vec4(c * soft, 1.0);
}
"""

BLUR_FRAG = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_dir;
out vec4 fragColor;
void main() {
    const float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
    vec3 sum = texture(u_tex, v_uv).rgb * w[0];
    for (int i = 1; i < 5; i++) {
        vec2 off = u_dir * float(i);
        sum += texture(u_tex, v_uv + off).rgb * w[i];
        sum += texture(u_tex, v_uv - off).rgb * w[i];
    }
    fragColor = vec4(sum, 1.0);
}
"""

COMPOSITE_FRAG = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform sampler2D u_bloom_tight;
uniform sampler2D u_bloom_wide;
out vec4 fragColor;

vec3 filmic_preserve_sat(vec3 x) {
    vec3 mapped = x / (1.0 + x * 0.76);
    return clamp(mapped, 0.0, 1.0);
}

void main() {
    vec3 scene = texture(u_scene, v_uv).rgb;
    vec3 b1 = texture(u_bloom_tight, v_uv).rgb;
    vec3 b2 = texture(u_bloom_wide, v_uv).rgb;

    vec3 hdr = scene + b1 * 0.62 + b2 * 0.54;

    // Subtle vignette preserving the glowing floor & pure black top corners
    vec2 vc = v_uv * 2.0 - 1.0;
    float vig = 1.0 - dot(vc * vec2(0.48, 0.36), vc * vec2(0.48, 0.36));
    hdr *= clamp(vig, 0.38, 1.0);

    vec3 mapped = filmic_preserve_sat(hdr * 1.26);
    mapped = pow(mapped, vec3(1.0 / 2.2));
    fragColor = vec4(mapped, 1.0);
}
"""
