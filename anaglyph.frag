#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_frame;
uniform sampler2D u_depth;
uniform float u_max_shift;
uniform float u_convergence;
uniform int u_enable_3d;
uniform int u_invert;
uniform int u_quality_mode;   // 0: Performance, 1: Balanced, 2: Quality
uniform int u_subtitle_lock;  // 1: Lock bottom 13% to zero-parallax convergence plane
uniform int u_letterbox_crop; // 1: Zero parallax in top/bottom 12.5% 21:9 letterbox bands
uniform vec2 u_texel_size;    // 1.0 / vec2(width, height)

// Dubois (2001) red/cyan anaglyph projection matrices (column-major).
const mat3 DUBOIS_L = mat3(
    0.456100, -0.0400822, -0.0152161,
    0.500484, -0.0378246, -0.0205971,
    0.176381, -0.0157589, -0.00546856
);
const mat3 DUBOIS_R = mat3(
    -0.0434706, 0.378476, -0.0721527,
    -0.0879388, 0.73364, -0.112961,
    -0.00155529, -0.0184503, 1.2264
);

float sample_depth(vec2 uv) {
    float d = texture(u_depth, clamp(uv, vec2(0.0), vec2(1.0))).r;
    if (u_invert == 1) {
        d = 1.0 - d;
    }
    // Gentle S-curve shaping for cleaner foreground/background separation.
    d = clamp(mix(d, d * d * (3.0 - 2.0 * d), 0.25), 0.0, 1.0);
    if (u_subtitle_lock == 1) {
        // v_uv.y = 0 at top, 1 at bottom; blend bottom 13% toward zero-parallax plane.
        float sub_mask = smoothstep(0.84, 0.90, uv.y);
        d = mix(d, u_convergence, sub_mask);
    }
    return d;
}

vec3 sample_eye_balanced(vec2 uv, float dir) {
    float d_center = sample_depth(uv);
    // Foreground boundary preservation: bias toward nearby foreground depth
    // so object silhouettes don't shear onto background parallax.
    vec2 step_uv = u_texel_size * 2.0;
    float d_max = d_center;
    d_max = max(d_max, sample_depth(uv + vec2(step_uv.x, 0.0)));
    d_max = max(d_max, sample_depth(uv - vec2(step_uv.x, 0.0)));
    float d = mix(d_center, d_max, 0.35);
    float off = (d - u_convergence) * u_max_shift * dir;
    return texture(u_frame, clamp(uv + vec2(off, 0.0), vec2(0.0), vec2(1.0))).rgb;
}

vec3 sample_eye_quality(vec2 uv, float dir) {
    // Multi-tap depth-aware view synthesis with disocclusion masking and
    // background-weighted hole filling to reduce foreground smearing.
    float d0 = sample_depth(uv);
    float off0 = (d0 - u_convergence) * u_max_shift * dir;
    vec2 warped_uv = clamp(uv + vec2(off0, 0.0), vec2(0.0), vec2(1.0));
    float d_warped = sample_depth(warped_uv);

    // Detect disocclusion: warped sample landed on a significantly nearer foreground
    // object that would otherwise smear into the exposed background gap.
    float disocc = clamp((d_warped - d0 - 0.08) * 6.0, 0.0, 1.0);

    vec3 primary = texture(u_frame, warped_uv).rgb;
    if (disocc <= 0.01) {
        return primary;
    }

    // Multi-tap neighborhood search biased toward background depth.
    vec3 accum = vec3(0.0);
    float w_sum = 0.0;
    for (int i = -2; i <= 2; ++i) {
        if (i == 0) continue;
        vec2 tap_uv = clamp(uv + vec2(float(i) * u_texel_size.x * 2.5, 0.0), vec2(0.0), vec2(1.0));
        float d_tap = sample_depth(tap_uv);
        float off_tap = (d_tap - u_convergence) * u_max_shift * dir;
        vec2 src_uv = clamp(tap_uv + vec2(off_tap, 0.0), vec2(0.0), vec2(1.0));
        // Prefer taps whose depth is close to or behind d0 (background).
        float bg_weight = exp(-max(0.0, d_tap - d0) * 12.0);
        accum += texture(u_frame, src_uv).rgb * bg_weight;
        w_sum += bg_weight;
    }
    vec3 filled = (w_sum > 1e-4) ? (accum / w_sum) : primary;
    return mix(primary, filled, disocc * 0.85);
}

void main() {
    vec3 flat_color = texture(u_frame, v_uv).rgb;
    if (u_enable_3d == 0) {
        frag_color = vec4(flat_color, 1.0);
        return;
    }
    if (u_letterbox_crop == 1 && (v_uv.y < 0.125 || v_uv.y > 0.875)) {
        frag_color = vec4(clamp(DUBOIS_L * flat_color + DUBOIS_R * flat_color, 0.0, 1.0), 1.0);
        return;
    }

    vec3 left;
    vec3 right;
    if (u_quality_mode == 0) {
        float d = sample_depth(v_uv);
        float off = (d - u_convergence) * u_max_shift;
        left  = texture(u_frame, clamp(v_uv + vec2(off, 0.0), vec2(0.0), vec2(1.0))).rgb;
        right = texture(u_frame, clamp(v_uv - vec2(off, 0.0), vec2(0.0), vec2(1.0))).rgb;
    } else if (u_quality_mode == 1) {
        left  = sample_eye_balanced(v_uv,  1.0);
        right = sample_eye_balanced(v_uv, -1.0);
    } else {
        left  = sample_eye_quality(v_uv,  1.0);
        right = sample_eye_quality(v_uv, -1.0);
    }

    frag_color = vec4(clamp(DUBOIS_L * left + DUBOIS_R * right, 0.0, 1.0), 1.0);
}
