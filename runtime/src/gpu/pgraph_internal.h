// Internal PGRAPH types shared by the state decoder (pgraph.cpp), the software
// rasteriser and the OpenGL backend (gl_backend.cpp).
#pragma once
#include <algorithm>
#include <cmath>
#include <array>
#include <cstdint>
#include <cstring>

#include "hotd3/helpers.h"
#include "hotd3/memory.h"

namespace hotd3::gpu::pgraph::detail {

using Vec4 = std::array<float, 4>;

// HOTD3 draws its 2D (HUD, text, sprites, fades) as quads at a fixed depth rather than with
// pretransformed vertices: w = 560.541 (the 2D layer: one screen pixel per unit at that distance) or
// about 0.1 (the near plane: text, the cutscene letterbox bars), besides w = 1. A draw whose vertices all share one of these is 2D ("flat").
// Text and titles also sit on a family of layers at whole multiples of w = 559.98 (2x, 3x, 5x ... 20x:
// chapter titles, the attract text), and the cutscene character profiles at w = 560.09 / 560.15.
// Those layer w values scale with the game's projection: 560.541 in Chapter 0, 84.08 from Chapter 1 on
// (the HUD plane's depth, z about 16761, stays). g_layer_scale = the HUD layer's w now / 560.541,
// learned from the HUD plane's own draws (note_layer); the other layers and the shells scale with it.
// (0.1001 and 1 don't change.)
inline float g_layer_scale = 1.0f;
inline void note_layer(float w, float z) {
    if (z > 16700.0f && z < 16800.0f && w > 2.0f && w < 5000.0f) g_layer_scale = w / 560.541f;
}
inline bool hotd3_text_layer_w(float w) {
    w /= g_layer_scale;
    if (w < 559.0f || w > 11300.0f) return false;
    const float k = std::round(w / 559.98f);
    return k >= 1.0f && k <= 20.0f && std::fabs(w - k * 559.98f) < 0.02f * k;
}
inline bool hotd3_profile_layer_w(float w) { w /= g_layer_scale; return w > 560.05f && w < 560.2f; }
inline bool hotd3_hud_layer_w(float w) { return std::fabs(w / g_layer_scale - 560.541f) < 0.05f; }
// The text layers at their Chapter 0 scale, whatever the scale now: the rankings screen (no HUD plane to learn
// the scale from) draws its rows at 5 x 559.98 even after a later chapter's demo set the scale to 0.15 -- the
// rows weren't taken for flat 2D and were stretched across the width (an F9 capture).
inline bool text_layer_unscaled_w(float w) {
    if (w < 559.0f || w > 11300.0f) return false;
    const float k = std::round(w / 559.98f);
    return k >= 1.0f && k <= 20.0f && std::fabs(w - k * 559.98f) < 0.02f * k;
}
inline bool screen_layer_w(float w, float first) {
    const bool layer = std::fabs(w - 1.0f) < 1e-4f || hotd3_hud_layer_w(w) || std::fabs(w - 0.1005f) < 0.0008f ||  // (0.1001 text, 0.101 the cutscene bars)
                       std::fabs(w - 0.5f) < 1e-5f ||  // the subtitles' shadow box
                       std::fabs(w - 168.032f) < 0.01f ||  // the title screen: logo, its glow and the copyright line
                       hotd3_text_layer_w(w) || hotd3_profile_layer_w(w) || text_layer_unscaled_w(w);
    return layer && std::fabs(w - first) <= 1e-4f * std::max(1.0f, first);
}

struct Vertex {
    float x, y, z, w;   // screen space, w = clip w
    Vec4 d0, d1, t[4];
    Vec4 b0, b1;        // back-side colours (two-sided lighting)
    float fog;
};

struct Surface {
    u32 color_base = 0, zeta_base = 0, color_pitch = 0, zeta_pitch = 0;
    u32 color_fmt = 0, zeta_fmt = 0;
    int width = 0, height = 0, scale_x = 1, scale_y = 1;
    bool swizzled = false;
    u32 sw_log_w = 0, sw_log_h = 0;
    int color_bpp() const { return (color_fmt == 3 || color_fmt == 1 || color_fmt == 2) ? 2 : (color_fmt == 9 ? 1 : 4); }
};

struct Texture {
    bool enabled = false;
    u32 base = 0, fmt = 0, w = 1, h = 1, pitch = 0, log_w = 0, log_h = 0;
    bool linear = false;
    u32 addr_u = 1, addr_v = 1;
    bool filter_linear = false;
    u32 palette = 0;
    u32 border = 0;
    bool cube = false;  // six faces, each with all its mip levels, 128-byte aligned
    // Volume (3D) texture: d slices of w x h (swizzled over x, y and z together). The renderer
    // keeps them side by side in one 2D texture (w*d x h) and filters between slices itself.
    u32 log_d = 0, d = 1;
    bool volume = false;
    u32 addr_p = 1;
    u32 levels = 1;
    // Minification: NV2A filter (1 nearest, 2 linear, 3-6 the GL mipmap modes in order
    // NEAREST_MIPMAP_NEAREST, LINEAR_MIPMAP_NEAREST, NEAREST_MIPMAP_LINEAR, LINEAR_MIPMAP_LINEAR),
    // LOD bias and the LOD clamps, in mip levels.
    u32 min_filter = 2;
    float lod_bias = 0, min_lod = 0, max_lod = 15;
};

struct Rgba {
    float r, g, b, a;
};

struct CombinerSetup {
    u32 stages = 0;
    bool mux_msb = false;
    struct Stage {
        u32 ci, ai, co, ao;
        Rgba c0, c1;
    } st[8];
    bool final = false;
    u32 f0 = 0, f1 = 0;
    Rgba fc0, fc1;
};

struct DrawState {
    Surface surf;
    CombinerSetup comb;
    int tex_used = 0;  // highest texture stage in use + 1
    Texture tex[4];
    u32 stage_modes;
    bool alpha_test, blend, depth_test, depth_write;
    u32 alpha_func, depth_func, color_mask_bits;
    float alpha_ref;
    u32 sfactor, dfactor, equation;
    Vec4 blend_color;
    bool fog;
    Vec4 fog_color;
    int clip_x0, clip_y0, clip_x1, clip_y1;
    // Primitive: GL_TRIANGLES for assembled triangles, or GL_POINTS / GL_LINES /
    // GL_LINE_LOOP / GL_LINE_STRIP with the vertices as submitted.
    u32 gl_prim = 0x0004;
    float point_size = 1.0f;
    bool point_sprite = false;  // points with POINT_SMOOTH: T3 = gl_PointCoord
    // Texture-shader stage inputs: dot-product mapping per stage (0x1E74) and the
    // stage each of stages 2/3 reads (0x1E78); bump-env matrix/luminance per stage.
    u32 dot_mapping = 0, other_stage_input = 0;
    float bump_mat[4][4] = {};  // m00, m01, m10, m11
    float bump_scale[4] = {}, bump_offset[4] = {};
    // Face culling / front face (the GPU vertex path culls in GL; the CPU path culls itself).
    bool cull = false, front_ccw = true;
    u32 cull_face = 0x405;
    bool gpu_two_sided = false;  // fragment shader picks back colours by facing
    bool full_screen_2d = false; // 2D draw covering the whole surface (widescreen: stretched)
    bool big_mesh = false;       // 64+ vertices
    // Textured with real image content (tiny textures, like the 8x8 fill behind letterbox
    // bars, count as solid colour).
    bool textured() const {
        for (int i = 0; i < tex_used && i < 4; ++i) {
            const u32 mode = (stage_modes >> (5 * i)) & 0x1F;
            if (mode && mode != 4 && tex[i].enabled && (tex[i].w > 16 || tex[i].h > 16)) return true;
        }
        return false;
    }
    // Widescreen: stretch a flat (2D) draw spanning the surface's width if it covers the
    // full height too (fades, backgrounds, copies) or is a solid fill (letterbox bars).
    // Textured bands (title bars with lettering) keep their shape.
    // Screen-space bounds of a small flat draw (widescreen HUD placement).
    bool flat2d = false;
    // A 2D overlay (HUD, text): a small draw of screen-space vertices (the CPU vertex path;
    // w = 1) not covering the whole target -- where SMAA stops (set with SMAA on).
    bool overlay2d = false;
    // Flat (2D layer) vertices, whatever the draw covers -- classified for the HUD Scale Filtering setting too.
    bool hud2d = false;
    void set_overlay2d(bool flat, float x0, float x1, float y0, float y1) {
        const bool full = x0 <= 2.0f && x1 >= float(surf.width) - 2.0f && y0 <= 2.0f && y1 >= float(surf.height) - 2.0f;
        overlay2d = flat && !full;
        hud2d = flat;
    }
    float bx0 = 0, bx1 = 0, by0 = 0, by1 = 0;
    // The AI Partner's targets: the whole draw's screen box (bx0.. can be a part of it: in widescreen, big 3D draws
    // are measured by their first vertices only). Set for its target textures and the draw trace; ax1 < ax0 none.
    float ax0 = 0, ax1 = -1, ay0 = 0, ay1 = 0;
    float bw0 = 0, bw1 = 0, bz0 = 0, bz1 = 0;
    float aw0 = 0, aw1 = 0;  // (with the AI box: its vertices' w, nearest and farthest)
    bool ai_mark = false;    // (the green weak-point mark of a boss: gl_backend.cpp kAiMark)
    u64 mesh_key = 0; u32 mesh_lo = 0, mesh_hi = 0;  // GPU vertex path: the vertex buffer drawn (base, stride) and index range; 0 unknown
    // w and z ranges of a small draw's vertices (CPU path)
    void classify_wide(bool flat, float x0, float x1, float y0, float y1) {
        flat2d = flat;
        bx0 = x0; bx1 = x1; by0 = y0; by1 = y1;  // (bounds kept for non-flat draws too)
        // Slack: some layers are offset by a pixel (pixel-centre conventions), and at times the game shifts
        // its whole 2D picture by a couple of pixels (seen: x 2..642): the letterbox bars then stayed 4:3.
        const bool full_w = x0 <= 6.0f && x1 >= float(surf.width) - 6.0f && x1 - x0 >= float(surf.width) - 4.0f;
        const bool full_h = y0 <= 6.0f && y1 >= float(surf.height) - 6.0f && y1 - y0 >= float(surf.height) - 4.0f;
        full_screen_2d = flat && full_w && (full_h || !textured());
        // Cutscene letterbox bars: untextured, edge to edge, at the top or bottom -- some scenes draw
        // them off the 2D layers (not flat), and they stopped short of the widescreen edges.
        if (!flat && full_w && !textured() && (y0 <= 6.0f || y1 >= float(surf.height) - 6.0f) && y1 - y0 < 130.0f &&
            x1 <= float(surf.width) + 6.0f && x0 >= -6.0f)
            full_screen_2d = true;
        // Cutscene fades: blended, edge to edge, between the letterbox bars (not the full height).
        if (flat && full_w && blend && y1 - y0 >= 300.0f) full_screen_2d = true;
    }
    bool stencil_test = false;
    u32 stencil_func = 0x207, stencil_ref = 0, stencil_func_mask = 0xFF, stencil_write_mask = 0xFF;
    u32 stencil_fail = 0x1E00, stencil_zfail = 0x1E00, stencil_zpass = 0x1E00;
    // Polygon offset (depth bias): enabled for this primitive type, slope scale, bias in depth-buffer units.
    bool poly_offset = false;
    float poly_offset_scale = 0, poly_offset_bias = 0;
    // W-buffering (SET_CONTROL0 bit 16): the depth buffer holds each pixel's w (perspective-correct),
    // not z/w. HOTD3's 3D scenes use it; their z/w sits within a hair of the far end, so as z/w
    // overlapping surfaces (decals, elevator buttons, zombies' layers) fought and flickered.
    bool w_buffer = false;
    // Draws that sample their own colour target (the sewer water's refraction): the part of
    // the target they can read, in guest pixels, so only that is copied first (a full copy
    // per draw is costly at high resolutions). fb_bounds false: unknown, copy it all.
    bool fb_bounds = false;
    float fbx0 = 0, fby0 = 0, fbx1 = 0, fby1 = 0;
    bool samples_own_target() const {
        for (int i = 0; i < tex_used && i < 4; ++i)
            if (tex[i].enabled && !tex[i].cube && tex[i].base == surf.color_base) return true;
        return false;
    }
    // From the draw's vertices (screen positions and texture coordinates).
    void own_target_bounds(const Vertex* v, size_t n);
};

// ---- fixed-function vertex state (snapshotted per draw; see pgraph.cpp)
using Mat4 = std::array<Vec4, 4>;  // rows as sent by the methods: out[j] = dot(v, row j)

struct Light {
    int type;  // 1 infinite, 2 local, 3 spot
    Vec4 amb, dif, spc, half, dir, falloff, spot_dir, pos, atten;
    Vec4 bamb, bdif, bspc;  // back-side colours (two-sided lighting)
    float range;
};

struct FfState {
    bool program;
    int skin_count = 0;
    bool skin_mix = false;
    bool normalize;
    Mat4 mv[4], imv[4], composite, texmat[4];
    bool texmat_en[4];
    u32 texgen[4][4];
    Vec4 texplane[4][4];
    bool infinite_viewer;
    bool lighting;
    u32 emission_src, ambient_src, diffuse_src, specular_src;
    Vec4 scene_ambient, mat_emission, spec_params, eye_pos;
    float mat_alpha;
    bool local_eye, separate_specular, specular_enable;
    int nlights = 0;
    Light lights[8];
    bool two_sided = false, has_back_diffuse = false, has_back_specular = false;
    Vec4 back_scene_ambient, back_emission, back_spec_params;
    float back_alpha = 1.0f;
    bool fog;
    u32 fog_mode, foggen;
    float fog_p0, fog_p1;
    Vec4 fog_plane;
    Vec4 vp_off;
};

extern FfState g_ff;  // the current draw's fixed-function vertex state (pgraph.cpp)

// Vertex arrays of a draw, for the GPU vertex path: the guest's own buffers are
// uploaded as they are and decoded by GL (packed CMP normals in the shader).
struct GpuArrays {
    struct Attr {
        bool enabled = false;
        u32 fmt = 0, base = 0, stride = 0;  // base: physical address of element 0
        Vec4 constant{0, 0, 0, 1};          // value when not an array
    } attr[16];
    u32 min_index = 0, max_index = 0;
};

constexpr float kInv255 = 1.0f / 255.0f;
inline Vec4 argb(u32 v) {
    return {float((v >> 16) & 0xFF) * kInv255, float((v >> 8) & 0xFF) * kInv255, float(v & 0xFF) * kInv255,
            float(v >> 24) * kInv255};
}

// Defined in pgraph.cpp
u8* ram(u32 phys);
u32 swizzle_offset(u32 x, u32 y, u32 log_w, u32 log_h);
u32 fetch_texel(const Texture& t, u32 x, u32 y);
u32 fetch_texel3(const Texture& t, u32 x, u32 y, u32 z);  // a volume texture's texel
u32 texel_bytes(u32 fmt);
void warn_once(const char* what, u32 v);

}  // namespace hotd3::gpu::pgraph::detail
