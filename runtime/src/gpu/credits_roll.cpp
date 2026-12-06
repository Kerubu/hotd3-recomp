// The recompilation team's entry at the end of the staff roll (see credits_roll.h). Liberation Serif (SIL OFL),
// close to the credits' own serif (a touch narrower, as theirs), white as theirs.
#include "gpu/credits_roll.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "gpu/gl_backend.h"

#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_STATIC
#include "imstb_truetype.h"

namespace hotd3::ui {
extern const unsigned char kCreditsFont[];
extern const std::size_t kCreditsFontSize;
}  // namespace hotd3::ui

namespace hotd3::gpu::credits_roll {
namespace {
// In 640x480 game pixels, measured on the game's own credits (Harry's screenshots): capitals 14 tall, the two
// lines' baselines at 375 and 399, the names' columns about 20 after a heading. After the last entry's right
// edge, the gap the game leaves between entries.
constexpr float kCapH = 14.0f, kBase[2] = {375.0f, 399.0f}, kTop = 356.0f, kBottom = 408.0f;
constexpr float kHeadGap = 20.0f, kColGap = 40.0f, kAfter = 48.0f, kNarrow = 0.94f;
const char* const kHeading = "[Recompilation Team]";
// The names, top line then bottom line, column by column.
const char* const kNames[] = {"Kerubu", "Claude (Anthropic)", "DingoSanchez", "Garaster", "sluphes"};
constexpr int kNameCount = int(sizeof kNames / sizeof kNames[0]);
constexpr uint32_t kFill = 0xFFFFFFFFu, kSoft = 0xFF8C8C8Cu;  // white; its edge, for a little smoothing

stbtt_fontinfo* font() {
    static stbtt_fontinfo f;
    static const bool ok = stbtt_InitFont(&f, ui::kCreditsFont, stbtt_GetFontOffsetForIndex(ui::kCreditsFont, 0)) != 0;
    return ok ? &f : nullptr;
}

// Width of `s` in pixels at scale sx (horizontal) -- the font's units times sx.
float text_w(stbtt_fontinfo* f, const char* s, float sx) {
    float pen = 0;
    int prev = 0;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        int adv, lsb;
        stbtt_GetCodepointHMetrics(f, *p, &adv, &lsb);
        if (prev) pen += stbtt_GetCodepointKernAdvance(f, prev, *p) * sx;
        pen += adv * sx;
        prev = *p;
    }
    return pen;
}

// Adds `s`'s coverage into cov (w x h) with its baseline at `base` and its pen starting at `x0`.
void draw_text(stbtt_fontinfo* f, std::vector<uint8_t>& cov, int w, int h, const char* s, float x0, int base, float sx, float sy) {
    float pen = x0;
    int prev = 0;
    std::vector<uint8_t> g;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        const int c = *p;
        int adv, lsb;
        stbtt_GetCodepointHMetrics(f, c, &adv, &lsb);
        if (prev) pen += stbtt_GetCodepointKernAdvance(f, prev, c) * sx;
        const float fx = pen - std::floor(pen);
        int bx0, by0, bx1, by1;
        stbtt_GetCodepointBitmapBoxSubpixel(f, c, sx, sy, fx, 0, &bx0, &by0, &bx1, &by1);
        const int gw = bx1 - bx0, gh = by1 - by0;
        if (gw > 0 && gh > 0) {
            g.assign(size_t(gw) * size_t(gh), 0);
            stbtt_MakeCodepointBitmapSubpixel(f, g.data(), gw, gh, gw, sx, sy, fx, 0, c);
            const int ox = int(std::floor(pen)) + bx0, oy = base + by0;
            for (int yy = 0; yy < gh; ++yy)
                for (int xx = 0; xx < gw; ++xx) {
                    const int X = ox + xx, Y = oy + yy;
                    if (X < 0 || Y < 0 || X >= w || Y >= h) continue;
                    uint8_t& d = cov[size_t(Y) * size_t(w) + size_t(X)];
                    d = uint8_t(std::min(255, d + g[size_t(yy) * size_t(gw) + size_t(xx)]));
                }
        }
        pen += adv * sx;
        prev = c;
    }
}

struct Entry {
    float px_per_game = 0, py_per_game = 0;  // what it was drawn for
    int w = 0, h = 0;
    float game_w = 0;  // its width in game pixels
    std::vector<uint32_t> px;
    uint64_t version = 0;
};

void render(Entry& e, float gx, float gy) {
    e.px_per_game = gx;
    e.py_per_game = gy;
    e.px.clear();
    e.w = e.h = 0;
    ++e.version;
    stbtt_fontinfo* f = font();
    if (!f) return;
    int x0, y0, x1, y1;
    if (!stbtt_GetCodepointBox(f, 'H', &x0, &y0, &x1, &y1) || y1 <= 0) return;
    const float sy = kCapH * gy / float(y1), sx = sy * kNarrow * gx / gy;  // font units -> window pixels
    // Layout in game pixels: the heading, then the names' columns.
    const float head = text_w(f, kHeading, sx) / gx;
    std::vector<float> col_x;
    float x = head + kHeadGap;
    for (int i = 0; i < kNameCount; i += 2) {
        col_x.push_back(x);
        float cw = text_w(f, kNames[i], sx) / gx;
        if (i + 1 < kNameCount) cw = std::max(cw, text_w(f, kNames[i + 1], sx) / gx);
        x += cw + kColGap;
    }
    e.game_w = x - kColGap;
    e.w = int(std::ceil(e.game_w * gx)) + 4;
    e.h = int(std::ceil((kBottom - kTop) * gy)) + 2;
    if (e.w <= 4 || e.h <= 2) return;
    std::vector<uint8_t> cov(size_t(e.w) * size_t(e.h), 0);
    const int base0 = int(std::lround((kBase[0] - kTop) * gy)), base1 = int(std::lround((kBase[1] - kTop) * gy));
    draw_text(f, cov, e.w, e.h, kHeading, 1.0f, base0, sx, sy);
    for (int i = 0; i < kNameCount; ++i)
        draw_text(f, cov, e.w, e.h, kNames[i], 1.0f + col_x[size_t(i / 2)] * gx, i % 2 ? base1 : base0, sx, sy);
    e.px.assign(cov.size(), 0);
    for (size_t i = 0; i < cov.size(); ++i) e.px[i] = cov[i] >= 140 ? kFill : cov[i] >= 50 ? kSoft : 0u;
}
}  // namespace

void add(float x, float y, float pw, float ph, std::vector<dev::OverlayImage>& images) {
    static const bool off = [] {
        const char* v = std::getenv("HOTD3_RECOMP_CREDITS");
        return v && (!std::strcmp(v, "0") || !std::strcmp(v, "off"));
    }();
    if (off) return;
    // Follows the roll: the rightmost entry's right edge, frame by frame, and its speed (game pixels a frame)
    // for when the game has no entries left on screen.
    static uint64_t last_epoch = ~0ull;
    static float last_right = 0, speed = 0;
    float right = 0;
    uint64_t right_epoch = 0, now = 0;
    if (!pgraph::glb::staff_roll_state(right, right_epoch, now) || right_epoch == ~0ull) {
        last_epoch = ~0ull;
        speed = 0;
        return;
    }
    if (right_epoch != last_epoch) {
        if (last_epoch != ~0ull && right_epoch > last_epoch && right < last_right) {
            const float v = (last_right - right) / float(right_epoch - last_epoch);
            if (v < 20.0f) speed = speed > 0 ? speed * 0.9f + v * 0.1f : v;
        }
        last_epoch = right_epoch;
        last_right = right;
    }
    if (now > right_epoch + 1 && speed <= 0) return;  // (no entries left and no speed known)
    const float left = right + kAfter - speed * float(now > right_epoch ? now - right_epoch : 0);
    const float gw = std::min(pw, ph * 4.0f / 3.0f), gx0 = x + (pw - gw) / 2;
    const float gx = gw / 640.0f, gy = ph / 480.0f;
    static Entry e;
    if (std::fabs(e.px_per_game - gx) > 1e-4f || std::fabs(e.py_per_game - gy) > 1e-4f) render(e, gx, gy);
    if (e.px.empty()) return;
    const float shown = pgraph::glb::staff_roll_map(left);
    if (shown + e.game_w < -2000.0f) return;
    dev::OverlayImage im{int(std::lround(gx0 + shown * gx)) - 1, int(std::lround(y + kTop * ph / 480.0f)), e.w, e.h, e.px.data(), 6, e.version};
    im.clip_x0 = int(std::lround(x));
    im.clip_x1 = int(std::lround(x + pw));
    images.push_back(im);
}
}  // namespace hotd3::gpu::credits_roll
