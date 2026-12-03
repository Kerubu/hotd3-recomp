// Netplay name tags (see name_tags.h). The game has no font -- its few words are ready-made pictures --
// so the names use Cinzel Bold (SIL OFL), a look-alike of its capitals, in the HUD text's colours.
#include "gpu/name_tags.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "gpu/gl_backend.h"
#include "netplay.h"

#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_STATIC
#include "imstb_truetype.h"

namespace hotd3::ui {
extern const unsigned char kNameFont[];
extern const std::size_t kNameFontSize;
}  // namespace hotd3::ui

namespace hotd3::gpu::name_tags {
namespace {
// In 640x480 game pixels: the names' capitals are 16 tall (as PRESS START BUTTON), their top 4 below the
// lives (lives and badge at y 415-437), centred under them (P1 x 76-207; P2 mirrored).
constexpr float kCapH = 16.0f, kTop = 441.0f, kCentreX[2] = {141.5f, 498.5f};
constexpr uint32_t kFill = 0xFFDEC8CEu, kEdge = 0xFF1E1418u;  // as the HUD's text: pale rose, dark outline

stbtt_fontinfo* font() {
    static stbtt_fontinfo f;
    static const bool ok = stbtt_InitFont(&f, ui::kNameFont, stbtt_GetFontOffsetForIndex(ui::kNameFont, 0)) != 0;
    return ok ? &f : nullptr;
}

struct Tag {
    std::string name;
    int cap = 0;           // capital height in window pixels
    int w = 0, h = 0, base_y = 0;  // image size; top of the capitals in it
    std::vector<uint32_t> px;
    uint64_t version = 0;
};

// Renders `name` with capitals `cap` pixels tall: coverage over half is drawn, ringed by the outline.
void render(Tag& t, const std::string& name, int cap) {
    t.name = name;
    t.cap = cap;
    t.px.clear();
    t.w = t.h = 0;
    ++t.version;
    stbtt_fontinfo* f = font();
    if (!f || name.empty() || cap < 4) return;
    int x0, y0, x1, y1;
    if (!stbtt_GetCodepointBox(f, 'H', &x0, &y0, &x1, &y1) || y1 <= 0) return;
    const float sc = float(cap) / float(y1);
    int asc, desc, gap;
    stbtt_GetFontVMetrics(f, &asc, &desc, &gap);
    const int edge = std::max(1, int(std::lround(cap / 14.0f)));
    const int pad = edge + 1;
    const int ascent = int(std::ceil(asc * sc)), descent = int(std::ceil(-desc * sc));
    // Width first.
    float pen = 0;
    int prev = 0;
    for (unsigned char c : name) {
        int adv, lsb;
        stbtt_GetCodepointHMetrics(f, c, &adv, &lsb);
        if (prev) pen += stbtt_GetCodepointKernAdvance(f, prev, c) * sc;
        pen += adv * sc;
        prev = c;
    }
    const int tw = int(std::ceil(pen)) + 2 * pad + 2, th = ascent + descent + 2 * pad;
    std::vector<uint8_t> cov(size_t(tw) * size_t(th), 0);
    pen = float(pad);
    prev = 0;
    const int base = pad + ascent;
    std::vector<uint8_t> g;
    for (unsigned char c : name) {
        int adv, lsb;
        stbtt_GetCodepointHMetrics(f, c, &adv, &lsb);
        if (prev) pen += stbtt_GetCodepointKernAdvance(f, prev, c) * sc;
        const float fx = pen - std::floor(pen);
        int bx0, by0, bx1, by1;
        stbtt_GetCodepointBitmapBoxSubpixel(f, c, sc, sc, fx, 0, &bx0, &by0, &bx1, &by1);
        const int gw = bx1 - bx0, gh = by1 - by0;
        if (gw > 0 && gh > 0) {
            g.assign(size_t(gw) * size_t(gh), 0);
            stbtt_MakeCodepointBitmapSubpixel(f, g.data(), gw, gh, gw, sc, sc, fx, 0, c);
            const int ox = int(std::floor(pen)) + bx0, oy = base + by0;
            for (int yy = 0; yy < gh; ++yy)
                for (int xx = 0; xx < gw; ++xx) {
                    const int X = ox + xx, Y = oy + yy;
                    if (X < 0 || Y < 0 || X >= tw || Y >= th) continue;
                    uint8_t& d = cov[size_t(Y) * tw + X];
                    d = uint8_t(std::min(255, d + g[size_t(yy) * gw + xx]));
                }
        }
        pen += adv * sc;
        prev = c;
    }
    t.w = tw;
    t.h = th;
    t.base_y = base - cap;
    t.px.assign(size_t(tw) * size_t(th), 0);
    for (int yy = 0; yy < th; ++yy)
        for (int xx = 0; xx < tw; ++xx) {
            if (cov[size_t(yy) * tw + xx] >= 128) { t.px[size_t(yy) * tw + xx] = kFill; continue; }
            bool near = false;
            for (int dy = -edge; dy <= edge && !near; ++dy)
                for (int dx = -edge; dx <= edge && !near; ++dx) {
                    const int X = xx + dx, Y = yy + dy;
                    if (X >= 0 && Y >= 0 && X < tw && Y < th && dx * dx + dy * dy <= edge * edge + edge &&
                        cov[size_t(Y) * tw + X] >= 128)
                        near = true;
                }
            if (near) t.px[size_t(yy) * tw + xx] = kEdge;
        }
}
}  // namespace

void add(float x, float y, float pw, float ph, std::vector<dev::OverlayImage>& images) {
    // HOTD3_NAME_TAGS_TEST="P1 name,P2 name" (testing): shows those names outside netplay.
    static const char* test = std::getenv("HOTD3_NAME_TAGS_TEST");
    if (!test && !netplay::sync_active()) return;
    static Tag tags[2];
    static std::string names[2];
    static uint64_t names_at = 0;
    if (test) {
        const std::string t = test;
        const size_t comma = t.find(',');
        names[0] = t.substr(0, comma);
        names[1] = comma == std::string::npos ? "" : t.substr(comma + 1);
    // (The names are fixed for the session: read once a second at most.)
    } else if (++names_at % 60 == 1) {
        const netplay::Status s = netplay::status();
        const int me = netplay::my_player() & 1;
        names[me] = s.my_name;
        names[me ^ 1] = s.peer_name;
    }
    const float gw = std::min(pw, ph * 4.0f / 3.0f), gx0 = x + (pw - gw) / 2;
    // The wide HUD takes the lives out to the picture's edges (game pixels past the 4:3 part on a side).
    const double k = pgraph::glb::widescreen_factor();
    const float ext = pgraph::glb::wide_hud() && k > 0 && k < 1.0 ? float(320.0 / k - 320.0) : 0.0f;
    const int cap = std::max(6, int(std::lround(kCapH * ph / 480.0f)));
    for (int p = 0; p < 2; ++p) {
        // (Only for a person playing: the attract demo after GAME OVER draws its players' shells too, and the name
        // showed there -- an F9 capture.)
        if (!pgraph::glb::shells_shown(p) || !hotd3::person_playing(p)) continue;
        Tag& t = tags[p];
        if (t.name != names[p] || t.cap != cap) render(t, names[p], cap);
        if (t.px.empty()) continue;
        const float cx = kCentreX[p] + (p == 0 ? -ext : ext);
        const int wx = int(std::lround(gx0 + cx * gw / 640.0f)) - t.w / 2;
        const int wy = int(std::lround(y + kTop * ph / 480.0f)) - t.base_y;
        images.push_back({wx, wy, t.w, t.h, t.px.data(), 3 + p, t.version});
    }
}
}  // namespace hotd3::gpu::name_tags
