#include "gpu/crosshair_image.h"
#include "ui/game_art.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <cmath>
#include <map>
#include <mutex>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_TGA
#define STBI_ONLY_JPEG
#define STBI_ONLY_GIF
#define STBI_WINDOWS_UTF8  // file names are UTF-8 (the launcher's file dialog)
#include "stb_image.h"

namespace hotd3::gpu::crosshair {

namespace {

struct Source {
    bool tried = false;
    int w = 0, h = 0;
    std::vector<uint8_t> rgba;  // as loaded (straight alpha)
    Image fitted;
    int fitted_size = -1;
    int from_h = 0;  // gun marks: the picture height they were cut from
    bool sharp = false;  // drawn with nearest filtering (the reload mark's picture: pixel art)
    float ox = 0, oy = 0;  // drawn moved by this many of its own pixels (the reload picture: onto the gun mark's ring)
    std::vector<uint8_t> batu;  // the game's own reload mark for this gun mark (SPR.AFS), same size; empty: none
    bool batu_white = false;    // drawn in white in the file (tinted in the player's colour)
    bool batu_flip = false;     // stored the way the other player's mark points (turned upside down)
};
Source g_src[2];
Source g_xsrc[2];  // the gun marks with an X in the ring (made from g_src)
std::atomic<bool> g_reload[2]{false, false};
uint64_t g_version = 0;
std::mutex g_load_m;  // the window thread and the GPU thread both ask
uint64_t g_src_version[2] = {0, 0};

// The game's gun marks, straight from its sprite archive (work/fs/FS/SPR.AFS, the common sprites zip):
// "scr_sight_<style><player>" in four DXT tiles (32x32, 16x32, 32x16, 16x16: a 48x48 picture, each tile
// stored upside down), drawn 1:1 on the game's 640x480 screen. Styles a-d (the Test Menu's GUN MARK);
// c, the ring with three prongs, is the one the game shows by default. Each has a reload mark with an X,
// "..batu": one for both players in white (a, c) or one per player (b, d).
// Read once for both players; false if the game files aren't there (not installed yet).
struct SprMarks {
    bool tried = false, ok = false;
    game_art::Rgba mark[2], batu[2];
    bool batu_white = false;
};
SprMarks g_spr;
const SprMarks& spr_marks() {
    if (g_spr.tried) return g_spr;
    g_spr.tried = true;
    std::error_code ec;
    const char* path = "work/fs/FS/SPR.AFS";
    if (!std::filesystem::exists(path, ec)) return g_spr;
    std::vector<uint8_t> afs;
    {
        std::ifstream f(path, std::ios::binary);
        afs.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    std::vector<uint8_t> zip;
    if (!game_art::afs_entry(afs, "_au_common.zip", zip) && !game_art::afs_entry(afs, "_aj_common.zip", zip)) return g_spr;
    const auto pics = game_art::zip_pictures(zip);
    std::string style = "c";
    if (const char* e = std::getenv("HOTD3_GUNMARK_STYLE"); e && e[0] >= 'a' && e[0] <= 'd' && !e[1]) style = e;
    for (int p = 0; p < 2; ++p) {
        g_spr.mark[p] = game_art::sight(pics, style + char('1' + p));
        g_spr.batu[p] = game_art::sight(pics, style + char('1' + p) + "batu");
    }
    if (!g_spr.batu[0].w) {  // (one white X mark for both players)
        g_spr.batu[0] = g_spr.batu[1] = game_art::sight(pics, style + "batu");
        g_spr.batu_white = g_spr.batu[0].w > 0;
    }
    g_spr.ok = g_spr.mark[0].w && g_spr.mark[1].w;
    std::fprintf(stderr, "[crosshair] gun marks (style %s) from SPR.AFS: %s\n", style.c_str(), g_spr.ok ? "found" : "not found");
    return g_spr;
}

void load(int p, Source& s) {
    s.tried = true;
    const char* path = std::getenv(p == 0 ? "HOTD3_CROSSHAIR_IMAGE_P1" : "HOTD3_CROSSHAIR_IMAGE_P2");
    // No image of the player's own: the game's gun marks, if they were taken from its Test Menu
    // (--extract-gunmarks) and the simple cross wasn't chosen.
    static const std::string gunmark[2] = {"work/hdd/gunmark_p1.tga", "work/hdd/gunmark_p2.tga"};
    if (!path || !*path) {
        const char* style = std::getenv("HOTD3_CROSSHAIR_STYLE");
        if (style && !std::strcmp(style, "simple")) return;
        // The game's own marks, from its files (no Test Menu run needed: issue #3).
        if (const SprMarks& m = spr_marks(); m.ok) {
            s.w = s.h = 48;
            s.rgba = m.mark[p].px;
            s.from_h = 480;  // (drawn 1:1 on the game's 640x480 screen)
            if (m.batu[p].w) {
                s.batu = m.batu[p].px;
                s.batu_white = m.batu_white;
                s.batu_flip = m.batu_white && p == 1;  // (the white one points the way player 1's mark does)
            }
            std::fprintf(stderr, "[crosshair] player %d: the game's gun mark (SPR.AFS) 48x48%s\n", p + 1,
                         s.batu.empty() ? "" : ", with its reload mark");
            return;
        }
        if (std::FILE* f = std::fopen(gunmark[p].c_str(), "rb")) std::fclose(f);
        else return;
        path = gunmark[p].c_str();
        // (its TGA image ID: "hotd3 gunmark h=N")
        if (std::FILE* f = std::fopen(path, "rb")) {
            unsigned char hdr[18 + 64] = {};
            const size_t n = std::fread(hdr, 1, sizeof hdr, f);
            std::fclose(f);
            if (n >= 18 && hdr[0] > 0 && 18u + hdr[0] <= n) {
                const std::string id(reinterpret_cast<const char*>(hdr + 18), hdr[0]);
                if (const size_t at = id.find("h="); at != std::string::npos) s.from_h = std::atoi(id.c_str() + at + 2);
            }
        }
    }
    int w = 0, h = 0, n = 0;
    stbi_uc* data = stbi_load(path, &w, &h, &n, 4);
    if (!data || w <= 0 || h <= 0) {
        // (no path in the log: it can name the player)
        std::fprintf(stderr, "[crosshair] player %d: the image couldn't be read (%s); using the built-in crosshair\n", p + 1,
                     stbi_failure_reason() ? stbi_failure_reason() : "unknown");
        if (data) stbi_image_free(data);
        return;
    }
    s.w = w;
    s.h = h;
    s.rgba.assign(data, data + size_t(w) * size_t(h) * 4);
    stbi_image_free(data);
    std::fprintf(stderr, "[crosshair] player %d: %s %dx%d\n", p + 1, s.from_h ? "the game's gun mark" : "custom image", w, h);
}

// Scale to fit `size` (up or down: 4x4 bilinear samples per pixel, alpha-weighted colour), then make
// it drawable without blending: the window overlay is a plain copy, so partly covered pixels (the soft
// edges) are drawn in an ordered dither by their coverage, in their own full colour -- not darkened
// toward black and cut off at a threshold, which left a rough dark rim.
void fit(Source& s, int size) {
    Image& out = s.fitted;
    const double k = double(size) / double(std::max(s.w, s.h));
    const int nw = std::max(1, int(s.w * k + 0.5)), nh = std::max(1, int(s.h * k + 0.5));
    out.w = nw;
    out.h = nh;
    out.px.assign(size_t(nw) * size_t(nh), 0);
    auto texel = [&](int x, int y) { return &s.rgba[(size_t(std::clamp(y, 0, s.h - 1)) * size_t(s.w) + size_t(std::clamp(x, 0, s.w - 1))) * 4]; };
    static const int bayer[4][4] = {{0, 8, 2, 10}, {12, 4, 14, 6}, {3, 11, 1, 9}, {15, 7, 13, 5}};
    for (int y = 0; y < nh; ++y)
        for (int x = 0; x < nw; ++x) {
            double r = 0, g = 0, b = 0, a = 0;
            for (int j = 0; j < 4; ++j)
                for (int i = 0; i < 4; ++i) {
                    const double fx = (x + (i + 0.5) / 4.0) * s.w / nw - 0.5, fy = (y + (j + 0.5) / 4.0) * s.h / nh - 0.5;
                    const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
                    const double tx = fx - x0, ty = fy - y0;
                    const double wts[4] = {(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty};
                    const uint8_t* q[4] = {texel(x0, y0), texel(x0 + 1, y0), texel(x0, y0 + 1), texel(x0 + 1, y0 + 1)};
                    for (int t = 0; t < 4; ++t) {
                        const double qa = q[t][3] / 255.0 * wts[t];
                        r += q[t][0] * qa; g += q[t][1] * qa; b += q[t][2] * qa; a += qa;
                    }
                }
            const double alpha = a / 16.0;  // coverage
            if (alpha < (bayer[y & 3][x & 3] + 0.5) / 16.0) continue;  // dithered by coverage
            // Straight colour: the alpha-weighted average.
            auto c = [&](double v) { return uint32_t(std::clamp(v / a + 0.5, 0.0, 255.0)); };
            out.px[size_t(y) * size_t(nw) + size_t(x)] = 0xFF000000u | c(r) << 16 | c(g) << 8 | c(b);
        }
    out.version = ++g_version;
    s.fitted_size = size;
}

// Where a mark's ring is centred, from the picture's centre, in its pixels (x right, y down). Left and
// right: the ring's outer edges along the middle row. Up and down: the outer edge on the side without
// the stem (the longer run along the middle column is the stem), less the ring's radius.
bool ring_offset(const std::vector<uint8_t>& rgba, int w, int h, float& dx, float& dy) {
    if (w < 8 || h < 8) return false;
    auto a = [&](int px, int py) { return rgba[(size_t(py) * size_t(w) + size_t(px)) * 4 + 3] >= 128; };
    const int cy = h / 2, cx = w / 2;
    int l = 0, r = w - 1, t = 0, b = h - 1;
    while (l < w && !a(l, cy)) ++l;
    while (r >= 0 && !a(r, cy)) --r;
    while (t < h && !a(cx, t)) ++t;
    while (b >= 0 && !a(cx, b)) --b;
    if (l >= r || t >= b) return false;
    int tl = t, bl = b;  // the outermost runs along the middle column
    while (tl < h && a(cx, tl)) ++tl;
    while (bl >= 0 && a(cx, bl)) --bl;
    const float radius = float(r + 1 - l) / 2.0f;
    dx = float(l + r + 1) / 2.0f - float(w) / 2.0f;
    const float ring_cy = (tl - t) > (b - bl) ? float(b + 1) - radius : float(t) + radius;
    dy = ring_cy - float(h) / 2.0f;
    return std::fabs(dx) < float(w) / 8 && std::fabs(dy) < float(h) / 8;
}

// The reload mark: the gun mark with its centre dot taken out and an X drawn across the inside of the
// ring, in the ring's colour and about its thickness. Found by measuring the picture: going right from
// the centre, the dot, a gap, then the ring.
void make_x(const Source& s, Source& x) {
    x = s;
    x.fitted_size = -1;
    if (s.rgba.empty()) return;
    const int w = s.w, h = s.h, cx = w / 2, cy = h / 2;
    auto a = [&](int px, int py) { return s.rgba[(size_t(py) * size_t(w) + size_t(px)) * 4 + 3]; };
    // Average the ring: from the centre outward along the 4 axes, skip the dot, find the ring.
    int inner = 0, thick = 0, n = 0;
    double cr = 0, cg = 0, cb = 0, cn = 0;
    // (Left and right only: above and below, the mark's tick and stem run on from the ring.)
    const int dirs[2][2] = {{1, 0}, {-1, 0}};
    for (const auto& dv : dirs) {
        int r = 0;
        const int lim = std::min(w, h) / 2 - 1;
        while (r < lim && a(cx + dv[0] * r, cy + dv[1] * r) >= 128) ++r;   // the dot
        while (r < lim && a(cx + dv[0] * r, cy + dv[1] * r) < 128) ++r;    // the gap
        const int r0 = r;
        while (r < lim && a(cx + dv[0] * r, cy + dv[1] * r) >= 128) {      // the ring
            const uint8_t* q = &s.rgba[(size_t(cy + dv[1] * r) * size_t(w) + size_t(cx + dv[0] * r)) * 4];
            cr += q[0]; cg += q[1]; cb += q[2]; cn += 1;
            ++r;
        }
        if (r > r0 && r < lim) { inner += r0; thick += r - r0; ++n; }
    }
    // (No ring found -- the Wheel, Star and Brackets marks: the colour of the whole mark, its coloured pixels.)
    if (!cn) {
        for (size_t t = 0; t < size_t(w) * size_t(h); ++t) {
            const uint8_t* q = &s.rgba[t * 4];
            const int hi = std::max({q[0], q[1], q[2]}), lo = std::min({q[0], q[1], q[2]});
            if (q[3] < 128 || hi - lo < 48) continue;
            cr += q[0]; cg += q[1]; cb += q[2]; cn += 1;
        }
    }
    const uint8_t col[3] = {uint8_t(cn ? cr / cn : 255), uint8_t(cn ? cg / cn : 255), uint8_t(cn ? cb / cn : 255)};
    // The game's own reload mark (SPR.AFS): the same 48x48 frame as the gun mark, so it is drawn in its
    // place as it is; the white one in the player's colour, turned to point the way their mark does.
    if (!s.batu.empty() && s.batu.size() == s.rgba.size()) {
        x.rgba.assign(s.batu.size(), 0);
        for (size_t t = 0; t < size_t(w) * size_t(h); ++t) {
            const size_t ty = t / size_t(w), tx = t % size_t(w);
            const uint8_t* q = &s.batu[((s.batu_flip ? size_t(h) - 1 - ty : ty) * size_t(w) + tx) * 4];
            uint8_t* o = &x.rgba[t * 4];
            o[3] = q[3];
            for (int c = 0; c < 3; ++c) o[c] = s.batu_white ? uint8_t(q[c] * col[c] / 255) : q[c];
        }
        x.ox = x.oy = 0;
        std::fprintf(stderr, "[crosshair] reload mark: the game's own (SPR.AFS)\n");
        return;
    }
    if (!n) return;  // (the reload marks made below need the ring's place)
    // A picture of the reload mark (white, as the home versions keep it: tinted in the player's
    // colour), if one is set or sits in work/hdd: scaled to the gun mark's size.
    {
        const char* e = std::getenv("HOTD3_CROSSHAIR_RELOAD_IMAGE");
        const std::string path = e && *e ? e : "work/hdd/crosshair_reload.png";
        int iw = 0, ih = 0, in = 0;
        if (stbi_uc* img = stbi_load(path.c_str(), &iw, &ih, &in, 4)) {
            // The picture's ring, measured the same way (going right from the centre: the X's crossing,
            // a gap, the ring): scaled so its ring is the gun mark's ring, centred on it.
            int pr = 0;
            {
                auto pa = [&](int px, int py) { return img[(size_t(py) * size_t(iw) + size_t(px)) * 4 + 3]; };
                const int pcx = iw / 2, pcy = ih / 2, lim = iw - pcx - 1;
                int r = 0;
                while (r < lim && pa(pcx + r, pcy) >= 128) ++r;
                while (r < lim && pa(pcx + r, pcy) < 128) ++r;
                while (r < lim && pa(pcx + r, pcy) >= 128) ++r;
                pr = r;
            }
            const double ring = double(inner) / n + double(thick) / n;  // the gun mark's ring's outer edge
            const double k = pr > 2 ? ring / pr : double(w) / iw;
            if (iw > 0 && ih > 0) {
                // Kept at its own pixels (drawn with nearest filtering at a whole-number scale): the
                // picture height it counts as cut from makes its ring the gun mark's ring on screen.
                // Enlarged a whole number of times (nearest: the picture's pixels stay square) so its ring
                // matches the gun mark's: a small picture next to a mark cut at a high resolution came out
                // a fraction of the mark's size (48x48 against a 261x261 mark).
                const int m = std::clamp(int(std::lround(k)), 1, 16);
                std::vector<uint8_t> big(size_t(iw * m) * size_t(ih * m) * 4);
                for (int by = 0; by < ih * m; ++by)
                    for (int bx = 0; bx < iw * m; ++bx)
                        std::memcpy(&big[(size_t(by) * size_t(iw * m) + size_t(bx)) * 4], img + (size_t(by / m) * size_t(iw) + size_t(bx / m)) * 4, 4);
                stbi_image_free(img);
                img = nullptr;
                iw *= m;
                ih *= m;
                const uint8_t* src = big.data();
                x.w = iw;
                x.h = ih;
                x.rgba.assign(size_t(iw) * size_t(ih) * 4, 0);
                // (The picture is drawn the way player 2's mark points, feet at the top: player 1's mark
                // is the same upside down.)
                const bool flip = &x == &g_xsrc[0];
                for (size_t t = 0; t < size_t(iw) * size_t(ih); ++t) {
                    const size_t ty = t / size_t(iw), tx = t % size_t(iw);
                    const uint8_t* q = src + ((flip ? size_t(ih) - 1 - ty : ty) * size_t(iw) + tx) * 4;
                    uint8_t* o = &x.rgba[t * 4];
                    o[3] = q[3];
                    for (int c = 0; c < 3; ++c) o[c] = uint8_t(q[c] * col[c] / 255);
                }
                // Drawn at the gun mark's own scale (both are the game's textures, cut from the same
                // picture height): pixel for pixel the size the normal mark is drawn at.
                x.from_h = s.from_h;
                x.sharp = true;
                // Its ring put on the gun mark's ring (the game's marks aren't centred in their pictures:
                // player 1's ring sits a pixel or two above the middle, player 2's below), so it doesn't
                // jump when the mark changes.
                float gx = 0, gy = 0, px = 0, py = 0;
                if (ring_offset(s.rgba, s.w, s.h, gx, gy) && ring_offset(x.rgba, x.w, x.h, px, py)) {
                    x.ox = gx - px;
                    x.oy = gy - py;
                }
                std::fprintf(stderr, "[crosshair] reload mark from a picture (%dx%d, x%d, moved %.1f,%.1f)\n", iw / m, ih / m, m, x.ox, x.oy);
                return;
            }
            stbi_image_free(img);
        }
    }
    inner /= n;
    thick = std::max(2, thick / n);
    // Take out the dot: everything well inside the ring.
    const double hole = inner - thick * 0.25;
    for (int py = 0; py < h; ++py)
        for (int px = 0; px < w; ++px)
            if (std::hypot(px - cx, py - cy) < hole) x.rgba[(size_t(py) * size_t(w) + size_t(px)) * 4 + 3] = 0;
    // The X: two diagonals reaching into the ring, anti-aliased by distance to the line.
    const double reach = inner + thick * 0.5, half = thick * 0.5;
    for (int py = 0; py < h; ++py)
        for (int px = 0; px < w; ++px) {
            const double dx = px + 0.5 - (cx + 0.5), dy = py + 0.5 - (cy + 0.5);
            if (std::hypot(dx, dy) > reach) continue;
            const double d = std::min(std::fabs(dx - dy), std::fabs(dx + dy)) / std::sqrt(2.0);
            const double cov = std::clamp(half + 0.5 - d, 0.0, 1.0);
            if (cov <= 0) continue;
            uint8_t* q = &x.rgba[(size_t(py) * size_t(w) + size_t(px)) * 4];
            const uint8_t na = uint8_t(cov * 255.0 + 0.5);
            if (na > q[3]) { q[0] = col[0]; q[1] = col[1]; q[2] = col[2]; q[3] = na; }
        }
}

// The source to draw for a player: the reload mark while their gun is empty (gun marks only).
Source& pick(int p) {
    Source& s = g_src[p];
    if (!s.tried) { load(p, s); g_src_version[p] = ++g_version; }
    static const bool on = [] { const char* e = std::getenv("HOTD3_CROSSHAIR_RELOAD"); return !e || std::strcmp(e, "off") != 0; }();
    if (!on || !s.from_h || !g_reload[p].load(std::memory_order_relaxed)) return s;
    Source& x = g_xsrc[p];
    if (!x.tried) { make_x(s, x); x.tried = true; }
    return x.rgba.empty() ? s : x;
}
uint64_t g_xsrc_version[2] = {0, 0};

}  // namespace

bool game_marks() {
    std::lock_guard lk(g_load_m);
    return spr_marks().ok;
}

bool sharp(int player) {
    if (player < 0 || player > 1) return false;
    // HUD Scale Filtering set to point sampling: the crosshairs are drawn with nearest filtering too, as the rest
    // of the HUD is. (It went by the picture's Scale Filtering before -- Harry: "id rather that be set to whatever
    // the hud scale filter is set to".)
    static const bool point = [] {
        const char* e = std::getenv("HOTD3_HUD_FILTER");
        return e && !std::strcmp(e, "point");
    }();
    if (point) return true;
    std::lock_guard lk(g_load_m);
    return pick(player).sharp;
}

void set_reload(int player, bool empty) {
    if (player >= 0 && player <= 1) g_reload[player].store(empty, std::memory_order_relaxed);
}

bool reload_shown(int player) { return player >= 0 && player <= 1 && g_reload[player].load(std::memory_order_relaxed); }

bool probe(const char* path, int& w, int& h) {
    int n = 0;
    return path && *path && stbi_info(path, &w, &h, &n) && w > 0 && h > 0;
}

void offset(int player, float& ox, float& oy) {
    ox = oy = 0;
    if (player < 0 || player > 1) return;
    std::lock_guard lk(g_load_m);
    const Source& s = pick(player);
    ox = s.ox;
    oy = s.oy;
}
int source_height(int player) {
    if (player < 0 || player > 1) return 0;
    std::lock_guard lk(g_load_m);
    Source& s = pick(player);
    return s.rgba.empty() ? 0 : s.from_h;
}
int source_size(int player) {
    if (player < 0 || player > 1) return 0;
    std::lock_guard lk(g_load_m);
    Source& s = pick(player);
    return s.rgba.empty() ? 0 : std::max(s.w, s.h);
}

const Image* get(int player, int size) {
    if (player < 0 || player > 1 || size < 1) return nullptr;
    std::lock_guard lk(g_load_m);
    Source& s = pick(player);
    if (s.rgba.empty()) return nullptr;
    if (s.fitted_size != size) fit(s, size);
    return &s.fitted;
}

const std::vector<uint8_t>* source_rgba(int player, int& w, int& h, uint64_t& version) {
    if (player < 0 || player > 1) return nullptr;
    std::lock_guard lk(g_load_m);
    Source& s = pick(player);
    if (s.rgba.empty()) return nullptr;
    w = s.w;
    h = s.h;
    if (&s == &g_xsrc[player] && !g_xsrc_version[player]) g_xsrc_version[player] = ++g_version;
    version = &s == &g_xsrc[player] ? g_xsrc_version[player] : g_src_version[player];
    return &s.rgba;
}

// Player p's crosshair's colour: the middle of their reload mark, the X (Harry: "can you use the middle of the X reload
// crosshair for the contoller colours?") -- the nearest solid pixel to the centre; without one, the average of the
// image's coloured pixels (the grey and white ones say nothing) at full strength; the built-in crosshair's (P1 red,
// P2 blue) with no image.
void colour(int player, uint8_t rgb[3]) {
    const uint8_t builtin[2][3] = {{255, 40, 40}, {40, 140, 255}};
    const int p = player & 1;
    std::memcpy(rgb, builtin[p], 3);
    std::lock_guard lk(g_load_m);
    Source& s = g_src[p];
    if (!s.tried) { load(p, s); g_src_version[p] = ++g_version; }
    if (s.rgba.empty()) return;
    Source* from = &s;
    if (s.from_h) {
        Source& x = g_xsrc[p];
        if (!x.tried) { make_x(s, x); x.tried = true; }
        if (!x.rgba.empty()) from = &x;
    }
    static const std::vector<uint8_t>* last[2] = {};
    static size_t last_size[2] = {};
    static uint8_t cached[2][3];
    if (last[p] != &from->rgba || last_size[p] != from->rgba.size()) {
        bool found = false;
        const int w = from->w, h = from->h;
        if (from != &s && w > 0 && h > 0 && from->rgba.size() >= size_t(w) * size_t(h) * 4) {
            // (Outward from the centre, ring by ring: the first solid pixel.)
            for (int r = 0; r <= std::max(w, h) / 4 && !found; ++r)
                for (int dy = -r; dy <= r && !found; ++dy)
                    for (int dx = -r; dx <= r && !found; ++dx) {
                        if (std::max(std::abs(dx), std::abs(dy)) != r) continue;
                        const int x = w / 2 + dx, y = h / 2 + dy;
                        if (x < 0 || y < 0 || x >= w || y >= h) continue;
                        const uint8_t* q = &from->rgba[(size_t(y) * size_t(w) + size_t(x)) * 4];
                        if (q[3] < 200) continue;
                        std::memcpy(cached[p], q, 3);
                        found = true;
                    }
        }
        if (!found) {
            double sum[3] = {};
            for (size_t i = 0; i + 3 < s.rgba.size(); i += 4) {
                const uint8_t* q = &s.rgba[i];
                const int hi = std::max({q[0], q[1], q[2]}), lo = std::min({q[0], q[1], q[2]});
                const double wgt = double(hi - lo) * q[3];
                for (int c = 0; c < 3; ++c) sum[c] += q[c] * wgt;
            }
            const double top = std::max({sum[0], sum[1], sum[2]});
            for (int c = 0; c < 3; ++c) cached[p][c] = top > 0 ? uint8_t(std::lround(255.0 * sum[c] / top)) : builtin[p][c];
        }
        last[p] = &from->rgba, last_size[p] = from->rgba.size();
        std::fprintf(stderr, "[crosshair] P%d's controller light: %d %d %d (%s)\n", p + 1, cached[p][0], cached[p][1], cached[p][2],
                     found ? "the middle of its reload mark" : "its mark's colour");
    }
    std::memcpy(rgb, cached[p], 3);
}

}  // namespace hotd3::gpu::crosshair
