#include "gpu/crosshair_image.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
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
};
Source g_src[2];
uint64_t g_version = 0;
std::mutex g_load_m;  // the window thread and the GPU thread both ask
uint64_t g_src_version[2] = {0, 0};

void load(int p, Source& s) {
    s.tried = true;
    const char* path = std::getenv(p == 0 ? "HOTD3_CROSSHAIR_IMAGE_P1" : "HOTD3_CROSSHAIR_IMAGE_P2");
    // No image of the player's own: the game's gun marks, if they were taken from its Test Menu
    // (--extract-gunmarks) and the simple cross wasn't chosen.
    static const std::string gunmark[2] = {"work/hdd/gunmark_p1.tga", "work/hdd/gunmark_p2.tga"};
    if (!path || !*path) {
        const char* style = std::getenv("HOTD3_CROSSHAIR_STYLE");
        if (style && !std::strcmp(style, "simple")) return;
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

}  // namespace

bool probe(const char* path, int& w, int& h) {
    int n = 0;
    return path && *path && stbi_info(path, &w, &h, &n) && w > 0 && h > 0;
}

int source_height(int player) {
    if (player < 0 || player > 1) return 0;
    Source& s = g_src[player];
    { std::lock_guard lk(g_load_m); if (!s.tried) { load(player, s); g_src_version[player] = ++g_version; } }
    return s.rgba.empty() ? 0 : s.from_h;
}
int source_size(int player) {
    if (player < 0 || player > 1) return 0;
    Source& s = g_src[player];
    { std::lock_guard lk(g_load_m); if (!s.tried) { load(player, s); g_src_version[player] = ++g_version; } }
    return s.rgba.empty() ? 0 : std::max(s.w, s.h);
}

const Image* get(int player, int size) {
    if (player < 0 || player > 1 || size < 1) return nullptr;
    Source& s = g_src[player];
    { std::lock_guard lk(g_load_m); if (!s.tried) { load(player, s); g_src_version[player] = ++g_version; } }
    if (s.rgba.empty()) return nullptr;
    if (s.fitted_size != size) fit(s, size);
    return &s.fitted;
}

const std::vector<uint8_t>* source_rgba(int player, int& w, int& h, uint64_t& version) {
    if (player < 0 || player > 1) return nullptr;
    Source& s = g_src[player];
    { std::lock_guard lk(g_load_m); if (!s.tried) { load(player, s); g_src_version[player] = ++g_version; } }
    if (s.rgba.empty()) return nullptr;
    w = s.w;
    h = s.h;
    version = g_src_version[player];
    return &s.rgba;
}

}  // namespace hotd3::gpu::crosshair
