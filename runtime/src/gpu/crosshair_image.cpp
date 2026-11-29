#include "gpu/crosshair_image.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Shrink to fit `size` (box filter, alpha-weighted colour), then make it drawable without blending.
void fit(Source& s, int size) {
    Image& out = s.fitted;
    int nw = s.w, nh = s.h;
    if (s.w > size || s.h > size) {
        const double k = double(size) / double(std::max(s.w, s.h));
        nw = std::max(1, int(s.w * k + 0.5));
        nh = std::max(1, int(s.h * k + 0.5));
    }
    out.w = nw;
    out.h = nh;
    out.px.assign(size_t(nw) * size_t(nh), 0);
    for (int y = 0; y < nh; ++y) {
        const int sy0 = int(int64_t(y) * s.h / nh), sy1 = std::max(sy0 + 1, int(int64_t(y + 1) * s.h / nh));
        for (int x = 0; x < nw; ++x) {
            const int sx0 = int(int64_t(x) * s.w / nw), sx1 = std::max(sx0 + 1, int(int64_t(x + 1) * s.w / nw));
            double r = 0, g = 0, b = 0, a = 0;
            int n = 0;
            for (int yy = sy0; yy < sy1; ++yy)
                for (int xx = sx0; xx < sx1; ++xx) {
                    const uint8_t* q = &s.rgba[(size_t(yy) * size_t(s.w) + size_t(xx)) * 4];
                    const double qa = q[3] / 255.0;
                    r += q[0] * qa;
                    g += q[1] * qa;
                    b += q[2] * qa;
                    a += qa;
                    ++n;
                }
            const double alpha = a / n;  // coverage
            if (alpha < 0.25) continue;  // transparent: not drawn
            // Colour over black by coverage (r,g,b are alpha-weighted sums: average = sum / n).
            auto c = [&](double v) { return uint32_t(std::clamp(v / n + 0.5, 0.0, 255.0)); };
            out.px[size_t(y) * size_t(nw) + size_t(x)] = 0xFF000000u | c(r) << 16 | c(g) << 8 | c(b);
        }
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
    if (!s.tried) load(player, s);
    return s.rgba.empty() ? 0 : s.from_h;
}
int source_size(int player) {
    if (player < 0 || player > 1) return 0;
    Source& s = g_src[player];
    if (!s.tried) load(player, s);
    return s.rgba.empty() ? 0 : std::max(s.w, s.h);
}

const Image* get(int player, int size) {
    if (player < 0 || player > 1 || size < 1) return nullptr;
    Source& s = g_src[player];
    if (!s.tried) load(player, s);
    if (s.rgba.empty()) return nullptr;
    if (s.fitted_size != size) fit(s, size);
    return &s.fitted;
}

}  // namespace hotd3::gpu::crosshair
