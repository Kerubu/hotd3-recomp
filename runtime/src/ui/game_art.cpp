#include "ui/game_art.h"

#include <miniz.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace hotd3::game_art {

static void rgb565(uint16_t c, uint8_t out[3]) {
    out[0] = uint8_t(((c >> 11) & 31) * 255 / 31);
    out[1] = uint8_t(((c >> 5) & 63) * 255 / 63);
    out[2] = uint8_t((c & 31) * 255 / 31);
}

// A DDS file's DXT1 or DXT3 picture as RGBA (other formats: empty).
Rgba decode_dds(const std::vector<uint8_t>& f) {
    Rgba img;
    if (f.size() < 128 || std::memcmp(f.data(), "DDS ", 4)) return img;
    auto u32at = [&](size_t o) { uint32_t v; std::memcpy(&v, f.data() + o, 4); return v; };
    const int h = int(u32at(12)), w = int(u32at(16));
    const bool dxt1 = !std::memcmp(f.data() + 84, "DXT1", 4), dxt3 = !std::memcmp(f.data() + 84, "DXT3", 4);
    if ((!dxt1 && !dxt3) || w <= 0 || h <= 0 || w > 4096 || h > 4096) return img;
    const size_t block = dxt1 ? 8 : 16, bw = size_t(w + 3) / 4, bh = size_t(h + 3) / 4;
    if (f.size() < 128 + bw * bh * block) return img;
    img.w = w;
    img.h = h;
    img.px.assign(size_t(w) * h * 4, 0);
    for (size_t by = 0; by < bh; ++by)
        for (size_t bx = 0; bx < bw; ++bx) {
            const uint8_t* b = f.data() + 128 + (by * bw + bx) * block;
            const uint8_t* alpha = dxt3 ? b : nullptr;
            const uint8_t* col = dxt3 ? b + 8 : b;
            const uint16_t c0 = uint16_t(col[0] | col[1] << 8), c1 = uint16_t(col[2] | col[3] << 8);
            uint8_t pal[4][4];
            rgb565(c0, pal[0]);
            rgb565(c1, pal[1]);
            pal[0][3] = pal[1][3] = 255;
            for (int k = 0; k < 3; ++k) {
                if (c0 > c1 || dxt3) {
                    pal[2][k] = uint8_t((2 * pal[0][k] + pal[1][k]) / 3);
                    pal[3][k] = uint8_t((pal[0][k] + 2 * pal[1][k]) / 3);
                } else {
                    pal[2][k] = uint8_t((pal[0][k] + pal[1][k]) / 2);
                    pal[3][k] = 0;
                }
            }
            pal[2][3] = 255;
            pal[3][3] = (c0 > c1 || dxt3) ? 255 : 0;
            const uint32_t idx = uint32_t(col[4] | col[5] << 8 | col[6] << 16 | uint32_t(col[7]) << 24);
            for (int py = 0; py < 4; ++py)
                for (int px = 0; px < 4; ++px) {
                    const size_t x = bx * 4 + size_t(px), y = by * 4 + size_t(py);
                    if (x >= size_t(w) || y >= size_t(h)) continue;
                    const int i = py * 4 + px;
                    uint8_t* o = &img.px[(y * size_t(w) + x) * 4];
                    std::memcpy(o, pal[(idx >> (2 * i)) & 3], 4);
                    if (alpha) o[3] = uint8_t(((alpha[i / 2] >> (4 * (i & 1))) & 15) * 17);
                }
        }
    return img;
}

void flip_v(Rgba& im) {
    for (int y = 0; y < im.h / 2; ++y)
        std::swap_ranges(im.px.begin() + ptrdiff_t(size_t(y) * im.w * 4), im.px.begin() + ptrdiff_t(size_t(y + 1) * im.w * 4),
                         im.px.begin() + ptrdiff_t(size_t(im.h - 1 - y) * im.w * 4));
}

// One entry of an AFS archive, by the end of its stored name.
bool afs_entry(const std::vector<uint8_t>& afs, const char* name_end, std::vector<uint8_t>& out) {
    if (afs.size() < 16 || std::memcmp(afs.data(), "AFS", 3)) return false;
    auto u32at = [&](size_t o) { uint32_t v = 0; if (o + 4 <= afs.size()) std::memcpy(&v, afs.data() + o, 4); return v; };
    const uint32_t n = u32at(4);
    if (n == 0 || n > 100000 || 8 + 8 * size_t(n) + 8 > afs.size()) return false;
    const uint32_t names = u32at(8 + 8 * size_t(n));
    if (!names || names + 48 * size_t(n) > afs.size()) return false;
    for (uint32_t i = 0; i < n; ++i) {
        char nm[33] = {};
        std::memcpy(nm, afs.data() + names + 48 * size_t(i), 32);
        const size_t len = std::strlen(nm), el = std::strlen(name_end);
        if (len < el || std::strcmp(nm + len - el, name_end)) continue;
        const uint32_t off = u32at(8 + 8 * size_t(i)), sz = u32at(12 + 8 * size_t(i));
        if (size_t(off) + sz > afs.size()) return false;
        out.assign(afs.begin() + off, afs.begin() + off + sz);
        return true;
    }
    return false;
}

// The DDS pictures of a zip held in memory, by file name.
std::map<std::string, Rgba> zip_pictures(const std::vector<uint8_t>& zip) {
    std::map<std::string, Rgba> out;
    mz_zip_archive z{};
    if (!mz_zip_reader_init_mem(&z, zip.data(), zip.size(), 0)) return out;
    for (mz_uint i = 0; i < mz_zip_reader_get_num_files(&z); ++i) {
        char name[256];
        mz_zip_reader_get_filename(&z, i, name, sizeof name);
        size_t n = 0;
        void* p = mz_zip_reader_extract_to_heap(&z, i, &n, 0);
        if (!p) continue;
        const std::vector<uint8_t> f(static_cast<uint8_t*>(p), static_cast<uint8_t*>(p) + n);
        mz_free(p);
        out[name] = decode_dds(f);
    }
    mz_zip_reader_end(&z);
    return out;
}

std::map<std::string, std::vector<uint8_t>> zip_files(const std::vector<uint8_t>& zip) {
    std::map<std::string, std::vector<uint8_t>> out;
    mz_zip_archive z{};
    if (!mz_zip_reader_init_mem(&z, zip.data(), zip.size(), 0)) return out;
    for (mz_uint i = 0; i < mz_zip_reader_get_num_files(&z); ++i) {
        char name[256];
        mz_zip_reader_get_filename(&z, i, name, sizeof name);
        size_t n = 0;
        void* p = mz_zip_reader_extract_to_heap(&z, i, &n, 0);
        if (!p) continue;
        out[name].assign(static_cast<uint8_t*>(p), static_cast<uint8_t*>(p) + n);
        mz_free(p);
    }
    mz_zip_reader_end(&z);
    return out;
}

Rgba sight(const std::map<std::string, Rgba>& pics, const std::string& name) {
    Rgba out;
    const int pos[4][2] = {{0, 0}, {32, 0}, {0, 32}, {32, 32}};
    int found = 0;
    out.w = out.h = 48;
    out.px.assign(48 * 48 * 4, 0);
    for (int t = 0; t < 4; ++t) {
        char suffix[64];
        std::snprintf(suffix, sizeof suffix, "_scr_sight_%s_%04d.dds", name.c_str(), t);
        const size_t sl = std::strlen(suffix);
        for (const auto& [n, im] : pics) {
            if (n.size() < sl || n.compare(n.size() - sl, sl, suffix) || !im.w) continue;
            Rgba tile = im;
            flip_v(tile);
            for (int y = 0; y < tile.h; ++y)
                for (int x = 0; x < tile.w; ++x) {
                    const int dx = pos[t][0] + x, dy = pos[t][1] + y;
                    if (dx < 48 && dy < 48) std::memcpy(&out.px[(size_t(dy) * 48 + size_t(dx)) * 4], &tile.px[(size_t(y) * size_t(tile.w) + size_t(x)) * 4], 4);
                }
            ++found;
            break;
        }
    }
    if (found != 4) out = {};
    return out;
}

}  // namespace hotd3::game_art
