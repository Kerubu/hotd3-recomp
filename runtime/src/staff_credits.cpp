// The staff roll at the end of the game (see staff_credits.h): wider in widescreen, and the recompilation
// team's entry after the copyright line, as part of the game's own roll.
#include "staff_credits.h"

#include <miniz.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

#include "gpu/gl_backend.h"
#include "hotd3/memory.h"
#include "hotd3/recomp.h"
#include "ui/game_art.h"

namespace fs = std::filesystem;

namespace hotd3::staff_credits {
namespace {
using game_art::Rgba;

bool enabled() {
    const char* e = std::getenv("HOTD3_RECOMP_CREDITS");
    return !(e && (!std::strcmp(e, "0") || !std::strcmp(e, "off")));
}

// ---------------------------------------------------------------- the pictures
// The roll's entries are ready-made pictures, 264x24 (four DDS pieces: 256x16 DXT3, 8x16 DXT1, 256x8 DXT3,
// 8x8 DXT1, each stored upside down), in a zip per language in SPR.AFS ("..._au_staff.zip": au_scr_sr_NN_000P.dds,
// NN the entry). The game has no font, so ours are put together from letters cut out of its own entries (the
// English zip), the way its names are spaced; the brackets from its headings, the "G" and the parentheses
// (the halves of the (C) sign's ring) from the copyright line.
struct Glyph {
    char ch;
    const char* entry;  // where it's cut from (au_scr_sr_<entry>)
    int a, b;           // the letter itself, columns [a, b) (it's spaced by these)
    int lo, hi;         // what's copied, with its soft edge: columns [lo, hi)
};
const Glyph kGlyphs[] = {
    {'A', "35", 42, 56, 39, 57},       {'C', "e16", 11, 22, 9, 24},      {'D', "e04", 10, 23, 8, 24},
    {'G', "usright", 61, 73, 58, 74},  {'K', "05", 3, 16, 1, 17},        {'R', "35", 3, 15, 1, 16},
    {'S', "27", 3, 12, 1, 13},         {'T', "27", 72, 85, 70, 86},      {'[', "e04", 2, 7, 0, 9},
    {']', "e04", 93, 98, 91, 100},     {'a', "16", 15, 22, 14, 23},      {'b', "05", 123, 132, 122, 133},
    {'c', "65", 140, 147, 139, 148},   {'d', "16", 23, 32, 22, 33},      {'e', "e04", 25, 32, 24, 33},
    {'g', "e04", 47, 56, 46, 57},      {'h', "65", 149, 159, 148, 160},  {'i', "e04", 42, 46, 41, 47},
    {'l', "e02", 22, 26, 21, 27},      {'m', "27", 43, 57, 42, 58},      {'n', "e04", 57, 66, 56, 67},
    {'o', "35", 16, 25, 15, 26},       {'p', "e12", 113, 122, 112, 123}, {'r', "e04", 75, 82, 74, 83},
    {'s', "e04", 34, 41, 33, 42},      {'t', "33", 33, 38, 32, 39},      {'u', "e12", 92, 101, 91, 102},
    {'z', "35", 98, 106, 97, 108},     {'(', "usright", 104, 109, 103, 109}, {')', "usright", 119, 124, 119, 125},
};
// Our entries: the heading, then the names in columns over the roll's two lines (top, bottom), as its own
// credits. x: from the end of the copyright line (game pixels); y: the game's two lines.
struct Ours {
    const char* text;
    float x, y;
};
const Ours kOurs[] = {
    {"[Recompilation Team]", 0, 368}, {"Kerubu", 200, 368}, {"Claude (Anthropic)", 200, 392},
    {"DingoSanchez", 392, 368},       {"Garaster", 392, 392}, {"sluphes", 552, 368},
};
constexpr int kOursN = int(sizeof kOurs / sizeof kOurs[0]);
// The copyright line: the roll's last entry, at x 8200 and 664 wide; ours start a gap after it.
constexpr float kAfterCopyright = 8200.0f + 664.0f + 56.0f;
// Entries the English roll never shows (31-38, 40-48: their pictures are in the zip, the roll's list leaves them
// out) carry ours. Sprite 0x4A4 is entry 00.
const int kSpare[] = {31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 48};
constexpr uint32_t kSprite00 = 0x4A4;

// One of the game's entries as a picture (264x24, right way up). The copyright line: its first 512 columns.
bool entry_picture(const std::map<std::string, Rgba>& pics, const std::string& entry, Rgba& out) {
    const bool wide = entry == "usright";
    out.w = wide ? 512 : 264;
    out.h = 24;
    out.px.assign(size_t(out.w) * 24 * 4, 0);
    const int pieces[2][4] = {{0, 1, 2, 3}, {0, 4, -1, -1}};
    const int at[2][4][2] = {{{0, 0}, {256, 0}, {0, 16}, {256, 16}}, {{0, 0}, {0, 16}, {0, 0}, {0, 0}}};
    for (int i = 0; i < 4; ++i) {
        const int p = pieces[wide][i];
        if (p < 0) continue;
        char name[64];
        std::snprintf(name, sizeof name, "au_scr_sr_%s_%04d.dds", entry.c_str(), p);
        auto it = pics.find(name);
        if (it == pics.end() || !it->second.w) return false;
        Rgba piece = it->second;
        game_art::flip_v(piece);
        for (int y = 0; y < piece.h; ++y)
            for (int x = 0; x < piece.w; ++x) {
                const int X = at[wide][i][0] + x, Y = at[wide][i][1] + y;
                if (X < out.w && Y < out.h)
                    std::memcpy(&out.px[(size_t(Y) * out.w + X) * 4], &piece.px[(size_t(y) * piece.w + x) * 4], 4);
            }
    }
    return true;
}

// `text` in the game's letters, 264x24 like its entries (in the first 256 columns).
bool compose(const std::map<std::string, Rgba>& sources, const char* text, Rgba& out) {
    out.w = 264;
    out.h = 24;
    out.px.assign(264 * 24 * 4, 0);
    float pen = 1.0f;
    for (const char* p = text; *p; ++p) {
        if (*p == ' ') {
            pen += 4.5f;
            continue;
        }
        const Glyph* g = nullptr;
        for (const Glyph& k : kGlyphs)
            if (k.ch == *p) g = &k;
        if (!g) return false;
        const Rgba& src = sources.at(g->entry);
        const int x0 = int(std::lround(pen));
        for (int x = g->lo; x < g->hi && x < src.w; ++x)
            for (int y = 0; y < 24; ++y) {
                const int X = x0 + x - g->a;
                if (X < 0 || X >= 256) continue;
                const uint8_t* s = &src.px[(size_t(y) * src.w + x) * 4];
                uint8_t* d = &out.px[(size_t(y) * 264 + X) * 4];
                if (s[3] > d[3]) std::memcpy(d, s, 4);  // (the letters' soft edges overlap a little)
            }
        pen += float(g->b - g->a) + 1.5f;
        if (pen > 255.0f) return false;
    }
    return true;
}

uint16_t to565(const uint8_t* c) { return uint16_t((c[0] >> 3) << 11 | (c[1] >> 2) << 5 | (c[2] >> 3)); }

// rows [y0, y0+h) of a 264x24 picture's first 256 columns as a DXT3 payload, upside down (as stored).
std::vector<uint8_t> dxt3(const Rgba& im, int y0, int h) {
    std::vector<uint8_t> out;
    for (int by = 0; by < h; by += 4)
        for (int bx = 0; bx < 256; bx += 4) {
            uint8_t px[16][4];
            for (int i = 0; i < 16; ++i) {
                const int x = bx + i % 4, yy = by + i / 4;  // (stored row yy = picture row h-1-yy)
                std::memcpy(px[i], &im.px[(size_t(y0 + h - 1 - yy) * im.w + x) * 4], 4);
            }
            uint8_t blk[16] = {};
            for (int i = 0; i < 16; ++i) blk[i / 2] |= uint8_t(std::min(15, (px[i][3] + 8) / 17) << (4 * (i & 1)));
            // Colour: white to black, by brightness (the credits are white letters with a dark edge; fixed ends keep
            // the picture as small as the game's own, to fit in their room).
            uint16_t c0 = 0, c1 = 0;
            uint32_t idx = 0;
            bool any = false;
            for (int i = 0; i < 16; ++i) any = any || px[i][3];
            if (any) {
                c0 = 0xFFFF;
                for (int i = 0; i < 16; ++i) {
                    const int l = (px[i][0] * 3 + px[i][1] * 6 + px[i][2]) / 10;  // 0..255
                    const int q = px[i][3] ? (255 - l + 42) / 85 : 3;  // 0: white .. 3: black
                    const int code = q == 0 ? 0 : q == 1 ? 2 : q == 2 ? 3 : 1;
                    idx |= uint32_t(code) << (2 * i);
                }
            }
            blk[8] = uint8_t(c0);
            blk[9] = uint8_t(c0 >> 8);
            blk[10] = uint8_t(c1);
            blk[11] = uint8_t(c1 >> 8);
            std::memcpy(blk + 12, &idx, 4);
            out.insert(out.end(), blk, blk + 16);
        }
    return out;
}

// An empty DXT1 payload (every block: the transparent colour), `blocks` blocks.
std::vector<uint8_t> dxt1_clear(size_t blocks) {
    std::vector<uint8_t> out;
    for (size_t i = 0; i < blocks; ++i) {
        const uint8_t b[8] = {0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF};  // (c0 <= c1: index 3 is transparent)
        out.insert(out.end(), b, b + 8);
    }
    return out;
}

uint32_t le32(const uint8_t* p) { return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24; }
uint16_t le16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }
void put32(uint8_t* p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i)); }

struct ZipFile {
    std::string name;
    size_t central = 0;  // its central directory record
    size_t local = 0;    // its local header
    size_t data = 0;     // its compressed data
    uint32_t csize = 0, usize = 0;
    uint16_t method = 0;
};
std::vector<ZipFile> zip_files(const uint8_t* z, size_t n) {
    std::vector<ZipFile> out;
    if (n < 22) return out;
    size_t e = n - 22;
    while (e > 0 && le32(z + e) != 0x06054b50u) --e;
    if (le32(z + e) != 0x06054b50u) return out;
    const size_t count = le16(z + e + 10);
    size_t c = le32(z + e + 16);
    for (size_t i = 0; i < count && c + 46 <= n && le32(z + c) == 0x02014b50u; ++i) {
        ZipFile f;
        f.central = c;
        f.method = le16(z + c + 10);
        f.csize = le32(z + c + 20);
        f.usize = le32(z + c + 24);
        const size_t nl = le16(z + c + 28), xl = le16(z + c + 30), cl = le16(z + c + 32);
        f.local = le32(z + c + 42);
        f.name.assign(reinterpret_cast<const char*>(z + c + 46), nl);
        if (f.local + 30 > n || le32(z + f.local) != 0x04034b50u) return {};
        f.data = f.local + 30 + le16(z + f.local + 26) + le16(z + f.local + 28);
        if (f.data + f.csize > n) return {};
        out.push_back(f);
        c += 46 + nl + xl + cl;
    }
    return out;
}

// Deflates a file the way the zip's own are (raw deflate).
std::vector<uint8_t> deflate_raw(const std::vector<uint8_t>& data) {
    std::vector<uint8_t> packed(data.size() + 1024);
    const mz_uint flags = tdefl_create_comp_flags_from_zip_params(MZ_UBER_COMPRESSION, -MZ_DEFAULT_WINDOW_BITS, MZ_DEFAULT_STRATEGY);
    const size_t n = tdefl_compress_mem_to_mem(packed.data(), packed.size(), data.data(), data.size(), int(flags));
    packed.resize(n);
    return packed;
}

// The original DDS file of a zip entry (for its header).
std::vector<uint8_t> inflate_file(const uint8_t* z, const ZipFile& f) {
    std::vector<uint8_t> out(f.usize);
    if (f.method != 8) return {};
    const size_t n = tinfl_decompress_mem_to_mem(out.data(), out.size(), z + f.data, f.csize, 0);
    if (n != f.usize) return {};
    return out;
}

// Which spare entry carries each of ours (sprite 0x4A4 + it), found when SPR.AFS is made.
std::mutex g_m;
int g_slot[kOursN] = {};
bool g_ready = false;

// One spare entry's four pictures, one after another in the zip, replaced by one of ours in the same room: the
// rest of the zip, and the archive around it, stay byte for byte as they were (only these four files' places
// within their room and their sizes change, in the zip's directory).
struct Block {
    int entry = 0;
    const ZipFile* f[4] = {};
    size_t start = 0, end = 0;  // the room: from the first one's header to what follows the last
};
bool block_of(const std::vector<ZipFile>& files, size_t central_start, const std::string& lang, int entry, Block& b) {
    b.entry = entry;
    for (int k = 0; k < 4; ++k) {
        char name[64];
        std::snprintf(name, sizeof name, "%s_scr_sr_%02d_%04d.dds", lang.c_str(), entry, k);
        for (const ZipFile& f : files)
            if (f.name == name) b.f[k] = &f;
        if (!b.f[k]) return false;
    }
    for (int k = 1; k < 4; ++k)
        if (b.f[k]->local < b.f[k - 1]->local) return false;
    b.start = b.f[0]->local;
    b.end = central_start;
    for (const ZipFile& f : files)
        if (f.local > b.f[3]->local && f.local < b.end) b.end = f.local;
    // (Nothing else in between.)
    for (const ZipFile& f : files) {
        bool ours = false;
        for (int k = 0; k < 4; ++k) ours = ours || &f == b.f[k];
        if (!ours && f.local >= b.start && f.local < b.end) return false;
    }
    return true;
}
// A file that moved: the game's sprite table (SPRTBL.AFS) finds each picture as ":<local header + 4>,<compressed
// size>" (hex), so those strings follow it.
struct Move {
    uint32_t old_at, old_size, new_at, new_size;
};
// Writes `pics` (four whole DDS files) into the block; false (nothing written) if they don't fit.
bool fill_block(uint8_t* z, const Block& b, const std::vector<uint8_t> (&dds)[4], std::vector<Move>& moves) {
    std::vector<uint8_t> hdr[4], packed[4];
    uint32_t crc[4];
    size_t total = 0;
    for (int k = 0; k < 4; ++k) {
        const ZipFile& f = *b.f[k];
        if (f.method != 8 || (le16(z + f.local + 6) & 8) || dds[k].size() != f.usize) return false;  // (no data descriptors)
        packed[k] = deflate_raw(dds[k]);
        if (packed[k].empty()) return false;
        crc[k] = uint32_t(mz_crc32(MZ_CRC32_INIT, dds[k].data(), dds[k].size()));
        hdr[k].assign(z + f.local, z + f.data);
        put32(hdr[k].data() + 14, crc[k]);
        put32(hdr[k].data() + 18, uint32_t(packed[k].size()));
        total += hdr[k].size() + packed[k].size();
    }
    if (total > b.end - b.start) return false;
    // The game walks a zip's local headers one after another (its pictures are found as "<header + 4>,<size>"),
    // so the room left over goes in the last one's extra field: the next file's header still follows at once.
    const size_t spare = b.end - b.start - total;
    const size_t extra = le16(hdr[3].data() + 28);
    if (extra + spare > 0xFFFF) return false;
    hdr[3][28] = uint8_t((extra + spare) & 0xFF);
    hdr[3][29] = uint8_t((extra + spare) >> 8);
    hdr[3].insert(hdr[3].end(), spare, 0);
    std::vector<uint8_t> out;
    size_t local_at[4];
    for (int k = 0; k < 4; ++k) {
        local_at[k] = b.start + out.size();
        out.insert(out.end(), hdr[k].begin(), hdr[k].end());
        out.insert(out.end(), packed[k].begin(), packed[k].end());
    }
    if (out.size() != b.end - b.start) return false;
    std::memcpy(z + b.start, out.data(), out.size());
    for (int k = 0; k < 4; ++k) {
        moves.push_back({uint32_t(b.f[k]->local + 4), b.f[k]->csize, uint32_t(local_at[k] + 4), uint32_t(packed[k].size())});
        uint8_t* c = z + b.f[k]->central;
        put32(c + 16, crc[k]);
        put32(c + 20, uint32_t(packed[k].size()));
        put32(c + 42, uint32_t(local_at[k]));
    }
    return true;
}

// Writes our pictures into one staff zip (z, n: inside the AFS). The roll's list is the same for every
// language, so each zip carries ours in the same spare entries: `slot` is chosen by the first zip (each of ours,
// biggest first, in the smallest room it fits) and kept for the rest.
// `keys`: every file's place as the sprite table has it, before (to find the zip's run of strings there).
bool patch_zip(uint8_t* z, size_t n, const std::string& lang, const Rgba (&ours)[kOursN], bool choose, int (&slot)[kOursN],
               std::vector<Move>& moves, std::vector<std::pair<uint32_t, uint32_t>>& keys) {
    const std::vector<ZipFile> files = zip_files(z, n);
    if (files.empty()) return false;
    for (const ZipFile& f : files) keys.push_back({uint32_t(f.local + 4), f.csize});
    size_t central_start = n;
    for (const ZipFile& f : files) central_start = std::min(central_start, f.central);
    constexpr int kSpareN = int(sizeof kSpare / sizeof kSpare[0]);
    Block blocks[kSpareN];
    bool have[kSpareN] = {};
    for (int s = 0; s < kSpareN; ++s) have[s] = block_of(files, central_start, lang, kSpare[s], blocks[s]);
    // Ours as DDS files (the spare entry's own headers: the same sizes and formats).
    std::vector<uint8_t> dds[kOursN][4];
    size_t need[kOursN] = {};
    for (int i = 0; i < kOursN; ++i) {
        const std::vector<uint8_t> body[4] = {dxt3(ours[i], 0, 16), dxt1_clear(2 * 4), dxt3(ours[i], 16, 8), dxt1_clear(2 * 2)};
        int s0 = 0;
        while (s0 < kSpareN && !have[s0]) ++s0;
        if (s0 == kSpareN) return false;
        for (int k = 0; k < 4; ++k) {
            const std::vector<uint8_t> orig = inflate_file(z, *blocks[s0].f[k]);
            if (orig.size() != 128 + body[k].size()) return false;
            dds[i][k].assign(orig.begin(), orig.begin() + 128);
            dds[i][k].insert(dds[i][k].end(), body[k].begin(), body[k].end());
            need[i] += deflate_raw(dds[i][k]).size() + (blocks[s0].f[k]->data - blocks[s0].f[k]->local);
        }
    }
    int order[kOursN];
    for (int i = 0; i < kOursN; ++i) order[i] = i;
    std::sort(order, order + kOursN, [&](int a, int b) { return need[a] > need[b]; });
    bool used[kSpareN] = {};
    for (int oi = 0; oi < kOursN; ++oi) {
        const int i = order[oi];
        int best = -1;
        for (int s = 0; s < kSpareN; ++s) {
            if (!have[s] || used[s] || (!choose && kSpare[s] != slot[i])) continue;
            if (blocks[s].end - blocks[s].start < need[i]) continue;
            if (best < 0 || blocks[s].end - blocks[s].start < blocks[best].end - blocks[best].start) best = s;
        }
        if (best < 0 || !fill_block(z, blocks[best], dds[i], moves)) return false;
        used[best] = true;
        slot[i] = kSpare[best];
    }
    return true;
}

std::vector<uint8_t> read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
bool write_file(const fs::path& out, const std::vector<uint8_t>& data) {
    std::error_code ec;
    fs::create_directories(out.parent_path(), ec);
    const fs::path tmp = out.string() + ".tmp";
    {
        std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
        o.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
        if (!o) return false;
    }
    fs::rename(tmp, out, ec);
    return !ec;
}

// One AFS entry in place, by the end of its name.
uint8_t* afs_find(std::vector<uint8_t>& afs, const std::string& name_end, size_t& size) {
    if (afs.size() < 16 || std::memcmp(afs.data(), "AFS", 3)) return nullptr;
    const uint32_t count = le32(afs.data() + 4);
    if (8 + 8 * size_t(count) + 8 > afs.size()) return nullptr;
    const uint32_t names = le32(afs.data() + 8 + 8 * count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t off = le32(afs.data() + 8 + 8 * i), sz = le32(afs.data() + 12 + 8 * i);
        if (!names || names + 48 * size_t(i + 1) > afs.size() || off + size_t(sz) > afs.size()) continue;
        const std::string name(reinterpret_cast<const char*>(afs.data() + names + 48 * i), strnlen(reinterpret_cast<const char*>(afs.data() + names + 48 * i), 32));
        if (name.size() >= name_end.size() && name.compare(name.size() - name_end.size(), name_end.size(), name_end) == 0) {
            size = sz;
            return afs.data() + off;
        }
    }
    return nullptr;
}

// Follows the moved files in one language's sprite table (sprtbl_<lang>.bin): its strings ":<hex>,<hex>\0" for
// the staff zip are one run, every file of the zip once; each moved one is rewritten in place, the same length
// (zero-padded), so nothing else in the table moves.
bool patch_table(uint8_t* t, size_t n, const std::vector<std::pair<uint32_t, uint32_t>>& keys, const std::vector<Move>& moves) {
    struct Str { size_t at, len; uint32_t a, b; size_t la, lb; };
    std::vector<Str> strs;
    for (size_t i = 0; i < n; ++i) {
        if (t[i] != ':') continue;
        size_t j = i + 1;
        uint32_t a = 0, b = 0;
        size_t la = 0, lb = 0;
        auto hex = [&](uint8_t ch) { return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'); };
        auto val = [&](uint8_t ch) { return uint32_t(ch <= '9' ? ch - '0' : ch - 'a' + 10); };
        while (j < n && hex(t[j]) && la < 8) { a = a * 16 + val(t[j]); ++j; ++la; }
        if (!la || j >= n || t[j] != ',') continue;
        ++j;
        while (j < n && hex(t[j]) && lb < 8) { b = b * 16 + val(t[j]); ++j; ++lb; }
        if (!lb || j >= n || t[j] != 0) continue;
        strs.push_back({i, j - i, a, b, la, lb});
        i = j;
    }
    auto is_key = [&](const Str& s) {
        for (const auto& k : keys)
            if (k.first == s.a && k.second == s.b) return true;
        return false;
    };
    // The run: keys.size() strings in a row, all the zip's.
    size_t run = SIZE_MAX;
    for (size_t i = 0, len = 0; i < strs.size(); ++i) {
        len = is_key(strs[i]) ? len + 1 : 0;
        if (len == keys.size()) {
            if (run != SIZE_MAX) return false;  // (two: can't tell)
            run = i + 1 - len;
        }
    }
    if (run == SIZE_MAX) return false;
    for (const Move& m : moves) {
        Str* hit = nullptr;
        for (size_t i = run; i < run + keys.size(); ++i)
            if (strs[i].a == m.old_at && strs[i].b == m.old_size) hit = &strs[i];
        if (!hit) return false;
        char buf[32];
        std::snprintf(buf, sizeof buf, ":%0*x,%0*x", int(hit->la), m.new_at, int(hit->lb), m.new_size);
        if (std::strlen(buf) != hit->len) return false;  // (longer than it was)
        std::memcpy(t + hit->at, buf, hit->len);
    }
    return true;
}

bool make_spr(const fs::path& orig, const fs::path& tbl_orig, const fs::path& out, const fs::path& tbl_out) {
    std::vector<uint8_t> afs = read_file(orig);
    if (afs.size() < 16 || std::memcmp(afs.data(), "AFS", 3)) return false;
    std::vector<uint8_t> tbl = read_file(tbl_orig);
    if (tbl.size() < 16 || std::memcmp(tbl.data(), "AFS", 3)) return false;
    std::vector<uint8_t> zip;
    if (!game_art::afs_entry(afs, "_au_staff.zip", zip)) return false;
    const auto pics = game_art::zip_pictures(zip);
    std::map<std::string, Rgba> sources;
    for (const Glyph& g : kGlyphs)
        if (!sources.count(g.entry) && !entry_picture(pics, g.entry, sources[g.entry])) return false;
    Rgba ours[kOursN];
    for (int i = 0; i < kOursN; ++i)
        if (!compose(sources, kOurs[i].text, ours[i])) return false;
    // Every staff zip in the archive (one per language).
    const uint32_t count = le32(afs.data() + 4);
    if (8 + 8 * size_t(count) + 8 > afs.size()) return false;
    const uint32_t names = le32(afs.data() + 8 + 8 * count);
    int slot[kOursN] = {};
    bool first = true, any = false;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t off = le32(afs.data() + 8 + 8 * i), size = le32(afs.data() + 12 + 8 * i);
        if (!names || names + 48 * size_t(i + 1) > afs.size() || off + size_t(size) > afs.size()) continue;
        const std::string name(reinterpret_cast<const char*>(afs.data() + names + 48 * i), strnlen(reinterpret_cast<const char*>(afs.data() + names + 48 * i), 32));
        const size_t at = name.rfind("_staff.zip");
        if (at == std::string::npos || at < 2 || at + 10 != name.size()) continue;
        const std::string lang = name.substr(at - 2, 2);
        std::vector<Move> moves;
        std::vector<std::pair<uint32_t, uint32_t>> keys;
        if (!patch_zip(afs.data() + off, size, lang, ours, first, slot, moves, keys)) {
            std::fprintf(stderr, "[credits] %s: no room for the recompilation team's entry\n", name.c_str());
            return false;
        }
        size_t tn = 0;
        uint8_t* t = afs_find(tbl, "sprtbl_" + lang + ".bin", tn);
        if (!t || !patch_table(t, tn, keys, moves)) {
            std::fprintf(stderr, "[credits] sprtbl_%s.bin: couldn't follow the staff pictures\n", lang.c_str());
            return false;
        }
        first = false;
        any = true;
    }
    if (!any || !write_file(tbl_out, tbl) || !write_file(out, afs)) return false;
    // The slots chosen, next to it (the next runs use the made file as it is).
    std::ofstream s(out.string() + ".slots", std::ios::trunc);
    for (int i = 0; i < kOursN; ++i) s << slot[i] << "\n";
    return bool(s);
}

// ---------------------------------------------------------------- the roll itself
// fn 0x69080 draws the roll (this: ecx; [this+4] its phase, 1 while scrolling; [this+0xC] the scroll, from 0
// down by 4 at a time). Its list at 0x1E1B2C: {sprite id, x, y} x 68, then -1; an entry is drawn at
// x + scroll while that's left of 640 (0x177394) and its right edge (x + scroll + 264, 0x177390; the copyright
// line: + 656, 0x17738C) is right of 0.
constexpr uint32_t kList = 0x1E1B2C, kRight = 0x177394, kWidth = 0x177390, kWidthWide = 0x17738C;
constexpr float kRightOrig = 640.0f, kWidthOrig = 264.0f, kWidthWideOrig = 656.0f;
bool g_list_saved = false, g_list_ours = false;
uint8_t g_list_orig[kOursN * 12];
bool g_bounds_set = false;

void restore_list() {
    if (!g_list_ours) return;
    for (int i = 0; i < kOursN * 12; ++i) wr<uint8_t>(kList + uint32_t(i), g_list_orig[i]);
    g_list_ours = false;
}
void restore_bounds() {
    if (!g_bounds_set) return;
    wr<float>(kRight, kRightOrig);
    wr<float>(kWidth, kWidthOrig);
    wr<float>(kWidthWide, kWidthWideOrig);
    g_bounds_set = false;
}
}  // namespace

// The other one of the pair, next to `host` (the names' case as on disk).
fs::path sibling(const fs::path& host, const char* low_name) {
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(host.parent_path(), ec)) {
        std::string n = e.path().filename().string();
        for (char& ch : n) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        if (n == low_name) return e.path();
    }
    return host.parent_path() / low_name;
}

fs::path patched_spr(const fs::path& host) {
    std::string low = host.filename().string();
    for (char& ch : low) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    const bool is_tbl = low == "sprtbl.afs";
    if ((low != "spr.afs" && !is_tbl) || !enabled()) return host;
    std::lock_guard lk(g_m);
    // SPR.AFS and SPRTBL.AFS go together (the table says where each picture is in the archive): both made at
    // once, the first time either is opened, and both served or neither.
    static std::map<std::string, std::pair<fs::path, fs::path>> made;  // by folder: {spr, sprtbl} served
    const std::string dir = host.parent_path().string();
    auto it = made.find(dir);
    if (it == made.end()) {
        const fs::path spr = is_tbl ? sibling(host, "spr.afs") : host;
        const fs::path tbl = is_tbl ? host : sibling(host, "sprtbl.afs");
        // Made once (a version in the name: a new build with other pictures makes them again).
        const fs::path out = fs::path("work") / "patch" / "SPR-credits3.AFS";
        const fs::path tbl_out = fs::path("work") / "patch" / "SPRTBL-credits3.AFS";
        std::error_code ec;
        bool ok = fs::exists(out, ec) && fs::file_size(out, ec) == fs::file_size(spr, ec) && !ec &&
                  fs::exists(tbl_out, ec) && fs::file_size(tbl_out, ec) == fs::file_size(tbl, ec) && !ec;
        auto read_slots = [&] {
            std::ifstream s(out.string() + ".slots");
            bool good = true;
            for (int i = 0; i < kOursN && good; ++i) good = bool(s >> g_slot[i]);
            return good;
        };
        if (ok) ok = read_slots();
        if (!ok) ok = make_spr(spr, tbl, out, tbl_out) && read_slots();
        g_ready = ok;
        std::fprintf(stderr, "[credits] recompilation team in the staff roll: %s\n", ok ? "on" : "off (couldn't be made)");
        it = made.emplace(dir, ok ? std::make_pair(out, tbl_out) : std::make_pair(fs::path(), fs::path())).first;
    }
    if (it->second.first.empty()) return host;
    return is_tbl ? it->second.second : it->second.first;
}

void roll_hook(Cpu& c) {
    const uint32_t self = c.ecx;
    // Widescreen: the game keeps each entry until it's past the wide picture's edge, not the 4:3 one's (Harry:
    // names "spawn in on the right" and vanished on the left in view).
    const double k = gpu::pgraph::glb::widescreen_factor();
    const float ext = k > 0.0 && k < 1.0 ? float(320.0 / k - 320.0) : 0.0f;
    wr<float>(kRight, kRightOrig + ext);
    wr<float>(kWidth, kWidthOrig + ext);
    wr<float>(kWidthWide, kWidthWideOrig + ext);
    g_bounds_set = ext != 0.0f;
    if (!g_ready) return;
    // Ours go in the list in place of its first entries once those are long gone (scrolled well off the left),
    // and the list is put back as a roll starts.
    const float scroll = rd<float>(self + 0xC);
    if (!g_list_saved) {
        for (int i = 0; i < kOursN * 12; ++i) g_list_orig[i] = rd<uint8_t>(kList + uint32_t(i));
        g_list_saved = true;
    }
    if (scroll > -2000.0f) {
        restore_list();
    } else if (!g_list_ours) {
        for (int i = 0; i < kOursN; ++i) {
            const uint32_t at = kList + uint32_t(i) * 12;
            wr<uint32_t>(at, kSprite00 + uint32_t(g_slot[i]));
            wr<float>(at + 4, kAfterCopyright + kOurs[i].x);
            wr<float>(at + 8, kOurs[i].y);
        }
        g_list_ours = true;
    }
}

void per_vblank() {
    // (The wider bounds only during the ending: 640 is read elsewhere too.)
    if (rd<int16_t>(0x0027A118) != 7) {
        restore_bounds();
        restore_list();
    }
}
}  // namespace hotd3::staff_credits
