// Custom music: see custom_music.h.
#include "audio/custom_music.h"

#include <algorithm>
#include <atomic>
#include <thread>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>

namespace hotd3::audio::custom_music {

namespace fs = std::filesystem;

const std::vector<Track>& tracks() {
    // (Harry's names for them, in his order: 01 to 20 of his own extracted set.)
    static const std::vector<Track> t = {
        {11, "music_11", "Theme of the House of the Dead 3"},
        {6, "music_06", "Maneuver"},
        {5, "music_05", "Prelude of Impatience"},
        {8, "music_08", "Infiltrate"},
        {7, "music_07", "Incubation"},
        {9, "music_09", "Memory of the Dark"},
        {10, "music_10", "Refracted Laboratory"},
        {3, "music_03", "Flash of Labyrinth"},
        {12, "music_12", "Ocean of Passion"},
        {2, "music_02", "Fugue of Awaking"},
        {4, "music_04", "Theme of the Last Mystery"},
        {13, "music_13", "Look to the Sky (Ending 0)"},
        {14, "music_14", "The Next Advancement (Ending 1)"},
        {15, "music_15", "File Z (Ending 2)"},
        {16, "music_16", "File Y (Ending 3)"},
        {17, "music_17", "Secret File (Ending 4)"},
        {20, "music_20", "Stage Clear"},
        {18, "music_18", "Game Over"},
        {19, "music_19", "Name Entry"},
        {1, "music_01", "Door to The House of the Dead 2"},
    };
    return t;
}

namespace {

constexpr unsigned kRate = 48000;
constexpr int kFrame = 32;            // samples per ADX frame, per channel
constexpr int kFrameBytes = 18;       // 2 (scale) + 16 (32 4-bit samples)
// Where the samples begin. The game's player goes back to the loop point by disc sector (2 KB): in its own tracks
// the loop start is always at a sector's first byte (Maneuver's at 0x18800), the header's size and a few samples
// of padding chosen to make it so. Ours loop from the first sample, so that is put at a sector's start. (At 0x230,
// as the game's headers are, the loop began mid-sector: the player decoded from the sector's start, out of step
// with the frames -- Harry: "when the game loops the custom music audio it goes insanely loud".)
constexpr uint32_t kDataStart = 0x800;

uint16_t be16(const uint8_t* p) { return uint16_t(p[0] << 8 | p[1]); }
uint32_t be32(const uint8_t* p) { return uint32_t(p[0]) << 24 | uint32_t(p[1]) << 16 | uint32_t(p[2]) << 8 | p[3]; }
void put16(std::vector<uint8_t>& v, size_t o, uint16_t x) { v[o] = uint8_t(x >> 8), v[o + 1] = uint8_t(x); }
void put32(std::vector<uint8_t>& v, size_t o, uint32_t x) {
    v[o] = uint8_t(x >> 24), v[o + 1] = uint8_t(x >> 16), v[o + 2] = uint8_t(x >> 8), v[o + 3] = uint8_t(x);
}
uint32_t le32(const std::vector<uint8_t>& v, size_t o) { uint32_t x = 0; std::memcpy(&x, v.data() + o, 4); return x; }
void putle32(std::vector<uint8_t>& v, size_t o, uint32_t x) { std::memcpy(v.data() + o, &x, 4); }

// The prediction coefficients of a 500 Hz high-pass at 48 kHz (the game's tracks' own), 12-bit fixed point.
void coefs(unsigned rate, unsigned cutoff, int& c1, int& c2) {
    const double a = std::sqrt(2.0) - std::cos(2.0 * M_PI * cutoff / rate), b = std::sqrt(2.0) - 1.0;
    const double c = (a - std::sqrt((a + b) * (a - b))) / b;
    c1 = int(std::lround(c * 2.0 * 4096)), c2 = int(std::lround(-(c * c) * 4096));
}

// 48 kHz stereo, 16-bit, from any rate and channel count (windowed-sinc resampling).
std::vector<int16_t> to_48k_stereo(const Pcm& in) {
    const size_t ch = in.channels, n = in.samples.size() / ch;
    auto at = [&](size_t i, int c) { return in.samples[i * ch + size_t(std::min<int>(c, int(ch) - 1))]; };
    std::vector<int16_t> out;
    auto clip = [](float v) { return int16_t(std::clamp(std::lround(v * 32767.0f), -32768l, 32767l)); };
    if (in.rate == kRate) {
        out.resize(n * 2);
        for (size_t i = 0; i < n; ++i) out[2 * i] = clip(at(i, 0)), out[2 * i + 1] = clip(at(i, 1));
        return out;
    }
    // (A table of the filter at 512 positions between two samples: working each weight out per sample, with a
    // sine and a cosine apiece, took minutes on a full song -- Harry: "the game is taking a long time to load".)
    const double step = double(in.rate) / kRate;
    const size_t m = size_t(double(n) / step);
    constexpr int taps = 16, phases = 512, width = 2 * taps;
    const double fc = std::min(1.0, 1.0 / step);  // (lower the cut-off when going down)
    std::vector<float> table(size_t(phases) * width);
    for (int p = 0; p < phases; ++p) {
        const double frac = double(p) / phases;
        double sum = 0;
        for (int k = 0; k < width; ++k) {
            const double x = frac - double(k - taps + 1);  // (the sample at base + k - taps + 1)
            const double sx = x * fc;
            const double sinc = std::fabs(sx) < 1e-9 ? 1.0 : std::sin(M_PI * sx) / (M_PI * sx);
            const double win = std::fabs(x) >= taps + 1 ? 0.0 : 0.5 + 0.5 * std::cos(M_PI * x / (taps + 1));
            const double w = sinc * win;
            table[size_t(p) * width + size_t(k)] = float(w), sum += w;
        }
        for (int k = 0; k < width; ++k) table[size_t(p) * width + size_t(k)] /= float(sum);
    }
    // (Two plain channels, so the inner loop is one array against the table.)
    std::vector<float> l(n), r(n);
    for (size_t i = 0; i < n; ++i) l[i] = at(i, 0), r[i] = at(i, 1);
    out.resize(m * 2);
    for (size_t j = 0; j < m; ++j) {
        const double pos = double(j) * step;
        long base = long(pos);
        int ph = int((pos - double(base)) * phases + 0.5);
        if (ph >= phases) ph = 0, ++base;
        const float* w = &table[size_t(ph) * width];
        const long first = base - taps + 1;
        float s0 = 0, s1 = 0;
        if (first >= 0 && size_t(first) + width <= n) {
            const float *pl = &l[size_t(first)], *pr = &r[size_t(first)];
            for (int k = 0; k < width; ++k) s0 += w[k] * pl[k], s1 += w[k] * pr[k];
        } else {
            for (int k = 0; k < width; ++k) {
                const long i = first + k;
                if (i >= 0 && size_t(i) < n) s0 += w[k] * l[size_t(i)], s1 += w[k] * r[size_t(i)];
            }
        }
        out[2 * j] = clip(s0), out[2 * j + 1] = clip(s1);
    }
    return out;
}

// An ADX file (version 3, stereo, 48 kHz) of the samples: looping over the whole track if `loop`. Padded with
// silence to whole frames; ended by the end mark and zeros to the next 2 KB, as the game's own.
std::vector<uint8_t> encode_adx(std::vector<int16_t> pcm, bool loop) {
    size_t n = pcm.size() / 2;
    if (n == 0) n = kFrame;
    n = (n + kFrame - 1) / kFrame * kFrame;
    pcm.resize(n * 2, 0);
    const size_t frames = n / kFrame;
    std::vector<uint8_t> out(kDataStart + frames * 2 * kFrameBytes, 0);
    put16(out, 0x00, 0x8000);
    put16(out, 0x02, uint16_t(kDataStart - 4));
    out[0x04] = 3, out[0x05] = kFrameBytes, out[0x06] = 4, out[0x07] = 2;
    put32(out, 0x08, kRate);
    put32(out, 0x0C, uint32_t(n));
    put16(out, 0x10, 500);
    out[0x12] = 3, out[0x13] = 0;
    if (loop) {
        put16(out, 0x14, 0), put16(out, 0x16, 1);
        put32(out, 0x18, 1);
        put32(out, 0x1C, 0), put32(out, 0x20, kDataStart);
        put32(out, 0x24, uint32_t(n)), put32(out, 0x28, uint32_t(kDataStart + frames * 2 * kFrameBytes));
    }
    std::memcpy(out.data() + kDataStart - 6, "(c)CRI", 6);
    int c1, c2;
    coefs(kRate, 500, c1, c2);
    int h1[2] = {0, 0}, h2[2] = {0, 0};  // (decoded history: the encoder follows what the decoder will make)
    for (size_t f = 0; f < frames; ++f)
        for (int c = 0; c < 2; ++c) {
            const int16_t* s = &pcm[(f * kFrame) * 2 + size_t(c)];
            // The scale: from the residuals against an ideal prediction (from the samples themselves).
            int lo = 0, hi = 0, p1 = h1[c], p2 = h2[c];
            for (int i = 0; i < kFrame; ++i) {
                const int x = s[2 * i];
                const int d = x - ((c1 * p1 + c2 * p2) >> 12);
                lo = std::min(lo, d), hi = std::max(hi, d);
                p2 = p1, p1 = x;
            }
            int scale = std::max((hi + 6) / 7, (-lo + 7) / 8);
            scale = std::clamp(scale, 1, 0x7FFF);
            uint8_t* o = &out[kDataStart + (f * 2 + size_t(c)) * kFrameBytes];
            o[0] = uint8_t(scale >> 8), o[1] = uint8_t(scale);
            for (int i = 0; i < kFrame; ++i) {
                const int pred = (c1 * h1[c] + c2 * h2[c]) >> 12;
                const int d = s[2 * i] - pred;
                int q = int(std::lround(double(d) / scale));
                q = std::clamp(q, -8, 7);
                int v = std::clamp(q * scale + pred, -32768, 32767);
                h2[c] = h1[c], h1[c] = v;
                o[2 + i / 2] |= uint8_t((q & 0xF) << (i & 1 ? 0 : 4));
            }
        }
    // End mark: 0x8001, a length, and zeros to the next 2 KB.
    const size_t end = out.size();
    size_t total = (end + 4 + 0x7FF) / 0x800 * 0x800;
    out.resize(total, 0);
    put16(out, end, 0x8001);
    put16(out, end + 2, uint16_t(total - end - 4));
    return out;
}

// An ADX track's sound (for the play buttons), and whether it loops.
bool decode_adx(const std::vector<uint8_t>& a, Pcm& out) {
    if (a.size() < 0x30 || be16(a.data()) != 0x8000) return false;
    const uint32_t start = be16(&a[2]) + 4u;
    const int fb = a[5], ch = a[7];
    const uint32_t rate = be32(&a[8]), n = be32(&a[12]);
    const unsigned cutoff = be16(&a[0x10]);
    if (a[4] != 3 || fb != kFrameBytes || ch < 1 || ch > 2 || !rate) return false;
    int c1, c2;
    coefs(rate, cutoff, c1, c2);
    out.channels = unsigned(ch), out.rate = rate;
    out.samples.assign(size_t(n) * size_t(ch), 0.0f);
    int h1[2] = {0, 0}, h2[2] = {0, 0};
    for (uint32_t f = 0; size_t(f) * kFrame < n; ++f)
        for (int c = 0; c < ch; ++c) {
            const size_t o = start + (size_t(f) * size_t(ch) + size_t(c)) * size_t(fb);
            if (o + size_t(fb) > a.size()) return true;
            const int scale = be16(&a[o]);
            if (scale & 0x8000) return true;
            for (int i = 0; i < kFrame; ++i) {
                const size_t k = size_t(f) * kFrame + size_t(i);
                if (k >= n) break;
                int q = (a[o + 2 + size_t(i / 2)] >> (i & 1 ? 0 : 4)) & 0xF;
                if (q & 8) q -= 16;
                const int v = std::clamp(q * scale + ((c1 * h1[c] + c2 * h2[c]) >> 12), -32768, 32767);
                h2[c] = h1[c], h1[c] = v;
                out.samples[k * size_t(ch) + size_t(c)] = float(v) / 32768.0f;
            }
        }
    return true;
}

bool read_file(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}
bool afs_track(const std::vector<uint8_t>& afs, int i, std::vector<uint8_t>& out) {
    if (afs.size() < 16 || std::memcmp(afs.data(), "AFS", 3)) return false;
    const uint32_t n = le32(afs, 4);
    if (i < 0 || uint32_t(i) >= n || 16 + 8 * size_t(n) > afs.size()) return false;
    const uint32_t off = le32(afs, 8 + 8 * size_t(i)), sz = le32(afs, 12 + 8 * size_t(i));
    if (size_t(off) + sz > afs.size()) return false;
    out.assign(afs.begin() + off, afs.begin() + off + sz);
    return true;
}
fs::path u8path(const std::string& s) { return fs::path(std::u8string(s.begin(), s.end())); }

// Each chosen track's file, and what it was when last made (to tell when it changed).
std::string signature(const std::vector<std::pair<int, std::string>>& chosen) {
    std::ostringstream s;
    s << "custom-music-2\n";  // (2: the samples start at a sector, for the loop)
    for (const auto& [i, p] : chosen) {
        std::error_code ec;
        const fs::path fp = u8path(p);
        const auto sz = fs::file_size(fp, ec);
        const auto t = fs::last_write_time(fp, ec).time_since_epoch().count();
        s << i << ' ' << p << ' ' << (ec ? 0 : sz) << ' ' << (long long)t << '\n';
    }
    return s.str();
}

bool make_bgm(const fs::path& orig, const std::vector<std::pair<int, std::string>>& chosen, const fs::path& out) {
    std::vector<uint8_t> afs;
    if (!read_file(orig, afs) || afs.size() < 16 || std::memcmp(afs.data(), "AFS", 3)) return false;
    const uint32_t n = le32(afs, 4);
    if (n != 21 || 16 + 8 * size_t(n) > afs.size()) return false;
    std::vector<std::vector<uint8_t>> entries(n);
    for (uint32_t i = 0; i < n; ++i)
        if (!afs_track(afs, int(i), entries[i])) return false;
    const uint32_t names_off = le32(afs, 8 + 8 * size_t(n)), names_sz = le32(afs, 12 + 8 * size_t(n));
    std::vector<uint8_t> names;
    if (names_off && size_t(names_off) + names_sz <= afs.size()) names.assign(afs.begin() + names_off, afs.begin() + names_off + names_sz);
    // Each chosen track on a thread of its own (a full set of songs is a lot of decoding).
    std::atomic<int> replaced{0};
    std::mutex log_m;
    std::vector<std::thread> work;
    for (const auto& ch : chosen) {
        work.emplace_back([&, i = ch.first, p = ch.second] {
            Pcm pcm;
            std::string why;
            if (!decode_music_file(p, pcm, why)) {
                std::lock_guard lk(log_m);
                std::fprintf(stderr, "[music] track %d: %s %s: the game's own is kept\n", i, p.c_str(), why.c_str());
                return;
            }
            const bool loop = entries[size_t(i)].size() > 0x1C && be32(&entries[size_t(i)][0x18]) == 1;
            std::vector<uint8_t> adx = encode_adx(to_48k_stereo(pcm), loop);
            std::lock_guard lk(log_m);
            entries[size_t(i)] = std::move(adx);
            if (names.size() >= 48 * size_t(n)) putle32(names, 48 * size_t(i) + 44, uint32_t(entries[size_t(i)].size()));
            std::fprintf(stderr, "[music] track %d: %s (%.1f s%s)\n", i, p.c_str(), double(pcm.samples.size() / pcm.channels) / pcm.rate,
                         loop ? ", looping" : "");
            ++replaced;
        });
    }
    for (std::thread& t : work) t.join();
    if (!replaced) return false;
    // The archive again: the table, then each entry at the next 2 KB, then the names.
    const size_t head = (16 + 8 * size_t(n) + 0x7FF) / 0x800 * 0x800;
    std::vector<uint8_t> a(head, 0);
    std::memcpy(a.data(), afs.data(), 8);
    for (uint32_t i = 0; i < n; ++i) {
        const size_t off = a.size();
        putle32(a, 8 + 8 * size_t(i), uint32_t(off));
        putle32(a, 12 + 8 * size_t(i), uint32_t(entries[i].size()));
        a.insert(a.end(), entries[i].begin(), entries[i].end());
        a.resize((a.size() + 0x7FF) / 0x800 * 0x800, 0);
    }
    if (!names.empty()) {
        putle32(a, 8 + 8 * size_t(n), uint32_t(a.size()));
        putle32(a, 12 + 8 * size_t(n), uint32_t(names.size()));
        a.insert(a.end(), names.begin(), names.end());
        a.resize((a.size() + 0x7FF) / 0x800 * 0x800, 0);
    }
    std::error_code ec;
    fs::create_directories(out.parent_path(), ec);
    const fs::path tmp = fs::path(out).concat(".tmp");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f.write(reinterpret_cast<const char*>(a.data()), std::streamsize(a.size()))) return false;
    }
    fs::rename(tmp, out, ec);
    return !ec;
}

}  // namespace

// The extra lines (play_voice).
std::mutex g_vm;
fs::path g_fs_dir;
struct Playing { std::vector<int16_t> pcm; size_t at = 0; };
std::vector<Playing> g_playing;
void note_fs_dir(const fs::path& d) {
    std::lock_guard lk(g_vm);
    if (g_fs_dir.empty()) g_fs_dir = d;
}

// The game's own lines (24 kHz ADX) reach the sound chip at 48 kHz from the game's ADX player, which doubles the rate
// with a short interpolator: the samples kept, one between each pair from the six around it. Measured from the voice
// stream as the game played it (the in-between samples fit these weights, and the picture above 12 kHz and the dip
// toward it match): its top end a little softer, -1 dB at 9 kHz and -3.5 dB at 11 kHz, with some of the mirror images
// left in. Our lines went through the music's long, clean filter instead and sounded "too fresh" next to the game's
// (Harry: "the problem with the dialogue is it isnt the volume, it sounds too "fresh"").
std::vector<int16_t> voice_to_48k_stereo(const Pcm& in) {
    if (in.rate * 2 != kRate) return to_48k_stereo(in);
    const size_t ch = in.channels, n = in.samples.size() / ch;
    auto at = [&](long i) { return i < 0 || size_t(i) >= n ? 0.0f : in.samples[size_t(i) * ch]; };
    static constexpr float kW[3] = {0.5811f, -0.1206f, 0.0395f};  // (the pairs at 1, 3 and 5 half-samples; they sum to 1)
    auto clip = [](float v) { return int16_t(std::clamp(std::lround(v * 32767.0f), -32768l, 32767l)); };
    std::vector<int16_t> out(n * 4);
    for (size_t i = 0; i < n; ++i) {
        const long k = long(i);
        const int16_t a = clip(at(k));
        const int16_t b = clip(kW[0] * (at(k) + at(k + 1)) + kW[1] * (at(k - 1) + at(k + 2)) + kW[2] * (at(k - 2) + at(k + 3)));
        out[4 * i] = out[4 * i + 1] = a;
        out[4 * i + 2] = out[4 * i + 3] = b;
    }
    return out;
}

bool play_voice(int id) {
    fs::path dir;
    {
        std::lock_guard lk(g_vm);
        dir = g_fs_dir;
    }
    if (dir.empty()) { std::fprintf(stderr, "[voice] line %d: the game's FS folder isn't known yet\n", id); return false; }
    // (Only its entry is read: the archive is large.)
    std::ifstream f(dir / "VOICE_US.AFS", std::ios::binary);
    if (!f) {
        std::error_code ec;
        for (const auto& e : fs::directory_iterator(dir, ec)) {
            std::string l = e.path().filename().string();
            for (char& ch : l) ch = char(std::tolower(static_cast<unsigned char>(ch)));
            if (l == "voice_us.afs") { f.open(e.path(), std::ios::binary); break; }
        }
    }
    uint8_t h[16];
    if (!f || !f.read(reinterpret_cast<char*>(h), 16) || std::memcmp(h, "AFS", 3)) { std::fprintf(stderr, "[voice] line %d: VOICE_US.AFS can't be read\n", id); return false; }
    const uint32_t n = uint32_t(h[4]) | uint32_t(h[5]) << 8 | uint32_t(h[6]) << 16 | uint32_t(h[7]) << 24;
    if (id < 0 || uint32_t(id) >= n) { std::fprintf(stderr, "[voice] line %d: not in the archive (%u lines)\n", id, n); return false; }
    uint8_t e[8];
    f.seekg(8 + 8 * std::streamoff(id));
    if (!f.read(reinterpret_cast<char*>(e), 8)) return false;
    const uint32_t off = uint32_t(e[0]) | uint32_t(e[1]) << 8 | uint32_t(e[2]) << 16 | uint32_t(e[3]) << 24;
    const uint32_t sz = uint32_t(e[4]) | uint32_t(e[5]) << 8 | uint32_t(e[6]) << 16 | uint32_t(e[7]) << 24;
    if (!sz || sz > (16u << 20)) return false;
    std::vector<uint8_t> adx(sz);
    f.seekg(off);
    if (!f.read(reinterpret_cast<char*>(adx.data()), sz)) return false;
    Pcm pcm;
    if (!decode_adx(adx, pcm)) { std::fprintf(stderr, "[voice] line %d: not an ADX the decoder knows\n", id); return false; }
    Playing pl{voice_to_48k_stereo(pcm), 0};
    std::fprintf(stderr, "[voice] line %d: playing (%.2f s, %u Hz, %u ch)\n", id, double(pl.pcm.size() / 2) / kRate, pcm.rate, pcm.channels);
    std::lock_guard lk(g_vm);
    g_playing.push_back(std::move(pl));
    return true;
}

bool stop_voices() {
    std::lock_guard lk(g_vm);
    const bool any = !g_playing.empty();
    g_playing.clear();
    return any;
}

void mix_voices(float* buf, int frames, float gain) {
    std::lock_guard lk(g_vm);
    if (g_playing.empty()) return;
    for (Playing& pl : g_playing)
        for (int i = 0; i < frames && pl.at + 1 < pl.pcm.size(); ++i, pl.at += 2) {
            buf[2 * i] += pl.pcm[pl.at] / 32768.0f * gain;
            buf[2 * i + 1] += pl.pcm[pl.at + 1] / 32768.0f * gain;
        }
    std::erase_if(g_playing, [](const Playing& pl) { return pl.at + 1 >= pl.pcm.size(); });
}

fs::path patched_bgm(const fs::path& host) {
    std::string low = host.filename().string();
    for (char& ch : low) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    if (low == "bgm.afs" || low == "voice_us.afs" || low == "evtbl.bin") note_fs_dir(host.parent_path());
    if (low != "bgm.afs") return host;
    static std::mutex m;
    static std::map<std::string, fs::path> made;
    std::lock_guard lk(m);
    if (auto it = made.find(host.string()); it != made.end()) return it->second;
    std::vector<std::pair<int, std::string>> chosen;
    for (const Track& t : tracks()) {
        char env[32];
        std::snprintf(env, sizeof env, "HOTD3_MUSIC_%02d", t.index);
        const char* p = std::getenv(env);
        if (p && *p) chosen.push_back({t.index, p});
    }
    // (The Audio page's "Custom music" switch: off, the game's own archive, the chosen files kept.)
    if (const char* on = std::getenv("HOTD3_CUSTOM_MUSIC"); on && *on == '0') {
        if (!chosen.empty()) std::fprintf(stderr, "[music] custom music: switched off (%zu tracks chosen)\n", chosen.size());
        return made[host.string()] = host;
    }
    if (chosen.empty()) return made[host.string()] = host;
    const fs::path out = fs::path("work") / "patch" / "BGM-custom.AFS";
    const fs::path key = fs::path(out).concat(".key");
    const std::string sig = signature(chosen);
    std::string had;
    {
        std::ifstream f(key, std::ios::binary);
        had.assign(std::istreambuf_iterator<char>(f), {});
    }
    std::error_code ec;
    bool ok = had == sig && fs::exists(out, ec);
    if (!ok) {
        fs::remove(key, ec);
        ok = make_bgm(host, chosen, out);
        if (ok) std::ofstream(key, std::ios::binary) << sig;
    }
    std::fprintf(stderr, "[music] custom music: %s\n", ok ? "on" : "off (none of the files could be used)");
    if (ok) {  // (where each track is in it, for the log: the reads are logged by their place -- kernel/io.cpp)
        std::ifstream f(out, std::ios::binary);
        std::vector<uint8_t> h(8 + 8 * 22, 0);
        f.read(reinterpret_cast<char*>(h.data()), std::streamsize(h.size()));
        std::string line;
        for (int i = 0; i < 21; ++i) line += " " + std::to_string(i) + "@" + std::to_string(le32(h, 8 + 8 * size_t(i)));
        std::fprintf(stderr, "[music] archive tracks:%s\n", line.c_str());
    }
    return made[host.string()] = ok ? out : host;
}

bool track_pcm(const Track& t, const std::string& file, const fs::path& afs, Pcm& out, std::string& why) {
    if (!file.empty()) return decode_music_file(file, out, why);
    std::vector<uint8_t> a, e;
    if (!read_file(afs, a) || !afs_track(a, t.index, e)) { why = "the game's music can't be read"; return false; }
    if (!decode_adx(e, out)) { why = "the game's track can't be decoded"; return false; }
    return true;
}

}  // namespace hotd3::audio::custom_music
