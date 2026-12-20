// The AI partner's subtitles (see ai_subtitles.h).
// The game's subtitle lettering is a set of pictures, one per character, in SPR.AFS's "spr_au_font.zip"
// (au_fnt_<name>_000N.dds: "l" and a letter the capitals, "s" and a letter the small ones, the digits, and apos,
// comma, double, excla, hyphen, period, ques, ten (...)), each in 2 or 4 tiles stored upside down: one tile above
// the other, or two by two. The dark box behind a line is au_fnt_bg2 at its ends and au_fnt_bg1 stretched between.
// Laid out as the game does (Harry's F9 capture of "I just wanna get through here..."): each letter put after the
// last by its own drawn width, a space 10, the box 32 tall and 8 wider at each end, centred, its top at y 378.
// In the game's other languages, the line's translation (tools/i18n/ai_lines.txt) in that language's lettering:
// spr_ag/af/as/ai_font.zip, the same letters with z01-z36 for the accented ones; spr_aj_font.zip for Japanese, a
// 32x32 picture for each kana (aj_serifu_ the hiragana, aj_serifuk_ the katakana, in the order of the syllabary),
// kanji (aj_serifub_), digit (aj_serifus_) and sign (aj_serifuf_), each drawn in the middle of its square.
#include "gpu/ai_subtitles.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <thread>
#include <sstream>

#include "audio/custom_music.h"
#include "ui/game_art.h"

namespace hotd3::kernel { int game_language(); }

namespace hotd3::gpu::ai_subtitles {
namespace {
// The translations, by voice line ([1] German ... [5] Japanese: kernel::game_language()).
struct Translated { int id; const char* t[6]; };
const Translated kTranslated[] = {
#define AI_LINES_ROW(id, de, fr, es, it, ja) {id, {nullptr, de, fr, es, it, ja}},
#include "gpu/ai_lines_i18n.inc"
#undef AI_LINES_ROW
};
struct Kanji { const char* c; int pic; };
const Kanji kKanji[] = {
#define AI_LINES_KANJI(c, pic) {c, pic},
#include "gpu/ai_lines_i18n.inc"
#undef AI_LINES_KANJI
};
// Each language's lettering in SPR.AFS ([0] English ... [5] Japanese).
const char* const kFontZip[6] = {"_au_font.zip", "_ag_font.zip", "_af_font.zip", "_as_font.zip", "_ai_font.zip", "_aj_font.zip"};
int lang_now() { const int l = kernel::game_language(); return l >= 0 && l < 6 ? l : 0; }

using Clock = std::chrono::steady_clock;
using game_art::Rgba;
constexpr int kBoxH = 32, kCap = 8, kSpace = 10, kTop = 378, kMaxW = 640 - 2 * 62 + 2 * 8;
// (Two lines 26 apart, as the game's own two-line subtitles are -- Harry's screenshot of "I don't know... / My father
// always put work ahead of his family.": their boxes overlap, and there the darker one, not both.)
constexpr int kLineH = 26;
// (And the first line starts 62 from the picture's left, the last ends 62 from its right, any between centred --
// Harry: "its like the top subtitle is aligned from the left, whilst the one below is aligned from the right". One line
// stays centred.)
constexpr int kMargin = 62;

std::mutex g_m;
std::string g_text;
Clock::time_point g_until{};
uint64_t g_serial = 0;

struct Glyph { Rgba im; int adv = 0, off = 0; };
struct Font {
    std::map<std::string, Glyph> g;  // by its name in the zip (less "au_fnt_", "aj_", ...)
    Rgba bg1, bg2;
    bool ok = false, ja = false;
};

Font load_font(int lang) {
        Font f;
        f.ja = lang == 5;
        std::ifstream in("work/fs/FS/SPR.AFS", std::ios::binary);
        const std::vector<uint8_t> afs((std::istreambuf_iterator<char>(in)), {});
        std::vector<uint8_t> zip;
        if (!game_art::afs_entry(afs, kFontZip[lang], zip)) { std::fprintf(stderr, "[subtitles] the game's lettering (spr%s) isn't there\n", kFontZip[lang]); return f; }
        const auto pics = game_art::zip_pictures(zip);
        const std::string pre = std::string(kFontZip[lang] + 1, 2) + "_";  // ("au_", "aj_", ...)
        auto tile = [&](const std::string& name, int t, Rgba& out) {
            char nm[96];
            std::snprintf(nm, sizeof nm, "%s%s_%04d.dds", pre.c_str(), name.c_str(), t);
            const auto it = pics.find(nm);
            if (it == pics.end() || !it->second.w) return false;
            out = it->second;
            game_art::flip_v(out);
            return true;
        };
        std::map<std::string, std::vector<Rgba>> tiles;
        for (const auto& [n, im] : pics) {
            if (n.rfind(pre, 0) || n.size() < pre.size() + 10) continue;
            const std::string name = n.substr(pre.size(), n.size() - pre.size() - 9);  // (less "_000N.dds"; "fnt_sa", "serifu_001")
            if (tiles.count(name)) continue;
            std::vector<Rgba> v;
            for (int t = 0; t < 4; ++t) { Rgba r; if (!tile(name, t, r)) break; v.push_back(std::move(r)); }
            tiles[name] = std::move(v);
        }
        for (auto& [name, v] : tiles) {
            if (v.empty()) continue;
            if (name == "fnt_bg1") { f.bg1 = v[0]; continue; }
            if (name == "fnt_bg2") { f.bg2 = v[0]; continue; }
            Glyph g;
            Rgba& o = g.im;
            const int cols = v.size() == 4 ? 2 : 1;
            o.w = v[0].w + (cols == 2 ? v[1].w : 0);
            o.h = v[0].h + (v.size() >= 2 ? v[cols].h : 0);
            o.px.assign(size_t(o.w) * o.h * 4, 0);
            for (size_t t = 0; t < v.size(); ++t) {
                const int ox = cols == 2 && (t & 1) ? v[0].w : 0, oy = t >= size_t(cols) ? v[0].h : 0;
                for (int y = 0; y < v[t].h; ++y)
                    for (int x = 0; x < v[t].w; ++x)
                        if (ox + x < o.w && oy + y < o.h)
                            std::memcpy(&o.px[(size_t(oy + y) * o.w + ox + x) * 4], &v[t].px[(size_t(y) * v[t].w + x) * 4], 4);
            }
            // (Its width: to its last drawn column -- the gaps in the capture are just that.)
            for (int x = o.w - 1; x >= 0 && !g.adv; --x)
                for (int y = 0; y < o.h; ++y)
                    if (o.px[(size_t(y) * o.w + x) * 4 + 3] > 60) { g.adv = x + 1; break; }
            // (The Japanese squares: each character some 22 across in the middle of its 32, put 24 apart.)
            if (name.rfind("serifu", 0) == 0) g.adv = 24, g.off = -4;
            f.g[name] = std::move(g);
        }
        f.ok = f.bg1.w && f.bg2.w && f.g.count(f.ja ? "serifu_001" : "fnt_sa");
        std::fprintf(stderr, "[subtitles] the game's lettering (spr%s): %zu characters%s\n", kFontZip[lang], f.g.size(), f.ok ? "" : " (not usable)");
        return f;
}

const Font& font(int lang) {
    static std::once_flag once[6];
    static Font fonts[6];
    std::call_once(once[lang], [&] { fonts[lang] = load_font(lang); });
    return fonts[lang];
}

// The code point at s[i] (UTF-8), and its length.
char32_t code_at(const std::string& s, size_t i, size_t& used) {
    const unsigned char c = (unsigned char)s[i];
    int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if (i + size_t(n) > s.size()) n = 1;
    char32_t u = n == 1 ? c : n == 2 ? c & 0x1F : n == 3 ? c & 0x0F : c & 0x07;
    for (int k = 1; k < n; ++k) u = (u << 6) | ((unsigned char)s[i + size_t(k)] & 0x3F);
    used = size_t(n);
    return u;
}
// The European letterings' z01-z36, in order.
constexpr std::u32string_view kAccents = U"ÀÁÄÉÈÚÜÖÑÇßúüûùéêëèâäàáçïîìíôöòóñœ¿¡";
// The Japanese kana pictures, in order: aj_serifu_001-075 and aj_serifuk_001-082.
constexpr std::u32string_view kHira = U"あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんっゃゅょがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ";
constexpr std::u32string_view kKata = U"アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲンッャュョガギグゲゴザジズゼゾダヂヅデドバビブベボパピプペポヴァィゥェォー";
std::string numbered(const char* what, size_t n) {
    char b[32];
    std::snprintf(b, sizeof b, "%s_%03zu", what, n);
    return b;
}

// The picture's name for the character at s[i] (and how many bytes it takes); empty: none (a space, or unknown).
std::string glyph_name(const Font& f, const std::string& s, size_t i, size_t& used) {
    used = 1;
    const unsigned char c = (unsigned char)s[i];
    if (s.compare(i, 3, "...") == 0 || s.compare(i, 3, "\xE2\x80\xA6") == 0) return used = 3, f.ja ? "serifuf_003" : "fnt_ten";  // (…)
    if (s.compare(i, 3, "\xE2\x80\x99") == 0) return used = 3, "fnt_apos";  // (’)
    if (f.ja) {
        const char32_t u = code_at(s, i, used);
        if (const size_t k = kHira.find(u); k != kHira.npos) return numbered("serifu", k + 1);
        if (const size_t k = kKata.find(u); k != kKata.npos) return numbered("serifuk", k + 1);
        for (const Kanji& kj : kKanji)
            if (s.compare(i, used, kj.c) == 0) return numbered("serifub", size_t(kj.pic));
        if (u >= '0' && u <= '9') return numbered("serifus", size_t(u - '0'));
        switch (u) {
            case U'!': return "serifuf_001";
            case U'?': return "serifuf_002";
            case U'、': return "serifuf_004";
            case U'。': return "serifuf_005";
            case U'G': return "serifuf_013";
            case U'・': return "serifuf_014";
            default: return "";
        }
    }
    if (c >= 0x80) {
        const char32_t u = code_at(s, i, used);
        if (const size_t k = kAccents.find(u); k != kAccents.npos) {
            char b[16];
            std::snprintf(b, sizeof b, "fnt_z%02zu", k + 1);
            return b;
        }
        return "";  // (a no-break space, or unknown)
    }
    if (c >= 'A' && c <= 'Z') return std::string("fnt_l") + char(c - 'A' + 'a');
    if (c >= 'a' && c <= 'z') return std::string("fnt_s") + char(c);
    if (c >= '0' && c <= '9') return std::string("fnt_") + char(c);
    switch (c) {
        case '\'': return "fnt_apos";
        case ',': return "fnt_comma";
        case '"': return "fnt_double";
        case '!': return "fnt_excla";
        case '-': return "fnt_hyphen";
        case '.': return "fnt_period";
        case '?': return "fnt_ques";
        default: return "";
    }
}

int space_w(const Font& f) { return f.ja ? 12 : kSpace; }

int text_width(const Font& f, const std::string& s) {
    int w = 0;
    for (size_t i = 0; i < s.size();) {
        size_t used;
        const std::string n = glyph_name(f, s, i, used);
        const auto it = f.g.find(n);
        w += it != f.g.end() ? it->second.adv : space_w(f);
        i += used;
    }
    return w;
}

std::vector<std::string> lines_of(const Font& f, const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    std::string para;
    while (std::getline(in, para)) {
        if (!para.empty() && para.back() == '\r') para.pop_back();
        std::istringstream words(para);
        std::string w, line;
        bool fits = true;
        {
            std::istringstream all(para);
            std::string a, one;
            while (all >> a) one += (one.empty() ? "" : " ") + a;
            fits = text_width(f, one) + 2 * kCap <= kMaxW;
        }
        while (words >> w) {
            const std::string t = line.empty() ? w : line + " " + w;
            if (!line.empty() && text_width(f, t) + 2 * kCap > kMaxW) out.push_back(line), line = w;
            else line = t;
            // (Each new sentence on a new line -- Harry: "make it so it goes to a new line of each new sentence" --
            // but only for a line too long for one row: "G! Watch out!" split in two looked broken, Harry.)
            if (const char e = w.back(); !fits && (e == '.' || e == '!' || e == '?' || (f.ja && w.size() >= 3 && !w.compare(w.size() - 3, 3, "\xE3\x80\x82")))) out.push_back(line), line.clear();
        }
        if (!line.empty()) out.push_back(line);
    }
    if (out.size() > 3) out.resize(3);
    return out;
}

// `src` over `dst` at (x, y), straight alpha; `sw` columns of it (a stretched middle: its column `stretch_from`
// repeated), mirrored if `mirror`.
void put(Rgba& dst, const Rgba& src, int x, int y, int w = -1, bool mirror = false, bool darkest = false) {
    if (w < 0) w = src.w;
    for (int yy = 0; yy < src.h; ++yy)
        for (int xx = 0; xx < w; ++xx) {
            const int X = x + xx, Y = y + yy;
            if (X < 0 || Y < 0 || X >= dst.w || Y >= dst.h) continue;
            int sx = w == src.w ? xx : src.w / 2;  // (stretched: its middle column)
            if (mirror) sx = src.w - 1 - sx;
            const uint8_t* s = &src.px[(size_t(yy) * src.w + sx) * 4];
            uint8_t* d = &dst.px[(size_t(Y) * dst.w + X) * 4];
            if (darkest) {  // (the box: black, so the larger alpha)
                if (s[3] > d[3]) std::memcpy(d, s, 4);
                continue;
            }
            const float sa = s[3] / 255.0f, da = d[3] / 255.0f, oa = sa + da * (1 - sa);
            if (oa <= 0) continue;
            for (int c = 0; c < 3; ++c) d[c] = uint8_t(std::lround((s[c] * sa + d[c] * da * (1 - sa)) / oa));
            d[3] = uint8_t(std::lround(oa * 255));
        }
}

struct Pic { uint64_t serial = ~0ull; Rgba im; float x = 0, y = 0; uint64_t version = 0; };

void render(Pic& p, const std::string& text, int lang) {
    ++p.version;
    p.im = Rgba{};
    const Font& f = font(lang);
    if (!f.ok) return;
    const std::vector<std::string> lines = lines_of(f, text);
    if (lines.empty()) return;
    int widest = 0;
    for (const std::string& l : lines) widest = std::max(widest, text_width(f, l));
    const bool staggered = lines.size() > 1;
    p.im.w = staggered ? kMaxW : widest + 2 * kCap;
    p.im.h = kBoxH + kLineH * (int(lines.size()) - 1);
    p.im.px.assign(size_t(p.im.w) * p.im.h * 4, 0);
    for (size_t li = 0; li < lines.size(); ++li) {
        const int tw = text_width(f, lines[li]), y0 = kLineH * int(li);
        const int x0 = !staggered ? (widest - tw) / 2 : li == 0 ? 0 : li + 1 == lines.size() ? p.im.w - tw - 2 * kCap : (p.im.w - tw) / 2 - kCap;
        // (bg2 fades out sideways: the ends; bg1 only at its top and bottom: the middle. They were the other way
        // round, and the box's ends were cut square -- Harry's screenshots.)
        put(p.im, f.bg2, x0, y0, -1, false, true);
        put(p.im, f.bg1, x0 + kCap, y0, tw, false, true);
        put(p.im, f.bg2, x0 + kCap + tw, y0, -1, true, true);
    }
    for (size_t li = 0; li < lines.size(); ++li) {
        const int tw = text_width(f, lines[li]), y0 = kLineH * int(li);
        const int x0 = !staggered ? (widest - tw) / 2 : li == 0 ? 0 : li + 1 == lines.size() ? p.im.w - tw - 2 * kCap : (p.im.w - tw) / 2 - kCap;
        int x = x0 + kCap;
        for (size_t i = 0; i < lines[li].size();) {
            size_t used;
            const auto it = f.g.find(glyph_name(f, lines[li], i, used));
            if (it != f.g.end()) put(p.im, it->second.im, x + it->second.off, y0), x += it->second.adv;
            else x += space_w(f);
            i += used;
        }
    }
    // (Centred; the last line's box where the game's is.)
    p.x = staggered ? float(kMargin - kCap) : 320.0f - float(p.im.w) / 2.0f;
    p.y = float(kTop + kBoxH - p.im.h);
}

// "subtitle test.txt" in the game folder (for trying the look and the wording): each time it's saved, its text
// shows for 6 s (looked at once a second). A first line "voice N" plays VOICE_US.AFS line N with it (and isn't shown).
void poll_test_file() {
    static Clock::time_point next{};  // (once a second: a file stat on the GPU thread)
    if (Clock::now() < next) return;
    next = Clock::now() + std::chrono::seconds(1);
    static std::filesystem::file_time_type was{};
    std::error_code ec;
    const std::filesystem::path p = "subtitle test.txt";
    const auto t = std::filesystem::last_write_time(p, ec);
    if (ec || t == was) return;
    was = t;
    std::ifstream in(p, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    std::string s = ss.str();
    if (s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB && (unsigned char)s[2] == 0xBF) s.erase(0, 3);
    std::fprintf(stderr, "[subtitles] test file: \"%s\"\n", s.c_str());
    int id = -1;  // (and its translation, in another language)
    if (std::sscanf(s.c_str(), " voice %d", &id) == 1) {
        audio::custom_music::play_voice(id);
        const size_t nl = s.find('\n');
        s = nl == std::string::npos ? "" : s.substr(nl + 1);
    }
    show(s, 6.0, id);
}

int g_lang = 0;
}  // namespace

void show(const std::string& text, double seconds, int voice) {
    // (In the game's own language, where there's a translation -- Harry: "please translate the subtitles too".)
    const int lang = lang_now();
    std::string shown = text;
    if (lang && voice >= 0)
        for (const Translated& t : kTranslated)
            if (t.id == voice && t.t[lang]) { shown = t.t[lang]; break; }
    std::lock_guard lk(g_m);
    g_text = shown;
    g_lang = lang && shown != text ? lang : 0;
    g_until = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
    ++g_serial;
}

void preload() {
    static std::once_flag once;
    std::call_once(once, [] { std::thread([] { font(0); if (const int l = lang_now()) font(l); }).detach(); });
}

void cut() {
    const bool voice = audio::custom_music::stop_voices();
    std::lock_guard lk(g_m);
    if (voice || !g_text.empty()) std::fprintf(stderr, "[lines] a cutscene began: the AI partner's line stopped\n");
    g_text.clear();
    ++g_serial;
}

bool picture(const std::vector<uint8_t>*& rgba, int& w, int& h, float& x, float& y, uint64_t& version) {
    static const bool off = [] { const char* e = std::getenv("HOTD3_SUBTITLES"); return e && (!std::strcmp(e, "0") || !std::strcmp(e, "off")); }();
    poll_test_file();
    if (off) return false;
    std::string text;
    uint64_t serial;
    int lang;
    {
        std::lock_guard lk(g_m);
        if (g_text.empty() || Clock::now() >= g_until) return false;
        text = g_text;
        serial = g_serial;
        lang = g_lang;
    }
    static Pic pic;
    if (pic.serial != serial) pic.serial = serial, render(pic, text, lang);
    if (pic.im.px.empty()) return false;
    rgba = &pic.im.px;
    w = pic.im.w, h = pic.im.h, x = pic.x, y = pic.y, version = pic.version;
    return true;
}
}  // namespace hotd3::gpu::ai_subtitles
