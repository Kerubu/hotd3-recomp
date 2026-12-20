#include <algorithm>
#include "baseboard.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>
#include <SDL3/SDL_locale.h>

#include "io/jvs.h"
#include "io/outputs.h"
#include "log.h"
#include "settings.h"
#include "io/ohci.h"
#include "io/usb.h"

namespace hotd3::io::baseboard {

using u8 = uint8_t;

namespace {

bool trace() {
    static const bool on = std::getenv("HOTD3_TRACE_USB") != nullptr;
    return on;
}

// EEPROM contents as one region (layout of MAME's "others" region, word-swapped):
//   0x0000 ic10_g24lc64.bin (8 KiB: base board firmware data, serial, region at 0x1F10)
//   0x2000 ic11_24lc024.bin (128 B)
//   0x2080 pc20_g24lc64.bin (8 KiB, read by the AN2131SC)
//   0x4080 the upper half of the 24LC024 (256 bytes; the dumps have the first 128): the game keeps
//          its GAME ASSIGNMENTS there (difficulty, lives, blood colour, violence...)
constexpr size_t kIc11Hi = 0x4080;
std::vector<uint8_t> g_region(0x4100, 0xFF);
// Offset in g_region of byte `a` of the 24LC024.
size_t ic11_at(size_t a) { a &= 0xFF; return a < 0x80 ? 0x2000 + a : kIc11Hi + (a - 0x80); }

void apply_region();
void apply_default_gun_adjustment();
void apply_coin();
void apply_game_assignments();
void apply_region_mark();
void apply_language();
void apply_pad_gun_adjustment();

void load_eeproms() {
    const char* dir = std::getenv("HOTD3_BIOS_DIR");
    const std::string base = dir ? dir : "work/bios";
    struct { const char* file; size_t off, size; } files[] = {
        {"ic10_g24lc64.bin", 0x0000, 0x2000}, {"ic11_24lc024.bin", 0x2000, 0x80}, {"pc20_g24lc64.bin", 0x2080, 0x2000}};
    for (const auto& f : files) {
        const std::string path = base + "/" + f.file;
        std::FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) { std::fprintf(stderr, "[baseboard] missing %s (base board EEPROM)\n", path.c_str()); continue; }
        const size_t n = std::fread(&g_region[f.off], 1, f.size, fp);
        std::fclose(fp);
        for (size_t i = 0; i + 1 < n; i += 2) std::swap(g_region[f.off + i], g_region[f.off + i + 1]);  // ROM_LOAD16_WORD_SWAP
    }
    apply_default_gun_adjustment();
    apply_region();
    apply_region_mark();
    apply_coin();
    apply_game_assignments();
    apply_language();
}

// ---- Battery-backed storage the game writes: the AN2131QC's external memory (a 128 KiB SRAM on the
// base board; the game keeps its test-menu settings and bookkeeping there -- 0x2DC bytes at 0x8400) and
// the EEPROMs. Without these the cabinet "forgets" every test-menu change at the next start. Kept in the
// data folder (work/hdd, next to the hard-disk images), opened on the game's first request: the
// launcher can still switch folders after init().
constexpr size_t kSramSize = 0x20000;
std::vector<uint8_t> g_sram(kSramSize, 0);
bool g_backup_ready = false;
// The save folder: work/hdd, or HOTD3_HDD_DIR (a netplay session plays on its own fresh copy).
std::string hdd_file(const char* name) {
    const char* d = std::getenv("HOTD3_HDD_DIR");
    return std::string(d && *d ? d : "work/hdd") + "/" + name;
}
// (read when used: netplay sets HOTD3_HDD_DIR after start-up)
#define kSramFile hdd_file("baseboard_sram.bin")
#define kEepromFile hdd_file("baseboard_eeprom.bin")  // g_region as the game last wrote it

// HOTD3_REGION (launcher: Region): the game reads the region from the first byte of a 32-byte block
// at 0x1F00 of the base board EEPROM (1 Japan, 2 USA, 3 Export); the Chihiro's system menu sets it.
// "system": from the system's region (its first preferred locale): the USA and Canada play the USA
// version, Japan the Japanese one, anywhere else (or no locale found) Export.
const char* region_from_system() {
    int n = 0;
    const char* out = "export";
    if (SDL_Locale** l = SDL_GetPreferredLocales(&n)) {
        for (int i = 0; i < n && l[i]; ++i) {
            const char* c = l[i]->country;
            const char* lang = l[i]->language;
            if (c && *c) {
                out = !SDL_strcasecmp(c, "US") || !SDL_strcasecmp(c, "CA") ? "usa" : !SDL_strcasecmp(c, "JP") ? "japan" : "export";
                break;
            }
            if (lang && !SDL_strcasecmp(lang, "ja")) { out = "japan"; break; }  // (a language without a country)
        }
        SDL_free(l);
    }
    return out;
}

// "system" for the game's language (and the launcher's): the first preferred locale's language, when it is one
// the game has (German, French, Spanish, Italian); English otherwise.
const char* language_from_system() {
    int n = 0;
    const char* out = "english";
    if (SDL_Locale** l = SDL_GetPreferredLocales(&n)) {
        if (n > 0 && l[0] && l[0]->language) {
            const char* g = l[0]->language;
            out = !SDL_strcasecmp(g, "de") ? "german" : !SDL_strcasecmp(g, "fr") ? "french" : !SDL_strcasecmp(g, "es") ? "spanish"
                : !SDL_strcasecmp(g, "it") ? "italian" : "english";
        }
        SDL_free(l);
    }
    return out;
}

// First start (the 24LC024's upper half is blank: the board dumps don't have it): the game's settings
// block there, "HOD4EEP0" (u16 size in dwords, 16; u16 byte sum of the 64 data bytes; then the data), is
// written with a gun adjustment that suits a mouse in a window better than the factory one -- the same
// for both guns -- and the factory game assignments. Two copies, at 0x80 and 0xD0 of the chip.
const uint8_t kGun[6] = {0x19, 0x7C, 0xCD, 0x19, 0x78, 0xD7};  // x min / centre / max, y min / centre / max
void apply_default_gun_adjustment() {
    if (!std::memcmp(&g_region[kIc11Hi], "HOD4EEP0", 8) || !std::memcmp(&g_region[kIc11Hi + 0x50], "HOD4EEP0", 8)) return;
    uint8_t data[64] = {0x04, 0x01, 0x01, 0x00};
    for (int g = 0; g < 2; ++g)
        for (int i = 0; i < 6; ++i) data[4 + g * 24 + i * 4] = kGun[i];
    static const uint8_t kAssign[10] = {0x02, 0x02, 0x04, 0x00, 0x00, 0x00, 0x02, 0x80, 0x02, 0x80};
    std::memcpy(data + 52, kAssign, sizeof kAssign);
    unsigned sum = 0;
    for (uint8_t b : data) sum += b;
    // (The second copy, 76 bytes from 0xD0, doesn't fit before the chip's end: only what fits is written -- written
    // straight on, it ran 28 bytes past the end of the EEPROM image. The game's own saves leave it the same way,
    // with a checksum that doesn't match, and go by the first copy.)
    uint8_t block[76];
    std::memcpy(block, "HOD4EEP0", 8);
    block[8] = 0x10; block[9] = 0x00;
    block[10] = uint8_t(sum); block[11] = uint8_t(sum >> 8);
    std::memcpy(block + 12, data, sizeof data);
    for (size_t base : {size_t(0x80), size_t(0xD0)})
        for (size_t i = 0; i < sizeof block && base + i < 0x100; ++i) g_region[ic11_at(base + i)] = block[i];
    std::fprintf(stderr, "[baseboard] no settings block in the EEPROM dump: default gun adjustment and game assignments (the game's own saved copy, if any, is loaded over them)\n");
}

void apply_region() {
    const char* r = std::getenv("HOTD3_REGION");
    if (!r || !*r || !std::strcmp(r, "auto")) return;
    if (!std::strcmp(r, "system")) {
        static const char* sys = region_from_system();
        r = sys;
    }
    const uint8_t v = !std::strcmp(r, "japan") ? 1 : !std::strcmp(r, "usa") ? 2 : !std::strcmp(r, "export") ? 3 : 0;
    if (!v) return;
    static bool said = false;
    g_region[0x1F00] = v;
    if (!said) std::fprintf(stderr, "[baseboard] region: %s\n", r);
    said = true;
}

// HOTD3_FREE_PLAY / HOTD3_COIN_CHUTE (launcher: Coin settings): the coin assignments live in the
// 24LC024 (ic11) as two copies of a 64-byte block: "ACBU0001", u16 size in dwords (13), u16 byte
// sum of the 52 data bytes, then the data. The coin part starts at data+0x10: [3] chute type
// (0 common, 1 individual), [4] service type, [6] coin/credit setting (1-9, 10 = free play),
// [7] free play, [8..B] that setting's coins/credits (checked against the game's table).
// "auto" leaves what the dump or the game last saved.
// HOTD3_SET_CREDITS (launcher: Set credits, Harry's): the game starts with 1-9 credits every time, free play off
// and 1 coin to 1 credit, the coin buttons do nothing (poll_coins), and the save keeps the credits it had before
// (ensure_backup, save_sram). 0: off. (Off in netplay and the Debug runs: main.cpp, netplay.cpp.)
int set_credits() {
    const char* e = std::getenv("HOTD3_SET_CREDITS");
    const int n = e && *e ? std::atoi(e) : 0;
    return n >= 1 && n <= 9 ? n : 0;
}

void apply_coin() {
    const char* fp = std::getenv("HOTD3_FREE_PLAY");
    const char* ch = std::getenv("HOTD3_COIN_CHUTE");
    const int set = set_credits();
    const int free_play = set ? 0 : !fp || !*fp || !std::strcmp(fp, "auto") ? -1 : !std::strcmp(fp, "on") || !std::strcmp(fp, "1");
    const int chute = !ch || !*ch || !std::strcmp(ch, "auto") ? -1 : !std::strcmp(ch, "individual");
    if (free_play < 0 && chute < 0) return;
    static const uint8_t kDefault[0x34] = {  // as the game writes it when the block is blank
        1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x63, 9, 4, 0, 1, 1, 1, 0, 1, 1, 0, 1,
        1, 1, 1, 1, 1, 1, 1, 1};
    for (size_t blk = 0x2000; blk < 0x2080; blk += 0x40) {
        uint8_t* b = &g_region[blk];
        if (std::memcmp(b, "ACBU0001", 8) || b[8] != 0x0D || b[9] != 0) {
            std::memcpy(b, "ACBU0001", 8);
            b[8] = 0x0D; b[9] = 0;
            std::memcpy(b + 12, kDefault, sizeof kDefault);
        }
        uint8_t* coin = b + 12 + 0x10;
        if (chute >= 0) coin[3] = uint8_t(chute);
        // Free play off: the launcher's Coin to credit rate (HOTD3_COIN_RATE, the game's settings 1-9; its table
        // at 0x1C50E8, 4 values each: 2-5 are 2-5 coins for 1 credit, 6-9 1 coin for 2-5 credits -- tried in the game).
        int rate = 1;
        if (const char* r = std::getenv("HOTD3_COIN_RATE"); !set && r && std::atoi(r) >= 1 && std::atoi(r) <= 9) rate = std::atoi(r);
        if (free_play == 1) { coin[6] = 10; coin[7] = 1; }
        else if (free_play == 0) { coin[6] = uint8_t(rate); coin[7] = 0; }
        if (free_play == 1) { coin[8] = 1; coin[9] = 1; coin[10] = 0; coin[11] = 1; }  // setting 10: as setting 1
        else if (free_play == 0) {
            coin[8] = uint8_t(rate >= 6 ? rate - 4 : 1);  // (as the game's table: credits)
            coin[9] = 1; coin[10] = 0;
            coin[11] = uint8_t(rate >= 2 && rate <= 5 ? rate : 1);  // (coins)
        }
        unsigned sum = 0;
        for (int i = 0; i < 0x34; ++i) sum += b[12 + i];
        b[10] = uint8_t(sum); b[11] = uint8_t(sum >> 8);
    }
    static bool said = false;
    if (!said) std::fprintf(stderr, "[baseboard] coin: free play %s, chute %s\n", set ? "off (set credits)" : fp ? fp : "auto", ch ? ch : "auto");
    said = true;
}

// The "HOD4EEP0" block (gun adjustment, game assignments, language) is for one region (data[0]: 1 USA, 2 Japan,
// 4 Export): the game ignores a block for another region and starts from its defaults -- the gun adjustment
// too, so each Region setting had its own calibration (Harry). The block is given the board's region, so one
// calibration and one set of game assignments go with every region.
void apply_region_mark() {
    const uint8_t board = g_region[0x1F00];
    if (board < 1 || board > 3) return;
    const uint8_t mark = board == 1 ? 2 : board == 2 ? 1 : 4;
    const size_t base = 0x80;
    auto at = [&](size_t i) -> uint8_t& { return g_region[ic11_at(base + i)]; };
    if (std::memcmp(&g_region[ic11_at(base)], "HOD4EEP0", 8) || at(8) != 0x10 || at(9) != 0) return;
    const uint8_t was = at(12);
    if (was == mark || (was != 1 && was != 2 && was != 4)) return;
    at(12) = mark;
    unsigned sum = 0;
    for (size_t i = 0; i < 64; ++i) sum += at(12 + i);
    at(10) = uint8_t(sum);
    at(11) = uint8_t(sum >> 8);
    std::fprintf(stderr, "[baseboard] settings block (gun adjustment, game assignments) moved from region mark %u to %u\n", unsigned(was), unsigned(mark));
}

// The launcher's Game page (single player): HOTD3_GA_DIFFICULTY 0-4, HOTD3_GA_INITIAL_LIFE and HOTD3_GA_MAX_LIFE
// 1-9, HOTD3_GA_VIOLENCE 0-2, HOTD3_GA_BLOOD 0-1, HOTD3_GA_ADVERTISE 0-1; "auto" or unset leaves that one as the
// game last saved it (the test menu's choice). Only the ones set are written, each start.
static void apply_own_game_assignments() {
    static const char* const kEnv[6] = {"HOTD3_GA_DIFFICULTY", "HOTD3_GA_INITIAL_LIFE", "HOTD3_GA_MAX_LIFE",
                                        "HOTD3_GA_VIOLENCE", "HOTD3_GA_BLOOD", "HOTD3_GA_ADVERTISE"};
    int v[6];
    bool any = false;
    for (int i = 0; i < 6; ++i) {
        const char* e = std::getenv(kEnv[i]);
        v[i] = -1;
        if (!e || !*e || !std::strcmp(e, "auto")) continue;
        char* end = nullptr;
        const long x = std::strtol(e, &end, 10);
        if (end == e) continue;
        v[i] = int(x);
        any = true;
    }
    if (!any) return;
    static const uint8_t kGameDefault[64] = {1, 1, 1, 0, 2, 0, 0, 0, 118, 0, 0, 0, 220, 0, 0, 0, 27, 0, 0, 0, 136, 0, 0, 0,
                                             227, 0, 0, 0, 18, 0, 0, 0, 136, 0, 0, 0, 243, 0, 0, 0, 18, 0, 0, 0, 128, 0, 0, 0,
                                             229, 0, 0, 0, 2, 2, 4, 1, 1, 0, 2, 128, 2, 128, 0, 0};
    const size_t base = 0x80;  // (the first copy: the game goes by it)
    auto at = [&](size_t i) -> uint8_t& { return g_region[ic11_at(base + i)]; };
    bool ok = at(8) == 0x10 && at(9) == 0;
    for (size_t i = 0; i < 8; ++i) ok = ok && at(i) == uint8_t("HOD4EEP0"[i]);
    if (!ok) {
        for (size_t i = 0; i < 8; ++i) at(i) = uint8_t("HOD4EEP0"[i]);
        at(8) = 0x10; at(9) = 0;
        for (size_t i = 0; i < 64; ++i) at(12 + i) = kGameDefault[i];
    }
    const uint8_t board = g_region[0x1F00];
    if (board >= 1 && board <= 3) at(12) = board == 1 ? 2 : board == 2 ? 1 : 4;
    if (v[0] >= 0) at(12 + 52) = uint8_t(std::clamp(v[0], 0, 4));
    // (lives are stored minus one; max life is never below the initial life)
    int life = std::clamp(int(at(12 + 53)) + 1, 1, 9), max_life = std::clamp(int(at(12 + 54)) + 1, 1, 9);
    if (v[1] >= 0) life = std::clamp(v[1], 1, 9);
    if (v[2] >= 0) max_life = std::clamp(v[2], 1, 9);
    if (max_life < life) {
        if (v[2] >= 0 && v[1] < 0) life = max_life;
        else max_life = life;
    }
    at(12 + 53) = uint8_t(life - 1);
    at(12 + 54) = uint8_t(max_life - 1);
    if (v[3] >= 0) at(12 + 55) = uint8_t(std::clamp(v[3], 0, 2));
    // (The Japan region only has green blood -- Harry: "it can only be set to green when set to Japan due to
    // censorship"; the launcher hides the setting there.)
    if (board == 1 && v[4] >= 0) v[4] = 1;
    if (v[4] >= 0) at(12 + 56) = uint8_t(std::clamp(v[4], 0, 1));
    if (v[5] >= 0) at(12 + 1) = uint8_t(std::clamp(v[5], 0, 1));
    unsigned sum = 0;
    for (size_t i = 0; i < 64; ++i) sum += at(12 + i);
    at(10) = uint8_t(sum);
    at(11) = uint8_t(sum >> 8);
    static bool said = false;
    if (!said)
        std::fprintf(stderr, "[baseboard] game assignments from the launcher: difficulty %d, life %d of %d, violence %d, blood %d, advertise sound %d (-1: as saved)\n",
                     v[0], life, max_life, v[3], v[4], v[5]);
    said = true;
}

// HOTD3_GAME_ASSIGN (netplay: the host's game assignments, the same on both PCs) = "difficulty,initial life,
// max life,violence,blood colour,advertise sound": the test menu's GAME ASSIGNMENTS. They live in the "HOD4EEP0"
// block (see apply_default_gun_adjustment): data+52 difficulty 0-4 (VERY EASY .. VERY HARD), initial and max life
// minus one, violence 0-2 (GRATUITOUS, MEDIUM, MILD), blood colour 0-7 (RED, GREEN, BLUE, DARK, LIGHT, ORANGE,
// PURPLE, YELLOW); data+1 advertise sound (0 OFF, 1 ON) -- found by setting each and reading the test menu.
// data[0] is the region the block is for (1 USA, 2 Japan, 4 Export): the game ignores a block for another region
// and uses its own defaults. So the block gets this board's region (a missing block: the game's own defaults
// first, from a block the game wrote; the gun adjustment in it is kept otherwise). data+2 is the LANGUAGE (apply_language).
void apply_game_assignments() {
    const char* e = std::getenv("HOTD3_GAME_ASSIGN");
    if (!e || !*e) { apply_own_game_assignments(); return; }
    int v[6] = {2, 3, 5, 1, 1, 1};  // the game's defaults: NORMAL, 3, 5, MEDIUM, GREEN, ON
    {
        int n = 0;
        for (const char* q = e; *q && n < 6;) {
            char* end = nullptr;
            const long x = std::strtol(q, &end, 10);
            if (end == q) break;
            v[n++] = int(x);
            q = *end == ',' ? end + 1 : end;
        }
    }
    v[0] = std::clamp(v[0], 0, 4);
    v[1] = std::clamp(v[1], 1, 9) - 1;
    v[2] = std::clamp(v[2], v[1] + 1, 9) - 1;
    v[3] = std::clamp(v[3], 0, 2);
    v[4] = std::clamp(v[4], 0, 7);
    v[5] = std::clamp(v[5], 0, 1);
    static const uint8_t kGameDefault[64] = {1, 1, 1, 0, 2, 0, 0, 0, 118, 0, 0, 0, 220, 0, 0, 0, 27, 0, 0, 0, 136, 0, 0, 0,
                                             227, 0, 0, 0, 18, 0, 0, 0, 136, 0, 0, 0, 243, 0, 0, 0, 18, 0, 0, 0, 128, 0, 0, 0,
                                             229, 0, 0, 0, 2, 2, 4, 1, 1, 0, 2, 128, 2, 128, 0, 0};
    const size_t base = 0x80;  // (the first copy: the game goes by it)
    auto at = [&](size_t i) -> uint8_t& { return g_region[ic11_at(base + i)]; };
    bool ok = at(8) == 0x10 && at(9) == 0;
    for (size_t i = 0; i < 8; ++i) ok = ok && at(i) == uint8_t("HOD4EEP0"[i]);
    if (!ok) {
        for (size_t i = 0; i < 8; ++i) at(i) = uint8_t("HOD4EEP0"[i]);
        at(8) = 0x10; at(9) = 0;
        for (size_t i = 0; i < 64; ++i) at(12 + i) = kGameDefault[i];
    }
    // The board's region (apply_region has set it: 1 Japan, 2 USA, 3 Export) as the block's mark.
    const uint8_t board = g_region[0x1F00];
    if (board >= 1 && board <= 3) at(12) = board == 1 ? 2 : board == 2 ? 1 : 4;
    at(12 + 1) = uint8_t(v[5]);
    for (int i = 0; i < 5; ++i) at(12 + 52 + size_t(i)) = uint8_t(v[i]);
    unsigned sum = 0;
    for (size_t i = 0; i < 64; ++i) sum += at(12 + i);
    at(10) = uint8_t(sum);
    at(11) = uint8_t(sum >> 8);
    static bool said = false;
    if (!said) std::fprintf(stderr, "[baseboard] game assignments: %s (block for region %u)\n", e, unsigned(at(12)));
    said = true;
}

// HOTD3_LANGUAGE (launcher: Game language): the test menu's GAME ASSIGNMENTS > LANGUAGE, data+2 of the "HOD4EEP0"
// block: the index into the game's name table at 0x1A8880 (8 bytes each: 1 ENGLISH, 3 GERMAN, 4 FRENCH, 5 SPANISH,
// 6 ITALIAN; the code at 0xAC464 reads it). Export only: Japan always plays in Japanese, the USA in English.
// "auto" leaves what the game last saved (the test menu's choice); "system" goes by the system's language.
void apply_language() {
    const char* e = std::getenv("HOTD3_LANGUAGE");
    if (!e || !*e || !std::strcmp(e, "auto")) return;
    if (!std::strcmp(e, "system")) e = language_from_system();
    const int v = !std::strcmp(e, "english") ? 1 : !std::strcmp(e, "german") ? 3 : !std::strcmp(e, "french") ? 4
                : !std::strcmp(e, "spanish") ? 5 : !std::strcmp(e, "italian") ? 6 : 0;
    if (!v) return;
    const size_t base = 0x80;
    auto at = [&](size_t i) -> uint8_t& { return g_region[ic11_at(base + i)]; };
    bool ok = at(8) == 0x10 && at(9) == 0;
    for (size_t i = 0; i < 8; ++i) ok = ok && at(i) == uint8_t("HOD4EEP0"[i]);
    if (!ok) {
        // No block yet: the game's defaults (as apply_game_assignments writes them) with this language.
        static const uint8_t kGameDefault[64] = {1, 1, 1, 0, 2, 0, 0, 0, 118, 0, 0, 0, 220, 0, 0, 0, 27, 0, 0, 0, 136, 0, 0, 0,
                                                 227, 0, 0, 0, 18, 0, 0, 0, 136, 0, 0, 0, 243, 0, 0, 0, 18, 0, 0, 0, 128, 0, 0, 0,
                                                 229, 0, 0, 0, 2, 2, 4, 1, 1, 0, 2, 128, 2, 128, 0, 0};
        for (size_t i = 0; i < 8; ++i) at(i) = uint8_t("HOD4EEP0"[i]);
        at(8) = 0x10; at(9) = 0;
        for (size_t i = 0; i < 64; ++i) at(12 + i) = kGameDefault[i];
        const uint8_t board = g_region[0x1F00];
        if (board >= 1 && board <= 3) at(12) = board == 1 ? 2 : board == 2 ? 1 : 4;
    }
    at(12 + 2) = uint8_t(v);
    unsigned sum = 0;
    for (size_t i = 0; i < 64; ++i) sum += at(12 + i);
    at(10) = uint8_t(sum);
    at(11) = uint8_t(sum >> 8);
    static bool said = false;
    if (!said) std::fprintf(stderr, "[baseboard] language: %s\n", e);
    said = true;
}

// ---- Time Attack's own rankings (the Game mode setting; hooks.cpp). The arcade game has one rankings table, and
// Time Attack's scores -- the time left is added at a thousand points a second -- are several times an Arcade
// game's (Harry cleared it: 1,086,236 at the top of a table whose best was 209,280. "we need a seperate save file
// for the timed scores"). The game keeps its backup at 0x8400 of the SRAM: "HOD3BKUP", then two copies each of
// the bookkeeping, the settings and the rankings, every copy ending in its own 16-bit check (fn 0x48510). The
// rankings: 0xFE bytes at 0x84CC and again at 0x85CC -- ten entries of 24 bytes (three letters, A = 0; the rank,
// 0 SS .. 6 E; the score; the clear time as text "MM", "SS", "CC").
// A run in Time Attack: the game is shown Time Attack's table in their place; the Arcade table is held aside and
// written back unchanged at every save. Time Attack's table is kept in the same file ("you saying we dont need
// another save file? that would be awesome"), in the SRAM's unused end: "HOD3TIME" at 0x1F000, then the two copies
// as the game writes them. The game never reads there, and a build from before this keeps it as it found it. All
// the rest of the backup (settings, bookkeeping) stays one.
// Runs with cheats on (infinite ammo or lives, off-screen reload, turbo, Stage Selection) have tables of their own
// too, one for each mode, so a cheated score never goes into the real rankings (issue #22 asked to edit scores;
// Harry: "my primary concern is people cheating their scores"). Fast-forward isn't a cheat here: the whole game,
// its clock too, runs faster, so it gains nothing. The same way, further along: "HOD3CHAR" (Arcade with cheats) at
// 0x1F400 and "HOD3CHTA" (Time Attack with cheats) at 0x1F800.
constexpr size_t kRankAt = 0x84CC, kRankCopy = 0x100;
struct Slot { size_t at; const char* tag; const char* name; };
// Table 0: the game's own (Arcade); 1 Time Attack; 2 Arcade with cheats; 3 Time Attack with cheats.
constexpr Slot kSlots[4] = {{0, nullptr, "Arcade"}, {0x1F000, "HOD3TIME", "Time Attack"},
                            {0x1F400, "HOD3CHAR", "Arcade with cheats"}, {0x1F800, "HOD3CHTA", "Time Attack with cheats"}};
int g_table = 0;                         // this run's table (0: the game's own place, nothing swapped)
std::vector<uint8_t> g_arcade_rankings;  // the Arcade table as its file has it (both copies)
uint16_t backup_check(const uint8_t* p, size_t n) {
    uint32_t v = 0xDEBDEB00u;
    auto turn = [&v] {
        for (int i = 0; i < 8; ++i) {
            if (v & 0x80000000u) v ^= 0x08108000u;
            v <<= 1;
        }
    };
    for (size_t i = 0; i < n; ++i) { v |= p[i]; turn(); }
    turn();
    return uint16_t(v >> 16);
}
bool rankings_valid(const uint8_t* copy) {
    const uint16_t c = backup_check(copy, kRankCopy - 2);
    return copy[kRankCopy - 2] == uint8_t(c) && copy[kRankCopy - 1] == uint8_t(c >> 8);
}
// The game's own first table (as it writes it to a blank SRAM), both copies.
std::vector<uint8_t> default_rankings() {
    struct Row { const char* name; uint8_t rank; uint32_t score; const char* minutes; };
    static const Row kRows[10] = {{"TFF", 1, 80000, "25"}, {"JIN", 2, 75000, "26"}, {"SNB", 2, 70000, "27"}, {"HOR", 3, 65000, "28"},
                                  {"OMO", 3, 60000, "29"}, {"KZW", 4, 55000, "30"}, {"TUJ", 4, 50000, "31"}, {"IJC", 5, 45000, "32"},
                                  {"IWA", 5, 40000, "33"}, {"FUJ", 6, 35000, "34"}};
    std::vector<uint8_t> v(2 * kRankCopy, 0);
    for (int i = 0; i < 10; ++i) {
        uint8_t* e = v.data() + i * 24;
        for (int k = 0; k < 3; ++k) e[k] = uint8_t(kRows[i].name[k] - 'A');
        e[4] = kRows[i].rank;
        for (int k = 0; k < 4; ++k) e[8 + k] = uint8_t(kRows[i].score >> (8 * k));
        std::memcpy(e + 12, kRows[i].minutes, 2);
        std::memcpy(e + 15, "00", 2);
        std::memcpy(e + 18, "00", 2);
    }
    const uint16_t c = backup_check(v.data(), kRankCopy - 2);
    v[kRankCopy - 2] = uint8_t(c); v[kRankCopy - 1] = uint8_t(c >> 8);
    std::copy(v.begin(), v.begin() + kRankCopy, v.begin() + kRankCopy);
    return v;
}
void save_file(const std::string& path, const std::vector<uint8_t>& data);
// Set credits: the credit library's backup in the SRAM as the file had it before this run (put back at every save).
// The library keeps it at 0x8000 and again at 0x8200: "ACBU0001", its size in dwords (0x7D), a 16-bit sum of its
// bytes, then the 500 bytes of 0x4CBE18 in RAM -- a version byte, 8 on, each chute's 16 bytes (credits, the coins
// towards the next credit, the coins per credit, two counts), and from 0x48 on the coin counts (bookkeeping).
constexpr size_t kCreditAt = 0x8000, kCreditCopy = 0x200;
std::vector<uint8_t> g_credits_before;  // (empty: Set credits off)
void put_credits_back(std::vector<uint8_t>& file) {
    if (!g_credits_before.empty()) std::copy(g_credits_before.begin(), g_credits_before.end(), file.begin() + kCreditAt);
}
// The block with n credits on chute 0 (and chute 1 with individual chutes), 1 coin each.
void write_credits(int n, bool individual) {
    // Individual chutes: the credits are split between the players (Credit sharing, HOTD3_CREDIT_SHARING: on, the
    // default, or off: the full amount each), odd ones rounded down, at least 1 each.
    const char* sh = std::getenv("HOTD3_CREDIT_SHARING");
    if (individual && !(sh && !std::strcmp(sh, "off"))) n = std::max(1, n / 2);
    for (size_t at = kCreditAt; at < kCreditAt + 2 * kCreditCopy; at += kCreditCopy) {
        uint8_t* b = &g_sram[at];
        if (std::memcmp(b, "ACBU0001", 8) || b[8] != 0x7D || b[9] != 0) {  // (none yet: a new one, as the game makes it)
            std::memset(b, 0, 12 + 500);
            std::memcpy(b, "ACBU0001", 8);
            b[8] = 0x7D;
        }
        uint8_t* d = b + 12;
        if (d[0] < 1) d[0] = 1;
        for (int c = 0; c < 4; ++c) {
            uint8_t* e = d + 8 + 16 * c;
            std::memset(e, 0, 16);
            e[0] = uint8_t(c == 0 || (c == 1 && individual) ? n : 0);
            e[8] = 1;  // (coins per credit: the library throws the credits away unless it matches the setting)
        }
        unsigned sum = 0;
        for (int i = 0; i < 500; ++i) sum += d[i];
        b[10] = uint8_t(sum); b[11] = uint8_t(sum >> 8);
    }
}

void save_sram() {
    if (!g_table) {
        if (g_credits_before.empty()) { save_file(kSramFile, g_sram); return; }
        std::vector<uint8_t> file = g_sram;
        put_credits_back(file);
        save_file(kSramFile, file);
        return;
    }
    const size_t kTimeAt = kSlots[g_table].at;
    const char* const kTimeTag = kSlots[g_table].tag;
    // (g_sram keeps the file's Time Attack block in step too, for whatever reads it next.)
    const uint8_t* t = g_sram.data() + kRankAt;
    if (rankings_valid(t) || rankings_valid(t + kRankCopy)) {
        std::memcpy(g_sram.data() + kTimeAt, kTimeTag, 8);
        std::memcpy(g_sram.data() + kTimeAt + 8, t, 2 * kRankCopy);
    }
    std::vector<uint8_t> file = g_sram;
    std::copy(g_arcade_rankings.begin(), g_arcade_rankings.end(), file.begin() + kRankAt);
    put_credits_back(file);
    save_file(kSramFile, file);
}

void ensure_backup() {
    if (g_backup_ready) return;
    g_backup_ready = true;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(kSramFile).parent_path(), ec);
    if (std::FILE* f = std::fopen(kSramFile.c_str(), "rb")) {
        if (std::fread(g_sram.data(), 1, g_sram.size(), f)) {}
        std::fclose(f);
    }
    {
        const char* gm = std::getenv("HOTD3_GAME_MODE");
        const bool ta = gm && !std::strcmp(gm, "time_attack");
        auto on = [](const char* k) { const char* e = std::getenv(k); return e && *e && std::strcmp(e, "0") != 0; };
        const bool cheats = on("HOTD3_CHEAT_AMMO") || on("HOTD3_CHEAT_LIVES") ||  // (the Heavy Cheats; Off Screen Reload is a light one -- Harry)
                            on("HOTD3_CHEAT_TURBO") || on("HOTD3_CHEAT_INSTANT_RELOAD") || (std::getenv("HOTD3_DEBUG_STAGE") && *std::getenv("HOTD3_DEBUG_STAGE")) ||
                            (gm && !std::strcmp(gm, "hotd2_elevator"));  // (the HOTD2 Elevator: never the arcade rankings)
        g_table = (ta ? 1 : 0) + (cheats ? 2 : 0);
    }
    if (g_table) {
        const size_t kTimeAt = kSlots[g_table].at;
        const char* const kTimeTag = kSlots[g_table].tag;
        // (A blank or damaged Arcade table: the game's first one, as it would write it itself.)
        const bool blank = std::memcmp(g_sram.data() + 0x8400, "HOD3BKUP", 8) != 0;
        g_arcade_rankings.assign(g_sram.begin() + kRankAt, g_sram.begin() + kRankAt + 2 * kRankCopy);
        if (!rankings_valid(g_arcade_rankings.data()) && !rankings_valid(g_arcade_rankings.data() + kRankCopy))
            g_arcade_rankings = default_rankings();
        std::vector<uint8_t> t(g_sram.begin() + kTimeAt + 8, g_sram.begin() + kTimeAt + 8 + 2 * kRankCopy);
        const bool have = !std::memcmp(g_sram.data() + kTimeAt, kTimeTag, 8) && (rankings_valid(t.data()) || rankings_valid(t.data() + kRankCopy));
        if (!have) t = default_rankings();
        // (A blank SRAM stays blank: the game sets its whole backup up itself, the rankings with it.)
        if (!blank) std::copy(t.begin(), t.end(), g_sram.begin() + kRankAt);
        std::fprintf(stderr, "[baseboard] rankings: %s (%s)\n", kSlots[g_table].name, have ? "from the save" : "a new table");
    }
    if (std::FILE* f = std::fopen(kEepromFile.c_str(), "rb")) {
        std::vector<uint8_t> v(g_region.size());
        // (Saves from before the 24LC024's upper half was kept are 0x4080 bytes: the rest stays blank.)
        const size_t n = std::fread(v.data(), 1, v.size(), f);
        if (n == v.size() || n == kIc11Hi) {
            if (n == kIc11Hi) std::fill(v.begin() + kIc11Hi, v.end(), 0xFF);
            g_region = v;
        }
        std::fclose(f);
    }
    apply_pad_gun_adjustment();
    apply_region();
    apply_region_mark();
    apply_coin();
    apply_game_assignments();
    apply_language();
    if (const int n = set_credits()) {
        g_credits_before.assign(g_sram.begin() + kCreditAt, g_sram.begin() + kCreditAt + 2 * kCreditCopy);
        const char* ch = std::getenv("HOTD3_COIN_CHUTE");
        const bool individual = ch && !std::strcmp(ch, "individual") ? true
                              : ch && !std::strcmp(ch, "common") ? false
                              : g_region[0x2000 + 12 + 0x10 + 3] == 1;  // ("From the board dump": the board's own)
        write_credits(n, individual);
        std::fprintf(stderr, "[baseboard] set credits: %d (the save's own credits kept for later)\n", n);
    }
}

void save_file(const std::string& path, const std::vector<uint8_t>& data) {
    // Whole file each time (writes are rare: leaving the test menu, bookkeeping), via a temporary
    // file so a crash mid-write can't leave a half-written backup.
    const std::string tmp = std::string(path) + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { std::fprintf(stderr, "[baseboard] can't write %s\n", tmp.c_str()); return; }
    const bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    if (std::fclose(f) != 0 || !ok) { std::fprintf(stderr, "[baseboard] can't write %s\n", tmp.c_str()); return; }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {  // some Windows file systems won't replace an existing file by rename
        std::filesystem::remove(path, ec);
        std::filesystem::rename(tmp, path, ec);
    }
    if (ec) std::fprintf(stderr, "[baseboard] can't replace %s: %s\n", path.c_str(), ec.message().c_str());
}

// ------------------------------------------------------------------ JVS I/O board
// Sega 837-13551. message() takes a packet body (commands, no sync/len/sum) and
// produces the raw reply in MAME's jvs_host format: {0x00, len, status, reports...}.
class Jvs13551 {
public:
    bool address_set() const { return address_ >= 0; }

    std::vector<uint8_t> message(uint8_t dest, const uint8_t* s, size_t n) {
        std::vector<uint8_t> r;
        if (n == 2 && s[0] == 0xF1) {  // set address
            address_ = s[1];
            r = {0x01, 0x01};
        } else if (dest == 0xFF || int(dest) == address_) {
            r.push_back(0x01);  // status: normal
            begin_poll();
            poll_coins();
            size_t i = 0;
            while (i < n) {
                const int used = command(s + i, n - i, r);
                if (used <= 0) { r.push_back(0x02); break; }  // unknown command
                i += size_t(used);
            }
        } else {
            return {};
        }
        std::vector<uint8_t> out = {0x00, uint8_t(r.size() + 1)};
        out.insert(out.end(), r.begin(), r.end());
        return out;
    }

private:
    int address_ = -1;
    uint16_t coins_[2] = {};
    bool prev_coin_[2] = {};

    void poll_coins() {
        const auto st = state();
        for (int i = 0; i < 2; ++i) {
            if (st.coin[i] && !prev_coin_[i] && !set_credits()) coins_[i] = uint16_t((coins_[i] + 1) & 0x3FFF);  // (Set credits: no coins)
            prev_coin_[i] = st.coin[i];
        }
    }

    // Returns bytes consumed (0 = unsupported).
    int command(const uint8_t* s, size_t n, std::vector<uint8_t>& r) {
        auto str = [&](const char* t) { r.insert(r.end(), t, t + std::strlen(t) + 1); };
        switch (s[0]) {
            case 0xF0:  // reset (F0 D9)
                if (n < 2) return 0;
                address_ = -1;
                return 2;
            case 0x10: r.push_back(1); str("SEGA ENTERPRISES,LTD.;I/O BD JVS;837-13551"); return 1;
            case 0x11: r.push_back(1); r.push_back(0x11); return 1;  // command format version
            case 0x12: r.push_back(1); r.push_back(0x20); return 1;  // JVS version
            case 0x13: r.push_back(1); r.push_back(0x10); return 1;  // communication version
            case 0x14:                                               // feature list
                r.push_back(1);
                r.insert(r.end(), {0x01, 2, 13, 0,    // switches: 2 players, 13 buttons
                                   0x02, 2, 0, 0,     // coins: 2 slots
                                   0x03, 8, 16, 0,    // analog: 8 channels, 16 bits
                                   0x12, 6, 0, 0,     // general outputs: 6
                                   0x00});
                return 1;
            case 0x20: {  // switches(players, bytes per player)
                if (n < 3) return 0;
                const auto st = state();
                r.push_back(1);
                r.push_back(uint8_t((st.test ? 0x80 : 0)));
                for (int p = 0; p < s[1]; ++p) {
                    const auto& g = st.gun[p < 2 ? p : 0];
                    uint16_t v = 0;
                    if (p < 2) {
                        // Cabinet wiring as on Virtua Cop 3 (same JVS gun I/O). TODO(hotd3): verify in HOTD3's INPUT TEST.
                        if (g.start) v |= 0x8000;
                        if (p == 0 ? st.service : st.service2) v |= 0x4000;  // (each side's SERVICE switch)
                        if (g.trigger) v |= 0x0200;
                        if (g.offscreen) v |= 0x0100;  // gun screen sensor: set = pointing off screen
                        if (g.change) v |= 0x0080;  // HOTD3: the shotgun's pump (reload); VC3: change weapon
                        if (g.pedal) v |= 0x0040;
                    }
                    for (int b = 0; b < s[2]; ++b) r.push_back(uint8_t(v >> (8 * (1 - b))));
                }
                return 3;
            }
            case 0x21:  // coin counters(slots)
                if (n < 2) return 0;
                r.push_back(1);
                for (int i = 0; i < s[1] && i < 2; ++i) { r.push_back(uint8_t(coins_[i] >> 8)); r.push_back(uint8_t(coins_[i])); }
                return 2;
            case 0x22: {  // analog(channels): ch0/1 = P1 X/Y, ch2/3 = P2 X/Y
                if (n < 2) return 0;
                const auto st = state();
                r.push_back(1);
                for (int ch = 0; ch < s[1]; ++ch) {
                    uint16_t v = 0x8000;
                    if (ch < 4) {
                        const auto& g = st.gun[ch / 2];
                        v = g.offscreen ? 0 : (ch & 1 ? g.y : g.x);
                    }
                    r.push_back(uint8_t(v >> 8));
                    r.push_back(uint8_t(v));
                }
                return 2;
            }
            case 0x30: case 0x31: {  // coin decrease / increase(slot, amount)
                if (n < 4) return 0;
                const int slot = s[1] - 1;
                const int amount = (s[2] << 8) | s[3];
                if (slot >= 0 && slot < 2) coins_[slot] = uint16_t((coins_[slot] + (s[0] == 0x30 ? -amount : amount)) & 0x3FFF);
                r.push_back(1);
                return 4;
            }
            case 0x32:  // general output(bytes, data...)
                if (n < 2 || n < size_t(2 + s[1])) return 0;
                if (std::getenv("HOTD3_TRACE_JVS_OUT")) {
                    static std::string last;
                    std::string cur(reinterpret_cast<const char*>(s + 2), s[1]);
                    if (cur != last) {
                        last = cur;
                        std::fprintf(stderr, "[jvsout] %.1f s:", log::uptime());
                        for (unsigned char b : cur) std::fprintf(stderr, " %02x", b);
                        std::fprintf(stderr, "\n");
                    }
                }
                outputs::jvs_general(s + 2, s[1]);
                r.push_back(1);
                return 2 + s[1];
            case 0x38:  // general output 3
                if (n < 3) return 0;
                if (std::getenv("HOTD3_TRACE_JVS_OUT")) std::fprintf(stderr, "[jvsout] %.1f s: out3 %02x %02x\n", log::uptime(), s[1], s[2]);
                r.push_back(1);
                return 3;
            default:
                std::fprintf(stderr, "[jvs] unsupported command %02x\n", s[0]);
                return 0;
        }
    }
};

Jvs13551 g_jvs;
std::mutex g_jvs_m;

// Simple bulk endpoint: a read cursor into a byte buffer (IN) or a write cursor (OUT).
struct Endpoint {
    std::vector<uint8_t> data;
    size_t pos = 0, remain = 0;
};

std::vector<uint8_t> descriptor(std::initializer_list<int> bytes) {
    std::vector<uint8_t> v;
    for (int b : bytes) v.push_back(uint8_t(b));
    return v;
}

std::vector<uint8_t> config(int total, int nendpoints, std::initializer_list<int> endpoints) {
    auto v = descriptor({0x09, 0x02, total & 0xFF, total >> 8, 0x01, 0x01, 0x00, 0x80, 0x96,
                         0x09, 0x04, 0x00, 0x00, nendpoints, 0xFF, 0x00, 0x00, 0x00});
    for (int ep : endpoints) {
        const auto e = descriptor({0x07, 0x05, ep, 0x02, 0x40, 0x00, 0x00});
        v.insert(v.end(), e.begin(), e.end());
    }
    return v;
}

// ------------------------------------------------------------------ AN2131QC: JVS bridge
class An2131qc : public usb::StandardDevice {
public:
    An2131qc() {
        device_desc_ = descriptor({0x12, 0x01, 0x00, 0x01, 0x60, 0x00, 0x00, 0x40, 0xA3, 0x0C, 0x02, 0x00, 0x08, 0x01, 0x01, 0x02, 0x00, 0x01});
        config_desc_ = config(0x58, 10, {0x01, 0x02, 0x03, 0x04, 0x05, 0x81, 0x82, 0x83, 0x84, 0x85});
        strings_ = {descriptor({0x04, 0x03, 0x00, 0x00}), descriptor({0x0A, 0x03, 'S', 0, 'E', 0, 'G', 0, 'A', 0}),
                    descriptor({0x0E, 0x03, 'B', 0, 'A', 0, 'S', 0, 'E', 0, 'B', 0x03, 0xFF, 0x0B})};
    }

protected:
    bool vendor_request(const usb::SetupPacket& s) override {
        if (trace()) std::fprintf(stderr, "[an2131qc] request %02x value=%04x index=%04x len=%u\n", s.bRequest, s.wValue, s.wIndex, s.wLength);
        ctl_.resize(s.wLength);
        for (size_t i = 0; i < ctl_.size(); ++i) ctl_[i] = uint8_t(0x50 ^ i);
        std::lock_guard lk(g_jvs_m);
        const uint8_t sense = g_jvs.address_set() ? 0 : 3;
        auto put = [&](size_t i, uint8_t v) { if (i < ctl_.size()) ctl_[i] = v; };
        // PINSA: bits 0-5 filter board DIP switches, bits 6-7 the filter board TEST/SERVICE
        // buttons (MAME's idle value 0x4B). Pressing a button toggles its bit.
        {
            const auto st = state();
            u8 pinsa = 0x4B;
            // The game also samples these, but mirroring TEST/SERVICE here as well as
            // in the JVS switch report makes the test menu see doubled / phantom
            // presses (e.g. releasing TEST advances the GUN ADJUSTMENT cursor), so
            // they are JVS-only unless HOTD3_PINSA_BUTTONS is set.
            static const bool pinsa_buttons = std::getenv("HOTD3_PINSA_BUTTONS") != nullptr;
            if (pinsa_buttons && st.test) pinsa ^= 0x80;     // filter board TEST button
            if (pinsa_buttons && st.service) pinsa ^= 0x40;  // filter board SERVICE button
            put(1, pinsa);
        }
        put(2, 0x52 | sense);  // PINSB: JVS sense line in bits 0-1
        put(3, 0x53);          // OUTB
        uint8_t status = 0;
        switch (s.bRequest) {
            // (The saved copies are loaded before the first read of anything: the game reads the
            // EEPROMs at start-up before the SRAM, and got the dump's settings back each time --
            // test-menu changes kept there, like the blood colour, were lost at the next start.)
            case 0x16: ensure_backup(); set_in(1, g_region.data() + s.wValue, s.wIndex & 0xFF); break;          // read EEPROM 1 via EP1
            case 0x17: {  // read EEPROM 2 (256 bytes) via EP2
                ensure_backup();
                uint8_t b[256];
                const size_t n = s.wIndex & 0xFF;
                for (size_t i = 0; i < n; ++i) b[i] = g_region[ic11_at(s.wValue + i)];
                set_in(2, b, n);
                break;
            }
            case 0x18:  // read external memory (SRAM) via EP3: address wValue, wIndex bytes
                ensure_backup();
                set_in(3, g_sram.data() + std::min<size_t>(s.wValue, kSramSize),
                       std::min<size_t>(s.wIndex, kSramSize - std::min<size_t>(s.wValue, kSramSize)));
                break;
            case 0x1D:  // write EEPROM 1 / EEPROM 2 / external memory: the data follows on EP1 / EP2 / EP3 OUT
            case 0x1E:
            case 0x1F: {
                ensure_backup();
                const int ep = s.bRequest - 0x1C;
                out_[ep] = {s.wValue, s.wIndex, {}};
                break;
            }
            case 0x1C: case 0x24: break;  // RTC
            case 0x19:  // fetch JVS replies prepared by 0x20, via EP4
                put(4, uint8_t(jvs_out_.size()));
                put(5, uint8_t(jvs_out_.size() >> 8));
                ep_[4].data = jvs_out_;
                ep_[4].pos = 0;
                ep_[4].remain = jvs_out_.size();
                jvs_out_.clear();
                break;
            case 0x20:  // send JVS packets: wIndex bytes follow on EP4 OUT
                if (jvs_out_.empty()) jvs_out_ = {0, 0};
                jvs_in_.clear();
                jvs_in_expected_ = s.wIndex;
                break;
            case 0x30:
                put(4, (s.wValue & 0xFF) == 0 ? 0 : ((s.wValue & 0xFF) < 128 ? 1 : 0));
                put(5, 0);
                break;
            default: status = 0x99; break;
        }
        put(0, status);
        return true;
    }

    int bulk(int ep, usb::Pid pid, uint8_t* buf, int len) override {
        if (pid == usb::Pid::In && ep < 6) {
            auto& e = ep_[ep];
            const int n = std::min<int>(len, int(e.remain));
            if (n > 0) std::memcpy(buf, e.data.data() + e.pos, size_t(n));
            e.pos += size_t(n);
            e.remain -= size_t(n);
            return n;
        }
        if (pid == usb::Pid::Out && ep == 4) {
            const int n = std::min<int>(len, int(jvs_in_expected_ - jvs_in_.size()));
            jvs_in_.insert(jvs_in_.end(), buf, buf + n);
            if (n > 0 && jvs_in_.size() == jvs_in_expected_) process_jvs();
            return n;
        }
        if (pid == usb::Pid::Out && ep >= 1 && ep <= 3) {
            auto& w = out_[ep];
            const int n = std::min<int>(len, int(w.expected - w.data.size()));
            if (n <= 0) return len;
            w.data.insert(w.data.end(), buf, buf + n);
            if (w.data.size() == w.expected) finish_write(ep);
            return n;
        }
        return len;  // other OUT endpoints: accept and ignore
    }

private:
    Endpoint ep_[6];
    struct PendingWrite { size_t addr = 0, expected = 0; std::vector<uint8_t> data; };
    PendingWrite out_[4];  // EP1 EEPROM 1, EP2 EEPROM 2, EP3 external memory

    void finish_write(int ep) {
        auto& w = out_[ep];
        std::lock_guard lk(g_jvs_m);
        if (trace()) std::fprintf(stderr, "[an2131qc] write %zu bytes at %#zx (EP%d)\n", w.data.size(), w.addr, ep);
        if (ep == 3) {
            for (size_t i = 0; i < w.data.size() && w.addr + i < kSramSize; ++i) g_sram[w.addr + i] = w.data[i];
            save_sram();
        } else {
            if (ep == 1) {
                for (size_t i = 0; i < w.data.size() && w.addr + i < 0x2000; ++i) g_region[w.addr + i] = w.data[i];
            } else {
                for (size_t i = 0; i < w.data.size() && w.addr + i < 0x100; ++i) g_region[ic11_at(w.addr + i)] = w.data[i];
            }
            save_file(kEepromFile, g_region);
        }
        w = {};
    }
    std::vector<uint8_t> jvs_in_, jvs_out_;
    size_t jvs_in_expected_ = 0;

    void set_in(int ep, const uint8_t* p, size_t n) {
        ep_[ep].data.assign(p, p + n);
        ep_[ep].pos = 0;
        ep_[ep].remain = n;
    }

    // Host data: {0, npackets, then per packet: 0, 0xE0, dest, len, body(len-1), sum}.
    // Reply (EP4): {0, npackets, then per packet: node, 0, len16, 0xE0, raw reply..., sum}.
    void process_jvs() {
        const size_t np = jvs_in_.size() > 1 ? jvs_in_[1] : 0;
        size_t p = 2;
        std::lock_guard lk(g_jvs_m);
        for (size_t k = 0; k < np && p + 4 <= jvs_in_.size(); ++k) {
            ++p;  // leading 0
            if (jvs_in_[p] != 0xE0) break;
            const uint8_t dest = jvs_in_[p + 1], len = jvs_in_[p + 2];
            p += 3;
            if (p + len > jvs_in_.size() || len == 0) break;
            int sum = dest + len;
            for (int m = 0; m < len - 1; ++m) sum += jvs_in_[p + size_t(m)];
            if ((sum & 0xFF) != jvs_in_[p + len - 1]) { p += len; continue; }
            if (trace()) {
                std::fprintf(stderr, "[jvs] -> %02x:", dest);
                for (int m = 0; m < len - 1; ++m) std::fprintf(stderr, " %02x", jvs_in_[p + size_t(m)]);
                std::fprintf(stderr, "\n");
            }
            const auto reply = g_jvs.message(dest, &jvs_in_[p], size_t(len - 1));
            p += len;
            if (reply.empty()) continue;
            int rs = 0;
            for (uint8_t b : reply) rs += b;
            const size_t body = reply.size() + 2;  // 0xE0 + reply + sum
            jvs_out_.push_back(dest == 0xFF ? 0 : dest);
            jvs_out_.push_back(0);
            jvs_out_.push_back(uint8_t(body));
            jvs_out_.push_back(uint8_t(body >> 8));
            jvs_out_.push_back(0xE0);
            jvs_out_.insert(jvs_out_.end(), reply.begin(), reply.end());
            jvs_out_.push_back(uint8_t(rs));
            jvs_out_[1] = uint8_t(jvs_out_[1] + 1);
        }
    }
};

// ------------------------------------------------------------------ AN2131SC: serial ports
class An2131sc : public usb::StandardDevice {
public:
    An2131sc() {
        device_desc_ = descriptor({0x12, 0x01, 0x00, 0x01, 0x60, 0x01, 0x00, 0x40, 0xA3, 0x0C, 0x03, 0x00, 0x10, 0x01, 0x01, 0x02, 0x00, 0x01});
        config_desc_ = config(0x3C, 6, {0x01, 0x02, 0x03, 0x81, 0x82, 0x83});
        strings_ = {descriptor({0x04, 0x03, 0x00, 0x00}), descriptor({0x0A, 0x03, 'S', 0, 'E', 0, 'G', 0, 'A', 0}),
                    descriptor({0x0E, 0x03, 'B', 0, 'A', 0, 'S', 0, 'E', 0, 'B', 0, 'D', 0})};
    }

protected:
    bool vendor_request(const usb::SetupPacket& s) override {
        if (trace()) std::fprintf(stderr, "[an2131sc] request %02x value=%04x index=%04x len=%u\n", s.bRequest, s.wValue, s.wIndex, s.wLength);
        ctl_.resize(s.wLength);
        for (size_t i = 0; i < ctl_.size(); ++i) ctl_[i] = uint8_t(0x50 ^ i);
        auto put = [&](size_t i, uint8_t v) { if (i < ctl_.size()) ctl_[i] = v; };
        put(1, 0); put(2, 0x52); put(3, 0x53); put(4, 0); put(5, 0); put(6, 0x56); put(7, 0x57);
        uint8_t status = 0;
        switch (s.bRequest) {
            case 0x16:  // read EEPROM via EP1
                ep1_.data.assign(g_region.begin() + 0x2080 + s.wValue, g_region.begin() + 0x2080 + s.wValue + (s.wIndex & 0xFF));
                ep1_.pos = 0;
                ep1_.remain = ep1_.data.size();
                break;
            case 0x17: case 0x1E: status = 0x90; break;
            case 0x1B: {  // uart1 receive: bytes available via EP3
                const size_t n = (s.wIndex == 0 || s.wIndex > response_.size()) ? response_.size() : s.wIndex;
                put(4, uint8_t(n)); put(5, uint8_t(n >> 8));
                ep3_.data.assign(response_.begin(), response_.begin() + long(n));
                response_.erase(response_.begin(), response_.begin() + long(n));
                ep3_.pos = 0;
                ep3_.remain = s.wIndex;
                break;
            }
            case 0x1D: case 0x23: case 0x25: case 0x26: case 0x27: case 0x31: break;
            case 0x2E: midi_rs232_ = uint8_t(s.wValue); break;
            case 0x2F: put(4, midi_rs232_); break;
            case 0x30: put(4, (s.wValue & 0xFF) == 0 ? 0 : ((s.wValue & 0xFF) < 128 ? 1 : 0)); put(5, 0); break;
            default: status = 0x99; break;
        }
        put(0, status);
        return true;
    }

    int bulk(int ep, usb::Pid pid, uint8_t* buf, int len) override {
        Endpoint* e = ep == 1 ? &ep1_ : ep == 3 ? &ep3_ : nullptr;
        if (pid == usb::Pid::In && e) {
            const int n = std::min<int>(len, int(std::min(e->remain, e->data.size() - e->pos)));
            if (n > 0) std::memcpy(buf, e->data.data() + e->pos, size_t(n));
            e->pos += size_t(n);
            e->remain -= size_t(std::min<int>(n, int(e->remain)));
            return n;
        }
        if (pid == usb::Pid::Out && ep == 3) {
            for (int i = 0; i < len; ++i) uart1_byte(buf[i]);
            return len;
        }
        return pid == usb::Pid::Out ? len : 0;
    }

private:
    Endpoint ep1_, ep3_;
    std::vector<uint8_t> response_;
    uint8_t packet_[4] = {}, midi_rs232_ = 0;
    int step_ = 0;

    // 4-byte packets on uart1 (MIDI-style; drives a cabinet peripheral). Replies per MAME.
    void uart1_byte(uint8_t b) {
        if (step_ == 0 && !(b & 0x80)) return;
        packet_[step_] = b;
        if (++step_ < 4) return;
        step_ = 0;
        uint8_t result = 0;
        switch (packet_[0]) {
            case 0xFF: result = 2; break;
            case 0x81: result = 1; break;
            case 0xFC: result = 3; break;
            default: result = 0; break;
        }
        if (response_.size() < 256) response_.push_back(uint8_t(result | result << 4));
    }
};

An2131qc g_qc;
An2131sc g_sc;

}  // namespace

void init() {
    load_eeproms();
    ohci::attach(0, 0, &g_qc);
    ohci::attach(0, 1, &g_sc);
}

namespace {
// A player who aims with a gamepad can't calibrate (Harry): that gun's adjustment is put back to the default if it
// isn't already, so the pad's aim lines up. (The first copy, at 0x80 of the chip, as reset_gun_adjustment.)
void apply_pad_gun_adjustment() {
    const size_t base = 0x80;
    auto at = [&](size_t i) -> uint8_t& { return g_region[ic11_at(base + i)]; };
    if (std::memcmp(&g_region[ic11_at(base)], "HOD4EEP0", 8)) return;
    bool changed = false;
    for (int g = 0; g < 2; ++g) {
        const std::string aim = settings::get(g == 0 ? "p1_aim" : "p2_aim");
        if (aim.rfind("pad", 0) != 0) continue;
        bool this_one = false;
        for (int i = 0; i < 6; ++i) {
            uint8_t& b = at(12 + 4 + size_t(g) * 24 + size_t(i) * 4);
            if (b != kGun[i]) { b = kGun[i]; this_one = true; }
        }
        changed = changed || this_one;
        if (this_one) std::fprintf(stderr, "[baseboard] player %d aims with a gamepad: gun adjustment set to default\n", g + 1);
    }
    if (!changed) return;
    unsigned sum = 0;
    for (size_t i = 0; i < 64; ++i) sum += at(12 + i);
    at(10) = uint8_t(sum); at(11) = uint8_t(sum >> 8);
}
}  // namespace

bool reset_gun_adjustment(int player) {
    std::vector<uint8_t> v;
    if (std::FILE* f = std::fopen(kEepromFile.c_str(), "rb")) {
        v.resize(g_region.size());
        v.resize(std::fread(v.data(), 1, v.size(), f));
        std::fclose(f);
    }
    // (No save, or one from before the 24LC024's upper half was kept: the default is set at the next start anyway.)
    if (v.size() != g_region.size()) return true;
    // (The first copy, at 0x80 of the chip: the one the game goes by -- the second doesn't fit before the chip's end.)
    {
        const size_t base = 0x80;
        auto at = [&](size_t i) -> uint8_t& { return v[ic11_at(base + i)]; };
        if (std::memcmp(&v[ic11_at(base)], "HOD4EEP0", 8)) return true;
        for (int g = 0; g < 2; ++g)
            if (player < 0 || player == g)
                for (int i = 0; i < 6; ++i) at(12 + 4 + size_t(g) * 24 + size_t(i) * 4) = kGun[i];
        unsigned sum = 0;
        for (size_t i = 0; i < 64; ++i) sum += at(12 + i);
        at(10) = uint8_t(sum); at(11) = uint8_t(sum >> 8);
    }
    std::FILE* f = std::fopen(kEepromFile.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(v.data(), 1, v.size(), f) == v.size();
    std::fclose(f);
    if (player < 0) std::fprintf(stderr, "[baseboard] gun adjustment reset to default (both guns)\n");
    else std::fprintf(stderr, "[baseboard] gun adjustment reset to default (player %d)\n", player + 1);
    return ok;
}

const char* system_region() { return region_from_system(); }
const char* system_language() { return language_from_system(); }

// Netplay: both games must start from the same board. The EEPROM dumps in work/bios are optional (some
// players' sets have them, some don't), so a netplay game goes without them on both PCs, as if missing.
void forget_dumps() {
    std::fill(g_region.begin(), g_region.end(), uint8_t(0xFF));
    apply_default_gun_adjustment();
    apply_region();
    apply_region_mark();
    apply_coin();
    apply_game_assignments();
    apply_language();
    std::fprintf(stderr, "[baseboard] netplay: base board EEPROM dumps not used (the same on both PCs)\n");
}


bool reset_rankings(int table, std::string& why) {
    std::vector<uint8_t> v(kSramSize, 0);
    size_t n = 0;
    if (std::FILE* f = std::fopen(kSramFile.c_str(), "rb")) {
        n = std::fread(v.data(), 1, v.size(), f);
        std::fclose(f);
    }
    if (n != v.size() || std::memcmp(v.data() + 0x8400, "HOD3BKUP", 8)) {
        why = "No rankings saved yet.";
        return false;
    }
    const std::vector<uint8_t> d = default_rankings();
    table = std::clamp(table, 0, 3);
    if (table) {
        std::memcpy(v.data() + kSlots[table].at, kSlots[table].tag, 8);
        std::copy(d.begin(), d.end(), v.begin() + kSlots[table].at + 8);
    } else {
        std::copy(d.begin(), d.end(), v.begin() + kRankAt);
    }
    save_file(kSramFile, v);
    std::vector<uint8_t> back(kSramSize, 0);
    if (std::FILE* f = std::fopen(kSramFile.c_str(), "rb")) {
        back.resize(std::fread(back.data(), 1, back.size(), f));
        std::fclose(f);
    }
    if (back != v) { why = "Couldn't save (is the game folder writable?)."; return false; }
    std::fprintf(stderr, "[baseboard] %s rankings reset to the game's first table (launcher)\n", kSlots[table].name);
    return true;
}

namespace {
bool load_save(std::vector<uint8_t>& v, std::string& why) {
    v.assign(kSramSize, 0);
    size_t n = 0;
    if (std::FILE* f = std::fopen(kSramFile.c_str(), "rb")) {
        n = std::fread(v.data(), 1, v.size(), f);
        std::fclose(f);
    }
    if (n != v.size() || std::memcmp(v.data() + 0x8400, "HOD3BKUP", 8)) {
        why = "No rankings saved yet. Play the game once first.";
        return false;
    }
    return true;
}
// A cheat table's two copies in the save; the game's first table if it has none yet (or a broken one).
std::vector<uint8_t> cheat_table(const std::vector<uint8_t>& v, int table) {
    const size_t at = kSlots[table].at;
    if (!std::memcmp(v.data() + at, kSlots[table].tag, 8) && rankings_valid(v.data() + at + 8))
        return std::vector<uint8_t>(v.begin() + ptrdiff_t(at + 8), v.begin() + ptrdiff_t(at + 8 + 2 * kRankCopy));
    return default_rankings();
}
}  // namespace

bool read_cheat_rankings(int table, RankRow rows[10], std::string& why) {
    if (table != 2 && table != 3) { why = "Only the cheat rankings can be edited."; return false; }
    std::vector<uint8_t> v;
    if (!load_save(v, why)) return false;
    const std::vector<uint8_t> t = cheat_table(v, table);
    for (int i = 0; i < 10; ++i) {
        const uint8_t* e = t.data() + i * 24;
        RankRow& r = rows[i];
        for (int k = 0; k < 3; ++k) r.name[k] = e[k] < 26 ? char('A' + e[k]) : 'A';
        r.name[3] = 0;
        r.rank = std::clamp(int(e[4]), 0, 6);
        r.score = uint32_t(e[8]) | uint32_t(e[9]) << 8 | uint32_t(e[10]) << 16 | uint32_t(e[11]) << 24;
        const auto two = [](const uint8_t* p) { return (p[0] >= '0' && p[0] <= '9' && p[1] >= '0' && p[1] <= '9') ? (p[0] - '0') * 10 + (p[1] - '0') : 0; };
        r.minutes = two(e + 12); r.seconds = two(e + 15); r.hundredths = two(e + 18);
    }
    return true;
}

bool write_cheat_rankings(int table, const RankRow rows_in[10], std::string& why) {
    if (table != 2 && table != 3) { why = "Only the cheat rankings can be edited."; return false; }
    std::vector<uint8_t> v;
    if (!load_save(v, why)) return false;
    std::vector<uint8_t> t = cheat_table(v, table);
    RankRow rows[10];
    for (int i = 0; i < 10; ++i) rows[i] = rows_in[i];
    std::stable_sort(rows, rows + 10, [](const RankRow& a, const RankRow& b) { return a.score > b.score; });  // best first
    for (int i = 0; i < 10; ++i) {
        uint8_t* e = t.data() + i * 24;
        const RankRow& r = rows[i];
        std::memset(e, 0, 24);
        for (int k = 0; k < 3; ++k) {
            const char ch = r.name[k];
            e[k] = uint8_t(ch >= 'a' && ch <= 'z' ? ch - 'a' : ch >= 'A' && ch <= 'Z' ? ch - 'A' : 0);
        }
        e[4] = uint8_t(std::clamp(r.rank, 0, 6));
        for (int k = 0; k < 4; ++k) e[8 + k] = uint8_t(r.score >> (8 * k));
        const auto two = [](uint8_t* p, int n) { n = std::clamp(n, 0, 99); p[0] = uint8_t('0' + n / 10); p[1] = uint8_t('0' + n % 10); };
        two(e + 12, r.minutes); two(e + 15, std::min(r.seconds, 59)); two(e + 18, r.hundredths);
    }
    const uint16_t c = backup_check(t.data(), kRankCopy - 2);
    t[kRankCopy - 2] = uint8_t(c); t[kRankCopy - 1] = uint8_t(c >> 8);
    std::copy(t.begin(), t.begin() + kRankCopy, t.begin() + kRankCopy);
    std::memcpy(v.data() + kSlots[table].at, kSlots[table].tag, 8);
    std::copy(t.begin(), t.end(), v.begin() + ptrdiff_t(kSlots[table].at + 8));
    save_file(kSramFile, v);
    std::vector<uint8_t> back(kSramSize, 0);
    if (std::FILE* f = std::fopen(kSramFile.c_str(), "rb")) {
        back.resize(std::fread(back.data(), 1, back.size(), f));
        std::fclose(f);
    }
    if (back != v) { why = "Couldn't save (is the game folder writable?)."; return false; }
    std::fprintf(stderr, "[baseboard] %s rankings edited (launcher)\n", kSlots[table].name);
    return true;
}

}  // namespace hotd3::io::baseboard
