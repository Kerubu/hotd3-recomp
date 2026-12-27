#include "stb_image_write.h"
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>
#include "../scheduler.h"
#include "../log.h"
#include "gl_backend.h"
#include "gpu/ai_subtitles.h"
#include "ui/game_art.h"
#include "gpu/device.h"
#include "gpu/gl_device.h"
#include "gpu/smaa.h"
#include "gpu/crosshair_image.h"
#include "gpu/nv2a.h"
#include "platform.h"
#ifdef HOTD3_HAVE_VULKAN
#include "gpu/vk_present.h"
#endif
#include "io/jvs.h"
#include "io/ohci.h"
#include "det.h"
#include "hotd3/memory.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace hotd3::gpu { extern std::atomic<bool> g_fast_hold; void take_gpu_frame_stats(u64& busy_ns, u64& flip_stall_ns); }
namespace hotd3::kernel::ke { void take_irq_latency(uint64_t& max_ns, uint32_t& isr); }
namespace hotd3 { bool player_ranking_screen(); }  // hooks.cpp
namespace hotd3::gpu::pgraph::glb {

using namespace detail;

namespace {

bool g_active = false;
dev::Device* g_dev = nullptr;  // the GPU thread's graphics device
// Rendered frames reach the window straight from GPU memory (display slots); otherwise
// the window shows guest RAM.
bool g_shared = false;

// ================================================================ helpers
// Time spent per backend activity (HOTD3_FPS report from flush()).
struct Prof { const char* name; std::chrono::nanoseconds t{}; u64 n = 0; };
// Surface transfer counts by reason (HOTD3_FPS report).
u64 g_n_fb_copy = 0, g_fb_copy_px = 0, g_n_dl_flip = 0, g_n_dl_sync = 0, g_n_dl_reshape = 0, g_n_up_new = 0, g_n_up_changed = 0;
Prof g_prof_prog{"program"}, g_prof_texbind{"tex-bind"}, g_prof_state{"uniforms+state"}, g_prof_vbo{"vbo+draw"};
Prof g_prof_tex_hash{"tex-hash"}, g_prof_tex_upload{"tex-decode+upload"}, g_prof_surf_up{"surf-upload"},
    g_prof_surf_down{"surf-download"}, g_prof_draw{"draw-submit"}, g_prof_rt_hash{"rt-hash"};
// (Outside draws: waiting for the GPU to finish a frame's write-back to RAM, and handing a frame to the GPU.)
Prof g_prof_rb_wait{"wait-for-gpu-readback"}, g_prof_submit{"submit-frame"};
// (HOTD3_TRACE_HITCH [load] only: the device's own draw call, render-target binding, program lookup.)
Prof g_prof_dev{"device-draw"}, g_prof_target{"bind-target"}, g_prof_lookup{"program-lookup"};
struct ProfScope {
    Prof& p;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    explicit ProfScope(Prof& pr) : p(pr) {}
    ~ProfScope() { p.t += std::chrono::steady_clock::now() - t0; ++p.n; }
};
// The finer timers inside a draw (HOTD3_TRACE_HITCH only: each costs two clock reads, per draw).
const bool g_fine_prof = std::getenv("HOTD3_TRACE_HITCH") != nullptr;
struct FineProf {
    Prof& p;
    std::chrono::steady_clock::time_point t0{};
    explicit FineProf(Prof& pr) : p(pr) { if (g_fine_prof) t0 = std::chrono::steady_clock::now(); }
    ~FineProf() { if (g_fine_prof) { p.t += std::chrono::steady_clock::now() - t0; ++p.n; } }
};

u64 hash_bytes(const u8* p, size_t n) {
    // Four independent lanes so the multiplies overlap (a single chain is latency-bound).
    u64 h0 = 0x9E3779B97F4A7C15ull ^ n, h1 = 0xC2B2AE3D27D4EB4Full, h2 = 0x165667B19E3779F9ull, h3 = 0x27D4EB2F165667C5ull;
    size_t i = 0;
    auto mix = [](u64 h, u64 v) { h = (h ^ v) * 0xFF51AFD7ED558CCDull; return h ^ (h >> 29); };
    for (; i + 32 <= n; i += 32) {
        u64 v[4];
        std::memcpy(v, p + i, 32);
        h0 = mix(h0, v[0]);
        h1 = mix(h1, v[1]);
        h2 = mix(h2, v[2]);
        h3 = mix(h3, v[3]);
    }
    u64 h = mix(mix(mix(h0, h1), h2), h3);
    for (; i < n; ++i) h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}

// Cheap change detector: one 8-byte word every 256 bytes. Only used to notice the CPU
// overwriting a GPU-resident surface wholesale (a movie frame, a software blit).
u64 sparse_hash(const u8* p, size_t n) {
    u64 h = 0x9E3779B97F4A7C15ull ^ n;
    for (size_t i = 0; i + 8 <= n; i += 256) {
        u64 v;
        std::memcpy(&v, p + i, 8);
        h = (h ^ v) * 0xFF51AFD7ED558CCDull;
        h ^= h >> 29;
    }
    return h;
}

// ================================================================ surfaces
struct ColorSurface {
    Surface desc;  // color part
    dev::Tex tex;
    int gw = 0, gh = 0;  // GPU texture size (scaled; wider for widescreen)
    bool wide = false;
    bool gl_dirty = false;
    u64 ram_hash = 0;
    u64 ram_sparse = 0;         // sparse_hash of RAM at the same moment as ram_hash
    u64 checked_epoch = ~0ull;  // RAM compared against ram_hash this frame
    bool sampled = false;       // used directly as a texture (render-to-texture)
    // Asynchronous write-back in flight (device read id), not yet in RAM.
    u32 read_id = 0;
    bool pending = false;
    u32 bytes() const {
        return desc.swizzled ? u32(desc.width * desc.height * desc.color_bpp()) : desc.color_pitch * u32(desc.height);
    }
};
struct ZetaSurface {
    u32 base;
    int w, h;    // GPU size
    dev::Tex tex;
    dev::Tex as_color;  // its depth as a colour texture (the game sampling its depth buffer)
};

std::vector<ColorSurface> g_color;
// HOTD3_GL_FULL_SYNC=1: write every GL-rendered surface back to RAM at each flip
// (otherwise render targets that are only ever sampled as textures stay on the GPU).
const bool g_full_sync = std::getenv("HOTD3_GL_FULL_SYNC") != nullptr;
// Internal resolution scale (HOTD3_RES_SCALE=N, 1-8): GL copies of guest surfaces are
// N times the guest size in each direction. Guest RAM always holds the native-size
// image: uploads are scaled up and write-backs scaled down at that boundary.
// Widescreen (HOTD3_WIDESCREEN=auto (the display's shape), 16:9, 16:10, 21:9, or a width/height ratio): screen-size
// surfaces (640x480) get extra width; the 4:3 picture keeps its shape in the middle
// (so the crosshair still lines up with what the game hit-tests) and 3D extends into
// the sides. g_wide_k is the 4:3 picture's share of the width (1: off).
// These are read by configure() at startup (after the launcher has set the options).
double g_wide_k = 1.0;
bool displayed(u32 base);
// Screen-size surfaces: the displayed buffers and the offscreen ones scenes are
// rendered into before a full-screen copy. Draws keep their shape in the middle, and
// sampling one into anything but a full-screen draw reads that middle part, so
// smaller uses (preview boxes) come out as on the original.
// Half- and quarter-size copies of the screen (the blur passes: the game-over map goes from
// blurred to sharp) are widened too: a full-screen copy into one keeps the whole widescreen
// picture at its shape, and drawing it back fills the width (a 4:3 one squeezed it).
bool wide_surface(const Surface& s) {
    return g_wide_k < 1.0 && ((s.width == 640 && s.height == 480) || (s.width == 320 && s.height == 240) ||
                              (s.width == 160 && s.height == 120));
}
float g_cur_wide = 1.0f;  // uWide for draws into the bound target
int g_cur_gw = 0, g_cur_gh = 0, g_cur_native_w = 0;  // its GPU size and guest width
dev::Tex g_cur_color_tex;  // texture of the bound colour target
dev::Tex g_cur_zeta_tex;   // and of its depth buffer

int g_scale = 1;
// Addresses the display has scanned out (a few, for double/triple buffering).
constexpr int kScanouts = 8;
std::atomic<u32> g_scanouts[kScanouts];
std::atomic<int> g_scanout_next{0};
bool displayed(u32 base) {
    for (const auto& a : g_scanouts)
        if (a.load(std::memory_order_relaxed) == base) return true;
    return false;
}
// ---------------------------------------------------------------- display slots
struct Slot {
    dev::Tex tex;
    int w = 0, h = 0;
    dev::Sync read_fence = 0;  // the window's copy of this slot (wait before overwriting)
};
constexpr int kSlots = 4;
Slot g_slots[kSlots];
int g_slot_next = 0;
std::mutex g_display_m;  // guards g_published, read fences
std::map<u32, DisplayFrame> g_published;

u64 g_epoch = 0;
u64 g_continue_digit[2] = {~0ull, ~0ull};  // last frame a continue countdown digit was drawn at each player's side
int g_trace_hud_why = 0;  // F9 capture: why a draw's HUD move was off (0 on, 1 narrow target, 2 stretched, 3 size, 4 HUD rules)
std::atomic<u64> g_shells_epoch[2] = {~0ull, ~0ull};  // when each player's shells were last drawn
std::atomic<u64> g_reload_epoch[2] = {~0ull, ~0ull};  // when each player's RELOAD prompt was last drawn
std::atomic<u64> g_danger_epoch{~0ull};  // when the DANGER box (after RESCUE!, over the attackers) was last drawn
std::atomic<u64> g_rescue_epoch{~0ull};  // when the RESCUE! popup was last drawn
std::atomic<u64> g_twin_epoch[2] = {~0ull, ~0ull};  // when each player's TWIN SHOT rating was last drawn
// The player about to be rescued, by their own figure being drawn (Lisa the first player, the man the second): when
// last, and when this showing began.
std::atomic<u64> g_surv_epoch[2] = {~0ull, ~0ull}, g_surv_start[2] = {~0ull, ~0ull};
std::atomic<u64> g_boss_red_epoch{~0ull};  // (and its red meter: when, and how full, 0..1)
std::atomic<float> g_boss_red{0.0f};
std::atomic<u64> g_boss_green_epoch{~0ull};  // (and its green health bar: when, and how full, 0..1)
std::atomic<float> g_boss_green{0.0f};
std::atomic<u64> g_boss_bar_epoch{~0ull};  // when the BOSS health bar was last drawn
std::atomic<u64> g_instructions_epoch{~0ull};  // when the "Game Instructions" banner was last drawn
std::atomic<u64> g_instructions_ns{0};          // when it came up (SDL ticks)
// Screens shown whole at 4:3 in widescreen (the name entry and rankings: their picture is drawn on 3D layers
// filling the game's own screen, so it was stretched across the width): when their banner was last drawn.
std::atomic<u64> g_four3_epoch{~0ull};
// Time Attack's clock (the home versions' mode, hooks.cpp): the grey ring behind its green one and the coloured
// wedge that shows the time left are sprites the game places in screen coordinates like the rest of the HUD, but
// at depths of their own behind the HUD layer -- w = the HUD layer's + n x 55.998 (x the layer scale; seen: n 1-7
// for the wedge's slices, 50 for the ring). Not on a known 2D layer, they were taken for 3D pieces the game's
// widened projection had narrowed already: in widescreen they were drawn at full width, wider than the ring
// and off to its right (Harry: "the ui for the time is stretched"; an F9 capture). Flat 2D while Time Attack is
// played -- only then: a 3D sprite that faces the camera has one w too, and could land on one of these by chance.
std::atomic<bool> g_time_attack{false};
// Time Attack's rankings title (Harry: "when in TIME ATTACK mode, please use the time attack title"): the rankings
// screen's picture set has a TIME ATTACK RANKING title the game never shows, its tiles (au_scr_ra_mozitime_000N) the
// same sizes as the RANKINGS ones (mozira). In Time Attack each RANKINGS tile, known by its bytes, is shown with the
// TIME ATTACK RANKING one instead. Read from the player's SPR.AFS on a thread of its own when Time Attack first
// comes on (the archive is 24 MB). Every language's set: each has its own words.
struct TitleSwap { std::vector<uint8_t> from, to_dds; u32 w = 0, h = 0, fmt = 0; };  // (fmt: the game's tile, 0x0C DXT1 or 0x0E DXT3)
std::vector<TitleSwap> g_title_swaps;
std::atomic<int> g_title_swaps_state{0};  // 0 not read, 1 reading, 2 ready
// (The title goes by the Game mode setting, not the game's mode flag: in Time Attack every rankings table shown is
// Time Attack's, but the flag is off on some of those screens -- the attract loop clears it, and two players'
// PLAYER RANKING turns it off for a moment -- so the title showed RANKINGS, and flickered between the two as the flag
// went on and off. Harry, in netplay: "it didnt say TIME ATTACK RANKINGS", "the text also glitches out and in".)
bool time_attack_mode() {
    const char* e = std::getenv("HOTD3_GAME_MODE");  // (read each time: a netplay game sets its own, then clears it)
    return e && !std::strcmp(e, "time_attack");
}
void load_title_swaps() {
    std::ifstream in("work/fs/FS/SPR.AFS", std::ios::binary);
    const std::vector<uint8_t> afs((std::istreambuf_iterator<char>(in)), {});
    std::vector<TitleSwap> out;
    for (const char* lang : {"au", "aj", "af", "ag", "ai", "as"}) {
        std::vector<uint8_t> zip;
        if (!game_art::afs_entry(afs, (std::string("spr_") + lang + "_ranking.zip").c_str(), zip)) continue;
        const auto files = game_art::zip_files(zip);
        for (int t = 0; t < 8; ++t) {
            char a[64], b[64];
            std::snprintf(a, sizeof a, "%s_scr_ra_mozira_%04d.dds", lang, t);
            std::snprintf(b, sizeof b, "%s_scr_ra_mozitime_%04d.dds", lang, t);
            const std::vector<uint8_t>* fa = nullptr;
            const std::vector<uint8_t>* fb = nullptr;
            for (const auto& [n, f] : files) {
                const size_t la = std::strlen(a), lb = std::strlen(b);
                if (n.size() >= la && !n.compare(n.size() - la, la, a)) fa = &f;
                if (n.size() >= lb && !n.compare(n.size() - lb, lb, b)) fb = &f;
            }
            // (Either DXT1 or DXT3, each its own: some RANKINGS tiles are DXT1 where the TIME ATTACK RANKING ones are
            // DXT3 -- only DXT3 pairs were taken, and the title's last letter stayed the RANKINGS tile's.)
            const auto kind = [](const std::vector<uint8_t>* f) { return !std::memcmp(f->data() + 84, "DXT1", 4) ? 8 : !std::memcmp(f->data() + 84, "DXT3", 4) ? 16 : 0; };
            if (!fa || !fb || fa->size() <= 128 || fb->size() <= 128 || *fa == *fb || !kind(fa) || !kind(fb)) continue;
            u32 wa, ha, wb, hb;
            std::memcpy(&ha, fa->data() + 12, 4); std::memcpy(&wa, fa->data() + 16, 4);
            std::memcpy(&hb, fb->data() + 12, 4); std::memcpy(&wb, fb->data() + 16, 4);
            if (wa != wb || ha != hb || fb->size() - 128 < size_t((wb + 3) / 4) * ((hb + 3) / 4) * size_t(kind(fb))) continue;
            TitleSwap s;
            s.from.assign(fa->begin() + 128, fa->end());
            s.to_dds = *fb;
            s.w = wa, s.h = ha, s.fmt = kind(fa) == 8 ? 0x0Cu : 0x0Eu;
            out.push_back(std::move(s));
        }
    }
    std::fprintf(stderr, "[ranking] Time Attack's rankings title: %zu pictures ready\n", out.size());
    g_title_swaps = std::move(out);
    g_title_swaps_state.store(2, std::memory_order_release);
}
// The chapter RESULT screen's grade letters, S to E (spr_au_result.zip's au_scr_r_rank{s,a,b,c,d,e}_0000, the
// letter's top tile; the same in every language): all six stay loaded while the screen is up, and the one drawn for
// each player is known by its bytes (Harry's F9 captures of the screen, both players at S). For the AI Partner's
// lines on it.
std::vector<uint8_t> g_grade_pics[6];
std::atomic<int> g_grade_pics_state{0};  // 0 not read, 1 reading, 2 ready
std::atomic<int> g_grade_seen[2] = {-1, -1};
std::atomic<u64> g_grade_epoch[2] = {~0ull, ~0ull};
// And the LIFE BONUS (arcade) and TIME BONUS (Time Attack) popups over it, by their frames (au_scr_r_liwaku_0000,
// 128x128, and au_scr_r_timebwaku_0000, 256x128: the first 2048 bytes of each; the same in every language). Harry: "the
// dialogue should also start playing when it shows the LIFE BONUS or TIME BONUS popup".
std::vector<uint8_t> g_bonus_pics[2];
std::atomic<u64> g_bonus_epoch{~0ull};
// And two choice screens, for the AI Partner's lines on them: the floor choice (spr_a?_stageselect.zip's frame and
// "Shoot to select a floor." line; the archive keeps its name cut short, "spr_a?_stageselect.") and Chapter 1's approach
// (ENTRANCE or PARKING: a piece of its map, spr_a?_stage1.zip's a?_scr_p_bmap_0001, 64x128), each language's (the
// first 2048 bytes).
struct ScreenPic { int kind; u32 w, h; std::vector<uint8_t> bytes; };
std::vector<ScreenPic> g_screen_pics;
std::atomic<u64> g_screen_epoch[2] = {~0ull, ~0ull};  // 0 floor choice, 1 approach
// HOLD YOUR FIRE! in every language (spr_a?_game.zip's a?_scr_p_hold_0000-0002: 128x32, 32x32 and 16x32 tiles), for
// its place in widescreen: it was known by the English tiles alone, and in German its pieces went their own ways --
// Harry's F9 capture ("the HOLD YOUR FIRE text is not aligned").
// And the end ranking's SS (the agent level after the ending: spr_au_pranking.zip's au_scr_pr_rankds_0000, 64x32, the
// same in every language), by side, for the AI Partner's line on it.
std::vector<uint8_t> g_ss_pic;
std::atomic<u64> g_ss_epoch[2] = {~0ull, ~0ull};
struct HoldPic { int tile; u32 w; std::vector<uint8_t> bytes; };
std::vector<HoldPic> g_hold_pics;
void load_grade_pics() {
    std::ifstream in("work/fs/FS/SPR.AFS", std::ios::binary);
    const std::vector<uint8_t> afs((std::istreambuf_iterator<char>(in)), {});
    std::vector<uint8_t> zip;
    int n = 0;
    if (game_art::afs_entry(afs, "spr_au_result.zip", zip)) {
        const auto files = game_art::zip_files(zip);
        for (int g = 0; g < 6; ++g) {
            const std::string name = std::string("au_scr_r_rank") + "sabcde"[g] + "_0000.dds";
            const auto it = files.find(name);
            if (it == files.end() || it->second.size() < 128 + 2048) continue;
            g_grade_pics[g].assign(it->second.begin() + 128, it->second.begin() + 128 + 2048);
            ++n;
        }
        const char* const kBonus[2] = {"au_scr_r_liwaku_0000.dds", "au_scr_r_timebwaku_0000.dds"};
        for (int b = 0; b < 2; ++b)
            if (const auto it = files.find(kBonus[b]); it != files.end() && it->second.size() >= 128 + 2048)
                g_bonus_pics[b].assign(it->second.begin() + 128, it->second.begin() + 128 + 2048), ++n;
    }
    std::vector<ScreenPic> screens;
    for (const char lang : {'u', 'j', 'f', 'g', 'i', 's'})
        for (int kind = 0; kind < 2; ++kind) {
            const std::string pre = std::string("a") + lang;
            if (!game_art::afs_entry(afs, ("spr_" + pre + (kind ? "_stage1.zip" : "_stageselect.")).c_str(), zip)) continue;
            const auto files = game_art::zip_files(zip);
            // (Floor: its frame, or its "Shoot to select a floor." line, gun or pad -- Harry's screenshot of it. Approach:
            // a piece of its map with no writing on it, the same in every language -- Harry: "wouldnt it be better if you
            // used the picture of the approach map?"; his German F9 capture.)
            struct Name { const char* name; u32 w, h; };
            static const Name kNames[2][3] = {{{"_scr_ss_waku_0000.dds", 256, 64}, {"_scr_ss_egun_0000.dds", 256, 32}, {"_scr_ss_epad_0000.dds", 256, 32}},
                                              {{"_scr_p_bmap_0001.dds", 64, 128}, {nullptr, 0, 0}, {nullptr, 0, 0}}};
            for (const Name& nm : kNames[kind]) {
                if (!nm.name) continue;
                const auto it = files.find(pre + nm.name);
                if (it == files.end() || it->second.size() < 128 + 2048) continue;
                screens.push_back({kind, nm.w, nm.h, std::vector<uint8_t>(it->second.begin() + 128, it->second.begin() + 128 + 2048)});
            }
        }
    std::vector<HoldPic> holds;
    for (const char lang : {'u', 'j', 'f', 'g', 'i', 's'}) {
        const std::string pre = std::string("a") + lang;
        if (!game_art::afs_entry(afs, ("spr_" + pre + "_game.zip").c_str(), zip)) continue;
        const auto files = game_art::zip_files(zip);
        static const u32 kW[3] = {128, 32, 16};
        for (int t = 0; t < 3; ++t) {
            const auto it = files.find(pre + "_scr_p_hold_000" + char('0' + t) + ".dds");
            const size_t n = size_t(kW[t]) * 32;  // (DXT3: a byte a pixel)
            if (it != files.end() && it->second.size() >= 128 + n) holds.push_back({t, kW[t], std::vector<uint8_t>(it->second.begin() + 128, it->second.begin() + 128 + n)});
        }
    }
    g_hold_pics = std::move(holds);
    if (game_art::afs_entry(afs, "spr_au_pranking.zip", zip)) {
        const auto files = game_art::zip_files(zip);
        if (const auto it = files.find("au_scr_pr_rankds_0000.dds"); it != files.end() && it->second.size() >= 128 + 2048)
            g_ss_pic.assign(it->second.begin() + 128, it->second.begin() + 128 + 2048);
    }
    g_screen_pics = std::move(screens);
    std::fprintf(stderr, "[grade] the result screen's grade letters and bonus popups: %d of 8 ready; choice screens: %zu of 24; HOLD YOUR FIRE tiles: %zu of 18; end ranking SS: %d\n", n,
                 g_screen_pics.size(), g_hold_pics.size(), int(!g_ss_pic.empty()));
    g_grade_pics_state.store(2, std::memory_order_release);
}
bool sprite_depth_layer_w(float w, float first) {
    if (std::fabs(w - first) > 1e-4f * std::max(1.0f, first)) return false;
    w = w / g_layer_scale - 560.541f;
    if (w < 50.0f || w > 3400.0f) return false;
    const float n = std::round(w / 55.998f);
    return std::fabs(w - n * 55.998f) < 0.06f;
}
bool four3_screen() { const u64 at = g_four3_epoch.load(std::memory_order_relaxed); return at != ~0ull && g_epoch <= at + 2; }
// The RANKINGS table (after a game, and in the attract loop after the demo): its banner's frame drawn lately. The
// screen stays widescreen -- its backdrop is a 3D scene -- but nothing on it is a HUD piece.
std::atomic<u64> g_rankings_epoch{~0ull};
bool rankings_table() { const u64 at = g_rankings_epoch.load(std::memory_order_relaxed); return at != ~0ull && g_epoch <= at + 2; }
std::atomic<u64> g_epoch_now{0};
std::atomic<u64> g_cutscene_epoch{0};  // last letterbox bar or movie frame
int g_cutscene_line = 0;  // F9 capture: the source line that last set it
std::atomic<u64> g_cutscene_start{~0ull};  // first frame of the current run of cutscene frames
void note_cutscene(int line) {
    const u64 last = g_cutscene_epoch.load(std::memory_order_relaxed);
    if (g_cutscene_start.load(std::memory_order_relaxed) == ~0ull || last + 2 < g_epoch) g_cutscene_start = g_epoch;
    g_cutscene_epoch = g_epoch;
    g_cutscene_line = line;
}
// Zoomed cutscenes (HOTD3_CUTSCENE_ZOOM=1, widescreen): the letterbox bars' height (640x480 units) as
// last measured, and the zoom that fills the screen's height with the picture between them.
float g_bar_h_frame = 0;      // the tallest bar drawn this frame
u64 g_bar_frame = ~0ull;      // its frame
std::atomic<float> g_bar_h{0};
std::atomic<float> g_cut_zoom{1.0f};
bool cutscene_zoom_on() {
    static const bool on = [] { const char* e = std::getenv("HOTD3_CUTSCENE_ZOOM"); return e && (!std::strcmp(e, "1") || !std::strcmp(e, "on")); }();
    return on && g_wide_k < 1.0;
}
// Cutscenes without borders (HOTD3_CUTSCENE_ZOOM=2): the letterbox bars aren't drawn and the picture isn't
// zoomed -- the whole widened picture shows, including what the game draws behind the bars.
bool cutscene_bars_hidden() {
    static const bool on = [] { const char* e = std::getenv("HOTD3_CUTSCENE_ZOOM"); return e && !std::strcmp(e, "2"); }();
    return (on && g_wide_k < 1.0) || cutscene_zoom_on();
}
u64 g_3d_epoch = ~0ull;  // last frame with a 3D draw (any target)
std::atomic<bool> g_no_cull{false};   // F8 (developer)
std::atomic<bool> g_no_atest{false};  // F7 (developer)
std::atomic<bool> g_no_depth{false};  // F6 (developer)
std::map<u32, u64> g_smaa_done;   // colour target -> frame it was last anti-aliased in (SMAA)
std::map<u32, bool> g_smaa_dirty;  // colour target -> scene drawn since its last pass (SMAA)
// Smooth HUD (see hud_smooth): a colour target's picture as it was before its HUD went on, this frame.
struct PreHud {
    dev::Tex tex;
    int w = 0, h = 0;
    u64 epoch = ~0ull;   // the frame it was kept in
    bool dirty = false;  // a flat draw over the whole target followed: keep it again at the next HUD piece
};
std::map<u32, PreHud> g_prehud;
// The draw being submitted is the game's copy of its hidden picture into the shown one: drawn a second time into
// `to` with the hidden picture's pre-HUD copy `from` as its texture (prehud_snapshot).
uint32_t g_hud_forced = 0;  // textures given the HUD filter since the last [hud-filter] log line
struct PreHudReplay { dev::Tex to, from; int w = 0, h = 0; } g_prehud_replay;
std::vector<ZetaSurface> g_zeta;

u8* color_addr(const Surface& s, int x, int y) {
    if (s.swizzled) return ram(s.color_base + swizzle_offset(u32(x), u32(y), s.sw_log_w, s.sw_log_h) * u32(s.color_bpp()));
    return ram(s.color_base + u32(y) * s.color_pitch + u32(x) * u32(s.color_bpp()));
}

// Native-size scratch textures for scaling at the RAM boundary (by size).
std::map<std::pair<int, int>, dev::Tex> g_staging;
dev::Tex staging(int w, int h) {
    dev::Tex& t = g_staging[{w, h}];
    if (!t) t = g_dev->create_texture(w, h, 1, dev::Fmt::BGRA8);
    return t;
}

void upload_color(ColorSurface& cs) {
    ProfScope prof(g_prof_surf_up);
    const Surface& s = cs.desc;
    std::vector<u32> px(size_t(s.width) * size_t(s.height));
    for (int y = 0; y < s.height; ++y)
        for (int x = 0; x < s.width; ++x) {
            const u8* p = color_addr(s, x, y);
            u32 v;
            if (s.color_bpp() == 4) {
                std::memcpy(&v, p, 4);
                if (s.color_fmt != 8) v |= 0xFF000000u;
            } else {
                u16 c;
                std::memcpy(&c, p, 2);
                if (s.color_fmt == 3) {
                    const u32 r = (c >> 11) & 31, g = (c >> 5) & 63, b = c & 31;
                    v = 0xFF000000u | (r << 3 | r >> 2) << 16 | (g << 2 | g >> 4) << 8 | (b << 3 | b >> 2);
                } else {
                    const u32 r = (c >> 10) & 31, g = (c >> 5) & 31, b = c & 31;
                    v = 0xFF000000u | (r << 3 | r >> 2) << 16 | (g << 3 | g >> 2) << 8 | (b << 3 | b >> 2);
                }
            }
            px[size_t(y) * size_t(s.width) + size_t(x)] = v;
        }
    const size_t bytes = px.size() * 4;
    if (cs.gw == s.width && cs.gh == s.height) {
        g_dev->upload(cs.tex, 0, 0, 0, 0, s.width, s.height, px.data(), bytes);
    } else {  // upload at native size, then scale up (nearest: same look as the guest image)
        const dev::Tex st = staging(s.width, s.height);
        g_dev->upload(st, 0, 0, 0, 0, s.width, s.height, px.data(), bytes);
        // Widescreen: the guest image is the middle 4:3 part (where draws put it too); the
        // sides keep what the GPU drew there.
        const int off = (cs.gw - s.width * g_scale) / 2;
        g_dev->blit(st, 0, 0, s.width, s.height, cs.tex, off, 0, off + s.width * g_scale, cs.gh, false);
    }
    cs.ram_hash = hash_bytes(ram(s.color_base), cs.bytes());
    cs.ram_sparse = sparse_hash(ram(s.color_base), cs.bytes());
}

std::atomic<u64> g_ram_writes{0};
std::mutex g_ram_write_m;

// Store GPU pixels (BGRA8, row-major) of `cs` into guest RAM in the surface's format.
void write_ram(ColorSurface& cs, const u32* px) {
    std::lock_guard write_lock(g_ram_write_m);
    const Surface& s = cs.desc;
    {
        // Guard: a write-back must never land on the USB driver's descriptors. (Windows + OpenGL crashed
        // 4 times in the XDK USB driver following a descriptor whose next pointer read 0xFFFFFFFx --
        // what a white pixel looks like. If this triggers, the log says which surface did it.)
        const u32 lo = s.color_base & (mem::kRamSize - 1), hi = lo + u32(cs.bytes());
        if (io::ohci::overlaps_descriptors(lo, hi)) {
            static int logged = 0;
            if (logged++ < 10) {
                u32 dlo, dhi;
                io::ohci::descriptor_range(dlo, dhi);
                std::fprintf(stderr, "[gl] write-back of surface %08x (%dx%d, pitch %u, format %u%s, %zu bytes) overlaps USB "
                                     "descriptors %08x-%08x: not written\n",
                             s.color_base, s.width, s.height, s.color_pitch, s.color_fmt, s.swizzled ? ", swizzled" : "",
                             size_t(cs.bytes()), dlo, dhi);
            }
            return;
        }
    }
    if (!s.swizzled && s.color_bpp() == 4) {
        for (int y = 0; y < s.height; ++y) {
            u8* row = ram(s.color_base + u32(y) * s.color_pitch);
            const u32* src = &px[size_t(y) * size_t(s.width)];
            if (s.color_fmt == 8) {
                std::memcpy(row, src, size_t(s.width) * 4);
            } else {  // X8R8G8B8: hardware leaves the X byte as written; keep it opaque
                u32* dst = reinterpret_cast<u32*>(row);  // guest RAM rows are 4-byte aligned here
                for (int x = 0; x < s.width; ++x) dst[x] = src[x] | 0xFF000000u;
            }
        }
    } else {
        for (int y = 0; y < s.height; ++y)
            for (int x = 0; x < s.width; ++x) {
                const u32 v = px[size_t(y) * size_t(s.width) + size_t(x)];
                u8* p = color_addr(s, x, y);
                if (s.color_bpp() == 4) {
                    const u32 w = s.color_fmt == 8 ? v : (v | 0xFF000000u);
                    std::memcpy(p, &w, 4);
                } else if (s.color_fmt == 3) {
                    const u16 c = u16(((v >> 19) & 31) << 11 | ((v >> 10) & 63) << 5 | ((v >> 3) & 31));
                    std::memcpy(p, &c, 2);
                } else {
                    const u16 c = u16(0x8000 | ((v >> 19) & 31) << 10 | ((v >> 11) & 31) << 5 | ((v >> 3) & 31));
                    std::memcpy(p, &c, 2);
                }
            }
    }
    cs.ram_hash = hash_bytes(ram(s.color_base), cs.bytes());
    cs.ram_sparse = sparse_hash(ram(s.color_base), cs.bytes());
    g_ram_writes.fetch_add(1, std::memory_order_release);
    if (g_shared) {
        std::lock_guard lk(g_display_m);
        if (auto it = g_published.find(s.color_base & (mem::kRamSize - 1)); it != g_published.end() && !it->second.ram_sparse)
            it->second.ram_sparse = cs.ram_sparse ? cs.ram_sparse : 1;
    }
}

// Complete an asynchronous write-back. Returns false if not ready (non-blocking).
bool finish_readback(ColorSurface& cs, bool block) {
    if (!cs.pending) return true;
    const void* px;
    if (block) { ProfScope prof(g_prof_rb_wait); px = g_dev->read_poll(cs.read_id, true); }
    else px = g_dev->read_poll(cs.read_id, false);
    if (!px) return false;
    {
        ProfScope prof(g_prof_surf_down);
        write_ram(cs, static_cast<const u32*>(px));
    }
    g_dev->read_release(cs.read_id);
    cs.read_id = 0;
    cs.pending = false;
    return true;
}

// Start writing a GL-modified surface back to RAM without waiting for the GPU.
// The texture to read guest-size pixels from: the surface itself, or (scaled) a
// native-size copy filtered down from it.
dev::Tex native_image(const ColorSurface& cs) {
    const int w = cs.desc.width, h = cs.desc.height;
    if (cs.gw == w && cs.gh == h) return cs.tex;
    const dev::Tex st = staging(w, h);
    // Widescreen surfaces: guest RAM gets the middle 4:3 part (what the game itself
    // would have drawn; consistent with uploads).
    const int off = (cs.gw - w * g_scale) / 2;
    g_dev->blit(cs.tex, off, 0, off + w * g_scale, cs.gh, st, 0, 0, w, h, true);
    return st;
}

void start_readback(ColorSurface& cs) {
    finish_readback(cs, true);  // at most one in flight per surface
    cs.read_id = g_dev->read_start(native_image(cs), cs.desc.width, cs.desc.height);
    cs.gl_dirty = false;
    cs.pending = true;
}

// Synchronous write-back (something needs the RAM copy now).
void download_color(ColorSurface& cs) {
    finish_readback(cs, true);
    if (!cs.gl_dirty) return;
    ProfScope prof(g_prof_surf_down);
    std::vector<u32> px(size_t(cs.desc.width) * size_t(cs.desc.height));
    g_dev->read(native_image(cs), cs.desc.width, cs.desc.height, px.data());
    write_ram(cs, px.data());
    cs.gl_dirty = false;
}

// A surface GL rendered (not yet written back) whose memory the CPU has since
// overwritten -- e.g. a render target from an earlier scene now reused by the game
// as a CPU-written texture (Sofdec movie frames). The CPU data wins: reload it into
// the GL copy. Checked once per frame per surface. Returns true if reloaded.
bool reload_if_cpu_wrote(ColorSurface& cs) {
    if (cs.checked_epoch == g_epoch || !cs.gl_dirty) return false;  // clean: bind_color checks those
    if (!finish_readback(cs, false)) return false;  // RAM still being written back: try next time
    cs.checked_epoch = g_epoch;
    bool changed;
    { ProfScope prof(g_prof_rt_hash); changed = sparse_hash(ram(cs.desc.color_base), cs.bytes()) != cs.ram_sparse; }
    if (!changed) return false;
    ++g_n_up_changed;
    upload_color(cs);
    cs.gl_dirty = false;
    return true;
}

void poll_readbacks() {
    for (auto& cs : g_color)
        if (cs.pending) finish_readback(cs, false);
}

// Find (or create) the GL copy of the colour surface `s`, refreshed from RAM if
// the CPU changed it since GL last synchronised.
// `any_layout`: a clear addresses pixels, not memory layout, so it may use an
// existing copy that differs only in swizzling/pitch (HOTD3 clears its swizzled
// render targets through a linear surface description every frame).
ColorSurface& bind_color(const Surface& s, bool any_layout = false) {
    if (any_layout)
        for (auto& cs : g_color) {
            const Surface& d = cs.desc;
            if (d.color_base == s.color_base && d.width == s.width && d.height == s.height && d.color_fmt == s.color_fmt)
                return cs;
        }
    for (auto it = g_color.begin(); it != g_color.end(); ++it) {
        const Surface& d = it->desc;
        if (d.color_base != s.color_base) continue;
        if (d.width == s.width && d.height == s.height && d.color_pitch == s.color_pitch && d.color_fmt == s.color_fmt &&
            d.swizzled == s.swizzled) {
            if (it->wide != wide_surface(s)) {  // became displayed (or not): rebuild at the new width
                finish_readback(*it, true);
                if (it->gl_dirty) download_color(*it);
                g_dev->destroy_texture(it->tex);
                g_color.erase(it);
                break;
            }
            // CPU writes to a render target are detected once per frame.
            if (it->gl_dirty) reload_if_cpu_wrote(*it);
            if (!it->gl_dirty && it->checked_epoch != g_epoch) {
                it->checked_epoch = g_epoch;
                finish_readback(*it, true);
                bool changed;
                { ProfScope prof(g_prof_rt_hash); changed = hash_bytes(ram(s.color_base), it->bytes()) != it->ram_hash; }
                if (changed) { ++g_n_up_changed; upload_color(*it); }
            }
            return *it;
        }
        finish_readback(*it, true);
        if (it->gl_dirty) { ++g_n_dl_reshape; download_color(*it); }  // same address, new shape: retire the old copy
        g_dev->destroy_texture(it->tex);
        g_color.erase(it);
        break;
    }
    ColorSurface cs;
    cs.desc = s;
    cs.wide = wide_surface(s);
    cs.gw = cs.wide ? int(std::lround(s.width * g_scale / g_wide_k / 2.0)) * 2 : s.width * g_scale;
    cs.gh = s.height * g_scale;
    cs.tex = g_dev->create_texture(cs.gw, cs.gh, 1, dev::Fmt::BGRA8);
    ++g_n_up_new;
    upload_color(cs);
    g_color.push_back(cs);
    return g_color.back();
}

dev::Tex bind_zeta(const Surface& s, int gw, int gh) {
    if (!s.zeta_fmt) return {};
    for (auto& z : g_zeta)
        if (z.base == s.zeta_base && z.w == gw && z.h == gh) return z.tex;
    ZetaSurface z{s.zeta_base, gw, gh, {}, {}};
    z.tex = g_dev->create_texture(gw, gh, 1, dev::Fmt::D24S8);
    g_zeta.push_back(z);
    return z.tex;
}


// Bind the render target for `s`; returns the colour surface (nullptr if none).
ColorSurface* bind_target(const Surface& s, bool any_layout = false) {
    // (render targets: renderer-dependent memory, out of the netplay desync fingerprint)
    if (s.width > 0 && s.height > 0) {
        // (Marks are never taken back: a range marked a moment ago needn't be marked again -- per draw
        // that was ~600 page writes for a 640x480 target with depth.)
        static u32 marked[8][2];
        static unsigned next = 0;
        auto mark = [](u32 base, u32 bytes) {
            for (const auto& m : marked)
                if (m[0] == base && m[1] == bytes) return;
            det::mark_gpu(base, bytes);
            marked[next][0] = base;
            marked[next][1] = bytes;
            next = (next + 1) % 8;
        };
        mark(s.color_base, s.swizzled ? u32(s.width * s.height * s.color_bpp()) : s.color_pitch * u32(s.height));
        if (s.zeta_base) mark(s.zeta_base, s.swizzled ? u32(s.width * s.height * 4) : std::max(s.zeta_pitch, u32(s.width * 4)) * u32(s.height));
    }
    if (s.width <= 0 || s.height <= 0) return nullptr;
    ColorSurface& cs = bind_color(s, any_layout);
    const dev::Tex z = bind_zeta(s, cs.gw, cs.gh);
    g_dev->set_target(cs.tex, z, cs.gw, cs.gh);
    g_cur_zeta_tex = z;
    g_cur_wide = cs.wide ? float(g_wide_k) : 1.0f;
    g_cur_gw = cs.gw;
    g_cur_color_tex = cs.tex;
    g_cur_gh = cs.gh;
    g_cur_native_w = s.width;
    return &cs;
}

// Write back any GL-modified surface overlapping [base, base+size).
void sync_range(u32 base, u32 size) {
    for (auto& cs : g_color)
        if ((cs.gl_dirty || cs.pending) && base < cs.desc.color_base + cs.bytes() && cs.desc.color_base < base + size) {
            if (cs.gl_dirty) ++g_n_dl_sync;
            download_color(cs);
        }
}

// ================================================================ textures
struct CachedTexture {
    dev::Tex tex;
    u64 hash = 0;
    u64 epoch = ~0ull;
    bool compressed = false;  // S3TC storage (DXT uploaded as is)
    u64 changed_epoch = 0;    // last frame its content changed
    int streak = 0;           // content changes in a row, a few frames apart at most (a movie playing)
    bool movie = false;       // has played as a movie: its full-screen draws are movie frames from then on
    u64 shape = 0;            // hash of the top level alone, without the palette (the AI's targets: see ai_target_texture)
    bool title_swapped = false;  // holds a Time Attack title tile (one level), not the game's own picture
};
std::map<std::array<u32, 7>, CachedTexture> g_textures;
bool g_draw_tex0_moving = false;  // stage 0's texture changes every frame or two (movie frames)
u64 g_draw_tex0_shape = 0;        // stage 0's texture's top-level hash (CachedTexture::shape)

u32 level_bytes(const Texture& t, u32 w, u32 h) {
    switch (t.fmt) {
        case 0x0C: return std::max(1u, (w + 3) / 4) * std::max(1u, (h + 3) / 4) * 8;
        case 0x0E: case 0x0F: return std::max(1u, (w + 3) / 4) * std::max(1u, (h + 3) / 4) * 16;
        default: break;
    }
    if (t.linear) return t.pitch * h;
    u32 bpp = 4;
    switch (t.fmt) {
        case 0x00: case 0x01: case 0x0B: case 0x19: bpp = 1; break;
        case 0x02: case 0x03: case 0x04: case 0x05: case 0x1A: case 0x27: case 0x28: case 0x29: case 0x2C: case 0x32: bpp = 2; break;
        default: break;
    }
    return w * h * bpp;
}

// Distance between cube faces: one face with its whole mip chain, 128-byte aligned.
u32 cube_face_stride(const Texture& t) {
    u32 sum = 0;
    for (u32 l = 0; l < t.levels; ++l) sum += level_bytes(t, std::max(1u, t.w >> l), std::max(1u, t.h >> l));
    return (sum + 127) & ~127u;
}

// Mip levels to upload: the game's chain (stored after level 0, each level its own swizzled
// image), capped at the full chain; rect (linear) textures have none.
u32 gl_levels(const Texture& t) {
    if (t.linear) return 1;
    u32 full = 1;
    while ((std::max(t.w, t.h) >> full) != 0) ++full;
    return std::min(t.levels, full);
}

// One level's dimensions and its offset inside a face.
Texture mip_level(const Texture& t, u32 l, u32& offset) {
    offset = 0;
    for (u32 i = 0; i < l; ++i) offset += level_bytes(t, std::max(1u, t.w >> i), std::max(1u, t.h >> i));
    Texture m = t;
    m.w = std::max(1u, t.w >> l);
    m.h = std::max(1u, t.h >> l);
    m.log_w = t.log_w > l ? t.log_w - l : 0;
    m.log_h = t.log_h > l ? t.log_h - l : 0;
    return m;
}

u32 texture_bytes(const Texture& t) {
    if (t.cube) return cube_face_stride(t) * 6;
    if (t.volume) return t.w * t.h * t.d * texel_bytes(t.fmt);
    u32 off = 0;
    mip_level(t, gl_levels(t), off);
    return off;
}

// Render-to-texture: a texture that is exactly a surface the GPU rendered (same address,
// size, layout and pixel size) is sampled from the GPU copy, with no RAM round trip.
// *alpha_one: sample alpha as 1 (the surface or texture format has none).
dev::Tex alias_render_target(const Texture& t, float* wide_k, bool* alpha_one) {
    if (t.cube) return {};
    bool argb32 = false, rgb565 = false, x8 = false;
    switch (t.fmt) {
        case 0x06: case 0x12: argb32 = true; break;              // A8R8G8B8 (swizzled / linear)
        case 0x07: case 0x1E: argb32 = true; x8 = true; break;   // X8R8G8B8
        case 0x05: case 0x11: rgb565 = true; break;              // R5G6B5
        default: return {};
    }
    for (auto& cs : g_color) {
        const Surface& d = cs.desc;
        if (!(cs.gl_dirty || cs.pending) || d.color_base != t.base || u32(d.width) != t.w || u32(d.height) != t.h) continue;
        if (d.swizzled == t.linear) continue;
        if (argb32 && d.color_bpp() != 4) continue;
        if (rgb565 && d.color_fmt != 3) continue;
        if (reload_if_cpu_wrote(cs)) return {};  // RAM is current: sample it as a texture
        cs.sampled = true;
        // X8 surfaces/textures read with opaque alpha, as the RAM copy would have.
        if (alpha_one) *alpha_one = x8 || rgb565 || d.color_fmt != 8;
        if (wide_k) *wide_k = cs.wide ? float(g_wide_k) : 1.0f;
        return cs.tex;
    }
    return {};
}

// Depth read as a texture. The depth of field samples the depth buffer as a linear A8B8G8R8
// texture (one byte of depth per channel) to decide how blurred each pixel is. On the
// hardware that is just the zeta buffer's RAM; here depth stays on the GPU, so turn it into
// a colour texture holding the same bytes: the D24S8 word (z24 << 8) | stencil read as
// A8B8G8R8 gives R = stencil, G = z bits 0-7, B = z bits 8-15, A = z bits 16-23.
dev::Tex alias_zeta(const Texture& t, float* wide_k) {
    if (t.cube || !t.linear || (t.fmt != 0x3F && t.fmt != 0x3A)) return {};
    ZetaSurface* hit = nullptr;
    for (auto& z : g_zeta)
        if (z.base == t.base && z.tex && z.h == int(t.h) * g_scale && (!hit || z.w > hit->w)) hit = &z;
    if (!hit) return {};
    static dev::Program prog;
    if (!prog)
        prog = g_dev->program(
            "#version 450\n"
            "void main() {\n"
            "    vec2 p = vec2((VERTEX_ID << 1) & 2, VERTEX_ID & 2);\n"
            "    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
            "}\n",
            "#version 450\n"
            "layout(binding = 4) uniform sampler2D depthTex;\n"
            "layout(location = 0) out vec4 oColor;\n"
            "void main() {\n"
            "    uint z = uint(clamp(texelFetch(depthTex, ivec2(gl_FragCoord.xy), 0).r, 0.0, 1.0) * 16777215.0 + 0.5);\n"
            "    oColor = vec4(0.0, float(z & 255u), float((z >> 8) & 255u), float(z >> 16)) / 255.0;\n"
            "}\n");
    if (!prog) return {};
    if (!hit->as_color) hit->as_color = g_dev->create_texture(hit->w, hit->h, 1, dev::Fmt::BGRA8);
    g_dev->set_target(hit->as_color, dev::Tex{}, hit->w, hit->h);
    dev::Slice ubo;
    if (!g_dev->stream(16, g_dev->ubo_align(), ubo)) return {};
    dev::DrawCall dc;
    dc.prog = prog;
    dc.ubo0 = ubo;
    dc.tex[0] = hit->tex;
    dc.samp[0].min = dc.samp[0].mag = dev::kNearest;
    dc.samp[0].mip = dev::kMipNone;
    dc.first = 0;
    dc.count = 3;
    const bool ok = g_dev->draw(dc);
    if (g_cur_color_tex) g_dev->set_target(g_cur_color_tex, g_cur_zeta_tex, g_cur_gw, g_cur_gh);  // back to the game's target
    if (!ok) return {};
    static bool told = false;
    if (!told) {
        told = true;
        std::fprintf(stderr, "[gpu] depth buffer %08x read as a texture (%ux%u): converted on the GPU\n", t.base, t.w, t.h);
    }
    if (wide_k) *wide_k = hit->w != int(t.w) * g_scale ? float(g_wide_k) : 1.0f;
    return hit->as_color;
}

// Block-compressed formats for the Xbox DXT formats (BGRA8: none, decode on the CPU).
dev::Fmt bc_format(u32 fmt) {
    switch (fmt) {
        case 0x0C: return dev::Fmt::BC1;  // DXT1 (1-bit alpha)
        case 0x0E: return dev::Fmt::BC2;  // DXT2/3
        case 0x0F: return dev::Fmt::BC3;  // DXT4/5
        default: return dev::Fmt::BGRA8;
    }
}

// Decode one face of a texture into BGRA8 (A8R8G8B8 as a little-endian u32).
// 32-bit formats take fast paths (row copies; swizzled ones via per-axis offset
// tables); the rest go texel by texel.
void decode_texture(const Texture& t, u32* px) {
    const bool argb = t.fmt == 0x06 || t.fmt == 0x12, xrgb = t.fmt == 0x07 || t.fmt == 0x1E;
    if (argb || xrgb) {
        const u32 alpha = xrgb ? 0xFF000000u : 0;
        if (t.linear) {
            for (u32 y = 0; y < t.h; ++y) {
                const u8* row = ram(t.base + y * t.pitch);
                u32* out = px + size_t(y) * t.w;
                std::memcpy(out, row, size_t(t.w) * 4);
                if (alpha) for (u32 x = 0; x < t.w; ++x) out[x] |= alpha;
            }
        } else {
            // Swizzled offset = (bits of x) | (bits of y), interleaved: tabulate each axis.
            std::vector<u32> ox(t.w), oy(t.h);
            for (u32 x = 0; x < t.w; ++x) ox[x] = swizzle_offset(x, 0, t.log_w, t.log_h) * 4;
            for (u32 y = 0; y < t.h; ++y) oy[y] = swizzle_offset(0, y, t.log_w, t.log_h) * 4;
            const u8* base = ram(t.base);
            for (u32 y = 0; y < t.h; ++y) {
                u32* out = px + size_t(y) * t.w;
                const u8* rowb = base + oy[y];
                for (u32 x = 0; x < t.w; ++x) {
                    u32 v;
                    std::memcpy(&v, rowb + ox[x], 4);
                    out[x] = v | alpha;
                }
            }
        }
        return;
    }
    for (u32 y = 0; y < t.h; ++y)
        for (u32 x = 0; x < t.w; ++x) px[size_t(y) * t.w + x] = fetch_texel(t, x, y);
}

dev::Tex texture_for(const Texture& t, float* wide_k = nullptr, u64* content = nullptr, bool* alpha_one = nullptr) {
    if (wide_k) *wide_k = 1.0f;
    if (content) *content = 0;
    if (alpha_one) *alpha_one = false;
    if (const dev::Tex rt = alias_render_target(t, wide_k, alpha_one)) return rt;
    if (const dev::Tex zt = alias_zeta(t, wide_k)) return zt;
    const std::array<u32, 7> key{t.base, t.fmt, t.w, t.h, t.pitch, (t.linear ? 1u : 0u) | (t.cube ? 2u : 0u) | (t.levels << 4) | (t.log_d << 12),
                                 t.fmt == 0x0B ? t.palette : 0u};
    // (Draws mostly use the textures of the draws just before: a few recent keys skip the map.
    // Map nodes never move and are never erased.)
    static struct { std::array<u32, 7> key; CachedTexture* c; } recent[16];
    const unsigned slot = (t.base >> 6 ^ t.base >> 14 ^ t.w) & 15;
    if (!recent[slot].c || recent[slot].key != key) recent[slot] = {key, &g_textures[key]};
    CachedTexture& c = *recent[slot].c;
    struct Out {
        CachedTexture& c; u64* content;
        ~Out() { if (content) { *content = c.hash; g_draw_tex0_moving = c.movie; g_draw_tex0_shape = c.shape; } }
    } out{c, content};
    // Checked for changes once a guest frame -- while fast forward is held every third one: frames then
    // last 4 ms, and hashing every texture in use for each was a tenth of the GPU thread's time in the
    // chapter 1 car park (a changed texture shows at most 8 ms late).
    const u64 fresh = g_fast_hold.load(std::memory_order_relaxed) ? 2 : 0;
    if (c.tex && c.epoch != ~0ull && g_epoch - c.epoch <= fresh) return c.tex;
    const u32 bytes = texture_bytes(t);
    sync_range(t.base, bytes);  // render-to-texture: make RAM current first
    u64 h;
    {
        ProfScope prof(g_prof_tex_hash);
        h = hash_bytes(ram(t.base), bytes);
        if (t.fmt == 0x0B) h ^= hash_bytes(ram(t.palette & ~0x3Fu), 1024) * 31;
    }
    // The sunset sheet of the facility's sky (title flyover, chapter 1): its far end is plain blue, which the
    // cloud layer drawn after it is meant to cover. That layer's mesh ends at the side, so in a view wider than
    // 4:3 the blue corner showed past it as a wedge (issue #2). In widescreen the plain end fades out instead.
    // (Its own hash, so the texture is decoded again when the aspect setting changes.)
    const bool sunset_fade = h == 0x65ee154827241727ull && t.w == 256 && t.h == 256 && game_widens();
    if (sunset_fade) h ^= 1;
    // Time Attack: the rankings' TIME ATTACK RANKING title for its RANKINGS one (g_title_swaps). (Its own hash, so
    // it's uploaded again when the mode changes.)
    const TitleSwap* title_swap = nullptr;
    if ((t.fmt == 0x0C || t.fmt == 0x0E) && t.w <= 256 && t.h <= 16 && !t.cube && !t.volume && time_attack_mode() &&
        g_title_swaps_state.load(std::memory_order_acquire) == 2)
        for (const TitleSwap& s : g_title_swaps)
            if (s.fmt == t.fmt && s.w == t.w && s.h == t.h && s.from.size() <= bytes && !std::memcmp(ram(t.base), s.from.data(), s.from.size())) {
                title_swap = &s;
                h ^= 0x7173ull;
                break;
            }
    const auto fade_sunset = [&](const Texture& m, u32* p) {
        if (!sunset_fade) return;
        for (u32 y = 0; y < m.h; ++y) {
            const float v = (float(y) + 0.5f) / float(m.h);  // plain from about 0.8 down
            const float k = std::clamp((0.82f - v) / 0.14f, 0.0f, 1.0f);
            if (k >= 1.0f) continue;
            for (u32 x = 0; x < m.w; ++x) {
                u32& c4 = p[size_t(y) * m.w + x];
                c4 = (c4 & 0x00FFFFFFu) | (u32(float(c4 >> 24) * k) << 24);
            }
        }
    };
    c.epoch = g_epoch;
    if (c.tex && c.hash == h) return c.tex;
    if (c.tex) {
        // (Double-buffered movie frames, and movies at 15 fps: each buffer changes every 4-8 frames.)
        c.streak = c.changed_epoch + 12 >= g_epoch ? c.streak + 1 : 1;
        c.changed_epoch = g_epoch;
        if (c.streak >= 4 && t.w >= 512 && t.h >= 384) c.movie = true;
    }
    // A new full-screen picture the CPU writes straight into memory (linear 32-bit, 640x480): the game
    // only does that for movie frames (Sofdec), so it is a movie from its first frame. (Waiting for it
    // to change a few times left the start of each movie unzoomed for a quarter of a second.)
    if (!c.tex && t.linear && t.fmt == 0x12 && t.w == 640 && t.h == 480) c.movie = true;
    c.hash = h;
    // Some textures hash differently from one run to the next (bytes past the picture, or past a short palette,
    // that hold whatever was there before), so the AI also knows them by their top level alone.
    c.shape = t.volume || t.cube ? h : hash_bytes(ram(t.base), std::min(bytes, level_bytes(t, t.w, t.h)));
    ProfScope prof_up(g_prof_tex_upload);
    if (t.volume) {  // slices side by side (the shader filters between them)
        const u32 aw = t.w * t.d;
        if (c.tex && c.compressed) { g_dev->destroy_texture(c.tex); c.tex = {}; }
        if (!c.tex) {
            c.tex = g_dev->create_texture(int(aw), int(t.h), 1, dev::Fmt::BGRA8);
            c.compressed = false;
        }
        static int logged = 0;
        if (logged++ < 8)
            std::fprintf(stderr, "[tex] volume texture %08x %ux%ux%u fmt %02x addr %u/%u/%u border %08x\n", t.base, t.w, t.h, t.d, t.fmt, t.addr_u, t.addr_v, t.addr_p, t.border);
        std::vector<u32> px(size_t(aw) * t.h);
        for (u32 z = 0; z < t.d; ++z)
            for (u32 y = 0; y < t.h; ++y)
                for (u32 x = 0; x < t.w; ++x) px[size_t(y) * aw + z * t.w + x] = fetch_texel3(t, x, y, z);
        g_dev->upload(c.tex, 0, 0, 0, 0, int(aw), int(t.h), px.data(), px.size() * 4);
        return c.tex;
    }
    const u32 levels = gl_levels(t);
    const dev::Fmt bc = g_dev->supports_bc() ? bc_format(t.fmt) : dev::Fmt::BGRA8;
    // (One level, whatever the game's tile has: the game's copies come with a chain of mipmaps, which the title
    // pictures don't have -- with only one-level tiles swapped, the title never changed. A 256x16 tile drawn at its
    // size needs none.)
    if (title_swap) {
        // (Decoded and kept as BGRA8: the two tiles of a pair can be of different kinds, DXT1 and DXT3.)
        if (c.tex && (!c.title_swapped || c.compressed)) { g_dev->destroy_texture(c.tex); c.tex = {}; }
        if (!c.tex) c.tex = g_dev->create_texture(int(t.w), int(t.h), 1, dev::Fmt::BGRA8);
        c.compressed = false;
        c.title_swapped = true;
        const game_art::Rgba im = game_art::decode_dds(title_swap->to_dds);
        std::vector<u32> px(size_t(t.w) * t.h, 0);
        for (size_t i = 0; i < px.size() && i * 4 + 3 < im.px.size(); ++i) {
            const uint8_t* q = &im.px[i * 4];
            px[i] = u32(q[3]) << 24 | u32(q[0]) << 16 | u32(q[1]) << 8 | q[2];
        }
        g_dev->upload(c.tex, 0, 0, 0, 0, int(t.w), int(t.h), px.data(), px.size() * 4);
        return c.tex;
    }
    if (c.tex && (c.compressed != (bc != dev::Fmt::BGRA8) || c.title_swapped)) {
        g_dev->destroy_texture(c.tex);
        c.tex = {};
    }
    c.title_swapped = false;
    if (!c.tex) {
        c.tex = g_dev->create_texture(int(t.w), int(t.h), int(levels), bc, t.cube);
        c.compressed = bc != dev::Fmt::BGRA8;
    }
    const int faces = t.cube ? 6 : 1;
    const u32 stride = t.cube ? cube_face_stride(t) : 0;
    // DXT: the GPU decodes it natively; upload the blocks as they are.
    if (c.compressed) {
        for (int face = 0; face < faces; ++face)
            for (u32 l = 0; l < levels; ++l) {
                u32 off;
                const Texture m = mip_level(t, l, off);
                const u8* src = ram(t.base + u32(face) * stride + off);
                g_dev->upload(c.tex, int(l), face, 0, 0, int(m.w), int(m.h), src, level_bytes(t, m.w, m.h));
            }
        return c.tex;
    }
    std::vector<u32> px(size_t(t.w) * t.h);
    // HOTD3_DUMP_CUBES=1: write each cube map upload to work/cubes/ as a strip of its 6 faces.
    static const bool dump_cubes = std::getenv("HOTD3_DUMP_CUBES") != nullptr;
    std::vector<u32> strip;
    if (t.cube && dump_cubes) strip.resize(size_t(t.w) * 6 * t.h);
    for (int face = 0; face < faces; ++face) {  // +X -X +Y -Y +Z -Z, as in GL
        Texture ft = t;
        ft.base = t.base + u32(face) * stride;
        for (u32 l = 1; l < levels; ++l) {  // smaller levels first; level 0 below reuses px
            u32 off;
            Texture m = mip_level(ft, l, off);
            m.base = ft.base + off;
            decode_texture(m, px.data());
            fade_sunset(m, px.data());
            g_dev->upload(c.tex, int(l), face, 0, 0, int(m.w), int(m.h), px.data(), size_t(m.w) * m.h * 4);
        }
        decode_texture(ft, px.data());
        fade_sunset(ft, px.data());
        if (!strip.empty())
            for (u32 y = 0; y < t.h; ++y)
                std::memcpy(&strip[size_t(y) * t.w * 6 + size_t(face) * t.w], &px[size_t(y) * t.w], t.w * 4);
        g_dev->upload(c.tex, 0, face, 0, 0, int(t.w), int(t.h), px.data(), px.size() * 4);
    }
    if (!strip.empty()) {
        static int n = 0;
        std::filesystem::create_directories("work/cubes");
        char name[96];
        std::snprintf(name, sizeof name, "work/cubes/cube_%03d_%08x_fmt%02x_%ux%u.ppm", n++, t.base, t.fmt, t.w, t.h);
        if (std::FILE* f = std::fopen(name, "wb")) {
            std::fprintf(f, "P6\n%u %u\n255\n", t.w * 6, t.h);
            for (u32 v : strip) { const u8 rgb[3] = {u8(v >> 16), u8(v >> 8), u8(v)}; std::fwrite(rgb, 1, 3, f); }
            std::fclose(f);
        }
    }
    return c.tex;
}

u8 dev_wrap(u32 mode) {
    switch (mode) {
        case 1: return dev::kRepeat;
        case 2: return dev::kMirror;
        case 4: return dev::kClampBorder;
        default: return dev::kClampEdge;
    }
}

// ================================================================ shaders
// Resources shared by every generated program (same bindings in the Vulkan backend):
// binding 0 the per-draw block below, 1 the vertex stage's block (fixed-function state or
// vertex-program constants), 3 the widescreen HUD sides, 4-7 2D textures, 8-11 cube maps.
// Varyings have fixed locations so any vertex shader pairs with any fragment shader.
const char* const kDrawBlock = R"(layout(std140, binding = 0) uniform Draw {
    vec4 uC0[8], uC1[8];    // combiner constants per stage
    vec4 uFC0, uFC1, uFogColor;
    vec4 uBumpMat[4];
    vec4 uTexScale[4];      // .xy: texture coordinate scale (rect textures use texels)
    vec4 uTexWide;          // per stage: a widened target's 4:3 share of its width (1: normal)
    vec4 uBumpScale, uBumpOffset;
    vec4 uClipX;            // .xy: the 4:3 part, framebuffer x range
    float uAlphaRef, uFogEnable, uPointSize;
    // Widescreen: uWide is the 4:3 picture's share of the target's width (1: off): the
    // draw keeps its shape in the middle. -1: a full-screen 2D draw, stretched to the full
    // width (vFull tells texture lookups to read whole widened targets).
    float uWide;
    float uWideShift;       // 1: HUD pieces move out (per-vertex side in hudSide[])
    int uHudBase;           // hudSide index = vertex index - uHudBase
    float uPointScale;      // render scale for point sizes a vertex program writes (oPts)
    float uDepthSlope;      // w-buffered draws: polygon offset's slope factor (uClipX.z: 1/depth max, .w: offset)
    float uShiftY;          // zoomed cutscenes: a character profile moved up or down into a corner (clip space, times w)
};
)";
const char* const kVsCommon = R"(layout(std430, binding = 3) readonly buffer HudSides { float hudSide[]; };
layout(location = 0) out vec4 vD0;
layout(location = 1) out vec4 vD1;
layout(location = 2) out vec4 vT0;
layout(location = 3) out vec4 vT1;
layout(location = 4) out vec4 vT2;
layout(location = 5) out vec4 vT3;
layout(location = 6) out vec4 vB0;
layout(location = 7) out vec4 vB1;
layout(location = 8) out float vFog;
layout(location = 9) out float vFull;
layout(location = 10) out float vClip;  // 1: keep inside the 4:3 part (hudSide 2: shot sparks batched with HUD pieces)
vec4 widen(vec4 c) {
    vFull = uWide < 0.0 ? 1.0 : 0.0;
    vClip = 0.0;
    c.y += uShiftY * c.w;
    if (uWide > 0.0 && uWide < 1.0) {
        // 3: a 3D draw the game's widened projection narrowed already (4: and a HUD piece).
        if (uWideShift > 2.5) {
            if (uWideShift > 3.5) { float s = hudSide[VERTEX_ID - uHudBase]; if (s < 1.5) c.x += s * (1.0 - uWide) * c.w; }
            return c;
        }
        float hs = uWideShift > 0.5 ? hudSide[VERTEX_ID - uHudBase] : 0.0;  // VERTEX_ID: defined by the device
        if (uWideShift > 1.5) { c.y = c.y / uWide; return c; }  // movie zoomed to fill the width (top/bottom cut)
        // Pieces that stay in the middle (hs 0) are kept inside the 4:3 part too, as the original
        // screen edge did (the subtitles' shadow strip runs past it on both sides).
        if (hs > 1.5 || (uWideShift > 0.5 && hs == 0.0)) { vClip = 1.0; hs = 0.0; }
        c.x = c.x * uWide + hs * (1.0 - uWide) * c.w;
    }
    return c;
}
)";
const std::string kVertexShader = std::string("#version 450\n") + R"(layout(location = 0) in vec4 aPos;
layout(location = 1) in vec4 aD0;
layout(location = 2) in vec4 aD1;
layout(location = 3) in vec4 aT0;
layout(location = 4) in vec4 aT1;
layout(location = 5) in vec4 aT2;
layout(location = 6) in vec4 aT3;
layout(location = 7) in float aFog;
)" + kDrawBlock + kVsCommon + R"(void main() {
    gl_Position = widen(aPos);
    gl_PointSize = uPointSize;
    vB0 = aD0; vB1 = aD1;
    vD0 = aD0; vD1 = aD1; vT0 = aT0; vT1 = aT1; vT2 = aT2; vT3 = aT3; vFog = aFog;
}
)";

// Combiner input (register byte) as GLSL: rgb (vec3) or alpha (float).
std::string input_rgb(u32 in) {
    const std::string reg = "R[" + std::to_string(in & 0xF) + "]";
    const std::string v = (in & 0x10) ? "vec3(" + reg + ".a)" : reg + ".rgb";
    switch ((in >> 5) & 7) {
        case 0: return "max(" + v + ", 0.0)";
        case 1: return "(1.0 - clamp(" + v + ", 0.0, 1.0))";
        case 2: return "(2.0 * max(" + v + ", 0.0) - 1.0)";
        case 3: return "(1.0 - 2.0 * max(" + v + ", 0.0))";
        case 4: return "(max(" + v + ", 0.0) - 0.5)";
        case 5: return "(0.5 - max(" + v + ", 0.0))";
        case 6: return v;
        default: return "(-" + v + ")";
    }
}
std::string input_alpha(u32 in) {
    const std::string reg = "R[" + std::to_string(in & 0xF) + "]";
    const std::string v = (in & 0x10) ? reg + ".a" : reg + ".b";
    switch ((in >> 5) & 7) {
        case 0: return "max(" + v + ", 0.0)";
        case 1: return "(1.0 - clamp(" + v + ", 0.0, 1.0))";
        case 2: return "(2.0 * max(" + v + ", 0.0) - 1.0)";
        case 3: return "(1.0 - 2.0 * max(" + v + ", 0.0))";
        case 4: return "(max(" + v + ", 0.0) - 0.5)";
        case 5: return "(0.5 - max(" + v + ", 0.0))";
        case 6: return v;
        default: return "(-" + v + ")";
    }
}
std::string out_map(const std::string& x, u32 m) {
    switch (m) {
        case 0x08: return "(" + x + " - 0.5)";
        case 0x10: return "(" + x + " * 2.0)";
        case 0x18: return "((" + x + " - 0.5) * 2.0)";
        case 0x20: return "(" + x + " * 4.0)";
        case 0x30: return "(" + x + " * 0.5)";
        default: return x;
    }
}

struct ShaderKey {
    std::vector<u32> words;
    bool operator<(const ShaderKey& o) const { return words < o.words; }
    bool operator==(const ShaderKey& o) const { return words == o.words; }
};
struct ShaderKeyHash {
    size_t operator()(const ShaderKey& k) const {
        u64 h = 0x9E3779B97F4A7C15ull;
        for (u32 w : k.words) h = (h ^ w) * 0x100000001B3ull;
        return size_t(h ^ (h >> 29));
    }
};

void make_key_into(ShaderKey& k, const DrawState& d);
ShaderKey make_key(const DrawState& d) {
    ShaderKey k;
    make_key_into(k, d);
    return k;
}
// (Fills k.words after what is already there: callers reuse one buffer per draw.)
void make_key_into(ShaderKey& k, const DrawState& d) {
    for (int i = 0; i < 4; ++i)
        k.words.push_back(((d.stage_modes >> (5 * i)) & 0x1F) | ((i < d.tex_used && d.tex[i].enabled) ? 0x100u : 0u) |
                          ((i < d.tex_used && d.tex[i].enabled && d.tex[i].cube) ? 0x200u : 0u) |
                          // volume: log2 of its depth, and whether s/t/r wrap (else clamp)
                          ((i < d.tex_used && d.tex[i].enabled && d.tex[i].volume)
                               ? (d.tex[i].log_d << 12) | (d.tex[i].addr_u == 1 ? 0x10000u : 0u) |
                                     (d.tex[i].addr_v == 1 ? 0x20000u : 0u) | (d.tex[i].addr_p == 1 ? 0x40000u : 0u) |
                                     // border addressing per axis (outside the cone = border colour)
                                     (d.tex[i].addr_u == 4 ? 0x80000u : 0u) | (d.tex[i].addr_v == 4 ? 0x100000u : 0u) |
                                     (d.tex[i].addr_p == 4 ? 0x200000u : 0u) |
                                     (argb(d.tex[i].border)[0] > 0.5f ? 0x400000u : 0u) |
                                     (argb(d.tex[i].border)[3] > 0.5f ? 0x800000u : 0u)
                               : 0u));
    k.words.push_back(d.comb.stages | (d.comb.mux_msb ? 0x100u : 0u) | (d.alpha_test ? 0x1000u | (d.alpha_func << 16) : 0u) |
                      (d.w_buffer ? 0x40000000u : 0u));
    for (u32 s = 0; s < d.comb.stages; ++s) {
        k.words.push_back(d.comb.st[s].ci);
        k.words.push_back(d.comb.st[s].ai);
        k.words.push_back(d.comb.st[s].co);
        k.words.push_back(d.comb.st[s].ao);
    }
    k.words.push_back(d.comb.final ? d.comb.f0 : 0);
    k.words.push_back(d.comb.final ? d.comb.f1 : 0);
    k.words.push_back(d.comb.final ? 1 : 0);
    k.words.push_back(d.point_sprite ? 1 : 0);
    k.words.push_back(d.dot_mapping | d.other_stage_input);
    k.words.push_back(d.gpu_two_sided ? 1 : 0);
}

// Per draw, the program lookups built new keys (heap vectors) and hashed them into the maps: a few
// microseconds a draw, hundreds of draws a frame. Consecutive draws mostly use the same program, so
// the last key and its map entry are kept, and the key buffers are reused. (The maps never drop entries.)
template <class V>
struct LastLookup {
    ShaderKey key;
    V* value = nullptr;
    V& get(std::unordered_map<ShaderKey, V, ShaderKeyHash>& map, const ShaderKey& k) {
        if (value && k.words == key.words) return *value;
        key.words = k.words;
        value = &map[k];
        return *value;
    }
};

std::string fragment_source(const ShaderKey& key, const DrawState& d) {
    std::string s = std::string("#version 450\n") + kDrawBlock + R"(layout(location = 0) in vec4 vD0;
layout(location = 1) in vec4 vD1;
layout(location = 2) in vec4 vT0;
layout(location = 3) in vec4 vT1;
layout(location = 4) in vec4 vT2;
layout(location = 5) in vec4 vT3;
layout(location = 6) in vec4 vB0;
layout(location = 7) in vec4 vB1;
layout(location = 8) in float vFog;
layout(location = 9) in float vFull;
layout(location = 10) in float vClip;
layout(binding = 4) uniform sampler2D uTex0;
layout(binding = 5) uniform sampler2D uTex1;
layout(binding = 6) uniform sampler2D uTex2;
layout(binding = 7) uniform sampler2D uTex3;
layout(binding = 8) uniform samplerCube uCube0;
layout(binding = 9) uniform samplerCube uCube1;
layout(binding = 10) uniform samplerCube uCube2;
layout(binding = 11) uniform samplerCube uCube3;
// Widescreen: a widened render target sampled by anything but full-screen 2D is read
// from its middle 4:3 part (uTexWide: that part's share of the width, 1 = normal).
vec2 wuv(vec2 uv, int i) {
    float k = uTexWide[i];
    if (k < 1.0 && vFull < 0.5) uv.x = 0.5 + (uv.x - 0.5) * k;
    return uv;
}
// Signed texel components stored as unsigned bytes (texture shader helpers).
float sign1(float x) { return (x * 255.0 - 128.0) / 127.0; }
float sign2(float x) { x *= 255.0; return x >= 128.0 ? (x - 255.5) / 127.5 : (x + 0.5) / 127.5; }
float sign3(float x) { x *= 255.0; return x >= 128.0 ? (x - 256.0) / 127.0 : x / 127.0; }
layout(location = 0) out vec4 fragColor;
void main() {
    if (vClip > 0.5 && (gl_FragCoord.x < uClipX.x || gl_FragCoord.x > uClipX.y)) discard;
    vec4 R[16];
    for (int i = 0; i < 16; ++i) R[i] = vec4(0.0);
    vec4 T[4] = vec4[4](vT0, vT1, vT2, vT3);
    float dots[4] = float[4](0.0, 0.0, 0.0, 0.0);
)";
    if (d.point_sprite) s += "    T[3] = vec4(gl_PointCoord, 1.0, 1.0);\n";
    for (int i = 0; i < 4; ++i) {
        const u32 mode = key.words[size_t(i)] & 0x1F;
        const bool has_tex = key.words[size_t(i)] & 0x100;
        const std::string I = std::to_string(i);
        // Texture-shader stages that read another stage's texel.
        const u32 dm = i >= 1 ? (d.dot_mapping >> (4 * (i - 1))) & 0xF : 0;  // stage i's dot mapping
        const int in = i == 1 ? 0 : i == 2 ? int((d.other_stage_input >> 16) & 0xF) : int((d.other_stage_input >> 20) & 0xF);
        const std::string RI = "R[" + std::to_string(8 + i) + "]", RIN = "R[" + std::to_string(8 + in) + "]";
        auto dotmap = [&](const std::string& c) -> std::string {
            switch (dm) {
                case 1: return "vec3(sign1(" + c + ".r), sign1(" + c + ".g), sign1(" + c + ".b))";
                case 2: return "vec3(sign2(" + c + ".r), sign2(" + c + ".g), sign2(" + c + ".b))";
                case 3: return "vec3(sign3(" + c + ".r), sign3(" + c + ".g), sign3(" + c + ".b))";
                default: return c + ".rgb";  // 0: 0..1 (HILO modes approximated the same way)
            }
        };
        if (i >= 1 && (mode == 6 || mode == 7)) {  // BUMPENVMAP(_LUM): offset by the transformed (du, dv)
            s += "    { vec4 src = " + RIN + "; vec2 dsdt = mat2(uBumpMat[" + I + "].xy, uBumpMat[" + I +
                 "].zw) * vec2(sign3(src.b), sign3(src.g));\n";
            if (has_tex)
                s += "      " + RI + " = texture(uTex" + I + ", wuv((T[" + I + "].xy + dsdt) * uTexScale[" + I + "].xy, " + I + "));\n";
            if (mode == 7) s += "      " + RI + " *= uBumpScale[" + I + "] * src.r + uBumpOffset[" + I + "];\n";
            s += "    }\n";
            continue;
        }
        if (i >= 1 && (mode == 0x11 || mode == 0x0A || mode == 0x0C)) {  // DOT_PRODUCT / DOT_ZW / DOT_RFLCT_SPEC
            s += "    dots[" + I + "] = dot(T[" + I + "].xyz, " + dotmap(RIN) + ");\n";
            s += "    " + RI + " = vec4(0.0);\n";
            if (mode == 0x0C && i == 3 && has_tex) {  // reflect the eye vector about the bumped normal
                s += "    { vec3 n = vec3(dots[1], dots[2], dots[3]); vec3 e = vec3(T[1].w, T[2].w, T[3].w);\n"
                     "      vec3 rv = 2.0 * n * dot(n, e) / max(dot(n, n), 1e-20) - e;\n";
                s += (key.words[size_t(i)] & 0x200) ? "      " + RI + " = texture(uCube3, rv); }\n"
                                                    : "      " + RI + " = texture(uTex3, rv.xy * 0.5 + 0.5); }\n";
            }
            continue;
        }
        if (mode == 4) s += "    R[" + std::to_string(8 + i) + "] = clamp(T[" + I + "], 0.0, 1.0);\n";
        else if (mode && has_tex && (key.words[size_t(i)] & 0x200))  // cube map: direction lookup
            s += "    R[" + std::to_string(8 + i) + "] = texture(uCube" + I + ", T[" + I + "].xyz);\n";
        else if (mode && has_tex && ((key.words[size_t(i)] >> 12) & 0xF)) {
            // Volume texture (the flashlight's and the lamps' light cones): slices side by side in a
            // 2D texture; the lookup clamps or wraps inside a slice and blends the two nearest slices.
            // Sampled at level 0 with no derivatives: where the slice changes between two pixels the
            // atlas coordinate jumps, and anisotropic filtering then smeared whole rows of slices
            // into thin lines across the lit walls.
            const u32 w = key.words[size_t(i)];
            const std::string D = std::to_string(1u << ((w >> 12) & 0xF)) + ".0";
            const std::string q = (mode == 1 || mode == 2) ? "(T[" + I + "].w != 0.0 ? T[" + I + "].w : 1.0)" : "1.0";
            auto axis = [](const std::string& v, bool wrap) { return wrap ? "fract(" + v + ")" : "clamp(" + v + ", 0.0, 1.0)"; };
            s += "    { vec3 c = T[" + I + "].xyz / " + q + "; vec2 ts = vec2(textureSize(uTex" + I + ", 0)); float D = " + D + ";\n";
            s += "      vec2 uv = vec2(" + axis("c.x", w & 0x10000) + ", " + axis("c.y", w & 0x20000) + ");\n";
            s += "      vec2 hp = 0.5 / vec2(ts.x / D, ts.y); uv = clamp(uv, hp, 1.0 - hp);\n";
            s += "      float z = " + axis("c.z", w & 0x40000) + " * D - 0.5; float z0 = floor(z); float fz = z - z0;\n";
            if (w & 0x40000)
                s += "      float s0 = mod(z0, D), s1 = mod(z0 + 1.0, D);\n";
            else
                s += "      float s0 = clamp(z0, 0.0, D - 1.0), s1 = clamp(z0 + 1.0, 0.0, D - 1.0);\n";
            s += "      R[" + std::to_string(8 + i) + "] = mix(textureLod(uTex" + I + ", vec2((s0 + uv.x) / D, uv.y), 0.0), textureLod(uTex" + I +
                 ", vec2((s1 + uv.x) / D, uv.y), 0.0), fz);\n";
            // Border addressing: outside the texture (and behind the projector) is the border
            // colour. Clamping there smeared the cone's edge texels into streaks across the room.
            std::string out;
            if (w & 0x80000) out += " || c.x < 0.0 || c.x > 1.0";
            if (w & 0x100000) out += " || c.y < 0.0 || c.y > 1.0";
            if (w & 0x200000) out += " || c.z < 0.0 || c.z > 1.0";
            if (!out.empty()) {
                const std::string bc = std::string("vec4(") + ((w & 0x400000) ? "1.0, 1.0, 1.0, " : "0.0, 0.0, 0.0, ") + ((w & 0x800000) ? "1.0)" : "0.0)");
                s += "      if (" + q + " < 0.0" + out + ") R[" + std::to_string(8 + i) + "] = " + bc + ";\n";
            }
            s += "    }\n";
        }
        else if (mode && has_tex) {
            const std::string q = (mode == 1 || mode == 2) ? "(T[" + I + "].w != 0.0 ? T[" + I + "].w : 1.0)" : "1.0";
            s += "    R[" + std::to_string(8 + i) + "] = texture(uTex" + I + ", wuv(T[" + I + "].xy / " + q + " * uTexScale[" + I + "].xy, " + I + "));\n";
        }
    }
    s += R"(    R[3] = vec4(uFogColor.rgb, uFogEnable > 0.5 ? clamp(vFog, 0.0, 1.0) : 1.0);
    R[4] = vD0;
    R[5] = vD1;
)";
    if (d.gpu_two_sided) s += "    if (!gl_FrontFacing) { R[4] = vB0; R[5] = vB1; }\n";
    s += R"(
    R[12].a = R[8].a;
)";
    for (u32 st = 0; st < d.comb.stages; ++st) {
        const auto& c = d.comb.st[st];
        const std::string S = std::to_string(st);
        const u32 cf = c.co >> 12, af = c.ao >> 12;
        s += "    {\n        R[1] = uC0[" + S + "]; R[2] = uC1[" + S + "];\n";
        s += "        vec3 A = " + input_rgb(c.ci >> 24) + ", B = " + input_rgb((c.ci >> 16) & 0xFF) + ", C = " +
             input_rgb((c.ci >> 8) & 0xFF) + ", D = " + input_rgb(c.ci & 0xFF) + ";\n";
        s += std::string("        vec3 ab = ") + ((cf & 2) ? "vec3(dot(A, B))" : "A * B") + ";\n";
        s += std::string("        vec3 cd = ") + ((cf & 1) ? "vec3(dot(C, D))" : "C * D") + ";\n";
        s += std::string("        bool mux = ") +
             (d.comb.mux_msb ? "R[12].a >= 0.5" : "(int(floor(R[12].a * 255.0 + 0.5)) & 1) != 0") + ";\n";
        s += std::string("        vec3 sum = ") + ((cf & 4) ? "(mux ? cd : ab)" : "ab + cd") + ";\n";
        s += "        float aA = " + input_alpha(c.ai >> 24) + ", aB = " + input_alpha((c.ai >> 16) & 0xFF) + ", aC = " +
             input_alpha((c.ai >> 8) & 0xFF) + ", aD = " + input_alpha(c.ai & 0xFF) + ";\n";
        s += std::string("        float aab = aA * aB, acd = aC * aD, asum = ") + ((af & 4) ? "(mux ? acd : aab)" : "aab + acd") + ";\n";
        auto wr_rgb = [&](u32 reg, const char* v, bool b2a) {
            if (!reg) return;
            const std::string R = "R[" + std::to_string(reg) + "]";
            s += "        " + R + ".rgb = clamp(" + out_map(v, cf & 0x38) + ", -1.0, 1.0);\n";
            if (b2a) s += "        " + R + ".a = " + R + ".b;\n";
        };
        auto wr_a = [&](u32 reg, const char* v) {
            if (reg) s += "        R[" + std::to_string(reg) + "].a = clamp(" + out_map(v, af & 0x38) + ", -1.0, 1.0);\n";
        };
        wr_rgb(c.co & 0xF, "cd", cf & 0x40);
        wr_rgb((c.co >> 4) & 0xF, "ab", cf & 0x80);
        wr_rgb((c.co >> 8) & 0xF, "sum", false);
        if (!(cf & 0x40)) wr_a(c.ao & 0xF, "acd");
        if (!(cf & 0x80)) wr_a((c.ao >> 4) & 0xF, "aab");
        wr_a((c.ao >> 8) & 0xF, "asum");
        s += "    }\n";
    }
    if (d.comb.final) {
        const u32 f0 = d.comb.f0, f1 = d.comb.f1, flags = f1 & 0xFF;
        s += "    R[1] = uFC0; R[2] = uFC1;\n";
        s += "    R[15] = vec4(" + input_rgb(f1 >> 24) + " * " + input_rgb((f1 >> 16) & 0xFF) + ", 0.0);\n";
        s += std::string("    { vec3 v1 = ") + ((flags & 0x40) ? "1.0 - R[5].rgb" : "R[5].rgb") + ", r0 = " +
             ((flags & 0x20) ? "1.0 - R[12].rgb" : "R[12].rgb") + "; vec3 su = v1 + r0; " +
             ((flags & 0x80) ? "su = min(su, vec3(1.0)); " : "") + "R[14] = vec4(su, 0.0); }\n";
        s += "    vec3 fA = " + input_rgb(f0 >> 24) + ", fB = " + input_rgb((f0 >> 16) & 0xFF) + ", fC = " +
             input_rgb((f0 >> 8) & 0xFF) + ", fD = " + input_rgb(f0 & 0xFF) + ";\n";
        s += "    vec4 outc = vec4(clamp(fA * fB + (1.0 - fA) * fC + fD, 0.0, 1.0), clamp(" + input_alpha((f1 >> 8) & 0xFF) +
             ", 0.0, 1.0));\n";
    } else {
        s += "    vec4 outc = R[12];\n";
    }
    if (d.alpha_test) {
        static const char* ops[] = {"false", "a < uAlphaRef", "a == uAlphaRef", "a <= uAlphaRef",
                                    "a > uAlphaRef", "a != uAlphaRef", "a >= uAlphaRef", "true"};
        s += "    { float a = floor(clamp(outc.a, 0.0, 1.0) * 255.0 + 0.5) / 255.0; if (!(" +
             std::string(ops[d.alpha_func & 7]) + ")) discard; }\n";
    }
    s += "    fragColor = clamp(outc, 0.0, 1.0);\n";
    // W-buffer: the depth is the pixel's w (1 / gl_FragCoord.w: clip w is the NV2A's w), in depth
    // buffer units, with the polygon offset added here (the GPU's depth bias doesn't apply to it).
    if (key.words[4] & 0x40000000u)
        s += R"(    { float wz = 1.0 / gl_FragCoord.w;
      float sl = max(abs(dFdx(wz)), abs(dFdy(wz)));
      wz = wz > 0.0 ? wz + uClipX.w + uDepthSlope * sl : 1e30;
      gl_FragDepth = clamp(floor(wz) * uClipX.z, 0.0, 1.0); }
)";
    s += "}\n";
    return s;
}

// Programs by structural state (the device caches them by source too).
std::unordered_map<ShaderKey, dev::Program, ShaderKeyHash> g_programs;

dev::Program program_for(const DrawState& d) {
    const ShaderKey key = make_key(d);
    dev::Program& p = g_programs[key];
    if (!p) p = g_dev->program(kVertexShader, fragment_source(key, d));
    return p;
}

// The per-draw uniform block (kDrawBlock, std140).
struct DrawUbo {
    float c0[8][4], c1[8][4];
    float fc0[4], fc1[4], fog_color[4];
    float bump_mat[4][4];
    float tex_scale[4][4];
    float tex_wide[4];
    float bump_scale[4], bump_offset[4];
    float clip_x[4];
    float alpha_ref, fog_enable, point_size, wide;
    float wide_shift;
    int32_t hud_base;
    float point_scale;
    float depth_slope;
    float shift_y, pad_y[3];
};
static_assert(sizeof(DrawUbo) == 544, "std140 layout of Draw");
DrawUbo g_draw_ubo;  // filled by setup_draw; hud_base completed by the draw

struct GpuVertex {
    float pos[4], d0[4], d1[4], t[4][4], fog;
};


}  // namespace

bool init() {
    const char* r = std::getenv("HOTD3_RENDERER");
    if (r && std::string(r) == "vulkan") {
        g_dev = dev::create_vulkan_device();
        if (!g_dev) std::fprintf(stderr, "[gpu] Vulkan unavailable: using OpenGL\n");
    }
    if (!g_dev) {
        if (!dev::gl::create_context()) {
            std::fprintf(stderr, "[gl] no OpenGL 4.5 context available\n");
            return false;
        }
        g_dev = dev::create_gl_device();
        g_shared = dev::gl::shared();
    } else {
#ifdef HOTD3_HAVE_VULKAN
        g_shared = vkp::active();  // the window presents device textures directly
#endif
    }
    g_active = true;
    return true;
}

bool active() { return g_active; }

void run_depth_probe();
void clear(const Surface& s, u32 flags, u32 rect_h, u32 rect_v, u32 color, u32 zs) {
    poll_readbacks();
    ColorSurface* cs = bind_target(s, true);
    if (!cs) return;
    const int x0 = int(rect_h & 0xFFF), x1 = int((rect_h >> 16) & 0xFFF);
    const int y0 = int(rect_v & 0xFFF), y1 = int((rect_v >> 16) & 0xFFF);
    int sx, sw;
    if (!cs->wide) {
        sx = x0 * g_scale;
        sw = (x1 - x0 + 1) * g_scale;
    } else if (x0 <= 0 && x1 >= s.width - 1) {  // full width: the whole wide surface
        sx = 0;
        sw = cs->gw;
    } else {  // part of the 4:3 picture, which sits in the middle
        const int off = (cs->gw - s.width * g_scale) / 2;
        sx = off + x0 * g_scale;
        sw = (x1 - x0 + 1) * g_scale;
    }
    const bool do_color = flags & 0xF0;
    const bool has_alpha = s.color_fmt == 8;  // no alpha channel: alpha stays 1 (see setup_draw)
    const u8 mask = u8((flags & 0x40 ? 1 : 0) | (flags & 0x20 ? 2 : 0) | (flags & 0x10 ? 4 : 0) |
                       (has_alpha ? (flags & 0x80 ? 8 : 0) : 8));
    const float rgba[4] = {((color >> 16) & 0xFF) / 255.0f, ((color >> 8) & 0xFF) / 255.0f, (color & 0xFF) / 255.0f,
                           has_alpha ? (color >> 24) / 255.0f : 1.0f};
    const bool do_depth = (flags & 1) && s.zeta_fmt;
    const bool do_stencil = (flags & 2) && s.zeta_fmt == 2;
    const float z = s.zeta_fmt == 1 ? float((zs & 0xFFFF) / 65535.0) : float((zs >> 8) / 16777215.0);
    if (do_color) cs->gl_dirty = true;
    g_dev->clear(sx, y0 * g_scale, sw, (y1 - y0 + 1) * g_scale, do_color, mask, rgba, do_depth, z, do_stencil, u8(zs & 0xFF));
}

// ---------------------------------------------------------------- widescreen HUD
// HUD panels move out to the edges of a widescreen picture (keeping their shape);
// everything else -- the crosshair, enemy markers, score popups, shootable menu items --
// stays where the game put it, so aim and what it shows keep matching. Elements
// drawn with the HUD's textures move out to the edge on their side of the screen
// (player 1 left, player 2 right). HOTD3_WIDE_HUD=0 keeps the HUD in the 4:3 part.
bool g_wide_hud = true;

// The gameplay HUD's textures, by content (hash_bytes of the texture data: game data,
// the same every run). Only these move: shootable menu items (name entry), banners,
// popups and the crosshair use other textures and stay where the game hit-tests them.
constexpr u64 kHudTextures[] = {
    0x015263d3d78cc80aull,  // panel atlas (badges, bars, ammo gauge, weapon panel)
    0xf80c121fe47f2e37ull,  // level / lives digits
    0x036c40758a50879bull,  // score digits
    0xcde6b4b6c95f6c73ull,  // ammo digits
    0x2f811f12202e0fabull,  // ammo gauge bullets
};
bool hud_texture(u64 content) {
    for (u64 h : kHudTextures)
        if (h == content) return true;
    return false;
}

// HUD pieces are decided per connected element across the whole frame: triangles drawn
// with HUD textures side by side in a row at a similar height (letters of a text, often
// separate draws) form one element, which moves only if all of it lies
// in a single zone, so text crossing a zone border stays whole. Elements are grouped at
// the end of each frame and the result is used for the next (HUD and text are static);
// a piece not seen in the last frame uses its own zone test meanwhile.
struct TriBox { float x0, y0, x1, y1, u0 = 0, v0 = 0, u1 = 0, v1 = 0; bool text = false; bool hudl = false; u32 target = 0; };  // target: the picture it's drawn to; text: on the text layer (w 0.1001); hudl: on the HUD layer (w 560.54)
int zone_side(float x0, float y0, float x1, float y1);
// Centred HUD areas (box, last frame seen): see close_hud_frame.
std::vector<std::pair<TriBox, u64>> g_hud_center;
bool in_centre_area(const TriBox& b) {
    for (const auto& [c, ep] : g_hud_center)
        if (ep + 2 >= g_epoch && b.x0 >= c.x0 - 8 && b.x1 <= c.x1 + 8 && b.y0 >= c.y0 - 4 && b.y1 <= c.y1 + 4) return true;
    return false;
}
using BoxKey = std::array<int, 4>;
BoxKey box_key(const TriBox& b) { return {int(std::lround(b.x0)), int(std::lround(b.y0)), int(std::lround(b.x1)), int(std::lround(b.y1))}; }
std::vector<TriBox> g_hud_frame_tris;   // this frame's HUD triangles
std::map<BoxKey, int> g_hud_prev_side;  // decision per triangle position (remembered)
// Last frame's pieces and their elements' decisions: a piece that moved or grew a little since
// (popups rising, zooming or fading in: BONUS LIFE, SCORE +300) takes its nearest one's.
std::vector<std::pair<TriBox, int>> g_hud_prev_list;
int hud_near_side(const TriBox& b) {
    const float w = b.x1 - b.x0, h = b.y1 - b.y0, cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
    float best = 1e30f;
    int side = 0;
    bool found = false;
    for (const auto& [p, sd] : g_hud_prev_list) {
        const float pw = p.x1 - p.x0, ph = p.y1 - p.y0;
        if (std::fabs(pw - w) > 0.3f * std::max(w, pw) + 2.0f || std::fabs(ph - h) > 0.3f * std::max(h, ph) + 2.0f) continue;
        const float dx = (p.x0 + p.x1) / 2 - cx, dy = (p.y0 + p.y1) / 2 - cy, d2 = dx * dx + dy * dy;
        if (d2 < 24.0f * 24.0f && d2 < best) { best = d2; side = sd; found = true; }
    }
    return found ? side : 99;
}
u64 g_hud_frame = ~0ull;

struct Steady { u64 last = 0; int count = 0; };
std::map<BoxKey, Steady> g_hud_steady;  // element box -> consecutive frames seen
std::map<BoxKey, u64> g_hud_areas;      // established HUD element boxes -> last frame seen steady
// An element belongs to a HUD area if it overlaps one and has about the same size as
// the steady element that established it (the ammo gauge sliding during a reload keeps
// its size; a shot spark landing on a panel does not).
bool in_hud_area(const TriBox& b, bool size_match = true) {
    constexpr float pad = 8;
    const float w = b.x1 - b.x0, h = b.y1 - b.y0;
    for (const auto& [k, last] : g_hud_areas) {
        if (!(b.x0 < float(k[2]) + pad && b.x1 > float(k[0]) - pad && b.y0 < float(k[3]) + pad && b.y1 > float(k[1]) - pad)) continue;
        if (!size_match) return true;
        const float kw = float(k[2] - k[0]), kh = float(k[3] - k[1]);
        if (w >= 0.6f * kw - 2 && w <= 1.6f * kw + 2 && h >= 0.6f * kh - 2 && h <= 1.6f * kh + 2) return true;
    }
    return false;
}

// Shot sparks are small; panel parts that animate (the magazine sliding in a reload) are big.
bool small_piece(const TriBox& b) { return b.x1 - b.x0 <= 40.0f && b.y1 - b.y0 <= 40.0f; }
// The bullet sprite of the ammo gauge is also the blue shot spark. Bullets are unrotated
// 40x30 boxes on the gauge's slanted line (x 41 at y 296, one px left per 8 px down;
// player 2 mirrored), sliding straight up at x 41 during a reload; the spark spins and lands anywhere.
bool gauge_bullet(const TriBox& b) {
    const float w = b.x1 - b.x0, h = b.y1 - b.y0;
    if (w < 37 || w > 43 || h < 27 || h > 33 || b.y0 < 250 || b.y0 > 640) return false;
    const float line = 41.0f - std::max(0.0f, b.y0 - 296.0f) / 8.0f;
    // resting on the line / sliding in at x 41 / falling out with the magazine (x ~36, below the gauge)
    auto on = [&](float x) { return std::fabs(x - line) <= 4 || (x >= 25.0f && x <= 50.0f); };
    return on(b.x0) || on(640.0f - b.x1);
}
// Same place and size as a steady HUD element (centre within 12 px, size within 40%).
bool at_steady_spot(const TriBox& b) {
    const float cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2, w = b.x1 - b.x0, h = b.y1 - b.y0;
    for (const auto& [k, last] : g_hud_areas) {
        const float kx = float(k[0] + k[2]) / 2, ky = float(k[1] + k[3]) / 2, kw = float(k[2] - k[0]), kh = float(k[3] - k[1]);
        if (std::fabs(cx - kx) <= 12 && std::fabs(cy - ky) <= 12 && w >= 0.6f * kw && w <= 1.4f * kw + 2 && h >= 0.6f * kh && h <= 1.4f * kh + 2)
            return true;
    }
    return false;
}
bool inside_steady_box(const TriBox& b) {
    constexpr float pad = 12;  // the magazine's bullet slots stick out of the gauge frame a little
    for (const auto& [k, last] : g_hud_areas)
        if (b.x0 >= float(k[0]) - pad && b.x1 <= float(k[2]) + pad && b.y0 >= float(k[1]) - pad && b.y1 <= float(k[3]) + pad) return true;
    return false;
}

void close_hud_frame() {
    std::vector<TriBox>& tris = g_hud_frame_tris;
    const size_t n = tris.size();
    std::vector<int> parent(n);
    for (size_t i = 0; i < n; ++i) parent[i] = int(i);
    auto find = [&](int i) { while (parent[size_t(i)] != i) i = parent[size_t(i)] = parent[size_t(parent[size_t(i)])]; return i; };
    constexpr float gap = 16.0f;  // letter and word gaps
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) {
            const TriBox &a = tris[i], &b = tris[j];
            // Side by side (small gap), overlapping rows, similar height: letters of a line,
            // not a thin bar beside a tall badge.
            // Two wide panels are separate elements even when they nearly touch: the boss's
            // life bar frame (centred) beside the score panel (top left) dragged the panel
            // into the middle, while its digits still moved out.
            const float ha = a.y1 - a.y0, hb = b.y1 - b.y0;
            const bool two_panels = a.x1 - a.x0 > 60.0f && b.x1 - b.x0 > 60.0f;
            if (!two_panels && a.x0 <= b.x1 + gap && b.x0 <= a.x1 + gap && a.y0 < b.y1 && b.y0 < a.y1 &&
                std::max(ha, hb) <= 2.0f * std::max(1.0f, std::min(ha, hb)))
                parent[size_t(find(int(i)))] = find(int(j));
        }
    std::vector<TriBox> box(n, TriBox{1e30f, 1e30f, -1e30f, -1e30f});
    for (size_t i = 0; i < n; ++i) {
        TriBox& b = box[size_t(find(int(i)))];
        b.x0 = std::min(b.x0, tris[i].x0); b.y0 = std::min(b.y0, tris[i].y0);
        b.x1 = std::max(b.x1, tris[i].x1); b.y1 = std::max(b.y1, tris[i].y1);
    }
    // Only steady elements are HUD: one that stays at the same place for 8 frames
    // establishes a HUD area (remembered for 10 s); elements overlapping such an area move
    // too (the ammo gauge sliding during a reload). Short-lived things drawn from the HUD
    // atlas -- the shot effect where a bullet lands near the screen edge -- stay put.
    std::vector<int> elem_side(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (find(int(i)) != int(i)) continue;
        const TriBox& b = box[i];
        int side = zone_side(b.x0, b.y0, b.x1, b.y1);
        // A wide element that stays in the middle of a HUD band (the life bar's frame) marks
        // a centred area: what's drawn inside it stays put too (the bar's fill, whose centre
        // moves left as it drains).
        if (!side && b.x1 - b.x0 >= 100.0f && b.x1 - b.x0 <= 400.0f && (b.y0 >= 360.0f || b.y1 <= 72.0f)) {
            bool known = false;
            for (auto& [cb, ep] : g_hud_center)
                if (std::fabs(cb.x0 - b.x0) < 2 && std::fabs(cb.x1 - b.x1) < 2 && std::fabs(cb.y0 - b.y0) < 2 && std::fabs(cb.y1 - b.y1) < 2) {
                    ep = g_epoch;
                    known = true;
                }
            if (!known && g_hud_center.size() < 16) g_hud_center.push_back({b, g_epoch});
        }
        if (side && in_centre_area(b)) side = 0;
        if (side) {
            Steady& st = g_hud_steady[box_key(b)];
            st.count = st.last + 1 == g_epoch ? st.count + 1 : 1;
            st.last = g_epoch;
            if (st.count >= 8) g_hud_areas[box_key(b)] = g_epoch;
        }
        elem_side[i] = side;
    }
    for (auto it = g_hud_areas.begin(); it != g_hud_areas.end();)  // forget areas unseen for 10 s
        it = it->second + 600 < g_epoch ? g_hud_areas.erase(it) : std::next(it);
    std::erase_if(g_hud_center, [](const auto& c) { return c.second + 600 < g_epoch; });
    if (g_hud_steady.size() > 20000) g_hud_steady.clear();
    // Decisions are remembered by position (blinking text keeps its decision when it
    // comes back); every frame's grouping updates them.
    if (g_hud_prev_side.size() > 50000) g_hud_prev_side.clear();
    for (size_t i = 0; i < n; ++i) g_hud_prev_side[box_key(tris[i])] = elem_side[size_t(find(int(i)))];
    tris.clear();
}

// Which edge a whole HUD element goes to: by its centre, with a dead zone in the middle
// (the health bar and centred texts stay put). Elements keep moving consistently while
// they animate (the ammo gauge sliding during a reload).
int zone_side(float x0, float y0, float x1, float y1) {
    if (x1 - x0 > 400.0f) return 0;  // spans most of the screen: not a side panel
    // HUD panels sit against a screen edge or in the top/bottom bands; anything else drawn
    // with the HUD atlas (shot effects, the communication window) stays where it is.
    // Under a top corner panel (down to y 112: the kill points and the shot names such as
    // JUSTICE SHOT appear there) counts as that corner: decided by the band or by touching the
    // edge, those texts flipped between moving and staying as they changed (jumping about).
    const bool under_corner = y1 <= 112.0f && (x0 < 200.0f || x1 > 440.0f);
    if (!(x0 < 50.0f || x1 > 590.0f || y1 <= 72.0f || y0 >= 360.0f || under_corner)) return 0;  // gauge bullets start at x 41; comm window at 58
    const float cx = (std::max(x0, 0.0f) + std::min(x1, 640.0f)) / 2;
    return cx < 320.0f - 48.0f ? -1 : cx > 320.0f + 48.0f ? 1 : 0;
}

// Per-vertex sides for the draw being set up (GPU path: from pgraph; CPU path: here),
// read by the vertex shader from an SSBO at gl_VertexID - uHudBase.
u64 g_draw_tex0_hash = 0;  // content hash of stage 0's texture for the draw being set up
// The AI Partner's drawn targets (see draw()): the frame being drawn's boxes, and the last finished frame's.
std::mutex g_ai_targets_m;
std::atomic<int> g_p2_char{0};  // (p2_character)
u64 g_ai_targets_frame = ~0ull;
std::vector<AiBox> g_ai_targets_building, g_ai_targets_last;
u64 g_ai_targets_last_frame = 0;
std::atomic<bool> g_ai_active{false};  // the AI plays a side (only then are its targets' draws measured)
dev::Tex g_scene_color;  // (and the colour surface it was drawn to)
dev::Tex g_scene_zeta;  // the 3D scene's depth buffer this frame (GPU thread)
int g_scene_zw = 0, g_scene_zh = 0;
u64 g_scene_zeta_epoch = ~0ull;
// The AI Partner's depth probes: points (640x480 game pixels) it asks about, and the depth (0..1) drawn there
// at the end of a later frame, read back from the GPU without waiting (one probe in flight at a time).
std::mutex g_probe_m;
std::vector<DepthProbe> g_probe_want, g_probe_done;
bool ai_target_texture(u64 h);
// HOTD3_TRACE_AI_DRAWS's frames (from:to:step).
const std::array<u64, 3>& ai_trace_frames() {
    static const std::array<u64, 3> r = [] {
        std::array<u64, 3> v{0, 0, 0};
        if (const char* e = std::getenv("HOTD3_TRACE_AI_DRAWS")) std::sscanf(e, "%llu:%llu:%llu", (unsigned long long*)&v[0], (unsigned long long*)&v[1], (unsigned long long*)&v[2]);
        return v;
    }();
    return r;
}
bool ai_target_texture(u64 h) {
    static const std::vector<u64> list = [] {
        // The Chapter 1 vultures: body and wings, head, and a third part (from a trace of their draws beside
        // pictures of the same frames).
        // The Chapter 1 boss (Death): its head, the weak point (two draws; from a trace of the fight). In the second
        // fight, in the corridor, the head draws with two other textures (from a trace of that fight).
        std::vector<u64> v{0x9e9c3d1802d93e2bull, 0x5b52207cb7b518ebull, 0x7d0c4ed0f6ed2e47ull, 0x0b83bbbd11f04deeull,
                           0x85661de2fee7083dull, 0x4fb329dddc9e532aull,
                           // The spiders at the start of Chapter 2 (after the Chapter 1 boss): body and legs, and
                           // the head, which is the point aimed at (from a trace of that part).
                           0x032b75468c7725c2ull, 0x69c7c863b8d527bcull,
                           // (The big bugs in Chapter 3's lab, the spiders' model in other colours: Harry's F9
                           // capture -- "it also wont shoot these bugs".)
                           0xcd94a12467eac57aull,
                           // (The slugs in Chapter 3's lab, by the three small parts at the head end: the same in
                           // two of Harry's F9 captures, where the body's texture differed from run to run --
                           // "here it stopped shooting the slugs".)
                           0x5a5c459b38ce42a0ull, 0x753198ecb00898daull, 0xddeb8d5bd91a2175ull,
                           // The tentacle plant after the spiders: the claw at the end of each tentacle (two draws;
                           // from a trace of that part beside pictures of the same frames). These two are known by
                           // their top level alone (CachedTexture::shape): their full hash changes from run to run.
                           0x68d742ab5b5352d4ull, 0xd69b95b504f3ca33ull,
                           // The tree boss (Chapter 2 after Chapter 1, or Stage Selection's Chapter 3): its arms'
                           // claws are the plant's (above); its skulls and the glowing orb that comes at the player
                           // (by their top level), and its head (its mouth, the part that comes down and spits).
                           0xff3b799542ed9914ull, 0x67f4744cd882de39ull, 0x72ec68152e238004ull,
                           0xe6721d9a2c3d1034ull,  // (and what the head spits)
                           // (The spiky seeds it drops from above in its last part, by full hash and top level:
                           // from Harry's F9 capture of them -- "it still does not shoot the white stuff".)
                           0x6918f17272c644f1ull, 0xb2078ea5b70a5d1dull,
                           // (The gold coin out of a broken jar: Harry's F9 capture of one.)
                           0x6054b5a9dbfde8bfull, 0x9081d3344401c0f4ull,
                           // (The bonus room's LIFE boxes, gold frog and zombie doll: Harry's F9 capture.)
                           0xb80f1eae7ac29f06ull, 0xec5c57fd5879781cull, 0x6d044513dc96c0c3ull, 0xa547e5b643e5ce81ull,
                           0x2fe6e80cfd676768ull, 0x3dad3d4cbb9b3227ull,
                           // (Time Attack's secret TIME BONUS stopwatch: Harry's F9 capture of one.)
                           0x38f5160ee0553baaull, 0x0927dd055e6b47d4ull, 0xe32f24263fb05c19ull,
                           // (The corpses the sloth boss shakes down, Chapter 4: Harry's F9 capture of them.)
                           0x7873ad05dc1036b0ull, 0xdbfa653d0fdc62dcull,
                           0xaf6dadfdfbd74cf8ull, 0xbd8746d6aa8820f7ull,  // (and the sloth's hands)
                           0x18798c30a1387dbfull,  // (the Wheel of Fate's weak point, Chapter 5: Harry's F9 capture)
                           // (And what he throws: his lightning, his shield orb, the 20 frames of his charged
                           // orbs and his last phase's starbursts -- Harry's F9 captures.)
                           0xc522ac574fd06b1full, 0x5e6539dc4886c80aull, 0x196a445fb0ff632cull,
                           0xb70efbb86e5096dbull, 0x5db853c93f573b09ull, 0x9c13e13b07fb81adull, 0x83a1564451ff899aull,
                           0x76c8e66fd9df4733ull, 0x81e40c59a0d39658ull, 0x0cf39c7489449290ull, 0xaf990f0d0dd1eb57ull,
                           0xc5579314a4d17d86ull, 0x02b28ae4428979cbull, 0xa66c3343391913d7ull, 0xffc2a2a1a02ed17bull,
                           0x298047995d3a602bull, 0xad73b4b3ca206fbeull, 0xd8c08b881d510345ull, 0x653df61a46d8c55dull,
                           0x9b770fb548329bd2ull, 0xecec42133f5591fcull, 0xb0bd43ba0a858e7cull, 0x68b1468c9e75663aull,
                           // The bats in Chapter 2's corridors (by their top level, and their full hash).
                           0xc50c83ee2a739b23ull, 0x9fb8a7ef64e23760ull,
                           // The survivor in a RESCUE! event (ai_player.cpp: not a target, where they are).
                           0xfe8296f75480e978ull, 0xa72855a3c136905full, 0x27210b311196d490ull, 0xb40c3fdc6b30858aull,
                           0x1a049710be4f7c5cull, 0x14ae21b304410457ull, 0xabcdcc37485accd1ull,
                           0xa0168c0202b7b4b8ull, 0x6ffa181b8092dcc0ull, 0x04a3d4e7c0589e8bull, 0x4716f2ede5909212ull,
                           0x40e65400662002aeull, 0x020de4ab09325cc9ull, 0x4dd520e7e84f0f17ull,  // (Lisa's)
                           // The birds in the sky outside (Chapter 4's way up the building; from Harry's F9 capture
                           // of them): body and wings, head, and a third part, by their full hash and top level.
                           0x9d7b708bee6bf6a8ull, 0xabc880aeabaf86c8ull, 0xc287e3c54f4c8fe4ull,
                           0x34d13e2cbb0c89e5ull, 0xb7fa2f6c87530e5full, 0xaf7ae077c6cfd144ull,
                           0x7a7e573b37253118ull};  // (the BOSS bar's red meter: measured, not a target)
        if (const char* e = std::getenv("HOTD3_AI_TARGET_TEX"))
            for (const char* q = e; *q;) {
                char* end = nullptr;
                v.push_back(std::strtoull(q, &end, 16));
                q = end;
                if (*q == ',') ++q; else break;
            }
        return v;
    }();
    if (h == ~0ull) return !list.empty();  // (is there a list at all)
    return h && std::find(list.begin(), list.end(), h) != list.end();
}
bool title_logo_draw(const DrawState& d);
// Per-vertex sides for the draw being set up, read by the vertex shader from an SSBO at
// gl_VertexID - uHudBase.
std::vector<float> g_hud_sides;
TriBox g_profile_prev{0, 0, 0, 0}, g_profile_cur{1e30f, 1e30f, -1e30f, -1e30f};
float g_profile_shift_y = 0;  // this draw's vertical move (zoomed cutscenes: profiles to the corners)
u64 g_profile_frame = ~0ull;
std::vector<TriBox> g_draw_tris;    // this draw's triangles (640x480 bounds)
std::vector<u32> g_draw_corners;    // their corner vertices (3 each)
size_t g_draw_vertices = 0;
int32_t g_hud_base = 0;

// Which tile of HOLD YOUR FIRE! the draw is (0-2), or -1: the English tiles by their hash, any language's by content.
int hold_fire_tile(const DrawState& d) {
    const u64 h = g_draw_tex0_hash;
    if (h == 0x5da2b17d0652311bull) return 0;
    if (h == 0xa268743f0a79a783ull) return 1;
    if (h == 0xaaaf36d3c8b77943ull) return 2;
    if (!d.tex_used || !d.tex[0].enabled || d.tex[0].fmt != 0x0E || d.tex[0].h != 32 || (d.tex[0].w != 128 && d.tex[0].w != 32 && d.tex[0].w != 16) ||
        g_grade_pics_state.load(std::memory_order_acquire) != 2)
        return -1;
    for (const HoldPic& hp : g_hold_pics)
        if (hp.w == d.tex[0].w && !std::memcmp(ram(d.tex[0].base), hp.bytes.data(), hp.bytes.size())) return hp.tile;
    return -1;
}
// Whether this draw's HUD pieces may move: not stretched full-screen draws, nor
// anything that follows the aim (the crosshair).
// The HUD only moves during gameplay -- frames after one that drew the score panel's
// frame (an atlas piece in a top corner). Menus reuse the HUD textures for things that
// must stay put (the mission-select cursor follows the aim), and cutscene text (drawn
// with the score font) is better left where it is.
constexpr u64 kHudAtlas = 0x015263d3d78cc80aull;
constexpr u64 kAmmoSheet = 0x2f811f12202e0fabull;  // ammo gauge bullets (also the communication window's decorations)
u64 g_score_seen_epoch = ~0ull;  // last frame the gameplay HUD's score panel was drawn

// The HUD atlas also holds the shot sparks (frames in u 0.7..1 x v 0.375..0.5 and
// v 0.59..0.67 -- game data, found by logging parts that turn up all over the screen; identified by the atlas's content hash). Spark
// pieces never move, wherever they land; every other atlas piece belongs to the HUD
// (panels, the magazine's bullets sliding in, the red flash of the top bullet).
bool spark_part(const TriBox& b) {
    return b.u0 >= 0.70f && ((b.v0 >= 0.37f && b.v1 <= 0.51f) ||   // blue spark, 2 frames
                             (b.v0 >= 0.58f && b.v1 <= 0.68f));    // second spark animation, 3 frames
}

struct RecentSpark { float x, y; u64 epoch; };
std::vector<RecentSpark> g_recent_sparks;
RecentSpark g_mag_fall{0, 0, 0};  // where/when the magazine last started falling out

// The HUD zone a 2D element (its bounds, 640x480) lies in: -1 left, 1 right, 0 none. strict: a single
// draw not grouped yet (perhaps one letter of a centred text): only well away from the middle.
// Big flat panels this frame and the last (the boss's WEAK POINT card): what's drawn over them belongs to them.
struct Panel { float x0, y0, x1, y1; u64 epoch; };
std::vector<Panel> g_panels;
bool on_panel(float x0, float y0, float x1, float y1) {
    for (const Panel& p : g_panels)
        if (p.epoch + 1 >= g_epoch && x0 < p.x1 + 8 && x1 > p.x0 - 8 && y0 < p.y1 + 8 && y1 > p.y0 - 8) return true;
    return false;
}
bool shells_lately(u64 frames) {
    for (int p = 0; p < 2; ++p)
        if (const u64 at = g_shells_epoch[p].load(std::memory_order_relaxed); at != ~0ull && at + frames >= g_epoch) return true;
    return false;
}
u64 g_rating_epoch = ~0ull;  // when a rating / popup last went to a side (hud_zone)
int hud_zone(float x0, float y0, float x1, float y1, bool strict = false, bool text_layer = true, bool hud_layer = false) {
    if (x1 - x0 > 300.0f || y1 - y0 > 200.0f) return 0;            // not a HUD piece
    // (The shells are 3D models, moved by hud_enabled; flat pieces in their columns are other
    // things: ranking rows, attract-screen picture tiles, subtitles' ends.)
    // Shot ratings (EXCELLENT, GOOD, FASTER, TWIN SHOT) rise above each player's shells. Not for a
    // single new piece: the first letters of a caption at the side ("20 years after...").
    // (Up to 72 high: BONUS LIFE / BONUS SCORE popups are two rows -- the words, then the life symbol or
    // points under them -- joined into one element by the symbol's glow; at 48 they stayed in the 4:3
    // place while the lower piece of the symbol went to the side alone.)
    // (A new piece off the text layers may go too: a rating fades and grows in, its pieces in new places every
    // frame, so none had a remembered decision and it stayed in the 4:3 place until it settled -- a fifth of a
    // second. Captions are on the text layers.)
    const bool rating = (!strict || !text_layer) && y0 >= 64.0f && y1 <= 276.0f && y1 - y0 <= 96.0f &&
                        (hud_layer || g_epoch > g_cutscene_epoch + 2) &&  // (not profiles' lines in cutscenes)
                        (shells_lately(30) || (g_rating_epoch != ~0ull && g_rating_epoch + 2 >= g_epoch)) &&
                        !on_panel(x0, y0, x1, y1) && y1 - y0 >= 20.0f;
    // (Or one already out at a side, still on screen: a BONUS LIFE / BONUS SCORE collected just before a cutscene
    // outlives the shells, and half a second into the cutscene it went back to the 4:3 place -- Harry's F9 capture.)
    // (At least 20 high: a rating's pieces are 32 high, the card's stray corner 13.)
    // (Nor on or beside a big panel: a corner of the WEAK POINT card's highlight box, at the card's right edge,
    // went off to the right edge alone -- a screenshot.)
    // (Only in play, with a player's shells up in the last half second: on the results screen the right end of the
    // CLEAR TIME line, drawn as its own piece while the line grows, went off to the right edge as a rating.)
    // (The ratings are on the HUD layer, w 560.54; the profiles' lines are on their own, 560.1: a piece wholly on
    // the HUD layer goes whatever the cutscene timing. Right after the boss's intro an EXCELLENT stayed in the 4:3
    // place for several frames, with nothing on screen marking a cutscene; seen in an F9 capture.)
    // (+2, as for the score: at +30 a rating scored right after a cutscene showed in the 4:3 place for half a
    // second and then jumped out. The letterbox bars mark every cutscene frame, so 2 frames are enough.)
    // (By its centre: while it fades in it is drawn bigger, with a wide glow, and its right end passed x 175 --
    // it showed in the 4:3 place for its first few frames. A settled EXCELLENT spans x 48-144.)
    const float rcx = (x0 + x1) * 0.5f;
    if (rating && x1 - x0 <= 240.0f && rcx <= 150.0f) return g_rating_epoch = g_epoch, -1;
    if (rating && x1 - x0 <= 240.0f && rcx >= 490.0f) return g_rating_epoch = g_epoch, 1;
    // (A lives row on the HUD layer along the bottom reaches further in with more lives: the fourth flame ends at
    // x 208, the fifth at 240 -- in the last chapter the fourth one's top half stayed in the 4:3 place while its
    // bottom slice went out, on both sides -- Harry's F9 capture. The centred common-chute prompt is text, not this.)
    const bool lives_row = strict && hud_layer && y0 >= 380.0f;
    const float mid_l = strict ? (lives_row ? 248.0f : 200.0f) : 320.0f, mid_r = strict ? (lives_row ? 392.0f : 440.0f) : 320.0f;
    // "SKIP WITH THE START BUTTON" in cutscenes: the top right corner.
    // Text layer only: boss fights with letterbox bars count as cutscenes, and the right end of the
    // boss bar's frame (on the HUD layer) went off to the right on its own.
    // (Also on the route map between chapters, which isn't a cutscene: there the lower slices of its letters
    // went to the edge as score digits and the rest stayed -- the prompt came apart.)
    // (From x 160, not 330: the other languages' prompts are longer -- the French PASSER AVEC LA TOUCHE START starts
    // further left, and its first words stayed in the 4:3 place with a black box through them, issue #2.)
    if (!strict && text_layer && y0 >= 16.0f && y1 <= 76.0f && x0 >= 160.0f) return 1;
    // The score (shown with the show-score option): a row of digits near the top corners, under
    // the boss bar's level (that bar's frame starts at y 24 and runs from x 160 to 480).
    // (Not in cutscenes, where profiles' lines sit there -- unless the score was up in the last 15 s: when it
    // came back right after a boss's letterboxed ending, it showed a frame in the 4:3 place.)
    static u64 score_epoch[2] = {~0ull, ~0ull};
    const bool score_shape = y0 >= 40.0f && y1 <= 72.0f && y1 - y0 <= 26.0f && y1 - y0 >= 12.0f;
    // (The exception only for the score's own digit height, 19.)
    const auto recent = [&](u64 e) { return e != ~0ull && e + 900 >= g_epoch && y1 - y0 >= 17.0f && y1 - y0 <= 21.0f && x1 - x0 <= 130.0f; };
    // (Or the shells are up: play has begun under the last of a chapter's opening bars, as they slide away -- the
    // score showed in the 4:3 place till they were gone. Harry: "at the start of a chapter ... it will appear in the
    // 4:3 area first, then appear back in the widescreen area".)
    const bool play = g_epoch > g_cutscene_epoch + 2 || (shells_lately(2) && y1 - y0 >= 17.0f && y1 - y0 <= 21.0f && x1 - x0 <= 130.0f);
    // (Or exactly where the score was when it last went out: on the first frame of play after a long cutscene the
    // score is drawn before the shells, more than 15 s after it was last up, and showed in the 4:3 place for that one
    // frame -- Harry's screenshot. The profiles' lines in cutscenes aren't at the score's very place.)
    // (The digits are drawn one by one, 13 wide: the place kept is the row they make -- from the leftmost digit's left
    // to the rightmost's right -- and a piece within it goes. Kept as the last piece's own box, the first digits never
    // matched, and 108 still showed the glitch -- Harry.)
    static float score_box[2][4] = {{-1, -1, -1, -1}, {-1, -1, -1, -1}};  // x0, y0, x1, y1 of the row
    const auto same_place = [&](int k) {
        return std::fabs(y0 - score_box[k][1]) <= 1.5f && std::fabs(y1 - score_box[k][3]) <= 1.5f && x0 >= score_box[k][0] - 2.0f &&
               x1 <= score_box[k][2] + 2.0f && x1 - x0 <= 130.0f;
    };
    const auto keep = [&](int k) {
        score_epoch[k] = g_epoch;
        float* b = score_box[k];
        if (std::fabs(y0 - b[1]) <= 1.5f && std::fabs(y1 - b[3]) <= 1.5f) b[0] = std::min(b[0], x0), b[2] = std::max(b[2], x1);
        else b[0] = x0, b[1] = y0, b[2] = x1, b[3] = y1;
    };
    if (score_shape && x1 <= 200.0f && (play || recent(score_epoch[0]) || same_place(0))) { keep(0); return -1; }
    if (score_shape && x0 >= 440.0f && (play || recent(score_epoch[1]) || same_place(1))) { keep(1); return 1; }
    // The bottom band: what reaches below y 425 (the HUD sits at the very bottom). Cutscene subtitles
    // end above it (y ~410); they are typed out a letter at a time and used to come apart.
    // (No taller than 64: the demo loading pictures, the results and the name entry screen are drawn as
    // picture tiles, and the bottom right one, 96 high, went to the side and left a black hole.)
    // (Those tiles are 128 wide and reach the screen's edge -- 512..640 at 384..448 and 448..480, 64 and 32
    // high, so the height limit alone missed them; seen in an F9 capture. The HUD's pieces end at x 568.)
    const bool picture_tile = x1 - x0 >= 100.0f && (x0 <= 1.0f || x1 >= 639.0f);
    // (Up to 90 high for a piece ending above 470: when a player is hit, the lives digit jumps to 86 high (381-467)
    // for a moment, and player 1's whole lives row went back to the 4:3 place with it -- an F9 capture.)
    const bool bottom = y0 >= 380.0f && y0 < 480.0f && y1 >= 425.0f && (y1 - y0 <= 64.0f || (y1 - y0 <= 90.0f && y1 <= 470.0f)) &&
                        !picture_tile;
    if (bottom && x1 <= mid_l) return -1;      // player 1's label and lives
    if (bottom && x0 >= mid_r) return 1;       // player 2's (PRESS START when not playing)
    return 0;
}

// Wide 2D pieces (over 200 across: left out of the grouping below) this frame and the last. A HUD-sized
// piece on the same line, touching one, is the end of a long word or banner drawn in tiles: it stays with
// it. (The RESCUE! event's BONUS LIFE CHANCE is a 256-wide tile and two small ones at its right end: those
// went out to the right edge alone and cut the word in two -- Harry's F9 capture.)
std::vector<TriBox> g_wide_now, g_wide_last;
u64 g_wide_epoch = ~0ull;
void note_wide(const TriBox& b) {
    if (g_wide_epoch != g_epoch) {
        if (g_wide_epoch + 1 == g_epoch) g_wide_last.swap(g_wide_now); else g_wide_last.clear();
        g_wide_now.clear();
        g_wide_epoch = g_epoch;
    }
    if (g_wide_now.size() < 64) g_wide_now.push_back(b);
}
bool touches_wide(const TriBox& b) {
    // (Mid-screen only, and only a piece at one end of the wide one, on its line: a wide picture behind the lives
    // row in the last chapter held the flames over it in the 4:3 place while their bottom slices went out.)
    // (Along the bottom, only the ends of a line of text exactly as high as the wide piece: the end of a long skip
    // prompt -- the French PASSER AVEC LA TOUCHE START on the total ranking screen, a 256-wide tile and two small ones,
    // whose "RT" went out to the right edge -- Harry's F9 capture.)
    const bool bottom = b.y1 > 380.0f;
    if (b.y0 < 100.0f) return false;  // (not the score along the top)
    const float h = b.y1 - b.y0;
    for (const auto* v : {&g_wide_now, &g_wide_last})
        for (const TriBox& w : *v) {
            const float wh = w.y1 - w.y0;
            const bool at_end = std::fabs(b.x0 - w.x1) <= 2.0f || std::fabs(b.x1 - w.x0) <= 2.0f;
            if (bottom && !(wh <= 40.0f && std::fabs(b.y1 - w.y1) <= 1.0f && b.x1 - b.x0 <= 40.0f)) continue;
            if (!bottom && w.y1 > 380.0f) continue;
            if (at_end && std::fabs(b.y0 - w.y0) <= 2.0f && std::max(h, wh) <= 2.0f * std::max(1.0f, std::min(h, wh)))
                return true;
        }
    return false;
}

// Groups the last frame's 2D draws into elements (side by side on a line, similar height) and
// remembers each draw's element's zone by its place.
void close_hotd3_hud_frame() {
    std::vector<TriBox>& bx = g_hud_frame_tris;
    const size_t n = bx.size();
    std::vector<int> parent(n);
    for (size_t i = 0; i < n; ++i) parent[i] = int(i);
    auto find = [&](int i) { while (parent[size_t(i)] != i) i = parent[size_t(i)] = parent[size_t(parent[size_t(i)])]; return i; };
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) {
            const TriBox &a = bx[i], &b = bx[j];
            const float ha = a.y1 - a.y0, hb = b.y1 - b.y0;
            // (Or one's centre lies inside the other, whatever their heights: a glow drawn behind an
            // icon, as in the BONUS LIFE popup, whose glow used to go off on its own.)
            const float acx = (a.x0 + a.x1) / 2, acy = (a.y0 + a.y1) / 2, bcx = (b.x0 + b.x1) / 2, bcy = (b.y0 + b.y1) / 2;
            const bool nested = (acx >= b.x0 && acx <= b.x1 && acy >= b.y0 && acy <= b.y1) ||
                                (bcx >= a.x0 && bcx <= a.x1 && bcy >= a.y0 && bcy <= a.y1);
            // (Text-layer lines don't join HUD-layer pieces side by side: INSERT COIN(S), blinking just right
            // of player 1's lives, pulled the lives to the middle every other blink -- they jumped in and out.)
            // (Nor a subtitle line the prompts along the bottom: a tall subtitle letter -- a "g" or a "y", down to
            // y 416 -- touched player 2's PRESS START BUTTON / FREE PLAY under it and kept them in the middle.)
            const bool sub_vs_prompt = std::min(a.y0, b.y0) < 400.0f && std::max(a.y0, b.y0) >= 410.0f;
            if (sub_vs_prompt) continue;
            // (Nor pieces drawn to different pictures: at "We can't go this way!" in chapter 1 the subtitle, drawn
            // over the finished frame, sat on the same rows as player 1's lives, drawn into the scene's picture, and
            // held the flames in the 4:3 place while their bottom slices went out -- Harry's F9 capture.)
            if (a.target != b.target) continue;
            if ((a.x0 <= b.x1 + 16 && b.x0 <= a.x1 + 16 && a.y0 < b.y1 && b.y0 < a.y1 &&
                 std::max(ha, hb) <= 2.0f * std::max(1.0f, std::min(ha, hb)) && a.text == b.text) || nested)
                parent[size_t(find(int(i)))] = find(int(j));
        }
    std::vector<TriBox> el(n, TriBox{1e30f, 1e30f, -1e30f, -1e30f});
    std::vector<char> all_hudl(n, 1);
    for (size_t i = 0; i < n; ++i) {
        TriBox& e = el[size_t(find(int(i)))];
        if (!bx[i].hudl) all_hudl[size_t(find(int(i)))] = 0;
        e.x0 = std::min(e.x0, bx[i].x0); e.y0 = std::min(e.y0, bx[i].y0);
        e.x1 = std::max(e.x1, bx[i].x1); e.y1 = std::max(e.y1, bx[i].y1);
        e.text = e.text || bx[i].text;
    }
    if (g_hud_prev_side.size() > 50000) g_hud_prev_side.clear();
    g_hud_prev_list.clear();
    for (size_t i = 0; i < n; ++i) {
        const TriBox& e = el[size_t(find(int(i)))];
        int zone = hud_zone(e.x0, e.y0, e.x1, e.y1, false, e.text, all_hudl[size_t(find(int(i)))] != 0);
        // A score digit goes by its own place: with a boss on screen its row touches the end of the
        // boss bar's frame and was grouped with it (so it stayed in the middle).
        const TriBox& b = bx[i];
        if (!zone && b.y0 >= 40.0f && b.y1 <= 72.0f && b.y1 - b.y0 <= 26.0f && b.y1 - b.y0 >= 12.0f && b.x1 - b.x0 <= 24.0f && g_epoch > g_cutscene_epoch + 2)
            zone = b.x1 <= 200.0f ? -1 : b.x0 >= 440.0f ? 1 : 0;
        if (zone && (touches_wide(b) || touches_wide(e))) zone = 0;  // (the element too: a word's last letter touches only the one before it)
        g_hud_prev_side[box_key(bx[i])] = zone;
        if (g_hud_prev_list.size() < 4000) g_hud_prev_list.push_back({bx[i], zone});
    }
    bx.clear();
}

// A shotgun shell: a small 3D model in front of everything (w about 1000-1300, depth about 8e6 where
// the scene is at 1.67e7). Right after a cutscene the camera eases back and they sit a little
// nearer or farther for a second or two: the range allows for that.
bool hotd3_shell(const DrawState& d) {
    return d.bw0 / g_layer_scale > 600.0f && d.bw1 / g_layer_scale < 2200.0f && d.bz0 > 3.5e6f && d.bz1 < 1.25e7f && d.bx1 > d.bx0 &&
           d.bx1 - d.bx0 <= 100.0f && d.by1 - d.by0 <= 100.0f;
}

int g_hud_reason = 0;  // F9 capture: the source line of hud_enabled's "no" for the last draw
bool g_hud_prompt = false;  // the last draw moved as a player's RELOAD prompt (hud_enabled_impl)
#define HUD_NO do { g_hud_reason = __LINE__; return false; } while (0)
bool hud_enabled_impl(const DrawState& d);
// A word or banner drawn in tiles stays whole: a flat piece about to move out to a side, on the same line as a
// piece that stays where the game put it (touching it, of a like height; this frame or the last), stays too.
// (The RESCUE! event's BONUS LIFE CHANCE and the continue screen's CONTINUE?: their right-hand tiles went out to
// the edge as RELOAD or a shot rating would, and cut the word in two -- Harry's F9 captures.)
// Mid-screen only (y 100-380): the score along the top and the lives and prompts along the bottom keep their
// own rules (INSERT COIN beside player 1's lives must not hold the lives in).
bool hud_enabled(const DrawState& d) {
    struct Kept { float x0, y0, x1, y1; };
    static std::vector<Kept> kept_now, kept_last;
    static u64 kept_epoch = ~0ull;
    if (kept_epoch != g_epoch) {
        if (kept_epoch + 1 == g_epoch) kept_last.swap(kept_now); else kept_last.clear();
        kept_now.clear();
        kept_epoch = g_epoch;
    }
    g_hud_prompt = false;
    const bool moved = hud_enabled_impl(d);
    const bool mid = d.flat2d && !d.full_screen_2d && d.by0 >= 100.0f && d.by1 <= 380.0f && d.bx1 > d.bx0 && d.by1 > d.by0 &&
                     d.bx1 - d.bx0 <= 480.0f && d.by1 - d.by0 <= 96.0f;
    if (!mid) return moved;
    if (!moved) {
        if (kept_now.size() < 512) kept_now.push_back({d.bx0, d.by0, d.bx1, d.by1});
        return false;
    }
    const float h = d.by1 - d.by0;
    for (const auto* v : {&kept_now, &kept_last})
        for (const Kept& k : *v) {
            const float kh = k.y1 - k.y0;
            // (A player's own RELOAD / "Pump the Shotgun!" stays only as the next tile of that piece, end to end -- the
            // BONUS LIFE CHANCE word's tiles in RELOAD's place. Lying over it is no part of it: with RESCUE! up in the
            // middle of the screen on the same line, the RELOAD tiles reaching under that word stayed and the rest
            // went out to the edge -- Harry: "parts of the reload text will get cut off and put back in its 4:3
            // area". Letting every RELOAD piece go cut BONUS LIFE CHANCE in two again.)
            const bool end_to_end = std::fabs(d.bx0 - k.x1) <= 1.0f || std::fabs(d.bx1 - k.x0) <= 1.0f;
            if (g_hud_prompt && !end_to_end) continue;
            if (d.bx0 <= k.x1 + 1.0f && k.x0 <= d.bx1 + 1.0f && d.by0 < k.y1 && k.y0 < d.by1 &&
                std::fabs(d.by0 - k.y0) <= 2.0f && std::max(h, kh) <= 2.0f * std::max(1.0f, std::min(h, kh))) {
                g_hud_reason = __LINE__;
                // (It stays, so the next tile along stays with it: BONUS LIFE CHANCE is three tiles a row -- x 152-408,
                // 408-472, 472-488 in Harry's F9 capture -- and the last touches only the second.)
                // (Only when held by a piece of this same frame. Held by last frame's, it must not hold in turn: a
                // piece then held itself in place for good, by its own place a frame before -- a SCORE +100 popup
                // that missed one frame as the camera turned stayed in the 4:3 place, Harry's F9 capture.)
                if (v == &kept_now && kept_now.size() < 512) kept_now.push_back({d.bx0, d.by0, d.bx1, d.by1});
                return false;
            }
        }
    return true;
}

bool hud_enabled_impl(const DrawState& d) {
    g_hud_reason = 0;
    if (four3_screen()) HUD_NO;  // (the whole screen stays at 4:3, its labels with it)
    // (The RANKINGS table's rows stay put; the prompts along the bottom -- PRESS START BUTTON / FREE PLAY under each
    // player's side, with separate coin chutes -- keep their places at the sides.)
    if (rankings_table() && d.by0 < 380.0f) HUD_NO;
    // (The PLAYER RANKING too. Right after play -- Time Attack's time up leads straight to it -- the rules for the
    // game's own HUD still applied, and some of its chapter rows moved out of their panel to the left.)
    if (hotd3::player_ranking_screen() && d.by0 < 380.0f) HUD_NO;
    // The score (show-score option): each digit is its own 16x32 texture, drawn 13x19 at y 45-64 -- known by that, it
    // goes to its side on every frame, whatever the cutscene timing. (By place and timing alone it still showed a frame
    // in the 4:3 place after cutscenes, more so between chapters -- Harry: "it works differently when you go from one
    // stage to another, because of the score being different than 0000000?". The same textures, larger, are the
    // continue countdown and results' digits elsewhere: only this size and row.)
    {
        static constexpr u64 kScoreDigits[] = {0x32698a5a8b251c58ull, 0xf9c53b160732db07ull, 0x65c719f51561bdb3ull,
                                               0xcd0b74767f280c54ull, 0x898974e6f82316ffull, 0x1549827d7658f307ull,
                                               0xc73c07fcb7e392f9ull, 0xc4bdcb59d739495dull, 0xc378e7a1e36db0c1ull,
                                               0x3ae23755f8479c44ull};
        const float w = d.bx1 - d.bx0, h = d.by1 - d.by0;
        if (d.flat2d && !d.full_screen_2d && h >= 17.0f && h <= 21.0f && w >= 11.0f && w <= 15.0f && d.by0 >= 42.0f && d.by1 <= 67.0f &&
            (d.bx1 <= 200.0f || d.bx0 >= 440.0f) &&
            std::find(std::begin(kScoreDigits), std::end(kScoreDigits), g_draw_tex0_hash) != std::end(kScoreDigits)) {
            g_hud_sides.assign(g_draw_vertices, d.bx1 <= 200.0f ? -1.0f : 1.0f);
            return true;
        }
    }
    // HOTD3_TRACE_2D=1 (testing): every flat 2D draw (texture hash, bounding box), up to 40 per texture.
    if (static const bool t2 = std::getenv("HOTD3_TRACE_2D") != nullptr; t2 && !d.full_screen_2d && d.flat2d && !g_draw_tris.empty()) {
        static std::map<u64, int> seen;
        TriBox bb = g_draw_tris[0];
        for (const TriBox& b : g_draw_tris) {
            bb.x0 = std::min(bb.x0, b.x0); bb.y0 = std::min(bb.y0, b.y0);
            bb.x1 = std::max(bb.x1, b.x1); bb.y1 = std::max(bb.y1, b.y1);
        }
        if (seen[g_draw_tex0_hash]++ < 40)
            std::fprintf(stderr, "[2d] %016llx frame %llu box %.0f,%.0f-%.0f,%.0f (%zu tris)\n", (unsigned long long)g_draw_tex0_hash,
                         (unsigned long long)g_epoch, bb.x0, bb.y0, bb.x1, bb.y1, g_draw_tris.size());
    }
    // HOTD3_TRACE_HUD_TEX=1 (testing): each texture drawn flat in 2D during gameplay, with where (up to 12
    // places per texture) -- to find HUD pieces missing from kHudTextures.
    if (static const bool tr = std::getenv("HOTD3_TRACE_HUD_TEX") != nullptr;
        tr && !d.full_screen_2d && d.flat2d && !g_draw_tris.empty() && g_score_seen_epoch != ~0ull && g_score_seen_epoch + 1 >= g_epoch) {
        // =top: every distinct (texture, place) in the top band, once each (a boss's bar and name).
        static const bool top = !std::strcmp(std::getenv("HOTD3_TRACE_HUD_TEX"), "top");
        static std::map<u64, int> seen;
        static std::set<std::pair<u64, BoxKey>> seen_top;
        TriBox bb = g_draw_tris[0];
        for (const TriBox& b : g_draw_tris) {
            bb.x0 = std::min(bb.x0, b.x0); bb.y0 = std::min(bb.y0, b.y0);
            bb.x1 = std::max(bb.x1, b.x1); bb.y1 = std::max(bb.y1, b.y1);
        }
        const bool log_it = top ? bb.y1 < 140.0f && seen_top.size() < 5000 && seen_top.insert({g_draw_tex0_hash, box_key(bb)}).second
                                : seen[g_draw_tex0_hash]++ < 12;
        if (log_it) {
            std::fprintf(stderr, "[hudtex] %016llx %s frame %llu box %.0f,%.0f-%.0f,%.0f (%zu tris)\n",
                         (unsigned long long)g_draw_tex0_hash, hud_texture(g_draw_tex0_hash) ? "HUD  " : "other",
                         (unsigned long long)g_epoch, bb.x0, bb.y0, bb.x1, bb.y1, g_draw_tris.size());
        }
    }
    // The Test Menu (its own font, and the gun adjustment's targets) keeps everything where the game puts it:
    // the gun adjustment's right-hand target sits in the bottom band and went out to the right edge.
    // (Neither of the next two holds the PRESS START / FREE PLAY prompts low in the bottom band, on the
    // w 0.1001 text layer: the screens before the SEGA logo draw one of the Test Menu's textures, and the
    // rankings come straight after the route map, so the prompts stayed 4:3 there for a while.)
    const bool prompt = std::fabs(d.bw0 - 0.1001f) < 0.0008f && d.by0 >= 400.0f && d.by1 >= 425.0f && d.bx1 - d.bx0 <= 200.0f;
    {
        static u64 test_menu_epoch = ~0ull;
        const u64 h = g_draw_tex0_hash;
        if (h == 0x05d1720c83028dc6ull || h == 0x2092f564a87194c8ull || h == 0x2d26fd6665364fd2ull ||
            h == 0x9ba77599b33c26ddull || h == 0xba8e75122d1e10a5ull)
            test_menu_epoch = g_epoch;
        if (test_menu_epoch != ~0ull && test_menu_epoch + 2 >= g_epoch && !prompt) HUD_NO;
    }
    // The route map between chapters (and after a game over) keeps everything where the game puts it: its
    // "SKIP WITH THE START BUTTON" is cut into tiles (not the cutscenes' w 0.1001 text), whose 8-line lower
    // slices went to the right edge as score digits, and the START marker's burst at the bottom left was
    // split off to the left edge as player 1's lives. Known by that prompt's first tile (it blinks: the map
    // counts for 2 seconds after it was last drawn).
    {
        static u64 route_map_epoch = ~0ull;
        if (d.flat2d && std::fabs(d.bw0 - 0.1001f) >= 0.0008f && std::fabs(d.bx0 - 352.0f) <= 1.0f && std::fabs(d.by0 - 32.0f) <= 1.0f &&
            std::fabs(d.bx1 - 416.0f) <= 1.0f && std::fabs(d.by1 - 48.0f) <= 1.0f)
            route_map_epoch = g_epoch;
        if (route_map_epoch != ~0ull && route_map_epoch + 120 >= g_epoch && !prompt) HUD_NO;
    }
    // The same prompt sits at the bottom of the PLAYER RANKING screen after the last chapter, y about 408-432:
    // there its lower slices reached the bottom band and went to the right edge as player 2's lives -- a
    // screenshot. Known by its first tile there (any layer), with no shells up; while it is up, nothing in its
    // corner of the bottom band moves.
    {
        static u64 ranking_skip_epoch = ~0ull;
        static float skip_y0 = 0;
        if (d.flat2d && std::fabs(d.bx0 - 352.0f) <= 1.0f && d.by0 >= 396.0f && d.by0 <= 424.0f && std::fabs(d.bx1 - 416.0f) <= 1.0f &&
            std::fabs(d.by1 - d.by0 - 16.0f) <= 1.0f && !shells_lately(30)) {
            ranking_skip_epoch = g_epoch;
            skip_y0 = d.by0;
        }
        if (ranking_skip_epoch != ~0ull && ranking_skip_epoch + 120 >= g_epoch && d.by0 >= skip_y0 - 2.0f && d.by1 <= skip_y0 + 40.0f &&
            d.bx0 >= 340.0f && d.bx1 <= 620.0f)
            HUD_NO;
    }
    if (!g_wide_hud || d.full_screen_2d || g_draw_vertices == 0) HUD_NO;
    // The shotgun shells are small 3D models in front of everything (w about 1000-1300, depth about
    // 8e6 where the scene is at 1.67e7), in a column at each player's side: they move out with the
    // rest of that player's HUD.
    if (!d.flat2d) {
        // A shell is drawn in more than one pass over the same vertices (the brass rim's shine is a
        // pass the CPU can't measure): later passes of a mesh seen as a shell this frame go with it.
        // (Keyed by the vertex buffer; a pass over vertices overlapping the last shell drawn from it
        // this frame, with no bounds of its own or a shell's, goes to that shell's side.)
        struct ShellMesh { int side; u64 epoch; u32 lo, hi; };
        static std::unordered_map<u64, ShellMesh> shell_mesh;
        const bool column = hotd3_shell(d) && (d.bx1 <= 165.0f || d.bx0 >= 475.0f);
        // The shell just fired flies out of the top of the column, away from it, with a flame: the
        // same models (textures seen on a column shell this frame or the last), and the flame's
        // texture, near that side. They go with the column (half of it stayed at the 4:3 place).
        static std::unordered_map<u64, u64> shell_tex;  // texture hash -> last epoch on a column shell
        constexpr u64 kShellFlame = 0x511e587842d9c755ull;
        // (The DBR lab's boss fight draws the flame with another texture, 32x16: it stayed at the 4:3 place
        // with its glow while the shell went out to the side -- Harry's F9 capture, player 2.)
        constexpr u64 kShellFlameBoss = 0x5cfb6144fa9b5fabull;
        const float cx = (d.bx0 + d.bx1) * 0.5f;
        bool flying = false;
        if (!column && (cx < 260.0f || cx > 380.0f)) {
            const auto t = shell_tex.find(g_draw_tex0_hash);
            // The flame's other layers (in the Genome Ward stage another texture, 64x32, drawn over it): flame-like
            // pieces centred near where the flame was drawn this frame or the last (from an F9 capture).
            // (Every flame's centre, this frame's and last frame's: a frame draws several -- most of them
            // older shots' flames far off screen -- and the glow can come before or after its own flame,
            // so matching only the last flame drawn found it about half the time in the DBR lab.)
            struct FlameAt { float x, y; };
            static std::vector<FlameAt> flames_now, flames_last;
            static u64 flames_epoch = ~0ull;
            if (flames_epoch != g_epoch) {
                if (flames_epoch + 1 == g_epoch) flames_last.swap(flames_now); else flames_last.clear();
                flames_now.clear();
                flames_epoch = g_epoch;
            }
            auto near_flame = [&](float x, float y) {
                for (const auto* v : {&flames_now, &flames_last})
                    for (const FlameAt& f : *v)
                        if (std::fabs(x - f.x) <= 60.0f && std::fabs(y - f.y) <= 60.0f) return true;
                return false;
            };
            const bool flame_size = d.bw0 / g_layer_scale > 300.0f && d.bw1 / g_layer_scale < 2200.0f && d.bx1 - d.bx0 <= 220.0f && d.by1 - d.by0 <= 220.0f;
            const float cy = (d.by0 + d.by1) * 0.5f;
            // (The flame's glow in the DBR lab's boss arena: a 64x32 quad drawn additively. Matched by its texture
            // too: by nearness alone it stayed at the 4:3 place now and then -- Harry's F9 capture, player 1.)
            constexpr u64 kShellFlameGlow = 0xbdb3eeee16849721ull;
            if (g_draw_tex0_hash == kShellFlameGlow && flame_size) {
                flying = true;
            } else if (g_draw_tex0_hash == kShellFlame || g_draw_tex0_hash == kShellFlameBoss) {
                // (Right after the shot the flame is bigger and nearer: limits of w 600 and 100 px let its
                // first few frames stay at the 4:3 place before it jumped out.)
                flying = flame_size;
                if (flying && flames_now.size() < 32) flames_now.push_back({cx, cy});
            // (Whatever its depth: in the DBR lab the flame's glow, 64x32 drawn additively, sits at a shell's depth
            // and size, so it was taken for a shell -- not one of the column's -- and stayed at the 4:3 place.)
            // (Any blended draw at a shell's depth and size is the flame too: the shells themselves are opaque. In the
            // DBR lab's boss arena the flame's texture is redrawn as it burns, so its content -- the hash above -- only
            // matched now and then; in the other frames it and its glow stayed at the 4:3 place. Every F9 capture
            // happened to catch a matching frame -- Harry's trace runs.)
            } else if (d.blend && hotd3_shell(d)) {
                flying = true;
                if (flames_now.size() < 32) flames_now.push_back({cx, cy});
            } else if (flame_size && near_flame(cx, cy)) {
                flying = true;
            } else
                flying = hotd3_shell(d) && t != shell_tex.end() && t->second + 1 >= g_epoch;
        }
        const bool shell = column || flying;
        if (column && g_draw_tex0_hash) {
            if (shell_tex.size() > 64) shell_tex.clear();
            shell_tex[g_draw_tex0_hash] = g_epoch;
        }
        int side = 0;
        if (shell) {
            side = column ? (d.bx1 <= 165.0f ? -1 : 1) : (cx < 320.0f ? -1 : 1);
            if (d.mesh_key) {
                if (shell_mesh.size() > 256) shell_mesh.clear();
                shell_mesh[d.mesh_key] = {side, g_epoch, d.mesh_lo, d.mesh_hi};
            }
        } else if (d.mesh_key && ((d.bx0 == 0 && d.bx1 == 0) || hotd3_shell(d))) {
            const auto it = shell_mesh.find(d.mesh_key);
            if (it != shell_mesh.end() && it->second.epoch == g_epoch && d.mesh_lo <= it->second.hi && d.mesh_hi >= it->second.lo)
                side = it->second.side;
        }
        if (!side) HUD_NO;
        g_hud_sides.assign(g_draw_vertices, float(side));
        return true;
    }
    if (g_draw_tris.empty()) HUD_NO;
    // Cutscene character profiles (name, line and description, at one side): the whole profile moves
    // to the edge on its side, decided by where all of last frame's profile pieces lay together (one
    // piece at a time, the pieces near the middle went the wrong way or stayed: split apart).
    // (Only in cutscenes: the tutorial's text boxes use the same layer and stay where they are.)
    // (Not the subtitles' dark box, on the same layer along the bottom, under the centred line: it was
    // sent to the side with a profile's pieces and stuck out past its text.)
    // Off for now: the profiles stay where the game puts them (they're to go to the corners with a
    // zoomed-in cutscene option, HOTD3_CUTSCENE_ZOOM, not done yet). The subtitles' box is on the same
    // layer and was dragged along to a side.
    // With zoomed cutscenes on, the profiles go to the screen's corners: out to the edge on their side, and
    // up (or down) by the letterbox bar's height, into the room the bars left.
    // (The prologue draws its profiles on the HUD layer: those count while no gameplay HUD is up -- not in
    // boss fights, which have letterbox bars too.)
    // The attract tutorial's two lives boxes ("Taking damage will reduce your lives by one.", "When you run
    // out of lives, the game is over.") point down at player 1's lives, which go out to the left edge: the
    // box, its text and its pointer go with them (the other tutorial boxes stay where the game puts them).
    // Known by the box's top frame piece and the pointer's, both drawn only for these two boxes.
    // CONTINUE? and its countdown at a player's side, in a cutscene: out to the edge on that side as in play.
    // In play it goes out as a shot rating would, which needs the shells up lately and no cutscene; with one
    // player out when a cutscene starts it went back to the 4:3 place (Harry's F9 capture: the word's tiles at
    // x 56-240, y 192-224 and the digit's at x 120-176, y 224-288, on the profiles' layer). Known by the word
    // and digit together: the digit under it was drawn this frame or in the last half second.
    if (hotd3_profile_layer_w(d.bw0) && d.flat2d && !d.full_screen_2d) {
        const float ch = d.by1 - d.by0;
        const bool word = d.by0 >= 188.0f && d.by0 <= 196.0f && ch >= 28.0f && ch <= 36.0f;
        const bool digit = d.by0 >= 220.0f && d.by0 <= 228.0f && ch >= 60.0f && ch <= 68.0f;
        // (A little room at each end: player 2's last two tiles, the question mark at x 560-584, stayed behind.)
        const int cs = d.bx0 >= 54.0f && d.bx1 <= 242.0f ? 0 : d.bx0 >= 398.0f && d.bx1 <= 586.0f ? 1 : -1;
        if ((word || digit) && cs >= 0 && g_continue_digit[cs] != ~0ull && g_continue_digit[cs] + 30 >= g_epoch) {
            g_hud_sides.assign(g_draw_vertices, cs ? 1.0f : -1.0f);
            return true;
        }
        // GAME OVER at a player's side, in a cutscene (two players, one out of lives: Harry's F9 capture, the four
        // tiles at x 400-584, y 224-256 for player 2, "still in its 4:3 area"). The word starts with a 128-wide
        // tile at the left end of the side's place; the tiles after it in the same frame go with it.
        static u64 game_over[2] = {~0ull, ~0ull};
        const bool band = d.by0 >= 220.0f && d.by0 <= 228.0f && ch >= 28.0f && ch <= 36.0f;
        if (band && cs >= 0 && g_cutscene_epoch != ~0ull && g_cutscene_epoch + 30 >= g_epoch) {
            const float cw = d.bx1 - d.bx0, start = cs ? 400.0f : 56.0f;
            if (cw >= 120.0f && cw <= 136.0f && std::fabs(d.bx0 - start) <= 2.0f) game_over[cs] = g_epoch;
            if (game_over[cs] == g_epoch) {
                g_hud_sides.assign(g_draw_vertices, cs ? 1.0f : -1.0f);
                return true;
            }
        }
    }
    if (hotd3_profile_layer_w(d.bw0)) {
        static u64 lives_box_epoch = ~0ull;
        if (g_draw_tex0_hash == 0xbc8974acfad69222ull || g_draw_tex0_hash == 0xf20f54605f20b1a0ull) lives_box_epoch = g_epoch;
        if (lives_box_epoch != ~0ull && lives_box_epoch + 1 >= g_epoch && d.by0 >= 250.0f && d.by1 <= 360.0f && d.bx0 >= 80.0f && d.bx1 <= 560.0f) {
            g_hud_sides.assign(g_draw_vertices, -1.0f);
            return true;
        }
    }
    // The attract tutorial's shotgun boxes ("To Reload, pump the shotgun.", "The gun holds 6 shells.") point
    // left at player 1's shells, which go out to the left edge: the box (its frame, text and the gun
    // picture above it) goes with them. Known by the box frame with the pointer at its left end.
    {
        constexpr u64 kPointerBoxFrame = 0xace29df4e1e13286ull;
        static u64 shell_box_epoch = ~0ull;
        if (hotd3_profile_layer_w(d.bw0) && g_draw_tex0_hash == kPointerBoxFrame && d.bx0 <= 100.0f) shell_box_epoch = g_epoch;
        if (shell_box_epoch != ~0ull && shell_box_epoch + 1 >= g_epoch && hotd3_profile_layer_w(d.bw0) &&
            d.by0 >= 150.0f && d.by1 <= 345.0f && d.bx0 >= 80.0f && d.bx1 <= 440.0f) {
            g_hud_sides.assign(g_draw_vertices, -1.0f);
            return true;
        }
    }
    // RELOAD (and its glow) flashes right beside each player's shell column (player 1 x 64-232, player 2
    // mirrored): it goes out to the edge with the shells, as the shot ratings above them do.
    // (Only while that player's shells have been up lately -- they're gone while it's empty -- and not
    // in cutscenes.)
    // (With "Pump the Shotgun!" under it during play, y 275-298.)
    // (Or within that half second, once the shells are back this frame or the last: firing straight after a
    // cutscene, RELOAD came up in two pieces -- its top went out with the grouping, its bottom row stayed.)
    const auto shells_back = [] {
        for (int p = 0; p < 2; ++p)
            if (const u64 at = g_shells_epoch[p].load(std::memory_order_relaxed); at != ~0ull && at + 1 >= g_epoch) return true;
        return false;
    };
    // (Not the red brackets on a boss's WEAK POINT card, 32x32 like one of RELOAD's tiles: the Fool's lower left
    // one, at x 128-160, y 264-296, went off to the left edge alone -- Harry's F9 capture. Known by their two pictures.)
    const bool weak_bracket = g_draw_tex0_hash == 0x97b7274e09096096ull || g_draw_tex0_hash == 0x1c17bafb54dc98d7ull;
    // (Or with the RESCUE! popup up: the shells are hidden then and the frame's last copy counted as a cutscene, so
    // a RELOAD under RESCUE! stayed in the 4:3 place -- Harry: "the reload text goes back to 4:3 when the RESCUE
    // text is over it", F9 capture with cutscene_ago 1 and shells 121 frames before.)
    const bool rescue_up = g_rescue_epoch != ~0ull && g_rescue_epoch + 30 >= g_epoch;
    if (!weak_bracket && hotd3_hud_layer_w(d.bw0) && d.by0 >= 220.0f && d.by1 <= 306.0f && d.by1 - d.by0 <= 56.0f &&
        (g_epoch > g_cutscene_epoch + 30 || shells_back() || rescue_up)) {
        // (Or while that player's RELOAD has been up all along: with the shotgun left empty for more than ten
        // seconds the shells were long gone, RELOAD went out by another rule and "Pump the Shotgun!" under it stayed
        // in the 4:3 place -- Harry's F9 capture, shells last seen 748 frames before.)
        const auto lately = [](int p) {
            const u64 at = g_shells_epoch[p].load(std::memory_order_relaxed), rl = g_reload_epoch[p].load(std::memory_order_relaxed);
            return (at != ~0ull && at + 600 >= g_epoch) || (rl != ~0ull && rl + 90 >= g_epoch);
        };
        if (d.bx0 >= 56.0f && d.bx1 <= 240.0f && lately(0)) { g_reload_epoch[0] = g_epoch; g_hud_sides.assign(g_draw_vertices, -1.0f); g_hud_prompt = true; return true; }
        if (d.bx0 >= 400.0f && d.bx1 <= 584.0f && lately(1)) { g_reload_epoch[1] = g_epoch; g_hud_sides.assign(g_draw_vertices, 1.0f); g_hud_prompt = true; return true; }
    }
    // "Pump the Shotgun!" under a RELOAD that went out: with it, whatever layer and glow it has (it stayed in the 4:3
    // place while RELOAD went to the edge -- a screenshot). Only while that player's RELOAD is up.
    if (!weak_bracket && d.flat2d && !d.full_screen_2d && (hotd3_hud_layer_w(d.bw0) || hotd3_text_layer_w(d.bw0) || hotd3_profile_layer_w(d.bw0)) &&
        d.by0 >= 255.0f && d.by1 <= 324.0f && d.by1 - d.by0 <= 56.0f) {
        // (To 324: the Japanese prompt's second line ends right at 320, and its bottom row stayed in the 4:3 place --
        // Harry's F9 capture.)
        const auto up = [](int p) { const u64 at = g_reload_epoch[p].load(std::memory_order_relaxed); return at != ~0ull && at + 2 >= g_epoch; };
        if (d.bx0 >= 20.0f && d.bx1 <= 290.0f && up(0)) { g_hud_sides.assign(g_draw_vertices, -1.0f); g_hud_prompt = true; return true; }
        if (d.bx0 >= 350.0f && d.bx1 <= 620.0f && up(1)) { g_hud_sides.assign(g_draw_vertices, 1.0f); g_hud_prompt = true; return true; }
    }
    // (Or the shells up this frame or the last: play has resumed. Right after a cutscene, before the score
    // panel was back, a shot rating was taken for a profile for half a second and kept in place.)
    const auto shells_now = [](int p) { const u64 at = g_shells_epoch[p].load(std::memory_order_relaxed); return at != ~0ull && at + 1 >= g_epoch; };
    const bool gameplay_hud = (g_score_seen_epoch != ~0ull && g_score_seen_epoch + 30 >= g_epoch) || shells_now(0) || shells_now(1);
    if (cutscene_zoom_on() && (hotd3_profile_layer_w(d.bw0) || (hotd3_hud_layer_w(d.bw0) && !gameplay_hud)) &&
        g_epoch <= g_cutscene_epoch + 30 && d.by0 < 360.0f && d.by1 <= 372.0f) {
        if (g_profile_frame != g_epoch) {
            g_profile_prev = g_profile_cur;
            g_profile_cur = TriBox{1e30f, 1e30f, -1e30f, -1e30f};
            g_profile_frame = g_epoch;
        }
        g_profile_cur.x0 = std::min(g_profile_cur.x0, d.bx0); g_profile_cur.x1 = std::max(g_profile_cur.x1, d.bx1);
        g_profile_cur.y0 = std::min(g_profile_cur.y0, d.by0); g_profile_cur.y1 = std::max(g_profile_cur.y1, d.by1);
        const TriBox& u = g_profile_prev.x1 > g_profile_prev.x0 ? g_profile_prev : g_profile_cur;
        // (On the HUD layer, only what reaches toward a side, as the profiles do: not the captions typed out
        // across the picture at the start of the prologue.)
        if (!hotd3_profile_layer_w(d.bw0) && !(u.x0 < 80.0f || u.x1 > 560.0f)) HUD_NO;
        g_hud_sides.assign(g_draw_vertices, u.x0 + u.x1 < 640.0f ? -1.0f : 1.0f);
        const float bar = g_bar_h.load(std::memory_order_relaxed);
        // (Up into the top bar's room; a profile in the lower half goes down only as far as the subtitles allow.)
        // (At the top right, no higher than under "SKIP WITH THE START BUTTON", which ends at y 54.)
        const float dy = u.y0 + u.y1 >= 480.0f ? std::clamp(372.0f - u.y1, 0.0f, bar)
                         : u.x0 + u.x1 >= 640.0f ? -std::clamp(u.y0 - 60.0f, 0.0f, bar) : -bar;
        g_profile_shift_y = 2.0f * dy / 480.0f;
        if (static const bool tp = std::getenv("HOTD3_TRACE_PROFILE") != nullptr; tp)
            std::fprintf(stderr, "[profile] frame %llu box %.0f,%.0f-%.0f,%.0f group %.0f,%.0f-%.0f,%.0f bar %g shift %g\n", (unsigned long long)g_epoch,
                         d.bx0, d.by0, d.bx1, d.by1, u.x0, u.y0, u.x1, u.y1, bar, g_profile_shift_y);
        return true;
    }
    // HOTD3's HUD sits in fixed places: each player's shotgun shells in a column at the side
    // (shells ejected during a reload fall from there), and the player's label and lives (and the
    // PRESS START / CREDIT prompts) along the bottom. 2D elements lying in those places move out to
    // the widescreen edge on their side; anything reaching toward the middle (RELOAD prompts, text
    // across the bottom, menus) stays where the game put it. Text is often drawn a letter at a time:
    // the draws of each frame are grouped into elements (side by side on a line), decided as a whole,
    // and the decision is used from the next frame on (by the draw's place on screen).
    if (g_hud_frame != g_epoch) {
        close_hotd3_hud_frame();
        g_hud_frame = g_epoch;
    }
    TriBox box{d.bx0, d.by0, d.bx1, d.by1};
    box.text = std::fabs(d.bw0 - 0.1001f) < 0.0008f;
    box.hudl = hotd3_hud_layer_w(d.bw0);
    box.target = d.surf.color_base;
    // (Not picture tiles reaching the screen's edge, 100 or more across: the Sofdec / ADX logo screen is drawn
    // in tiles to a picture of its own, and its right-hand ones, 128 wide at x 512-640, were grouped with player 2's
    // PRESS START / FREE PLAY below them, which then stayed in the 4:3 place -- Harry's F9 capture.)
    const bool edge_tile = box.x1 - box.x0 >= 100.0f && (box.x0 <= 1.0f || box.x1 >= 639.0f);
    if (box.x1 - box.x0 <= 200.0f && box.y1 - box.y0 <= 200.0f && !edge_tile) g_hud_frame_tris.push_back(box);
    else if (box.x1 - box.x0 <= 480.0f && box.y1 - box.y0 <= 64.0f) note_wide(box);
    // HOLD YOUR FIRE! (its three tiles, by content) goes to the edge on its side wherever it is: along the bottom
    // in cutscenes, and mid-height under a player's side during a RESCUE! (it stayed in the 4:3 place there --
    // Harry: "the HOLD YOUR FIRE isnt aligned on the right").
    if (const int hold_tile = hold_fire_tile(d); hold_tile >= 0) {
        static struct { float x0 = 0, y0 = 0; int side = 0; u64 epoch = ~0ull; } hyf;
        // (By its first tile's place, which every tile of it follows: the last tile alone sits right of centre.)
        if (hold_tile == 0 || hyf.epoch == ~0ull || hyf.epoch + 1 < g_epoch || std::fabs(box.y0 - hyf.y0) > 2.0f)
            hyf = {box.x0, box.y0, 0, g_epoch};
        if (hold_tile == 0) {
            const float c = (box.x0 + box.x1) * 0.5f;
            hyf.side = c < 260.0f ? -1 : c > 380.0f ? 1 : 0;  // (one in the middle stays)
        }
        if (!hyf.side) HUD_NO;
        g_hud_sides.assign(g_draw_vertices, float(hyf.side));
        return true;
    }
    const auto it = g_hud_prev_side.find(box_key(box));
    // Not seen last frame (a new prompt): only the unambiguous places.
    // Text layers (subtitles, captions, ratings: typed out a letter at a time) never go by a single
    // letter: a new letter waits for its line's decision next frame (a subtitle's first letters,
    // at the side, used to leave for the edge).
    const bool text = std::fabs(d.bw0 - 0.1001f) < 0.0008f || hotd3_text_layer_w(d.bw0);
    // "SKIP WITH THE START BUTTON" (cutscenes, top right): every piece of it, at once. It blinks and is
    // drawn in layers whose letters group differently from frame to frame (halves of it were left behind).
    // Only on its own layer (w 0.1001): the boss's health bar sits in the same place, and as the
    // letterbox bars slide away it used to lose its right end to the side.
    const bool skip = std::fabs(d.bw0 - 0.1001f) < 0.0008f && box.y0 >= 16.0f && box.y1 <= 76.0f && box.x0 >= 160.0f;  // (160: other languages' longer prompts)
    const int near = it == g_hud_prev_side.end() && !skip ? hud_near_side(box) : 99;
    int side = skip ? 1
               : it != g_hud_prev_side.end() ? it->second
               : near != 99 ? near
               // A new text piece low in the bottom band (PRESS START / FREE PLAY / INSERT COIN under each
               // player's side, with separate coin chutes): goes by its own place at once -- it used to show a
               // frame in the 4:3 spot first, then jump out. (Subtitles end above this band.)
               // (Only pieces clearly in a player's own spot -- player 1's prompt spans x 46-238, player 2's
               // 398-590: with a common chute the one prompt is centred, x 236-404, and a new piece of it
               // near either end used to go to the side for a frame.)
               : text && box.y0 >= 400.0f && box.y1 >= 425.0f && box.x1 - box.x0 <= 200.0f
                   // (HOLD YOUR FIRE! ends at x 223: its last letters, 204-220, start past 200.)
                   ? (box.x0 < 230.0f && box.x1 <= 240.0f ? -1 : box.x0 >= 398.0f && box.x1 > 410.0f ? 1 : 0)
               : text ? 0 : hud_zone(box.x0, box.y0, box.x1, box.y1, true, false, box.hudl);
    // Along the bottom (HOLD YOUR FIRE, PRESS START / FREE PLAY in cutscenes): a piece that was at a side
    // stays there through a few frames' decisions of "middle" (they blink and fade, and now and then
    // a frame's grouping left them in the middle for a frame: they jumped in and back out).
    if (box.y0 >= 380.0f && box.y1 >= 425.0f) {
        struct Sticky { int side = 0; u64 seen = 0; u64 zero_since = ~0ull; };
        static std::map<BoxKey, Sticky> sticky;
        if (sticky.size() > 4096) sticky.clear();
        Sticky& st = sticky[box_key(box)];
        if (side) {
            st.side = side; st.seen = g_epoch; st.zero_since = ~0ull;
        } else if (st.side && g_epoch - st.seen <= 600) {
            if (st.zero_since == ~0ull) st.zero_since = g_epoch;
            if (g_epoch - st.zero_since < 6) side = st.side;
            else st.side = 0;
        }
    }
    if (static const bool ts = std::getenv("HOTD3_TRACE_SUB") != nullptr; ts && box.y0 >= 360.0f && box.y1 <= 425.0f)
        std::fprintf(stderr, "[sub] frame %llu box %.0f,%.0f-%.0f,%.0f w %g side %d (skip %d prev %d near %d text %d)\n",
                     (unsigned long long)g_epoch, box.x0, box.y0, box.x1, box.y1, d.bw0, side, int(skip),
                     it != g_hud_prev_side.end() ? it->second : 99, near, int(text));
    if (static const bool tb = std::getenv("HOTD3_TRACE_BOTTOM") != nullptr; tb && box.y0 >= 400.0f)
        std::fprintf(stderr, "[bottom] frame %llu box %.0f,%.0f-%.0f,%.0f w %g side %d (prev %d near %d text %d) cut %llu\n",
                     (unsigned long long)g_epoch, box.x0, box.y0, box.x1, box.y1, d.bw0, side,
                     it != g_hud_prev_side.end() ? it->second : 99, near, int(text), (unsigned long long)g_cutscene_epoch);
    // The continue countdown's digit goes with the CONTINUE? above it (with two players, player 2's
    // CONTINUE? went out to the right and its digit stayed nearer the middle -- Harry's F9 capture).
    // The digit is drawn after the word, right below it (64 high) and within its width.
    // (Known by the word's line, not its first tile: each language draws its own word -- in German the
    // word went out and the digit stayed in the 4:3 place, Harry's F9 capture. The word: pieces 28-36 high
    // that moved, on one line mid-screen; its left end is the first piece's.)
    {
        static struct { int side = 0; u64 epoch = ~0ull; float x0 = 0, y0 = 0, y1 = 0; } cont;
        const float h = box.y1 - box.y0;
        if (side && h >= 28.0f && h <= 36.0f && box.y0 >= 150.0f && box.y1 <= 300.0f) {
            if (cont.epoch == g_epoch && cont.side == side && std::fabs(box.y0 - cont.y0) <= 2.0f) cont.x0 = std::min(cont.x0, box.x0);
            else cont = {side, g_epoch, box.x0, box.y0, box.y1};
        } else if (!side && cont.epoch != ~0ull && cont.epoch + 1 >= g_epoch && h >= 48.0f && h <= 80.0f && box.y0 >= cont.y1 - 2.0f &&
                   box.y0 <= cont.y1 + 16.0f && box.x0 >= cont.x0 - 8.0f && box.x1 <= cont.x0 + 200.0f)
            side = cont.side;
    }
    // A thin slice (8 lines) right under a piece that moved this frame, within its width, goes with it: in a
    // cutscene the BONUS LIFE popup's life symbol came apart -- its bottom slice, too thin for the popup rule,
    // stayed in the 4:3 place (F9 captures).
    {
        struct Moved { TriBox b; int side; };
        static std::vector<Moved> moved;
        static u64 moved_epoch = ~0ull;
        if (moved_epoch != g_epoch) { moved.clear(); moved_epoch = g_epoch; }
        if (!side && box.y1 - box.y0 <= 8.5f)
            for (const Moved& m : moved)
                if (std::fabs(box.y0 - m.b.y1) <= 1.0f && box.x0 >= m.b.x0 - 1.0f && box.x1 <= m.b.x1 + 1.0f) { side = m.side; break; }
        if (side && moved.size() < 256) moved.push_back({box, side});
    }
    if (side && touches_wide(box)) side = 0;
    if (!side) HUD_NO;
    g_hud_sides.assign(g_draw_vertices, float(side));
    return true;
}

// Textures, uniforms and pipeline state shared by both vertex paths.
bool rendered_texture(const Texture& t);
bool had_3d_this_frame(u32 base);
bool shown_outside_gameplay(u32 base, const DrawState& d);
extern std::map<u32, u64> g_3d_drawn;
dev::Tex g_fb_copy;
int g_fb_copy_w = 0, g_fb_copy_h = 0;
// Copy of the bound target for a draw that samples it: only the part the draw can read
// when that is known (d.fb_bounds), else all of it.
dev::Tex feedback_copy(dev::Tex src, const DrawState& d) {
    if (!g_fb_copy || g_fb_copy_w != g_cur_gw || g_fb_copy_h != g_cur_gh) {
        if (g_fb_copy) g_dev->destroy_texture(g_fb_copy);
        g_fb_copy = g_dev->create_texture(g_cur_gw, g_cur_gh, 1, dev::Fmt::BGRA8);
        g_fb_copy_w = g_cur_gw;
        g_fb_copy_h = g_cur_gh;
    }
    int x0 = 0, y0 = 0, x1 = g_cur_gw, y1 = g_cur_gh;
    if (d.fb_bounds) {
        // Guest pixels -> target texels (widescreen: the 4:3 picture sits in the middle).
        // Distortion sprites spread across the whole width (see feedback_sprites) read
        // the widened target with that same mapping: the copy must cover what they read,
        // or near the sides they sample stale texels (hard-edged smears).
        const bool spread = g_cur_wide < 1.0f && d.blend && !d.full_screen_2d;
        const float off = spread ? 0.0f : float(g_cur_gw - g_cur_native_w * g_scale) / 2;
        const float sx = spread ? float(g_cur_gw) / float(g_cur_native_w) : float(g_scale);
        x0 = std::clamp(int(std::floor(off + d.fbx0 * sx)), 0, g_cur_gw);
        x1 = std::clamp(int(std::ceil(off + d.fbx1 * sx)), 0, g_cur_gw);
        y0 = std::clamp(int(std::floor(d.fby0 * float(g_scale))), 0, g_cur_gh);
        y1 = std::clamp(int(std::ceil(d.fby1 * float(g_scale))), 0, g_cur_gh);
        if (x1 <= x0 || y1 <= y0) return g_fb_copy;
    }
    ++g_n_fb_copy;
    g_fb_copy_px += u64(x1 - x0) * u64(y1 - y0);
    g_dev->copy_region(src, g_fb_copy, x0, y0, x1 - x0, y1 - y0);
    return g_fb_copy;
}

dev::DrawCall g_dc;  // the draw being set up
extern const DrawState* g_trace_d;
extern const char* g_trace_path;

// NV2A (GL-valued) enums -> device enums.
u8 stencil_op(u32 op) {
    switch (op) {
        case 0x0000: return dev::kZero;
        case 0x1E01: return dev::kReplace;
        case 0x1E02: return dev::kIncr;
        case 0x1E03: return dev::kDecr;
        case 0x150A: return dev::kInvert;
        case 0x8507: return dev::kIncrWrap;
        case 0x8508: return dev::kDecrWrap;
        default: return dev::kKeep;
    }
}
u8 blend_factor(u32 f) {
    switch (f) {
        case 0x0000: return dev::kZeroF;
        case 0x0001: return dev::kOne;
        case 0x0300: return dev::kSrcColor;
        case 0x0301: return dev::kOneMinusSrcColor;
        case 0x0302: return dev::kSrcAlpha;
        case 0x0303: return dev::kOneMinusSrcAlpha;
        case 0x0304: return dev::kDstAlpha;
        case 0x0305: return dev::kOneMinusDstAlpha;
        case 0x0306: return dev::kDstColor;
        case 0x0307: return dev::kOneMinusDstColor;
        case 0x0308: return dev::kSrcAlphaSaturate;
        case 0x8001: return dev::kConstColor;
        case 0x8002: return dev::kOneMinusConstColor;
        case 0x8003: return dev::kConstAlpha;
        case 0x8004: return dev::kOneMinusConstAlpha;
        default: return dev::kOne;
    }
}
u8 blend_eq(u32 e) {
    switch (e) {
        case 0x800A: return dev::kSub;
        case 0x800B: return dev::kRevSub;
        case 0x8007: return dev::kMin;
        case 0x8008: return dev::kMax;
        default: return dev::kAdd;  // FUNC_ADD 0x8006 (and anything unsupported)
    }
}
dev::Topology topology(u32 gl_prim) {
    switch (gl_prim) {
        case 0x0000: return dev::kPoints;
        case 0x0001: return dev::kLines;
        case 0x0002: return dev::kLineLoop;
        case 0x0003: return dev::kLineStrip;
        case 0x0005: return dev::kTriStrip;
        case 0x0006: return dev::kTriFan;
        default: return dev::kTriangles;
    }
}

// The staff roll (during the ending: stage 7 at 0x27A118, as Harry's F9 capture's RAM shows): its names scroll
// in from the right and out at the left on the band at y 352-416 (names' lines at 360-408; Harry's F9 captures).
// In widescreen the game keeps them until they're past the wide picture's edges (hooks.cpp, staff_roll), so
// they're drawn across the whole width, not cut at the 4:3 edges.
u64 g_staff_band_epoch = ~0ull;  // when the staff roll's dark band (0,352-640,416) was last drawn
bool staff_roll_draw(const DrawState& d) {
    if (std::fabs(d.bx0) < 1.0f && std::fabs(d.bx1 - 640.0f) < 1.0f && std::fabs(d.by0 - 352.0f) < 1.0f && std::fabs(d.by1 - 416.0f) < 1.0f)
        g_staff_band_epoch = g_epoch;
    // (Only while the band is up and not on the 4:3 screens: the rankings after the ending, still stage 7, had
    // their SCORE box moved -- Harry's screenshot.)
    if (g_staff_band_epoch == ~0ull || g_epoch > g_staff_band_epoch + 1 || four3_screen()) return false;
    // (Only the roll's own layer, w 84.08 in the captures: the ending's subtitles, w 0.10, sit on the same lines
    // in some scenes and were spread apart letter by letter -- Harry's screenshot.)
    return g_cur_wide < 1.0f && d.flat2d && d.surf.width == 640 && d.by0 >= 340.0f && d.by1 <= 420.0f &&
           d.bw0 > 60.0f && d.bw0 < 110.0f && hotd3::rd<uint16_t>(0x0027A118u) == 7;
}

void setup_draw(const DrawState& d, dev::Program prog) {
    g_trace_d = &d;
    std::optional<ProfScope> ps;
    g_dc = dev::DrawCall{};
    g_dc.prog = prog;
    dev::RasterState& rs = g_dc.rs;
    ps.emplace(g_prof_texbind);

    // Textures (bound before drawing: may write back surfaces used as textures)
    float scale[8], tex_wide[4] = {1, 1, 1, 1};
    g_draw_tex0_hash = 0;
    g_draw_tex0_moving = false;
    g_draw_tex0_shape = 0;
    for (int i = 0; i < 4; ++i) {
        scale[2 * i] = scale[2 * i + 1] = 1.0f;
        const u32 mode = (d.stage_modes >> (5 * i)) & 0x1F;
        if (i >= d.tex_used || !mode || mode == 4 || !d.tex[i].enabled) continue;
        const Texture& t = d.tex[i];
        bool alpha_one = false;
        dev::Tex tex = texture_for(t, &tex_wide[i], i == 0 ? &g_draw_tex0_hash : nullptr, &alpha_one);
        // Sampling the target being drawn into (water distortion re-reads the picture): GPUs
        // leave that undefined (tile-shaped garbage on NVIDIA). Sample a copy of it instead,
        // as the hardware reads what was there before the draw.
        if (tex && tex == g_cur_color_tex) tex = feedback_copy(tex, d);
        // HOTD3_DUMP_TEX=HASH[,HASH...] (dev): save those textures (stage 0, once each) to work/texdump/HASH.png.
        if (static const char* dt = std::getenv("HOTD3_DUMP_TEX"); dt && i == 0 && tex && t.w && t.h) {
            static std::set<u64> done;
            char hx[24];
            std::snprintf(hx, sizeof hx, "%016llx", (unsigned long long)g_draw_tex0_hash);
            const bool all = (!std::strncmp(dt, "all", 3) && t.w >= 128 && t.h >= 32) ||  // (all: every big one; text: the text layer's)
                             (!std::strncmp(dt, "text", 4) && std::fabs(d.bw0 - 0.1001f) < 0.0008f && d.surf.width == 640);
            if ((all || std::strstr(dt, hx)) && done.insert(g_draw_tex0_hash).second) {
                std::vector<uint8_t> px(size_t(t.w) * t.h * 4);
                g_dev->read(tex, int(t.w), int(t.h), px.data());
                for (size_t k = 0; k + 3 < px.size(); k += 4) std::swap(px[k], px[k + 2]);  // BGRA -> RGBA
                std::filesystem::create_directories("work/texdump");
                const std::string path = std::string("work/texdump/") + hx + ".png";
                stbi_write_png(path.c_str(), int(t.w), int(t.h), 4, px.data(), int(t.w) * 4);
                std::fprintf(stderr, "[tex] saved %s (%ux%u)\n", path.c_str(), t.w, t.h);
            }
        }
        const int slot = t.cube ? 4 + i : i;  // shader bindings 4-7 / 8-11
        g_dc.tex[slot] = tex;
        dev::SamplerDesc& sd = g_dc.samp[slot];
        // Minification as the game asks (trilinear for most 3D textures): without the mip
        // chain, detailed textures (city windows) shimmer and flicker at a distance.
        // Textures with a single level (render targets, rect textures) sample level 0.
        // NV2A min filters: 1 nearest, 2 linear, 3-6 nearest/linear x mip nearest/linear.
        const u32 mf = t.min_filter < 7 ? t.min_filter : 2;
        sd.min = (mf == 1 || mf == 3 || mf == 5) ? dev::kNearest : dev::kLinear;
        sd.mip = mf == 3 || mf == 4 ? dev::kMipNearest : mf == 5 || mf == 6 ? dev::kMipLinear : dev::kMipNone;
        sd.mag = t.filter_linear ? dev::kLinear : dev::kNearest;
        // HUD Scale Filtering (HOTD3_HUD_FILTER=point): the flat pictures and text the game lays over the scene are
        // sampled nearest, for sharp, blocky pixels at a high resolution (Harry). Not pictures the game rendered
        // itself (scene transitions) and not the movies.
        // Linear is forced as well: the game itself asks for nearest filtering on much of its 2D (the logos, the
        // lives), which left those blocky whatever the setting said (Harry: "the hud scale filter does not work,
        // only works on crosshair").
        if (static const int hud_mode = [] {
                const char* e = std::getenv("HOTD3_HUD_FILTER");
                return !e || !*e ? 0 : !std::strcmp(e, "point") ? 1 : !std::strcmp(e, "linear") ? 2 : 0;
            }();
            hud_mode && (d.flat2d || d.hud2d) && !t.cube && !(t.linear && t.fmt == 0x12) && !rendered_texture(t) &&
            // (Harry: "whatever you do, do not affect 3d graphics" -- in a frame with a 3D scene only what is on the
            // HUD's and the text's own layers: flat sprites that belong to the scene, sparks and smoke, are left.)
            (g_3d_epoch != g_epoch || hotd3_hud_layer_w(d.bw0) || hotd3_text_layer_w(d.bw0) || hotd3_profile_layer_w(d.bw0) ||
             text_layer_unscaled_w(d.bw0) || std::fabs(d.bw0 - 0.1005f) < 0.0008f)) {
            sd.min = sd.mag = hud_mode == 1 ? dev::kNearest : dev::kLinear;
            sd.mip = dev::kMipNone;
            ++g_hud_forced;
        }
        sd.lod_bias = t.lod_bias;
        sd.min_lod = t.min_lod;
        sd.max_lod = t.max_lod;
        sd.wrap_u = dev_wrap(t.addr_u);
        sd.wrap_v = dev_wrap(t.addr_v);
        sd.alpha_one = alpha_one;
        const Vec4 b = argb(t.border);
        std::memcpy(sd.border, b.data(), sizeof sd.border);
        if (t.linear) {  // rect textures use texel coordinates
            scale[2 * i] = 1.0f / float(t.w);
            scale[2 * i + 1] = 1.0f / float(t.h);
        }
    }

    // Stutter log: the route map's P marker and the end of its route line, each frame they move
    // (after a game over the P should glide; this tells a game-side step back from a display one).
    static const bool trace_map = std::getenv("HOTD3_TRACE_MAP") != nullptr;  // (dev; it was always on, up to 3000 log lines)
    if (trace_map && d.flat2d && (g_draw_tex0_hash == 0x7b4e0e8bc8bd4e5bull || g_draw_tex0_hash == 0x522dbf49fe609fb6ull)) {
        static int lines = 0;
        static float last[2][2] = {{-1, -1}, {-1, -1}};
        const int k = g_draw_tex0_hash == 0x7b4e0e8bc8bd4e5bull ? 0 : 1;
        if ((d.bx0 != last[k][0] || d.by0 != last[k][1]) && lines < 3000) {
            ++lines;
            last[k][0] = d.bx0; last[k][1] = d.by0;
            std::fprintf(stderr, "[mapP] %s epoch %llu t %.1f ms box %.2f,%.2f-%.2f,%.2f\n", k ? "line" : "P   ",
                         (unsigned long long)g_epoch, log::uptime() * 1000.0, d.bx0, d.by0, d.bx1, d.by1);
        }
    }
    ps.emplace(g_prof_state);
    // Uniforms (uploaded by the draw, once it knows uHudBase)
    DrawUbo& u = g_draw_ubo;
    u = DrawUbo{};
    for (u32 s = 0; s < 8; ++s) {
        const Rgba a = s < d.comb.stages ? d.comb.st[s].c0 : Rgba{}, b = s < d.comb.stages ? d.comb.st[s].c1 : Rgba{};
        u.c0[s][0] = a.r; u.c0[s][1] = a.g; u.c0[s][2] = a.b; u.c0[s][3] = a.a;
        u.c1[s][0] = b.r; u.c1[s][1] = b.g; u.c1[s][2] = b.b; u.c1[s][3] = b.a;
    }
    for (int i = 0; i < 4; ++i) { u.tex_scale[i][0] = scale[2 * i]; u.tex_scale[i][1] = scale[2 * i + 1]; }
    // Full-screen 2D stretches if it is a solid fill, copies a widened render target (the
    // game's scene) or is blended; an opaque full-screen picture (menu background) keeps
    // its shape so what the game draws over it stays aligned.
    const bool copies_wide = tex_wide[0] < 1.0f || tex_wide[1] < 1.0f || tex_wide[2] < 1.0f || tex_wide[3] < 1.0f;
    // Blended full-screen layers with small textures are effects (glows, the crack
    // overlay) and stretch; full-screen pictures (menu backgrounds 512x512, movie frames
    // 640x480) keep their shape so what is drawn over them stays aligned.
    const bool effect_layer = d.blend && d.tex[0].w <= 256 && d.tex[0].h <= 256;
    // Screen transitions drawn from an offscreen buffer (the game-over TV static, which
    // narrows from full width to a band): full height, centred, blended -- stretched about
    // the centre so the whole widescreen takes part. Movie frames (640x480) are excluded.
    if (!d.flat2d && d.gl_prim == 0x0004) g_3d_drawn[d.surf.color_base] = g_epoch;
    // SMAA: the scene (anything but overlays) changed this target since it was last
    // anti-aliased; 3D from the vertex paths (not the CPU path's screen-space vertices).
    if (!d.overlay2d) g_smaa_dirty[d.surf.color_base] = true;
    // (The shells count as HUD. A flat draw over the whole picture counts as scene: the widescreen scene arrives as one.)
    // Smooth HUD: a flat draw over the whole target after its pre-HUD picture was kept (a fade, a whole new picture)
    // becomes part of the scene -- the picture is kept again at the next HUD piece.
    // (Drawn into the kept picture as well where that can be done, so the HUD under a fade stays HUD.)
    if (!g_prehud_replay.to && ((d.hud2d && !d.overlay2d) || (d.flat2d && d.full_screen_2d)))  // (not the copy that just gave it one)
        if (const auto it = g_prehud.find(d.surf.color_base); it != g_prehud.end() && it->second.epoch == g_epoch && !it->second.dirty) {
            if (!d.depth_test && it->second.tex) g_prehud_replay = {it->second.tex, dev::Tex{}, it->second.w, it->second.h};
            else it->second.dirty = true;
        }
    if (d.depth_test && d.gl_prim == 0x0004 && std::strcmp(g_trace_path, "cpu") != 0) g_3d_epoch = g_epoch;
    const bool centred_transition = d.flat2d && d.blend && d.tex_used && d.tex[0].linear && rendered_texture(d.tex[0]) &&
                                    !(d.tex[0].w == 640 && d.tex[0].h == 480) && d.by0 <= 2.0f &&
                                    d.by1 >= float(d.surf.height) - 2.0f && d.bx1 - d.bx0 > float(d.surf.width) / 2 &&
                                    std::fabs(d.bx0 + d.bx1 - float(d.surf.width)) < 4.0f &&
                                    // The same buffer carries the mission-load map, a 3D scene rendered
                                    // into it (4:3 content, keeps its shape); the static is flat noise.
                                    !had_3d_this_frame(d.tex[0].base) && !shown_outside_gameplay(d.tex[0].base, d);
    // (Tall ones only: the subtitles' shadow strip spans the 4:3 width and keeps it.)
    const bool band_fade = d.full_screen_2d && d.blend && (d.by0 > 2.0f || d.by1 < float(d.surf.height) - 2.0f) && d.by1 - d.by0 >= 200.0f;
    const bool stretch = (d.full_screen_2d && (!d.textured() || copies_wide || effect_layer || band_fade)) || centred_transition;
    // A full-screen copy of a widened target reads all of it, whatever the destination
    // (blur and glow passes copy the scene into smaller buffers).
    // A mesh drawing the widened scene back over (nearly) the whole screen is a screen
    // distortion effect (the glass shattering when you're hit): it spans the whole width
    // too. Smaller ones (preview boxes) keep their shape.
    // Bounds come from the CPU's vertex evaluation, which can't do every vertex program
    // (it returns zeros): a big mesh without usable bounds is taken as covering the screen.
    const bool no_bounds = d.bx1 - d.bx0 < 1.0f && d.by1 - d.by0 < 1.0f;
    const bool screen_effect = copies_wide && !d.full_screen_2d &&
                               ((d.bx1 - d.bx0 >= float(d.surf.width) - 40.0f && d.by1 - d.by0 >= float(d.surf.height) - 40.0f) ||
                                (d.big_mesh && no_bounds));
    // Distortion sprites that sample the picture they draw into (the heat haze at the GALE
    // fight: ~190-pixel squares offset by a small noise texture, scattered over the 640-wide
    // view): spread across the whole width with the same mapping as their reads of the
    // widened picture, so the haze covers the widescreen sides too instead of only the
    // 4:3 middle (with a seam where it ended).
    bool reads_itself = false;
    for (int i = 0; i < 4; ++i)
        reads_itself |= tex_wide[i] < 1.0f && d.tex[i].base == d.surf.color_base;
    const bool feedback_sprites = g_cur_wide < 1.0f && reads_itself && d.blend && !d.full_screen_2d;
    const bool full_read = (stretch && (g_cur_wide < 1.0f || copies_wide)) || screen_effect || feedback_sprites;
    u.wide = full_read ? -1.0f : g_cur_wide;
    // The shotgun shells (small 3D models in front of everything at each player's side): the
    // crosshair shows while a player's are on screen (when that player can shoot).
    if (static const bool ts = std::getenv("HOTD3_TRACE_SHELLS") != nullptr; ts && !d.flat2d && d.surf.width == 640 && d.bx1 <= 165.0f && d.bx1 > d.bx0 && d.by0 >= 150.0f && d.bx1 - d.bx0 <= 100.0f && g_epoch % 60 == 0)
        std::fprintf(stderr, "[shellc] epoch %llu box %.0f,%.0f-%.0f,%.0f w %g..%g z %g..%g ls %g shell %d\n", (unsigned long long)g_epoch, d.bx0, d.by0, d.bx1, d.by1, d.bw0, d.bw1, d.bz0, d.bz1, g_layer_scale, int(hotd3_shell(d)));
    if (!d.flat2d && d.surf.width == 640 && d.surf.height == 480 && hotd3_shell(d) && d.by0 >= 150.0f) {
        if (static const bool ts = std::getenv("HOTD3_TRACE_SHELLS") != nullptr; ts && g_epoch % 60 == 0)
            std::fprintf(stderr, "[shells] epoch %llu box %.0f,%.0f-%.0f,%.0f w %g z %g..%g\n", (unsigned long long)g_epoch, d.bx0, d.by0, d.bx1, d.by1, d.bw0, d.bz0, d.bz1);
        if (d.bx1 <= 165.0f) g_shells_epoch[0] = g_epoch;
        else if (d.bx0 >= 475.0f) g_shells_epoch[1] = g_epoch;
    }
    // Cutscene letterbox bars and movie frames: not a screen to shoot at (the crosshair stays hidden).
    // (The secret ending draws its bars with a texture, on another layer: 0-64 and 416-480, from F9 captures.)
    constexpr u64 kSecretBar = 0x522dbf49fe609fb6ull;
    const bool textured_bar = g_draw_tex0_hash == kSecretBar && d.bx0 <= 6.0f && d.bx1 >= 634.0f && d.by1 - d.by0 < 100.0f;
    if ((((d.flat2d || d.full_screen_2d) && !d.textured() && (std::fabs(d.bw0 - 0.101f) < 0.0005f || !d.flat2d)) || textured_bar) &&
        d.bx1 - d.bx0 >= 600.0f && d.by1 - d.by0 < 100.0f) {
        note_cutscene(__LINE__);
        // (Zoomed cutscenes: the bar's height. Top bar: from the top edge; bottom bar: to the bottom edge.)
        if (d.surf.width == 640 && d.surf.height == 480 && (d.by0 <= 6.0f || d.by1 >= 474.0f)) {
            const float bh = d.by0 <= 6.0f ? std::max(0.0f, d.by1) : std::max(0.0f, 480.0f - d.by0);
            if (g_bar_frame != g_epoch) { g_bar_frame = g_epoch; g_bar_h_frame = 0; }
            g_bar_h_frame = std::max(g_bar_h_frame, std::min(bh, 120.0f));
        }
    }
    // (Movie frames drawn 4:3 or smaller -- the chapter title cards -- count too: big, moving pictures.)
    // (Not while a player's shells are up: in play, a full-screen effect pass -- the glass tanks' blur in the
    // chapter 0 corridor -- reads a texture at an address a movie used before, and every frame of it counted as
    // a cutscene: the shot ratings stayed in the 4:3 place. Seen in an F9 capture.)
    const auto shells_up = [] {
        for (int p = 0; p < 2; ++p)
            if (const u64 at = g_shells_epoch[p].load(std::memory_order_relaxed); at != ~0ull && at + 1 >= g_epoch) return true;
        return false;
    };
    // The RESCUE! popup (a survivor calls for help; no shooting until it goes): its word's textures, by content
    // (game data, found in F9 captures of the popup).
    if (g_draw_tex0_hash == 0xa942c56f3ffa4827ull || g_draw_tex0_hash == 0x09c0794f02811856ull) g_rescue_epoch = g_epoch;
    // The TWIN SHOT rating, above the shells of the player who made it, by which side it's on -- for the AI's "Yeah!"
    // (hooks.cpp). Its word's first tile (64x32) in each language's own picture: English (Japanese shows the same)
    // German's DOPPELTREFFER, French's DOUBLE TIR, Spanish's TIRO DOBLE and Italian's DOPPIO SPARO, from Harry's F9 captures.
    if ((g_draw_tex0_hash == 0x10ba9252ecc4dc80ull || g_draw_tex0_hash == 0xb51591bb18d14335ull || g_draw_tex0_hash == 0x2159acdc4582bc88ull ||
         g_draw_tex0_hash == 0x9aedf08ef09e1f30ull || g_draw_tex0_hash == 0x2e95af259af684b6ull) &&
        d.flat2d)
        g_twin_epoch[d.bx0 + d.bx1 < 640.0f ? 0 : 1] = g_epoch;
    // The "Game Instructions" banner's words (game data, from an F9 capture): shown after the start button, with
    // the shells already up, but nothing to shoot -- no crosshair while it is up.
    // The AI Partner's targets that keep no point of their own it can read (ai_player.cpp): their draws, by their
    // texture's content; each frame's boxes (640x480 game pixels), for the next frames.
    // (HOTD3_TRACE_AI_DRAWS=from:to:step, game frames: every textured 3D draw's texture and box, to find them.)
    if (const auto& tr = ai_trace_frames();
        tr[2] && g_epoch >= tr[0] && g_epoch <= tr[1] && (g_epoch - tr[0]) % tr[2] == 0)
        std::fprintf(stderr, "[draw] frame %llu tex %016llx shape %016llx box %.0f,%.0f-%.0f,%.0f z %.3f..%.3f surf %dx%d flat %d textured %d\n", (unsigned long long)g_epoch,
                     (unsigned long long)g_draw_tex0_hash, (unsigned long long)g_draw_tex0_shape, d.ax1 >= d.ax0 ? d.ax0 : d.bx0, d.ax1 >= d.ax0 ? d.ay0 : d.by0, d.ax1 >= d.ax0 ? d.ax1 : d.bx1, d.ax1 >= d.ax0 ? d.ay1 : d.by1, d.bz0, d.bz1, int(d.surf.width), int(d.surf.height), int(d.flat2d), int(d.textured()));
    // The picture's depth buffer (the 3D scene's, at 640x480), for the AI Partner's look at what's in front of
    // its targets (ai_depth_probe below).
    if (!d.flat2d && d.depth_test && d.surf.width == 640 && d.surf.height == 480 && g_cur_zeta_tex && g_ai_active.load(std::memory_order_relaxed)) {
        g_scene_zeta = g_cur_zeta_tex, g_scene_color = g_cur_color_tex, g_scene_zw = g_cur_gw, g_scene_zh = g_cur_gh, g_scene_zeta_epoch = g_epoch;
    }
    // (The picture's last draw, the copy to the screen's surface, writes its depth all over that buffer: the look
    // is taken just before it.)
    // (Whether or not it writes depth: in Chapter 2's archive room the copy is drawn with depth writes off, no look was
    // taken for some four seconds, and the zombies up on the shelves kept the answers of the last one -- "hidden",
    // from behind the doorway. Harry: "the AI wont shoot these zombies in Chapter 2 until they get close".)
    if (!d.depth_test && g_scene_zeta_epoch == g_epoch && g_cur_color_tex.id != g_scene_color.id && d.bx0 <= 1.0f && d.by0 <= 1.0f && d.bx1 >= 639.0f && d.by1 >= 479.0f)
        run_depth_probe();
    // (In widescreen the scene's 640 columns span the whole widened picture, while the aim's 640 are the 4:3 middle
    // of it: the AI's boxes are put into the aim's columns -- its crosshair sat a quarter short of the sloth boss's
    // mark, on the centre's side; Harry: "its crosshair is far too off target".)
    const auto aim_x = [](float x) { return g_cur_wide < 1.0f ? 320.0f + (x - 320.0f) / g_cur_wide : x; };
    // (P2's arm and hand: G's or Daniel's -- Harry's F9 captures with each, Daniel's reloading too; P1's, Lisa's, is the
    // same in both.)
    if (!d.flat2d) {
        // (The full hashes can differ run to run -- Harry's build 82 never saw Daniel's -- so his pictures' shapes count too,
        // from his captures.)
        const u64 h = g_draw_tex0_hash, sh = g_draw_tex0_shape;
        const bool g = h == 0x8187dde70a3911f3ull || h == 0x0de63aa20a4114bdull || sh == 0xf4be86bc9cbf3401ull || sh == 0x43641df581202cf4ull;
        const bool dan = h == 0xc172e69bc9cffe74ull || h == 0xdc064f4be5969789ull || h == 0x89a844939d13e098ull || sh == 0x828db08ca3d86628ull || sh == 0x1c3f7516f6614ea4ull;
        const int who = dan ? 2 : g ? 1 : 0;
        // (Per frame, Daniel's pictures win: in Harry's build 84 run G's were drawn in the same frames as Daniel's for
        // ten seconds after he joined, and the choice flipped back and forth each frame. Back to G only after a
        // second of frames with G's and none of Daniel's.)
        static u64 frame = ~0ull;
        static int seen = 0, g_frames = 0;
        if (g_epoch != frame) {
            const int was = g_p2_char.load(std::memory_order_relaxed);
            g_frames = seen == 1 ? g_frames + 1 : seen & 2 ? 0 : g_frames;
            const int now = seen & 2 ? 2 : seen == 1 && (was != 2 || g_frames >= 60) ? 1 : was;
            if (now != was) {
                g_p2_char.store(now, std::memory_order_relaxed);
                std::fprintf(stderr, "[lines] P2 is %s (frame %llu)\n", now == 2 ? "Daniel" : "G", (unsigned long long)g_epoch);
            }
            frame = g_epoch, seen = 0;
        }
        seen |= who == 2 ? 2 : who == 1 ? 1 : 0;
    }
    if (d.ai_mark && !d.flat2d && d.surf.width == 640 && d.surf.height == 480 && d.ax1 > d.ax0) {
        std::lock_guard lk(g_ai_targets_m);
        if (g_ai_targets_frame != g_epoch) g_ai_targets_frame = g_epoch, g_ai_targets_building.clear();
        g_ai_targets_building.push_back({aim_x(d.ax0), d.ay0, aim_x(d.ax1), d.ay1, kAiMark, d.aw0, d.aw1});
    } else if (!d.flat2d && d.surf.width == 640 && d.surf.height == 480 && d.ax1 > d.ax0 && g_draw_tex0_hash != 0x7a7e573b37253118ull &&
        (ai_target_texture(g_draw_tex0_hash) || ai_target_texture(g_draw_tex0_shape))) {
        std::lock_guard lk(g_ai_targets_m);
        if (g_ai_targets_frame != g_epoch) g_ai_targets_frame = g_epoch, g_ai_targets_building.clear();
        g_ai_targets_building.push_back({aim_x(d.ax0), d.ay0, aim_x(d.ax1), d.ay1, ai_target_texture(g_draw_tex0_hash) ? g_draw_tex0_hash : g_draw_tex0_shape, d.aw0, d.aw1});
    }
    // (A RESCUE! event's survivor is on the screen about half a second before the word, with both players' shells
    // still up: the one to be rescued is known by the figure -- Harry: "the crosshair of the player that needs
    // rescuing ... appears for like half a second then disappears when the text RESCUE! appears".)
    if (!d.flat2d && d.surf.width == 640 && d.surf.height == 480) {
        static const u64 kLisa[] = {0xa0168c0202b7b4b8ull, 0x6ffa181b8092dcc0ull, 0x04a3d4e7c0589e8bull, 0x4716f2ede5909212ull,
                                    0x40e65400662002aeull, 0x020de4ab09325cc9ull, 0x4dd520e7e84f0f17ull};
        static const u64 kMan[] = {0xfe8296f75480e978ull, 0xa72855a3c136905full, 0x27210b311196d490ull, 0xb40c3fdc6b30858aull,
                                   0x1a049710be4f7c5cull, 0x14ae21b304410457ull, 0xabcdcc37485accd1ull};
        const auto in = [](const u64* l) { return std::any_of(l, l + 7, [](u64 h) { return h == g_draw_tex0_hash || h == g_draw_tex0_shape; }); };
        const int who = in(kLisa) ? 0 : in(kMan) ? 1 : -1;
        if (who >= 0 && g_surv_epoch[who] != g_epoch) {
            const u64 last = g_surv_epoch[who].load(std::memory_order_relaxed);
            if (last == ~0ull || last + 300 < g_epoch) g_surv_start[who] = g_epoch;
            g_surv_epoch[who] = g_epoch;
        }
    }
    if (g_draw_tex0_hash == 0x4b0aa25ced2edb82ull) {
        const u64 last = g_instructions_epoch.load(std::memory_order_relaxed);
        if (last == ~0ull || last + 60 < g_epoch) g_instructions_ns.store(SDL_GetTicksNS(), std::memory_order_relaxed);
        g_instructions_epoch = g_epoch;
    }
    if (g_draw_tex0_hash == 0xd3564b460c8e43b8ull) g_four3_epoch = g_epoch;  // NAME ENTRY / rankings banner
    // The RANKINGS table's banner: its frame's left tiles, which have no words on them (game data, from a 2D trace:
    // 256 wide at x 120-376, y 32-64 and 64-80). Its rows rise from the bottom, a line of small 2D pieces each, and
    // right after the attract demo -- shells up a moment before -- a row's score and clear time passing the height
    // where shot ratings show went out to the right edge as one, and kept the rule alive for the rows after it
    // (Harry's screenshots: "the text showing the score numbers glitches to the widescreen area").
    if ((g_draw_tex0_hash == 0x70386f2c60464dc2ull || g_draw_tex0_hash == 0x9fa58be0f88541d4ull) && d.flat2d && d.by1 <= 100.0f &&
        d.bx1 - d.bx0 >= 200.0f)
        g_rankings_epoch = g_epoch;
    // (And the name entry's background picture, its top left tile, which has no words on it: the banner is each
    // language's own word -- in German, NAMENSEINTRAG, the screen was stretched to 16:9 and the letters were off
    // the board behind them, issue #2 and Harry's F9 capture.)
    if (g_draw_tex0_hash == 0x55adb783259498bcull && d.bx0 <= 1.0f && d.by0 <= 1.0f && d.bx1 >= 500.0f) g_four3_epoch = g_epoch;
    // (And by its place while it streaks in -- other textures each frame of the transition, so the X waited for it to
    // settle: the word's 256-wide half, on the HUD layer, centred on the screen at the middle's height.)
    if (d.flat2d && !d.full_screen_2d && hotd3_hud_layer_w(d.bw0) && d.tex_used && d.tex[0].w == 256 && d.tex[0].h <= 64 &&
        d.bx1 - d.bx0 <= 300.0f && std::fabs((d.bx0 + d.bx1) * 0.5f - 312.0f) <= 16.0f && std::fabs((d.by0 + d.by1) * 0.5f - 240.0f) <= 16.0f)
        g_rescue_epoch = g_epoch;
    // (Or a tall piece of one: the WEAK POINT card is drawn in columns 128, 64, 16 and 8 wide, 256 high, so it never
    // counted, and the corner brackets that slide over it after the boss's intro went off to the left edge as a
    // shot rating -- seen in an F9 capture, the Fool's card at x 56-272.)
    if (d.flat2d && !d.full_screen_2d && d.surf.width == 640 && d.bx1 - d.bx0 <= 420.0f && d.by1 - d.by0 <= 470.0f &&
        ((d.bx1 - d.bx0 >= 150.0f && d.by1 - d.by0 >= 200.0f) || (d.bx1 - d.bx0 >= 48.0f && d.by1 - d.by0 >= 240.0f))) {
        std::erase_if(g_panels, [](const Panel& p) { return p.epoch + 1 < g_epoch; });
        if (g_panels.size() < 32) g_panels.push_back({d.bx0, d.by0, d.bx1, d.by1, g_epoch});
    }
    // The DANGER box that follows (the attackers lit red; still no shooting the survivor): its 128x32 picture on the
    // HUD layer, centred, above the middle (from an F9 capture).
    if (g_draw_tex0_hash == 0xd9ded0bfda8b80f6ull ||
        (d.flat2d && !d.full_screen_2d && hotd3_hud_layer_w(d.bw0) && d.tex_used && d.tex[0].w == 128 && d.tex[0].h == 32 &&
         std::fabs((d.bx0 + d.bx1) * 0.5f - 315.0f) <= 16.0f && std::fabs((d.by0 + d.by1) * 0.5f - 165.0f) <= 20.0f))
        g_danger_epoch = g_epoch;
    // The chapter RESULT screen's grade letters (g_grade_pics): which is drawn on each player's side.
    if (int no = 0; g_grade_pics_state.compare_exchange_strong(no, 1)) std::thread(load_grade_pics).detach();
    // (Not only flat ones: in arcade play the screen is drawn as 3D quads, w 84 -- Harry's F9 captures of it; in Time
    // Attack, flat.)
    if (d.tex_used && d.tex[0].enabled && d.tex[0].fmt == 0x0E && d.tex[0].w == 64 && d.tex[0].h == 32 &&
        g_grade_pics_state.load(std::memory_order_acquire) == 2)
        for (int g = 0; g < 6; ++g)
            if (!g_grade_pics[g].empty() && !std::memcmp(ram(d.tex[0].base), g_grade_pics[g].data(), g_grade_pics[g].size())) {
                const int side = (d.bx0 + d.bx1) * 0.5f < 320.0f ? 0 : 1;
                if (g_grade_seen[side].exchange(g) != g)
                    std::fprintf(stderr, "[grade] player %d's grade: %c\n", side + 1, "SABCDE"[g]);
                g_grade_epoch[side] = g_epoch;
                break;
            }
    if (d.tex_used && d.tex[0].enabled && d.tex[0].fmt == 0x0E && d.tex[0].w == 64 && d.tex[0].h == 32 &&
        g_grade_pics_state.load(std::memory_order_acquire) == 2 && !g_ss_pic.empty() && !std::memcmp(ram(d.tex[0].base), g_ss_pic.data(), g_ss_pic.size())) {
        const int side = (d.bx0 + d.bx1) * 0.5f < 320.0f ? 0 : 1;
        if (g_ss_epoch[side].exchange(g_epoch) + 2 < g_epoch) std::fprintf(stderr, "[grade] player %d's end ranking: SS\n", side + 1);
    }
    if (d.tex_used && d.tex[0].enabled && d.tex[0].fmt == 0x0E &&
        ((d.tex[0].w == 256 && (d.tex[0].h == 32 || d.tex[0].h == 64)) || (d.tex[0].w == 64 && d.tex[0].h == 128)) &&
        g_grade_pics_state.load(std::memory_order_acquire) == 2)
        for (const ScreenPic& sp : g_screen_pics)
            if (sp.w == d.tex[0].w && sp.h == d.tex[0].h && !std::memcmp(ram(d.tex[0].base), sp.bytes.data(), sp.bytes.size())) {
                if (g_screen_epoch[sp.kind].exchange(g_epoch) + 2 < g_epoch)
                    std::fprintf(stderr, "[grade] the %s screen is up\n", sp.kind ? "approach choice" : "floor choice");
                break;
            }
    if (d.tex_used && d.tex[0].enabled && d.tex[0].fmt == 0x0E && d.tex[0].h == 128 && (d.tex[0].w == 128 || d.tex[0].w == 256) &&
        g_grade_pics_state.load(std::memory_order_acquire) == 2)
        if (const auto& pic = g_bonus_pics[d.tex[0].w == 256]; !pic.empty() && !std::memcmp(ram(d.tex[0].base), pic.data(), pic.size())) {
            if (g_bonus_epoch.exchange(g_epoch) + 2 < g_epoch)
                std::fprintf(stderr, "[grade] the %s BONUS popup is up\n", d.tex[0].w == 256 ? "TIME" : "LIFE");
        }
    // (And a movie drawn over the whole picture as a 3D quad, not a flat one: the chapter title cards after a chapter's
    // letterbox scene -- Harry's F9 capture of "Chapter 1 Chasing Shadows", where the crosshair showed: its movie frame
    // is drawn with w 84, and the last cutscene frame counted was 133 frames before.)
    const bool movie_quad = d.surf.width == 640 && d.surf.height == 480 && d.bx0 <= 1.0f && d.by0 <= 1.0f && d.bx1 >= 639.0f && d.by1 >= 479.0f;
    if (d.textured() && g_draw_tex0_moving && !shells_up() &&
        (d.full_screen_2d || movie_quad || (d.flat2d && (hotd3_text_layer_w(d.bw0) || (d.bx1 - d.bx0 >= 300.0f && d.by1 - d.by0 >= 200.0f))))) {
        note_cutscene(__LINE__);
    }
    g_profile_shift_y = 0.0f;
    if (static const bool tw = std::getenv("HOTD3_TRACE_CUTW") != nullptr; tw && g_epoch <= g_cutscene_epoch + 2 && d.surf.width == 640 && d.bx1 > d.bx0) {
        static std::map<std::pair<int, int>, int> seen;
        if (seen[{int(d.bw0 * 1000), int(d.by0) / 40}]++ < 2)
            std::fprintf(stderr, "[cutw] frame %llu flat %d w %g (/scale %g) box %.0f,%.0f-%.0f,%.0f\n", (unsigned long long)g_epoch, d.flat2d, d.bw0,
                         d.bw0 / g_layer_scale, d.bx0, d.by0, d.bx1, d.by1);
    }
    if (static const bool tt = std::getenv("HOTD3_TRACE_TOP2D") != nullptr; tt) {
        static std::set<u64> seen;
        if (seen.size() < 4000 && seen.insert(g_draw_tex0_hash).second)
            std::fprintf(stderr, "[top2d] frame %llu tex %016llx %dx%d w %g flat %d box %.0f,%.0f-%.0f,%.0f\n", (unsigned long long)g_epoch, (unsigned long long)g_draw_tex0_hash, int(d.tex[0].w), int(d.tex[0].h), d.bw0, int(d.flat2d), d.bx0, d.by0, d.bx1, d.by1);
    }
    // The BOSS health bar's frame, its two parts (game data, from a trace of the tree boss's fight: 160,24-416,56
    // and 416,24-480,56; drawn first when the bar came up) -- the AI Partner's level goes up while it's there.
    // (Each language has its own picture of the frame's top -- in German it went unseen, and with it the boss fights:
    // the AI left the tree boss's skulls alone; Harry's F9 captures. Also its bottom right slice, 416,56-480,64,
    // the same picture in English and German: no words on it.)
    if (g_draw_tex0_hash == 0x4b310839f9a02d91ull || g_draw_tex0_hash == 0xd38dfb1c572ebe67ull || g_draw_tex0_hash == 0xb0096c3ea5c731c1ull ||
        g_draw_tex0_hash == 0x3545f9fcec98d8ddull ||
        (g_draw_tex0_hash == 0x5bf6c0d6488e92d4ull && std::fabs(d.bx0 - 416.0f) <= 2.0f && std::fabs(d.by0 - 56.0f) <= 2.0f && std::fabs(d.bx1 - 480.0f) <= 2.0f))
        g_boss_bar_epoch = g_epoch;
    // Its red meter under the health (296,48 to 408,64 when full; drawn with no width when empty -- from the same
    // trace): how much is left before the boss's attack is called off (the tree boss's claws pull back at 0).
    // (With two players it's in two parts, the first player's and then the second's, each with its own picture: the
    // meter is as full as the furthest part reaches. Any flat piece in the meter's place while the bar is up.)
    if (g_draw_tex0_hash == 0x7a7e573b37253118ull ||
        (d.flat2d && g_boss_bar_epoch == g_epoch && d.surf.width == 640 && d.surf.height == 480 && d.bx0 >= 290.0f && d.bx1 <= 412.0f && d.by0 > 40.0f &&
         d.by0 < 56.0f && d.by1 > 56.0f && d.by1 < 72.0f)) {
        const bool a = d.ax1 >= d.ax0 && g_draw_tex0_hash == 0x7a7e573b37253118ull;
        const float x1 = a ? d.ax1 : d.bx1, y0 = a ? d.ay0 : d.by0;
        static u64 red_epoch = ~0ull;
        static float red_x1 = 0;
        if (y0 > 40.0f && y0 < 56.0f) {
            red_x1 = red_epoch == g_epoch ? std::max(red_x1, x1) : x1, red_epoch = g_epoch;
            g_boss_red = std::clamp((red_x1 - 296.0f) / 112.0f, 0.0f, 1.0f), g_boss_red_epoch = g_epoch;
        }
    }
    // Its green health bar, the boss's whole life (168,32 to about 472,48 when full -- from F9 captures of the Wheel
    // of Fate's fight: 360 with 63% left, 297 at 42%, the start of his 5th phase).
    if (g_draw_tex0_hash == 0x72065d3a9b79a208ull && g_boss_bar_epoch == g_epoch) {
        const bool a = d.ax1 >= d.ax0;
        const float x1 = a ? d.ax1 : d.bx1;
        g_boss_green = std::clamp((x1 - 168.0f) / 304.0f, 0.0f, 1.0f), g_boss_green_epoch = g_epoch;
    }
    const bool hud = g_cur_wide < 1.0f && !stretch && d.surf.width == 640 && d.surf.height == 480 && hud_enabled(d);
    g_trace_hud_why = !(g_cur_wide < 1.0f) ? 1 : stretch ? 2 : !(d.surf.width == 640 && d.surf.height == 480) ? 3 : hud ? 0 : 4;  // (F9 capture)
    // HOTD3_TRACE_BARS=1 (testing): wide, short 2D draws (letterbox bars, banners).
    if (static const bool tb = std::getenv("HOTD3_TRACE_BARS") != nullptr; tb && d.surf.width == 640 && d.bx1 - d.bx0 >= 560.0f && d.bx1 - d.bx0 < 700.0f && d.by1 - d.by0 < 120.0f && (d.by0 < 4.0f || d.by1 > 476.0f)) {
        static std::map<std::tuple<int, int, int, int, bool, bool, int>, int> seen;
        if (seen[{int(d.bx0) / 4, int(d.by0) / 4, int(d.bx1) / 4, int(d.by1) / 4, d.flat2d, stretch, int(g_epoch / 300)}]++ == 0)
            std::fprintf(stderr, "[bars] path %s fullread %d hud %d epoch %llu flat %d full %d stretch %d textured %d tex %ux%u blend %d box %.0f,%.0f-%.0f,%.0f w %g..%g prim %x\n",
                         g_trace_path, full_read, hud, (unsigned long long)g_epoch, d.flat2d, d.full_screen_2d, stretch, d.textured(), d.tex[0].w, d.tex[0].h, d.blend,
                         d.bx0, d.by0, d.bx1, d.by1, d.bw0, d.bw1, d.gl_prim);
    }
    // HOTD3_TRACE_COVER=1 (testing): untextured draws spanning the screen width (letterbox masks).
    if (static const bool tc2 = std::getenv("HOTD3_TRACE_COVER") != nullptr; tc2 && (!d.textured() || g_epoch >= 1250) && d.bx1 - d.bx0 >= 560.0f && d.bx1 - d.bx0 < 800.0f) {
        static std::map<std::tuple<int, int, int, int, bool, int>, int> seen;
        if (seen[{int(d.bx0) / 8, int(d.by0) / 8, int(d.bx1) / 8, int(d.by1) / 8, d.flat2d, int(g_epoch / 500)}]++ == 0)
            std::fprintf(stderr, "[cover] epoch %llu tex %ux%u %016llx path %s flat %d full %d stretch %d blend %d surf %ux%u @%08x box %.0f,%.0f-%.0f,%.0f w %g..%g z %g..%g prim %x verts %zu\n",
                         (unsigned long long)g_epoch, d.textured() ? d.tex[0].w : 0, d.textured() ? d.tex[0].h : 0, (unsigned long long)g_draw_tex0_hash,
                         g_trace_path, d.flat2d, d.full_screen_2d, stretch, d.blend, d.surf.width, d.surf.height, d.surf.color_base,
                         d.bx0, d.by0, d.bx1, d.by1, d.bw0, d.bw1, d.bz0, d.bz1, d.gl_prim, g_draw_tris.size());
    }
    // HOTD3_TRACE_TEX=1 (testing): each texture drawn (once): where it is in guest memory.
    if (static const bool tt = std::getenv("HOTD3_TRACE_TEX") != nullptr; tt && d.textured()) {
        static std::set<u64> seen;
        if (seen.insert(g_draw_tex0_hash).second)
            std::fprintf(stderr, "[tex] %016llx @%08x fmt %x lin %d %ux%u pitch %u epoch %llu path %s flat %d blend %d box %.0f,%.0f-%.0f,%.0f\n",
                         (unsigned long long)g_draw_tex0_hash, d.tex[0].base, d.tex[0].fmt, d.tex[0].linear, d.tex[0].w, d.tex[0].h, d.tex[0].pitch,
                         (unsigned long long)g_epoch, g_trace_path, d.flat2d, d.blend, d.bx0, d.by0, d.bx1, d.by1);
    }
    // HOTD3_TRACE_WIDE=1 (testing): draws reading a widened picture that are not stretched.
    if (static const bool tw = std::getenv("HOTD3_TRACE_WIDE") != nullptr; tw && copies_wide && d.surf.width >= 320) {
        static std::map<std::tuple<int, int, int, int, int, bool, bool>, int> seen;
        if (seen[{int(d.bx0) / 8, int(d.by0) / 8, int(d.bx1) / 8, int(d.by1) / 8, int(d.surf.width), d.flat2d, stretch}]++ == 0)
            std::fprintf(stderr, "[wide] epoch %llu flat %d full %d stretch %d fullread %d screen_fx %d fb %d blend %d surf %ux%u @%08x tex %ux%u @%08x tw %.3f box %.0f,%.0f-%.0f,%.0f w %g..%g prim %x\n",
                         (unsigned long long)g_epoch, d.flat2d, d.full_screen_2d, stretch, full_read, screen_effect, feedback_sprites, d.blend,
                         d.surf.width, d.surf.height, d.surf.color_base, d.tex[0].w, d.tex[0].h, d.tex[0].base, tex_wide[0],
                         d.bx0, d.by0, d.bx1, d.by1, d.bw0, d.bw1, d.gl_prim);
    }
    // HOTD3_TRACE_SMALL=1 (testing): small draws into the 640x480 picture (HUD candidates), per texture.
    if (static const bool ts = std::getenv("HOTD3_TRACE_SMALL") != nullptr; ts && d.surf.width == 640 && d.bx1 > d.bx0 && d.bx1 - d.bx0 < 500.0f) {
        static std::map<std::pair<u64, int>, int> seen;
        if (seen[{g_draw_tex0_hash, d.flat2d}]++ < 6)
            std::fprintf(stderr, "[small] %016llx @%08x fmt %x lin %d flat %d prim %x blend %d depth %d epoch %llu box %.0f,%.0f-%.0f,%.0f tex %ux%u tris %zu path %s w %g..%g z %g..%g\n",
                         (unsigned long long)g_draw_tex0_hash, d.tex[0].base, d.tex[0].fmt, d.tex[0].linear, d.flat2d, d.gl_prim, d.blend, d.depth_test, (unsigned long long)g_epoch,
                         d.bx0, d.by0, d.bx1, d.by1, d.tex[0].w, d.tex[0].h, g_draw_tris.size(), g_trace_path, d.bw0, d.bw1, d.bz0, d.bz1);
    }
    // 2D that the game keeps off-screen in 4:3 (pieces of an animation waiting to slide
    // in) would show in the widescreen side areas: clip flat draws to the 4:3 part, as
    // the original screen does. Not for stretched layers or HUD pieces moving out.
    // Shot effects (sparks, glows, streaks) are spawned where the gun is aimed; at the 4:3
    // edge they would spill into the widescreen sides. Small blended 3D effects drawn over a
    // gun's aim point are clipped to the 4:3 part like 2D.
    // A gun aimed into a widescreen side area shoots there (widescreen shooting): what's drawn at
    // that aim point -- sparks (2D), glows and streaks (3D) -- is shown there, not clipped.
    bool shot_effect = false, side_shot = false;
    if (g_cur_wide < 1.0f && d.bx1 > d.bx0 && d.bx1 - d.bx0 < 260.0f && d.by1 - d.by0 < 260.0f && d.surf.width == 640) {
        for (int gun = 0; gun < 2; ++gun) {
            float ax, ay;
            hotd3::io::aim_point(gun, ax, ay);
            const bool at_aim = ax >= d.bx0 - 16 && ax <= d.bx1 + 16 && ay >= d.by0 - 16 && ay <= d.by1 + 16;
            if (!at_aim) continue;
            // (With side-area shooting off, the aim stops at the 4:3 edges and so do its effects. With it on they
            // are never clipped: the clip also cut whatever see-through scenery the crosshair rested on -- clouds,
            // the buildings on the horizon -- and a shot's smoke drifting past the edge (issue 15).)
            const bool wide_aim = hotd3::io::aim_extent() > 0.0f;
            if (ax < 0.0f || ax > 640.0f) side_shot = true;
            else if (d.blend && !d.flat2d) shot_effect = !wide_aim;
            else if (d.blend && d.flat2d && wide_aim) side_shot = true;  // (sparks and smoke drawn on a 2D layer)
        }
    }
    if (static const bool tc = std::getenv("HOTD3_TRACE_CLIP") != nullptr; tc && g_cur_wide < 1.0f && d.bx0 < 0.0f && d.by0 < 140.0f && g_epoch >= 1000 && d.bx1 - d.bx0 < 600.0f) {
        static int n = 0;
        if (n++ < 300) {
            float a0x, a0y, a1x, a1y;
            hotd3::io::aim_point(0, a0x, a0y);
            hotd3::io::aim_point(1, a1x, a1y);
            std::fprintf(stderr, "[clip] epoch %llu flat %d blend %d box %.0f,%.0f-%.0f,%.0f full_read %d hud %d side_shot %d shot_effect %d stretch %d tex %016llx aims %.0f,%.0f %.0f,%.0f\n",
                         (unsigned long long)g_epoch, d.flat2d, d.blend, d.bx0, d.by0, d.bx1, d.by1, full_read, hud, side_shot, shot_effect, stretch,
                         (unsigned long long)g_draw_tex0_hash, a0x, a0y, a1x, a1y);
        }
    }
    // HOTD3_FMV_ZOOM=1 (launcher: Movies in widescreen): a full-screen movie frame (a texture whose
    // content changes every frame or two) is scaled up to fill the width, cutting off the top and bottom.
    static const bool fmv_zoom_on = std::getenv("HOTD3_FMV_ZOOM") && std::atoi(std::getenv("HOTD3_FMV_ZOOM")) != 0;
    const bool fmv_zoom = fmv_zoom_on && g_cur_wide < 1.0f && !full_read && d.textured() && g_draw_tex0_moving &&
                          (d.full_screen_2d || (d.flat2d && d.bx1 - d.bx0 >= 600.0f && d.by1 - d.by0 >= 440.0f) ||
                           // the chapter title cards: the movie drawn as tiles on a text/title layer
                           (d.flat2d && hotd3_text_layer_w(d.bw0) && !hud));
    if (static const bool tf = std::getenv("HOTD3_TRACE_FMV") != nullptr; tf && d.textured() && (d.full_screen_2d || g_draw_tex0_moving || d.bx1 - d.bx0 >= 400.0f)) {
        static int n = 0;
        static std::set<std::tuple<u32, u32, u32, bool, bool, bool, bool>> seen;
        if (n++ < 20000 && seen.insert({d.tex[0].w, d.tex[0].h, d.tex[0].fmt, g_draw_tex0_moving, d.blend, d.flat2d, d.full_screen_2d}).second)
            std::fprintf(stderr, "[fmv] epoch %llu tex %ux%u fmt %x moving %d zoom %d blend %d flat %d full %d box %.0f,%.0f-%.0f,%.0f w %g\n", (unsigned long long)g_epoch,
                         d.tex[0].w, d.tex[0].h, d.tex[0].fmt, g_draw_tex0_moving, fmv_zoom, d.blend, d.flat2d, d.full_screen_2d, d.bx0, d.by0, d.bx1, d.by1, d.bw0);
    }
    static const bool trace_strip = std::getenv("HOTD3_TRACE_STRIP") != nullptr;
    if (trace_strip && d.flat2d && (d.bx0 < -5.0f || d.bx1 > 645.0f) && d.by1 - d.by0 < 120.0f) {
        static int n = 0;
        if (n++ < 3000)
            std::fprintf(stderr, "[strip] epoch %llu box %.0f,%.0f-%.0f,%.0f w %g full %d stretch %d full_read %d hud %d fmv %d tex %d %ux%u blend %d screen_fx %d fb %d\n",
                         (unsigned long long)g_epoch, d.bx0, d.by0, d.bx1, d.by1, d.bw0, d.full_screen_2d, stretch, full_read, hud, fmv_zoom,
                         d.textured(), d.tex[0].w, d.tex[0].h, d.blend, screen_effect, feedback_sprites);
    }
    // The staff roll: in widescreen across the whole width, not cut at the 4:3 edges (staff_roll_draw).
    const bool staff_roll = staff_roll_draw(d);
    if (g_cur_wide < 1.0f && ((d.flat2d && !full_read && !hud && !fmv_zoom && !staff_roll) || shot_effect) && !side_shot) {
        // HOTD3_TRACE_SCISSOR=1 (testing): each kind of draw cut at the 4:3 edges that reaches past them.
        if (static const bool tsc = std::getenv("HOTD3_TRACE_SCISSOR") != nullptr; tsc && (d.bx0 < -1.0f || d.bx1 > 641.0f)) {
            static std::map<std::tuple<u64, bool, bool>, int> seen;
            if (seen[{g_draw_tex0_hash, d.flat2d, d.blend}]++ < 2)
                std::fprintf(stderr, "[scissor] epoch %llu tex %016llx %ux%u flat %d blend %d depth %d shot %d box %.0f,%.0f-%.0f,%.0f w %g..%g z %g..%g tris %zu\n",
                             (unsigned long long)g_epoch, (unsigned long long)g_draw_tex0_hash, d.tex[0].w, d.tex[0].h, d.flat2d, d.blend, d.depth_test,
                             shot_effect, d.bx0, d.by0, d.bx1, d.by1, d.bw0, d.bw1, d.bz0, d.bz1, g_draw_tris.size());
        }
        rs.scissor = true;
        rs.sx = (g_cur_gw - g_cur_native_w * g_scale) / 2;
        rs.sy = 0;
        rs.sw = g_cur_native_w * g_scale;
        rs.sh = g_cur_gh;
    }
    // HOTD3_HIDE_TEX=hash[,hash...] (testing): draws with that stage 0 texture (its hash as F9's draws.txt gives it) aren't shown.
    if (static const char* ht = std::getenv("HOTD3_HIDE_TEX"); ht) {
        char want[20];
        std::snprintf(want, sizeof want, "%016llx", (unsigned long long)g_draw_tex0_hash);
        if (std::strstr(ht, want)) { rs.scissor = true; rs.sx = rs.sy = 0; rs.sw = rs.sh = 1; }
    }
    u.wide_shift = fmv_zoom ? 2.0f : hud ? 1.0f : 0.0f;
    u.shift_y = hud ? g_profile_shift_y : 0.0f;
    // The game's widened projection (hooks.cpp) narrowed its 3D draws already; 2D layers (the
    // game's own screen coordinates) still take the renderer's narrowing.
    // (On the 4:3 screens -- name entry, rankings -- not for their picture layers, quads the CPU placed in screen
    // coordinates, which the widened projection never touched. Their 3D letters do go through it: narrowed
    // again here, they came out squeezed to three quarters of their width -- Harry's F9 capture.)
    const bool four3_layer = four3_screen() && std::strcmp(g_trace_path, "ff") != 0;
    if (game_widens() && !fmv_zoom && !d.flat2d && !d.full_screen_2d && u.wide > 0.0f && u.wide < 1.0f && g_cur_wide < 1.0f && !four3_layer)
        u.wide_shift = hud ? 4.0f : 3.0f;
    // HOTD3_TRACE_RESCUE=1 (testing): while the RESCUE! popup is up, each small 2D draw at the RELOAD prompt's height.
    if (static const bool trs = std::getenv("HOTD3_TRACE_RESCUE") != nullptr; trs && d.flat2d && !d.full_screen_2d &&
        ((g_rescue_epoch != ~0ull && g_rescue_epoch + 3 >= g_epoch) || std::getenv("HOTD3_TRACE_RESCUE")[0] == '2') && d.by0 >= 150.0f && d.by1 <= 340.0f)
        std::fprintf(stderr, "[rescue] epoch %llu tex %016llx box %.0f,%.0f-%.0f,%.0f w %g hud %d why %d cut_ago %lld shells_ago %lld %lld\n",
                     (unsigned long long)g_epoch, (unsigned long long)g_draw_tex0_hash, d.bx0, d.by0, d.bx1, d.by1, d.bw0, int(hud), g_hud_reason,
                     (long long)(g_epoch - g_cutscene_epoch), (long long)(g_epoch - g_shells_epoch[0].load()), (long long)(g_epoch - g_shells_epoch[1].load()));
    if (static const char* nt = std::getenv("HOTD3_NARROW_TEX"); nt && u.wide_shift == 3.0f) {  // (testing)
        char want[20];
        std::snprintf(want, sizeof want, "%016llx", (unsigned long long)g_draw_tex0_hash);
        if (std::strstr(nt, want)) u.wide_shift = 0.0f;
    }
    // The title logo's fade-in copies (the logo and the copyright line flying in) are 3D quads the
    // game lines up with its 2D title layer, so they take the same narrowing as that layer.
    if (u.wide_shift == 3.0f && title_logo_draw(d))
        u.wide_shift = 0.0f;
    // HOTD3_TRACE_FLAME: the shell flames' draws (the DBR lab's boss arena: the flame showed in the 4:3 place while
    // F9 captures had it moved -- what a normal frame does with it). Kept in memory, the last 600, and written to the
    // log when an F9 capture starts: the frames just before it, as they were drawn without the capture.
    if (static const bool tf = std::getenv("HOTD3_TRACE_FLAME") != nullptr;
        tf && (g_draw_tex0_hash == 0x5cfb6144fa9b5fabull || g_draw_tex0_hash == 0x511e587842d9c755ull)) {
        static std::deque<std::string> ring;
        static u64 dumped = ~0ull;
        float lo = 9, hi = -9;
        for (float sd : g_hud_sides) lo = std::min(lo, sd), hi = std::max(hi, sd);
        char b[512];
        std::snprintf(b, sizeof b, "[flame] epoch %llu tex %016llx path %s box %.0f,%.0f-%.0f,%.0f w %g..%g z %g..%g ls %g hud %d why %d shift %g wide %g base %d sides %zu (%g..%g) verts %zu flat %d capture %d",
                      (unsigned long long)g_epoch, (unsigned long long)g_draw_tex0_hash, g_trace_path, d.bx0, d.by0, d.bx1, d.by1, d.bw0, d.bw1,
                      d.bz0, d.bz1, g_layer_scale, int(hud), g_hud_reason, u.wide_shift, u.wide, g_hud_base, g_hud_sides.size(), lo, hi,
                      g_draw_vertices, int(d.flat2d), int(tracing_now()));
        if (tracing_now() && dumped != g_epoch) {
            dumped = g_epoch;
            std::fprintf(stderr, "[flame] F9 capture at epoch %llu: the last %zu flame draws before it\n", (unsigned long long)g_epoch, ring.size());
            for (const std::string& l : ring) std::fprintf(stderr, "%s\n", l.c_str());
            ring.clear();
        }
        ring.push_back(b);
        if (ring.size() > 600) ring.pop_front();
        if (tracing_now()) std::fprintf(stderr, "%s\n", b);
    }
    u.hud_base = g_hud_base;
    if (hud) {
        const size_t hb = std::max<size_t>(g_hud_sides.size(), 1) * sizeof(float);
        u8* hp = g_dev->stream(hb, 256, g_dc.hud);
        std::memset(hp, 0, hb);
        std::memcpy(hp, g_hud_sides.data(), g_hud_sides.size() * sizeof(float));
        const float off = float(g_cur_gw - g_cur_native_w * g_scale) / 2;
        u.clip_x[0] = off;
        u.clip_x[1] = off + float(g_cur_native_w * g_scale);
    }
    std::memcpy(u.tex_wide, tex_wide, sizeof u.tex_wide);
    u.fc0[0] = d.comb.fc0.r; u.fc0[1] = d.comb.fc0.g; u.fc0[2] = d.comb.fc0.b; u.fc0[3] = d.comb.fc0.a;
    u.fc1[0] = d.comb.fc1.r; u.fc1[1] = d.comb.fc1.g; u.fc1[2] = d.comb.fc1.b; u.fc1[3] = d.comb.fc1.a;
    std::memcpy(u.fog_color, d.fog_color.data(), sizeof u.fog_color);
    u.alpha_ref = d.alpha_ref;
    if (g_no_atest) {  // F7: every alpha test passes (functions 1 less ... 7 always, GL order)
        const u32 f = d.alpha_func & 7;
        if (f == 4 || f == 6) u.alpha_ref = -1.0f;      // greater / gequal
        else if (f == 1 || f == 3) u.alpha_ref = 2.0f;  // less / lequal
    }
    u.fog_enable = d.fog ? 1.0f : 0.0f;
    u.point_size = d.point_size * float(d.surf.scale_x) * float(g_scale);
    u.point_scale = float(d.surf.scale_x) * float(g_scale);
    std::memcpy(u.bump_mat, &d.bump_mat[0][0], sizeof u.bump_mat);
    std::memcpy(u.bump_scale, d.bump_scale, sizeof u.bump_scale);
    std::memcpy(u.bump_offset, d.bump_offset, sizeof u.bump_offset);

    // Fixed-function state (NV2A enum values are the GL ones)
    rs.depth_test = d.depth_test && !g_no_depth;  // F6 (developer): every draw passes
    rs.depth_func = u8(d.depth_func & 7);
    rs.depth_write = d.depth_write;
    u.clip_x[2] = d.w_buffer ? 1.0f / (d.surf.zeta_fmt == 1 ? 65535.0f : 16777215.0f) : 0.0f;
    u.clip_x[3] = d.w_buffer && d.poly_offset ? d.poly_offset_bias : 0.0f;
    u.depth_slope = d.w_buffer && d.poly_offset ? d.poly_offset_scale : 0.0f;
    if (d.poly_offset && !d.w_buffer) {
        // NV2A bias is in units of the surface's depth format; the GPU buffer is always 24-bit.
        rs.poly_offset = true;
        rs.poly_offset_scale = d.poly_offset_scale;
        rs.poly_offset_units = d.poly_offset_bias * (d.surf.zeta_fmt == 1 ? 256.0f : 1.0f);
    }
    if (d.stencil_test) {  // NV2A stencil enums are the GL ones (KEEP 0x1E00, ZERO 0, ...)
        rs.stencil_test = true;
        rs.stencil_func = u8(d.stencil_func & 7);
        rs.stencil_ref = u8(d.stencil_ref);
        rs.stencil_read_mask = u8(d.stencil_func_mask);
        rs.stencil_write_mask = u8(d.stencil_write_mask);
        rs.stencil_fail = stencil_op(d.stencil_fail);
        rs.stencil_zfail = stencil_op(d.stencil_zfail);
        rs.stencil_zpass = stencil_op(d.stencil_zpass);
    }
    if (d.blend) {
        rs.blend = true;
        rs.blend_src = blend_factor(d.sfactor);
        rs.blend_dst = blend_factor(d.dfactor);
        rs.blend_eq = blend_eq(d.equation);
        std::memcpy(rs.blend_color, d.blend_color.data(), sizeof rs.blend_color);
    }
    // Colour formats without alpha (X8R8G8B8, R5G6B5...): the hardware has no alpha to
    // write, and destination alpha reads as 1. Keep the GPU copy's alpha at 1 so blends
    // using DST_ALPHA behave the same (they cut wall-tile-shaped holes otherwise).
    const bool has_alpha = d.surf.color_fmt == 8;
    rs.color_mask = u8((d.color_mask_bits & 4 ? 1 : 0) | (d.color_mask_bits & 2 ? 2 : 0) | (d.color_mask_bits & 1 ? 4 : 0) |
                       ((d.color_mask_bits & 8) && has_alpha ? 8 : 0));
    rs.topology = topology(d.gl_prim);
}

// Upload the per-draw uniform block and hand the draw to the device.
// HOTD3_DRAW_TRACE=N: during frame N (renderer epoch, ~ guest flip), save the colour target
// after every draw to work/drawtrace/DDDD_<target>.ppm and describe each draw in
// work/drawtrace/draws.txt -- for finding what a missing effect does.
// request_draw_trace(dir) (the F9 capture) does the same for the next frame, into dir.
const DrawState* g_trace_d = nullptr;
const char* g_trace_path = "";  // "cpu", "ff", "vp"
std::mutex g_trace_m;
std::string g_trace_req_dir;  // a capture's folder, waiting for the next frame (guarded)
std::string g_trace_dir;          // the trace being written
u64 g_trace_epoch = ~0ull;        // ...during this frame
int g_trace_n = 0;
std::FILE* g_trace_log = nullptr;
// A requested trace starts with the next whole frame (GPU thread).
void trace_take_request() {
    std::lock_guard lk(g_trace_m);
    if (!g_trace_req_dir.empty() && g_trace_epoch != g_epoch + 1 && (g_trace_epoch == ~0ull || g_epoch > g_trace_epoch)) {
        if (g_trace_log) std::fclose(g_trace_log);
        g_trace_log = nullptr;
        g_trace_dir = g_trace_req_dir;
        g_trace_epoch = g_epoch + 1;
        g_trace_req_dir.clear();
        g_trace_n = 0;
    }
}
void trace_draw() {
    static const long at = std::getenv("HOTD3_DRAW_TRACE") ? std::atol(std::getenv("HOTD3_DRAW_TRACE")) : -1;
    std::string& dir = g_trace_dir;
    int& n = g_trace_n;
    std::FILE*& log = g_trace_log;
    trace_take_request();
    const bool requested = g_epoch == g_trace_epoch;
    if (!g_trace_d || (!requested && (at < 0 || long(g_epoch) != at))) return;
    if (!requested && dir.empty()) dir = "work/drawtrace";
    if (!log) {
        std::filesystem::create_directories(dir);
        log = std::fopen((dir + "/draws.txt").c_str(), "w");
        if (!log) return;
        // (Frame state for reading the HUD decisions: how long since the last cutscene mark and the shells.)
        const auto ago = [](u64 e) { return e == ~0ull ? -1LL : (long long)(g_epoch - e); };
        std::fprintf(log, "# epoch %llu cutscene_ago %lld cut_line %d shells_ago %lld %lld rescue_ago %lld layer_scale %g\n",
                     (unsigned long long)g_epoch, ago(g_cutscene_epoch), g_cutscene_line, ago(g_shells_epoch[0]), ago(g_shells_epoch[1]),
                     ago(g_rescue_epoch), g_layer_scale);
    }
    const DrawState& d = *g_trace_d;
    std::fprintf(log, "%04d %s target %08x %dx%d prim %u count %u blend %d %x/%x eq %x atest %d f%u ref %.2f depth t%d f%u w%d "
                      "stencil %d mask %x comb %u cull %d face %x ccw %d bounds %.0f,%.0f-%.0f,%.0f",
                 n, g_trace_path, d.surf.color_base, d.surf.width, d.surf.height, d.gl_prim, g_dc.count, int(d.blend), d.sfactor,
                 d.dfactor, d.equation, int(d.alpha_test), d.alpha_func, d.alpha_ref, int(d.depth_test), d.depth_func,
                 int(d.depth_write), int(d.stencil_test), d.color_mask_bits, d.comb.stages, int(d.cull), d.cull_face, int(d.front_ccw), d.bx0,
                 d.by0, d.bx1, d.by1);
    std::fprintf(log, " flat%d full%d w%.4f verts%zu hudwhy%d line%d tex%016llx", int(d.flat2d), int(d.full_screen_2d), d.bw0, g_draw_vertices, g_trace_hud_why, g_trace_hud_why == 4 ? g_hud_reason : 0, (unsigned long long)g_draw_tex0_hash);
    for (int i = 0; i < d.tex_used && i < 4; ++i)
        if (d.tex[i].enabled)
            std::fprintf(log, " t%d[%08x fmt%02x %ux%u mode%u]", i, d.tex[i].base, d.tex[i].fmt, d.tex[i].w, d.tex[i].h,
                         (d.stage_modes >> (5 * i)) & 0x1F);
    // Texture coordinate generation and texture matrices (projected lights, the flashlight).
    {
        const detail::FfState& f = detail::g_ff;
        std::fprintf(log, " %s", f.program ? "vprog" : "ffunc");
        for (int i = 0; i < d.tex_used && i < 4; ++i) {
            if (!d.tex[i].enabled) continue;
            const bool gen = f.texgen[i][0] || f.texgen[i][1] || f.texgen[i][2] || f.texgen[i][3];
            if (!gen && !f.texmat_en[i]) continue;
            std::fprintf(log, " tc%d[gen %x %x %x %x", i, f.texgen[i][0], f.texgen[i][1], f.texgen[i][2], f.texgen[i][3]);
            for (int c = 0; c < 4; ++c)
                if (f.texgen[i][c] == 0x2400 || f.texgen[i][c] == 0x2401)
                    std::fprintf(log, " p%d(%g %g %g %g)", c, f.texplane[i][c][0], f.texplane[i][c][1], f.texplane[i][c][2], f.texplane[i][c][3]);
            if (f.texmat_en[i])
                for (int r = 0; r < 4; ++r)
                    std::fprintf(log, " m%d(%g %g %g %g)", r, f.texmat[i][r][0], f.texmat[i][r][1], f.texmat[i][r][2], f.texmat[i][r][3]);
            std::fprintf(log, "]");
        }
    }
    // Widescreen HUD: how many of this draw's vertices moved left / right / stayed clipped.
    if (g_draw_ubo.wide_shift > 0.5f && !g_hud_sides.empty()) {
        int l = 0, r = 0, c = 0;
        for (float sd : g_hud_sides) l += sd < -0.5f, r += sd > 0.5f && sd < 1.5f, c += sd > 1.5f;
        std::fprintf(log, " hud L%d R%d clip%d", l, r, c);
    }
    std::fprintf(log, "\n");
    std::fflush(log);
    const int w = g_cur_gw, h = g_cur_gh;
    std::vector<u32> px(size_t(w) * size_t(h));
    g_dev->read(g_cur_color_tex, w, h, px.data());
    const int step = std::max(1, w / 640);
    char name[96];
    std::snprintf(name, sizeof name, "/%04d_%08x.ppm", n, d.surf.color_base);
    if (std::FILE* f = std::fopen((dir + name).c_str(), "wb")) {
        std::fprintf(f, "P6\n%d %d\n255\n", w / step, h / step);
        for (int y = 0; y + step <= h; y += step)
            for (int x = 0; x + step <= w; x += step) {
                const u32 v = px[size_t(y) * size_t(w) + size_t(x)];
                const u8 rgb[3] = {u8(v >> 16), u8(v >> 8), u8(v)};
                std::fwrite(rgb, 1, 3, f);
            }
        std::fclose(f);
    }
    ++n;
}

bool smaa_enabled() { return smaa::enabled(); }

bool toggle_no_alpha_test() { return g_no_atest = !g_no_atest; }
bool toggle_no_depth_test() { return g_no_depth = !g_no_depth; }
bool debug_no_depth() { return g_no_depth; }
bool debug_no_alpha() { return g_no_atest; }
bool no_cull() { return g_no_cull; }
bool toggle_no_cull() { return g_no_cull = !g_no_cull; }

bool tracing_now() {
    static const long at = std::getenv("HOTD3_DRAW_TRACE") ? std::atol(std::getenv("HOTD3_DRAW_TRACE")) : -1;
    trace_take_request();
    return g_epoch == g_trace_epoch || (at >= 0 && long(g_epoch) == at);
}

void request_draw_trace(const std::string& dir) {
    std::lock_guard lk(g_trace_m);
    g_trace_req_dir = dir;
}

void submit_draw() {
    u8* p = g_dev->stream(sizeof(DrawUbo), g_dev->ubo_align(), g_dc.ubo0);
    std::memcpy(p, &g_draw_ubo, sizeof(DrawUbo));
    { FineProf prof(g_prof_dev); g_dev->draw(g_dc); }
    if (g_prehud_replay.to) {
        const dev::Tex keep = g_dc.tex[0];
        g_dev->set_target(g_prehud_replay.to, g_cur_zeta_tex, g_prehud_replay.w, g_prehud_replay.h);
        if (g_prehud_replay.from) g_dc.tex[0] = g_prehud_replay.from;
        g_dev->draw(g_dc);
        g_dc.tex[0] = keep;
        if (g_cur_color_tex) g_dev->set_target(g_cur_color_tex, g_cur_zeta_tex, g_cur_gw, g_cur_gh);
        g_prehud_replay = {};
    }
    trace_draw();
}

// SMAA (HOTD3_SMAA) goes on the 3D picture before the 2D overlays (HUD, text), which stay
// sharp: when an overlay is drawn into a displayed buffer whose scene changed since its last
// pass, in a frame with 3D (the scene may be rendered elsewhere and copied in, as in
// widescreen), the buffer is anti-aliased in place. The last run of overlays (the HUD) is
// always after such a pass; an overlay between 3D draws may get smoothed too. A buffer whose
// scene changed after its last pass (or that had none) is anti-aliased when published, if
// the frame has 3D at all (movies, menus and transitions are left alone).
dev::Tex g_smaa_tmp;
int g_smaa_tmp_w = 0, g_smaa_tmp_h = 0;
// The final-stage cheat (hooks.cpp) skips the way the game normally gets there, and the
// chosen mission's briefing map -- a 512x512 picture (rendered by the game) laid over the whole
// screen each frame, which the game removes when that mission starts -- stays up through the final
// stage's intro. Until it stops being drawn (or 20 s), that draw is skipped.
std::atomic<bool> g_hide_map{false};
u64 g_hide_map_seen = 0, g_hide_map_from = 0;
bool skip_stale_map(const DrawState& d, const std::vector<Vertex>& tris) {
    if (!g_hide_map.load()) return false;
    if (!g_hide_map_from) g_hide_map_from = g_epoch;
    if (g_epoch > g_hide_map_from + 1200 || (g_hide_map_seen && g_epoch > g_hide_map_seen + 30)) {
        g_hide_map = false;
        g_hide_map_from = g_hide_map_seen = 0;
        return false;
    }
    if (tris.size() > 6 || !d.tex_used || !d.tex[0].enabled || d.tex[0].w != 512 || d.tex[0].h != 512 ||
        !displayed(d.surf.color_base & (mem::kRamSize - 1)))
        return false;
    float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
    for (const Vertex& v : tris) {
        x0 = std::min(x0, v.x); x1 = std::max(x1, v.x);
        y0 = std::min(y0, v.y); y1 = std::max(y1, v.y);
    }
    if (x0 > 2 || y0 > 2 || x1 < float(d.surf.width) - 2 || y1 < float(d.surf.height) - 2) return false;
    g_hide_map_seen = g_epoch;
    return true;
}
void hide_stale_map() { g_hide_map = true; }


// HUD Scale Filtering against Scale Filtering (Harry: "I want the HUD to look smooth while the 3D stays on
// Point"). The game draws its HUD into the same picture as the scene, so the scaling to the window treated both
// alike. With Scale Filtering on point sampling and HUD Scale Filtering on linear, the picture is kept as it was
// just before the HUD went on (prehud_snapshot), and the shown picture is composed at the window's own size
// (compose_smooth_hud): point sampled where nothing was drawn over the scene, linearly filtered where the HUD
// changed it. Frames with no 3D scene (menus, the logos) are filtered linearly whole.
std::atomic<uint32_t> g_window_px{0};
bool hud_smooth() {
    static const bool on = [] {
        const char* s = std::getenv("HOTD3_SCALE_FILTER");
        const char* h = std::getenv("HOTD3_HUD_FILTER");
        return s && !std::strcmp(s, "point") && !(h && !std::strcmp(h, "point"));
    }();
    return on;
}
bool hud_filter_set() {
    static const bool on = hud_smooth() || (std::getenv("HOTD3_HUD_FILTER") && !std::strcmp(std::getenv("HOTD3_HUD_FILTER"), "point"));
    return on;
}
bool prehud_size(PreHud& ph, int w, int h) {
    if (!ph.tex || ph.w != w || ph.h != h) {
        if (ph.tex) g_dev->destroy_texture(ph.tex);
        ph.tex = g_dev->create_texture(w, h, 1, dev::Fmt::BGRA8);
        ph.w = w;
        ph.h = h;
    }
    return bool(ph.tex);
}
// Called before each small flat draw. The game draws a scene and most of its HUD (lives, player badges, shells)
// into a hidden 640x480 picture, copies that into the shown one a couple of pixels off (its own picture shift),
// and puts the remaining text ("PRESS START BUTTON") straight on the shown one. So the picture before its HUD is
// kept for any target, at its first piece on one of the HUD's own layers; and when a target that has one is
// copied into another, the copy is drawn a second time from the pre-HUD picture, which gives the target it lands
// in its own. What is drawn after the first HUD piece -- the 3D shells and gun view too -- counts as HUD.
void prehud_snapshot(const DrawState& d, ColorSurface*& cs) {
    if (!hud_smooth() || !d.hud2d || g_3d_epoch != g_epoch) return;
    const bool whole = d.bx1 - d.bx0 >= 600.0f && d.by1 - d.by0 >= 440.0f;
    if (!d.overlay2d && !whole) return;
    const u32 base = d.surf.color_base;
    PreHud& ph = g_prehud[base];
    if (whole) {  // a whole picture, a little off the target's edge
        ph.dirty = true;
        if (!d.tex_used || !rendered_texture(d.tex[0]) || d.blend || d.depth_test) return;
        const auto src = g_prehud.find(d.tex[0].base);
        if (src == g_prehud.end() || src->second.epoch != g_epoch || !src->second.tex || !prehud_size(ph, cs->gw, cs->gh)) return;
        g_dev->copy(cs->tex, ph.tex, cs->gw, cs->gh);  // (what the copy doesn't cover)
        g_prehud_replay = {ph.tex, src->second.tex, cs->gw, cs->gh};
        ph.epoch = g_epoch;
        ph.dirty = false;
        cs = bind_target(d.surf);
        return;
    }
    if (ph.epoch == g_epoch && !ph.dirty) return;
    const float w = d.bw0;
    if (!(hotd3_hud_layer_w(w) || hotd3_text_layer_w(w) || hotd3_profile_layer_w(w) || text_layer_unscaled_w(w) || std::fabs(w - 0.1005f) < 0.0008f)) return;
    if (!prehud_size(ph, cs->gw, cs->gh)) return;
    g_dev->copy(cs->tex, ph.tex, cs->gw, cs->gh);
    ph.epoch = g_epoch;
    ph.dirty = false;
    if (static const bool tr = std::getenv("HOTD3_TRACE_HUD_SMOOTH") != nullptr; tr && g_epoch % 120 == 0)
        std::fprintf(stderr, "[hudsmooth] frame %llu kept surf %08x before a draw at %.0f,%.0f-%.0f,%.0f w %g tex %ux%u\n", (unsigned long long)g_epoch, base, d.bx0, d.by0, d.bx1, d.by1, d.bw0, d.tex[0].w, d.tex[0].h);
    cs = bind_target(d.surf);
}
// The picture `pic` (w x h) composed into `out` (ow x oh). `scene`: the picture before its HUD, or none.
bool compose_smooth_hud(dev::Tex pic, dev::Tex scene, dev::Tex out, int ow, int oh) {
    static dev::Program prog;
    if (!prog)
        prog = g_dev->program(
            "#version 450\n"
            "void main() {\n"
            "    vec2 p = vec2((VERTEX_ID << 1) & 2, VERTEX_ID & 2);\n"
            "    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
            "}\n",
            "#version 450\n"
            "layout(std140, binding = 0) uniform B { vec4 uOut; };\n"
            "layout(binding = 4) uniform sampler2D pic;\n"
            "layout(binding = 5) uniform sampler2D scene;\n"
            "layout(location = 0) out vec4 oColor;\n"
            "void main() {\n"
            "    vec2 uv = gl_FragCoord.xy * uOut.xy;\n"
            "    vec4 fl = texture(pic, uv);\n"
            "    if (uOut.z < 0.5) { oColor = fl; return; }\n"
            "    ivec2 sz = textureSize(pic, 0);\n"
            "    ivec2 at = clamp(ivec2(uv * vec2(sz)), ivec2(0), sz - 1);\n"
            "    vec4 fn = texelFetch(pic, at, 0);\n"
            "    vec3 dd = abs(fl.rgb - texture(scene, uv).rgb) + abs(fn.rgb - texelFetch(scene, at, 0).rgb);\n"
            "    oColor = dd.r + dd.g + dd.b > 0.004 ? mix(fl, vec4(1.0, 0.0, 1.0, 1.0), uOut.w) : fn;\n"
            "}\n");
    if (!prog) return false;
    g_dev->set_target(out, dev::Tex{}, ow, oh);
    dev::Slice ubo;
    u8* p = g_dev->stream(16, g_dev->ubo_align(), ubo);
    if (!p) return false;
    static const float mark = std::getenv("HOTD3_HUD_SMOOTH_MARK") ? 0.5f : 0.0f;  // (a test aid: what is taken for HUD, tinted)
    const float u[4] = {1.0f / float(ow), 1.0f / float(oh), scene ? 1.0f : 0.0f, mark};
    std::memcpy(p, u, 16);
    dev::DrawCall dc;
    dc.prog = prog;
    dc.ubo0 = ubo;
    dc.tex[0] = pic;
    dc.tex[1] = scene ? scene : pic;
    for (int i = 0; i < 2; ++i) {
        dc.samp[i].min = dc.samp[i].mag = dev::kLinear;
        dc.samp[i].mip = dev::kMipNone;
    }
    dc.first = 0;
    dc.count = 3;
    g_dev->draw(dc);
    if (g_cur_color_tex) g_dev->set_target(g_cur_color_tex, g_cur_zeta_tex, g_cur_gw, g_cur_gh);
    return true;
}

void smaa_before_overlay(const DrawState& d, ColorSurface*& cs) {
    if (!smaa::enabled() || !d.overlay2d || g_3d_epoch != g_epoch || !g_smaa_dirty[d.surf.color_base]) return;
    if (!displayed(d.surf.color_base & (mem::kRamSize - 1))) return;  // not a picture that's shown
    u64& done = g_smaa_done[d.surf.color_base];
    if (!g_smaa_tmp || g_smaa_tmp_w != cs->gw || g_smaa_tmp_h != cs->gh) {
        if (g_smaa_tmp) g_dev->destroy_texture(g_smaa_tmp);
        g_smaa_tmp = g_dev->create_texture(cs->gw, cs->gh, 1, dev::Fmt::BGRA8);
        g_smaa_tmp_w = cs->gw;
        g_smaa_tmp_h = cs->gh;
    }
    if (smaa::apply(*g_dev, cs->tex, g_smaa_tmp, cs->gw, cs->gh)) {
        g_dev->copy(g_smaa_tmp, cs->tex, cs->gw, cs->gh);
        done = g_epoch;
        g_smaa_dirty[d.surf.color_base] = false;
    }
    cs = bind_target(d.surf);  // the passes drew elsewhere
}

bool samples_wide_target(const Texture& t);
// HOTD3_HIDE_BOARD_ID=1 (setting "Board ID text"): the "MAIN BD ID / MEDIA BD ID" lines the game prints
// under the SEGA and WOW logos at start-up and in the attract loop (in the Chihiro's system font, two
// rows of up to 13 characters at x 209, y 369-401 of the 640x480 picture) are not drawn.
constexpr u64 kSystemFont = 0x05d1720c83028dc6ull;  // the system font's texture (content hash)
// The title logo's fade-in copies: the logo (256x256) and the copyright line (256x64).
bool title_logo_draw(const DrawState& d) {
    return (g_draw_tex0_hash == 0x65ee154827241727ull || g_draw_tex0_hash == 0x991770a46be62a92ull) && d.surf.width == 640;
}

std::atomic<u64> g_board_id_draws{0};
bool board_id_hiding() {
    static const bool on = [] { const char* e = std::getenv("HOTD3_HIDE_BOARD_ID"); return e && (!std::strcmp(e, "1") || !std::strcmp(e, "on")); }();
    return on;
}
bool hidden_board_id(const DrawState& d) {
    if (static const bool tb = std::getenv("HOTD3_TRACE_BDID") != nullptr; tb && g_draw_tex0_hash == kSystemFont)
        std::fprintf(stderr, "[bdid] box %.0f,%.0f-%.0f,%.0f w %d\n", d.bx0, d.by0, d.bx1, d.by1, d.surf.width);
    // (Its place is measured in 4:3 too -- small draws' bounds were only measured in widescreen, so in 4:3 the
    // setting did nothing.)
    const bool bdid = g_draw_tex0_hash == kSystemFont && d.surf.width == 640 && d.bx0 >= 205.0f && d.bx0 <= 213.0f &&
                      d.by0 >= 365.0f && d.by1 <= 405.0f && d.by1 - d.by0 <= 20.0f;
    if (bdid) g_board_id_draws.fetch_add(1, std::memory_order_relaxed);  // (netplay: the SEGA / WOW logo screen is up)
    return board_id_hiding() && bdid;
}

// Out of lives with one player, the game draws CONTINUE? and its countdown digit for one frame where a two player
// game has that player's (at their side: player 1 x 56-240, the word at y 192-224, the digit under it at
// y 224-288), and from the next frame on in the middle of the screen (Harry: "for one frame ... itll appear on the
// left, then return back to the middle"; found with a trace of the 2D draws of a game over). The first frame a
// side's CONTINUE? appears isn't drawn: with one player it is never seen at the side, with two it comes one frame
// later.
bool hidden_first_continue(const DrawState& d) {
    if (!d.flat2d || d.full_screen_2d || d.surf.width != 640 || d.surf.height != 480) return false;
    const float h = d.by1 - d.by0;
    const bool word = d.by0 >= 188.0f && d.by0 <= 196.0f && h >= 28.0f && h <= 36.0f;
    const bool digit = d.by0 >= 220.0f && d.by0 <= 228.0f && h >= 60.0f && h <= 68.0f;
    if (!word && !digit) return false;
    const int side = d.bx0 >= 56.0f && d.bx1 <= 240.0f ? 0 : d.bx0 >= 400.0f && d.bx1 <= 584.0f ? 1 : -1;
    if (side < 0) return false;
    static u64 first[2] = {~0ull, ~0ull}, last[2] = {~0ull, ~0ull};
    if (digit && d.bx1 - d.bx0 <= 40.0f && last[side] == g_epoch) g_continue_digit[side] = g_epoch;  // (under its word, this frame)
    if (digit && first[side] != g_epoch) return false;  // (the digit only with its word)
    if (word) {
        if (last[side] == ~0ull || last[side] + 1 < g_epoch) {
            first[side] = g_epoch;
            static int said = 0;
            if (said < 4) ++said, std::fprintf(stderr, "[hud] CONTINUE? at player %d's side: its first frame not drawn\n", side + 1);
        }
        last[side] = g_epoch;
    }
    return first[side] == g_epoch;
}

// Zoomed cutscenes: the letterbox bars aren't drawn (the zoomed picture fills their place).
bool hidden_bar(const DrawState& d) {
    if (!cutscene_bars_hidden() || d.surf.width != 640 || d.surf.height != 480 || d.bx1 - d.bx0 < 600.0f || d.by1 - d.by0 >= 100.0f ||
        !(d.by0 <= 6.0f || d.by1 >= 474.0f))
        return false;
    // (Or the secret endings' textured bars, on another layer: they were recognised for the zoom but still
    // drawn -- an F9 capture of the second secret cutscene, 0-64 and 416-480.)
    if (g_draw_tex0_hash == 0x522dbf49fe609fb6ull && d.bx0 <= 6.0f && d.bx1 >= 634.0f) return true;
    return (d.flat2d || d.full_screen_2d) && !d.textured() && (std::fabs(d.bw0 - 0.101f) < 0.0005f || !d.flat2d);
}

// Subtitles off (HOTD3_SUBTITLES=0): the cutscenes' subtitle lines and their dark shadow box aren't drawn.
// The lines are text-layer draws in the band above the bottom HUD (y about 360-412; the ending's sit higher,
// 296-342, above the credits: an F9 capture of the ending), the box is the w 0.5
// layer; both only while a cutscene is up (letterbox bars or a movie this frame or the last two).
bool hidden_subtitle(const DrawState& d) {
    static const bool off = [] { const char* e = std::getenv("HOTD3_SUBTITLES"); return e && (!std::strcmp(e, "0") || !std::strcmp(e, "off")); }();
    if (!off || !d.flat2d || d.surf.width != 640 || d.surf.height != 480 || g_cutscene_epoch == ~0ull || g_epoch > g_cutscene_epoch + 2) return false;
    // (From y 285: the ending's song lines start at about 296 -- the tops of their letters still showed at 300, the
    // rest hidden; F9 captures of the ending.)
    if (std::fabs(d.bw0 - 0.5f) < 1e-5f && d.by0 >= 285.0f) return true;  // the shadow box
    // (Under 421: PRESS START / INSERT COIN, on the 0.1001 layer, sit just below at y 412-432. At 418 the letters with
    // tails -- p, y, g: one 32-line piece, 386 to just past 418 -- still showed alone; an F9 capture.)
    return (hotd3_text_layer_w(d.bw0) || std::fabs(d.bw0 - 0.1001f) < 0.0008f) && d.by0 >= 285.0f && d.by1 <= 421.0f &&
           d.bx0 >= 24.0f && d.bx1 <= 616.0f;
}

// Cutscene prompts off (HOTD3_CUTSCENE_PROMPTS=0; GitHub issue 29, "having three separate flashing prompts in
// cutscenes is pretty distracting"; Harry: the HOLD YOUR FIRE! and skip prompts): while a cutscene is up, HOLD YOUR
// FIRE! (its three tiles, by content, as hotd3_hud_draw knows them) and the start button's skip prompt (the w 0.1001
// text layer in the top band, as hotd3_hud_draw finds it) aren't drawn. (HOLD YOUR FIRE! under a player in a RESCUE!
// stays: that's play, not a cutscene.) Also the prompts along the bottom (Harry: "remove the PRESS START BUTTON and FREE
// PLAY and INSERT COIN(S) in the cutscenes"). After setup_draw, so everything that watches for them still sees them.
bool hidden_prompt(const DrawState& d) {
    static const bool off = [] { const char* e = std::getenv("HOTD3_CUTSCENE_PROMPTS"); return e && (!std::strcmp(e, "0") || !std::strcmp(e, "off")); }();
    if (!off || !d.flat2d || d.surf.width != 640 || d.surf.height != 480 || g_cutscene_epoch == ~0ull || g_epoch > g_cutscene_epoch + 2) return false;
    if (hold_fire_tile(d) >= 0) return true;
    if (std::fabs(d.bw0 - 0.1001f) >= 0.0008f) return false;
    // (And the prompts low in the bottom band, on the same text layer: PRESS START BUTTON, FREE PLAY, INSERT COIN(S)
    // and INSERT MORE COIN(S) -- Harry. Below the subtitles, whose lowest letters end just past 418.)
    if (d.by0 >= 404.0f && d.by1 >= 420.0f) return true;
    return d.by0 >= 16.0f && d.by1 <= 76.0f && d.bx0 >= 160.0f;
}

void trace_subt(const DrawState& d) {
    if (static const bool tt = std::getenv("HOTD3_TRACE_SUBT") != nullptr; tt && d.surf.width == 640 && d.by0 >= 330.0f && d.by1 <= 440.0f && d.bx1 > d.bx0) {
    static std::set<std::tuple<u64, int, int>> seen;
    if (seen.insert({g_epoch / 20, int(d.bx0), int(d.by0)}).second && seen.size() < 20000)
        std::fprintf(stderr, "[subt] epoch %llu flat %d box %.0f,%.0f-%.0f,%.0f w %g tex %016llx cut %llu\n", (unsigned long long)g_epoch, int(d.flat2d),
                     d.bx0, d.by0, d.bx1, d.by1, d.bw0, (unsigned long long)g_draw_tex0_hash, (unsigned long long)g_cutscene_epoch);
    }
}

void draw(const DrawState& d_in, const std::vector<Vertex>& tris) {
    if (tris.empty() || skip_stale_map(d_in, tris)) return;
    // The game's picture shift: it draws each scene into a hidden 640x480 picture and copies that into the shown
    // one a few pixels off (seen: x 2..642), differently from one play to the next -- it looks like burn-in
    // protection for the cabinet's monitor, and leaves a thin black bar at one edge (Harry: "you notice the black
    // bars on one of the sides of the image?"). The copy is moved back onto the picture, unless the Debug page's
    // "Picture shift" is on (HOTD3_PIXEL_SHIFT=1).
    static const bool keep_shift = std::getenv("HOTD3_PIXEL_SHIFT") && !std::strcmp(std::getenv("HOTD3_PIXEL_SHIFT"), "1");
    // (And what the game then puts straight on the shown picture -- "PRESS START BUTTON", the credits -- it places
    // the same few pixels off, to sit right on its shifted copy: with the copy moved back, that text alone moved,
    // 2 pixels up, right, down, left, with each coin -- Harry: "you can see the PRESS START BUTTON move with each
    // credit insert". So the flat draws that follow the copy onto the same picture, in the same frame, are moved
    // back with it. Never a 3D draw.)
    static u32 unshift_base = 0;
    static u64 unshift_epoch = ~0ull;
    static float unshift_x = 0, unshift_y = 0;
    static thread_local bool in_unshift = false;
    static const bool trace_shift = std::getenv("HOTD3_TRACE_SHIFT") != nullptr;  // (development)
    // (The scene is the first picture of the plain copy, and the third of the depth-of-field one -- the depth, a small
    // blurred scene and the scene, in the cutscene before chapter 2's boss: that copy was left where the game put it,
    // so the whole picture went 2 pixels off for as long as the blur lasted -- Harry: "when the DOF effect happens".)
    const auto copies_scene = [&] {
        for (int i = 0; i < d_in.tex_used && i < 4; ++i)
            if (d_in.tex[i].w == 640 && d_in.tex[i].h == 480 && rendered_texture(d_in.tex[i])) return true;
        return false;
    };
    if (!keep_shift && !in_unshift && tris.size() <= 6 && d_in.surf.width == 640 && d_in.surf.height == 480 && d_in.tex_used && copies_scene()) {
        float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
        for (const Vertex& v : tris) {
            x0 = std::min(x0, v.x); x1 = std::max(x1, v.x);
            y0 = std::min(y0, v.y); y1 = std::max(y1, v.y);
        }
        const float ox = std::round(x0), oy = std::round(y0);  // (the game's full-screen quads sit at 1/32: 0.03 is no shift)
        if (std::fabs(x1 - x0 - 640.0f) < 0.6f && std::fabs(y1 - y0 - 480.0f) < 0.6f && (ox != 0.0f || oy != 0.0f) && std::fabs(ox) <= 16.0f &&
            std::fabs(oy) <= 16.0f) {
            if (trace_shift) {  // (each change of it)
                static float wx = 0, wy = 0;
                if (ox != wx || oy != wy) std::fprintf(stderr, "[shift] frame %llu: the picture's copy at %g,%g (%.3f,%.3f)\n", (unsigned long long)g_epoch, ox, oy, x0, y0), wx = ox, wy = oy;
            }
            unshift_base = d_in.surf.color_base, unshift_epoch = g_epoch, unshift_x = ox, unshift_y = oy;
            std::vector<Vertex> back = tris;
            for (Vertex& v : back) { v.x -= ox; v.y -= oy; }
            in_unshift = true;
            draw(d_in, back);
            in_unshift = false;
            return;
        }
    }
    if (!keep_shift && !in_unshift && unshift_epoch == g_epoch && d_in.surf.color_base == unshift_base && d_in.surf.width == 640 &&
        d_in.surf.height == 480 && !tris.empty()) {
        bool flat = tris.size() <= 384;
        for (size_t i = 0; flat && i < tris.size(); ++i) flat = screen_layer_w(tris[i].w, tris.front().w);
        // (Not a whole picture laid exactly on the shown one -- a second 640x480 copy the game puts at 0,0, unshifted,
        // seen in a game: moved, it would leave a strip bare at one edge. The letterbox bars are shifted like the
        // text -- the top one at -2..62 with the copy at 0,-2 -- and go back with it.)
        if (flat) {
            float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
            for (const Vertex& v : tris) { x0 = std::min(x0, v.x); x1 = std::max(x1, v.x); y0 = std::min(y0, v.y); y1 = std::max(y1, v.y); }
            if (std::fabs(x0) < 0.6f && std::fabs(y0) < 0.6f && std::fabs(x1 - 640.0f) < 0.6f && std::fabs(y1 - 480.0f) < 0.6f) flat = false;
        }
        if (trace_shift) {
            // (Each kind of draw once: by its picture's size, its size and where it is.)
            float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
            for (const Vertex& v : tris) { x0 = std::min(x0, v.x); x1 = std::max(x1, v.x); y0 = std::min(y0, v.y); y1 = std::max(y1, v.y); }
            static std::vector<u64> told;
            const u64 key = (u64(d_in.tex_used ? d_in.tex[0].w : 0) << 48) ^ (u64(d_in.tex_used ? d_in.tex[0].h : 0) << 36) ^ (u64(int(x0) & 0xFFF) << 24) ^ (u64(int(y0) & 0xFFF) << 12) ^
                            u64(int(x1 - x0) & 0xFFF) ^ (u64(flat) << 63);
            if (told.size() < 600 && std::find(told.begin(), told.end(), key) == told.end()) {
                told.push_back(key);
                std::fprintf(stderr, "[shift] frame %llu: after the copy (%g,%g), %zu vertices at %.1f,%.1f-%.1f,%.1f w %g tex %dx%d: %s\n", (unsigned long long)g_epoch, unshift_x, unshift_y,
                             tris.size(), x0, y0, x1, y1, tris.front().w, d_in.tex_used ? int(d_in.tex[0].w) : 0, d_in.tex_used ? int(d_in.tex[0].h) : 0, flat ? "moved back" : "left");
            }
        }
        if (flat) {
            std::vector<Vertex> back = tris;
            for (Vertex& v : back) { v.x -= unshift_x; v.y -= unshift_y; }
            in_unshift = true;
            draw(d_in, back);
            in_unshift = false;
            return;
        }
    }
    // The cutscene letterbox bars reach the picture's edges. The game draws them a little off -- the bottom one at
    // 414-478, the top at -2..62 (an F9 capture), or starting 2 in from the left -- which left a strip of the scene
    // showing at that edge: 9 rows at the bottom of a 4K window, or a sliver at the left (Harry: "the borders now
    // has something weird going on at the bottom"). Wide, short bars at the top or bottom edge, plain or with the
    // bars' black picture: stretched 4 past each edge they're near.
    static thread_local bool in_bar = false;
    if (!in_bar && tris.size() <= 6 && d_in.surf.width == 640 && d_in.surf.height == 480 &&
        (!(d_in.tex_used && d_in.tex[0].enabled) || (d_in.tex[0].w == 8 && d_in.tex[0].h == 8))) {  // (the bars' 8x8 black)
        float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
        for (const Vertex& v : tris) {
            x0 = std::min(x0, v.x); x1 = std::max(x1, v.x);
            y0 = std::min(y0, v.y); y1 = std::max(y1, v.y);
        }
        // (However far off the edge: as the bars slide away their near edge is well past it, and the sliver at the
        // left showed again until they'd gone -- Harry: "you can still see the cutout".)
        const bool top = y0 <= 6.0f, bottom = y1 >= 474.0f;
        // (Any height: as a cutscene ends the bars can meet in the middle for a frame, each half the screen high,
        // and the bottom one, too tall to count, left a strip of the scene under it -- Harry's frame-step screenshot of
        // a black frame with a grey line along the bottom. And one quad over the whole height, black, the same.)
        if (x1 - x0 >= 600.0f && x1 - x0 < 660.0f && (top || bottom)) {
            std::vector<Vertex> wide = tris;
            for (Vertex& v : wide) {
                if (x0 <= 16.0f && v.x <= x0 + 0.5f) v.x -= 4.0f + std::max(0.0f, x0);
                if (x1 >= 624.0f && v.x >= x1 - 0.5f) v.x += 4.0f + std::max(0.0f, 640.0f - x1);
                if (top && v.y <= y0 + 0.5f) v.y -= 4.0f + std::max(0.0f, y0);
                if (bottom && v.y >= y1 - 0.5f) v.y += 4.0f + std::max(0.0f, 480.0f - y1);
            }
            in_bar = true;
            draw(d_in, wide);
            in_bar = false;
            return;
        }
    }
    DrawState d = d_in;
    d.big_mesh = tris.size() >= 96;
    // Small draws (any target), and draws reading a widened target (screen effects).
    const bool shellish = tris.size() <= 6144 && tris.front().w / g_layer_scale > 600.0f && tris.front().w / g_layer_scale < 2200.0f && tris.front().z > 3.5e6f &&
                          tris.front().z < 1.25e7f;  // (a shotgun shell's part with many vertices: the brass rim)
    const bool small = tris.size() <= 384 || shellish;
    // The layer scale is learned in 4:3 too: the shells are recognised by it, and the crosshair shows with
    // them. (Only learned in widescreen, it stayed at Chapter 0's value: from Chapter 1 on the shells weren't
    // recognised in 4:3 and the crosshair never showed -- an F9 capture.)
    if (!tris.empty()) note_layer(tris.front().w, tris.front().z);
    if ((g_wide_k < 1.0 && (small || (d.tex_used && d.tex[0].enabled && samples_wide_target(d.tex[0])))) ||
        (smaa::enabled() && small) || (small && (board_id_hiding() || det::g_on || hud_filter_set()))) {  // (netplay: the logo screen's board ID lines)
        float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
        bool flat = true;
        d.bw0 = d.bz0 = 1e30f;
        d.bw1 = d.bz1 = -1e30f;
        const bool clock_layers = g_time_attack.load(std::memory_order_relaxed);
        for (const Vertex& v : tris) {
            flat = flat && (screen_layer_w(v.w, tris.front().w) || (clock_layers && sprite_depth_layer_w(v.w, tris.front().w)));
            x0 = std::min(x0, v.x); x1 = std::max(x1, v.x);
            y0 = std::min(y0, v.y); y1 = std::max(y1, v.y);
            d.bw0 = std::min(d.bw0, v.w); d.bw1 = std::max(d.bw1, v.w);
            d.bz0 = std::min(d.bz0, v.z); d.bz1 = std::max(d.bz1, v.z);
        }
        if (g_wide_k < 1.0) d.classify_wide(flat, x0, x1, y0, y1);
        else { d.bx0 = x0; d.bx1 = x1; d.by0 = y0; d.by1 = y1; }  // (4:3: the bounds alone, for the Board ID setting)
        if (small) d.set_overlay2d(flat, x0, x1, y0, y1);
    }
    if (static const bool tz = std::getenv("HOTD3_TRACE_ZW") != nullptr; tz && !tris.empty()) {
        static int n = 0;
        float w0 = 1e30f, w1 = -1e30f, z0 = 1e30f, z1 = -1e30f;
        for (const Vertex& v : tris) { w0 = std::min(w0, v.w); w1 = std::max(w1, v.w); z0 = std::min(z0, v.z); z1 = std::max(z1, v.z); }
        if (n++ % 50 == 0 && n < 20000) std::fprintf(stderr, "[zw] w %g..%g z %g..%g\n", w0, w1, z0, z1);
    }
    if (d.samples_own_target()) d.own_target_bounds(tris.data(), tris.size());
    g_draw_tris.clear();
    g_draw_corners.clear();
    g_draw_vertices = 0;
    if (g_wide_hud && d.flat2d && d.gl_prim == 0x0004 && d.surf.width == 640 && d.surf.height == 480) {
        for (size_t t = 0; t + 2 < tris.size(); t += 3) {
            const Vertex &a = tris[t], &b = tris[t + 1], &c = tris[t + 2];
            g_draw_tris.push_back({std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}),
                                   std::min({a.t[0][0], b.t[0][0], c.t[0][0]}), std::min({a.t[0][1], b.t[0][1], c.t[0][1]}),
                                   std::max({a.t[0][0], b.t[0][0], c.t[0][0]}), std::max({a.t[0][1], b.t[0][1], c.t[0][1]})});
            g_draw_corners.insert(g_draw_corners.end(), {u32(t), u32(t + 1), u32(t + 2)});
        }
        g_draw_vertices = tris.size();
    } else if (g_wide_hud && small && d.surf.width == 640 && d.surf.height == 480) {
        g_draw_vertices = tris.size();  // (3D HUD pieces -- the shells -- move whole)
    }
    poll_readbacks();
    ProfScope prof(g_prof_draw);
    ColorSurface* cs = bind_target(d.surf);
    if (!cs) return;
    smaa_before_overlay(d, cs);
    if (!cs) return;
    prehud_snapshot(d, cs);
    if (!cs) return;
    std::optional<ProfScope> ps;
    ps.emplace(g_prof_prog);
    g_trace_path = "cpu";
    setup_draw(d, program_for(d));  // culled on the CPU: no face culling here
    if (hidden_board_id(d) || hidden_bar(d) || hidden_subtitle(d) || hidden_prompt(d) || hidden_first_continue(d)) return;
    trace_subt(d);

    ps.emplace(g_prof_vbo);
    // Vertices: screen space -> clip space (keeping w for perspective-correct interpolation)
    const float W = float(d.surf.width), H = float(d.surf.height);
    const float zmax = d.surf.zeta_fmt == 1 ? 65535.0f : 16777215.0f;
    dev::Slice vs;
    GpuVertex* vb = reinterpret_cast<GpuVertex*>(g_dev->stream(tris.size() * sizeof(GpuVertex), 16, vs));
    for (size_t i = 0; i < tris.size(); ++i) {
        const Vertex& v = tris[i];
        GpuVertex& g = vb[i];
        const float w = v.w;
        g.pos[0] = (2.0f * v.x / W - 1.0f) * w;
        g.pos[1] = (2.0f * v.y / H - 1.0f) * w;
        g.pos[2] = std::clamp(v.z / zmax, 0.0f, 1.0f) * w;
        g.pos[3] = w;
        std::memcpy(g.d0, v.d0.data(), 16);
        std::memcpy(g.d1, v.d1.data(), 16);
        for (int t = 0; t < 4; ++t) std::memcpy(g.t[t], v.t[t].data(), 16);
        g.fog = v.fog;
    }
    g_dc.nbind = 1;
    g_dc.vbuf[0] = vs;
    g_dc.stride[0] = sizeof(GpuVertex);
    auto attr = [](u8 loc, u8 fmt, size_t off) {
        dev::VertexAttr& a = g_dc.attr[g_dc.nattr++];
        a.location = loc;
        a.binding = 0;
        a.fmt = fmt;
        a.offset = u32(off);
    };
    attr(0, dev::kF32x4, offsetof(GpuVertex, pos));
    attr(1, dev::kF32x4, offsetof(GpuVertex, d0));
    attr(2, dev::kF32x4, offsetof(GpuVertex, d1));
    for (int t = 0; t < 4; ++t) attr(u8(3 + t), dev::kF32x4, offsetof(GpuVertex, t) + sizeof(float) * 4 * size_t(t));
    attr(7, dev::kF32x1, offsetof(GpuVertex, fog));
    g_dc.count = u32(tris.size());
    g_draw_ubo.hud_base = 0;  // vertex ids start at 0 in this draw's own slice
    submit_draw();
    if (d.color_mask_bits) cs->gl_dirty = true;
}

namespace {
// ================================================================ GPU vertex path
// Fixed-function draws run their vertex processing in a generated vertex shader on
// the guest's own vertex arrays (uploaded as-is), instead of transforming every
// vertex on the CPU. The shader mirrors fixed_function()/transform() in pgraph.cpp.



// Uniform block (std140): matrices uploaded row-per-column so `v * M` is the NV2A's
// out[j] = dot(v, row j).
struct FfUbo {
    float mv[4][16], imv[4][16], comp[16], texm[4][16];
    float plane[16][4];
    float g[12][4];   // 0 scene ambient, 1 material emission, 2 specular params, 3 eye position, 11 (light count, types)
                      // 4 back scene ambient, 5 back emission, 6 back specular params,
                      // 7 (material alpha, back alpha, fog p0, fog p1), 8 fog plane,
                      // 9 viewport offset, 10 (W, H, zmax, 0)
    float L[8 * 13][4];  // per light: amb, dif, spc, bamb, bdif, bspc, half, dir, falloff, spot dir, pos, atten, range
};

void put4(float* dst, const Vec4& v) { std::memcpy(dst, v.data(), 16); }
void put_mat(float* dst, const Mat4& m) { for (int r = 0; r < 4; ++r) std::memcpy(dst + 4 * r, m[r].data(), 16); }

// Structural state of the generated vertex shader.
void ff_vs_key_into(std::vector<u32>& k, const FfState& f, u32 cmp_mask) {
    k.clear();
    k.push_back(u32(f.skin_count) | (f.skin_mix ? 0x10u : 0) | (f.normalize ? 0x20u : 0) | (f.lighting ? 0x40u : 0) |
                (f.local_eye ? 0x80u : 0) | (f.specular_enable ? 0x100u : 0) | (f.separate_specular ? 0x200u : 0) |
                (f.two_sided ? 0x400u : 0) | (f.has_back_diffuse ? 0x800u : 0) | (f.has_back_specular ? 0x1000u : 0) |
                (f.infinite_viewer ? 0x2000u : 0) | (f.fog ? 0x4000u : 0));
    k.push_back(f.emission_src | f.ambient_src << 2 | f.diffuse_src << 4 | f.specular_src << 6 | f.foggen << 8 | cmp_mask << 16);
    k.push_back(f.fog_mode);
    // Light count and types are uniforms (g[11]): the shader loops over the lights, so the
    // ever-changing set of dynamic lights (gunfire, explosions) doesn't make new shaders.
    k.push_back(0);
    for (int i = 0; i < 4; ++i) {
        u32 w = f.texmat_en[i] ? 1u : 0u;
        for (int c = 0; c < 4; ++c) w |= (f.texgen[i][c] & 0xFFFF) << 0;  // folded below
        k.push_back(w);
        for (int c = 0; c < 4; ++c) k.push_back(f.texgen[i][c]);
    }
}

std::string ff_vertex_source(const FfState& f, u32 cmp_mask) {
    std::string s = "#version 450\n";
    static const int kUsed[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12};
    for (int a : kUsed) {
        const std::string A = std::to_string(a);
        if (cmp_mask & (1u << a)) s += "layout(location = " + A + ") in uint ic" + A + ";\n";
        else s += "layout(location = " + A + ") in vec4 iv" + A + ";\n";
    }
    s += R"(layout(std140, binding = 1) uniform FF {
    mat4 mv[4]; mat4 imv[4]; mat4 comp; mat4 texm[4]; vec4 plane[16]; vec4 g[12]; vec4 L[104];
};
)" + std::string(kDrawBlock) + kVsCommon + R"(vec4 cmpv(uint x) {
    return vec4(float(int(x << 21u) >> 21) / 1023.0, float(int(x << 10u) >> 21) / 1023.0, float(int(x) >> 22) / 511.0, 1.0);
}
vec3 nrm3(vec3 v) { float l = length(v); return l > 0.0 ? v / l : v; }
)";
    auto A = [&](int a) -> std::string {
        const std::string n = std::to_string(a);
        return (cmp_mask & (1u << a)) ? "cmpv(ic" + n + ")" : "iv" + n;
    };
    // Lighting for one side, as GLSL: emits code computing c0/c1 (vec4) from n, epos.
    auto light_code = [&](bool back) -> std::string {
        const std::string B = back ? "true" : "false";
        auto src = [&](u32 which) -> std::string { return which == 1 ? "diffuse" : which == 2 ? "specular" : "vec4(1.0)"; };
        std::string c;
        const std::string n = back ? "(-en.xyz)" : "en.xyz";
        const std::string sceneAmb = back ? "g[4]" : "g[0]", emission = back ? "g[5]" : "g[1]", sp = back ? "g[6]" : "g[2]";
        const std::string alpha = f.diffuse_src == 0 ? (back ? "g[7].y" : "g[7].x") : f.diffuse_src == 2 ? "specular.a" : "diffuse.a";
        c += "    { vec3 n = " + n + "; vec4 c0 = vec4(0.0), c1 = vec4(0.0, 0.0, 0.0, specular.a);\n";
        if (f.emission_src == 0 || f.ambient_src == 0) {
            c += "      c0 = " + sceneAmb + ";\n";
            if (f.emission_src != 0) c += "      c0.rgb += " + src(f.emission_src) + ".rgb * " + emission + ".rgb;\n";
            else if (f.ambient_src != 0) c += "      c0.rgb += " + src(f.ambient_src) + ".rgb * " + emission + ".rgb;\n";
        } else {
            c += "      c0.rgb = " + src(f.emission_src) + ".rgb + " + src(f.ambient_src) + ".rgb * " + emission + ".rgb;\n";
        }
        // Lights: count in g[11].x, types (2 bits each: 1 directional, 2 point, 3 spot) in
        // g[11].y; light i's 13 vec4s start at L[13 * i].
        c += "      int nl = int(g[11].x), lt = int(g[11].y);\n"
             "      for (int li = 0; li < nl; ++li) {\n"
             "        int t = (lt >> (2 * li)) & 3, b = 13 * li;\n"
             "        float att = 1.0, ndl = 0.0, ndh = 0.0; bool lit = true;\n"
             "        if (t == 1) {\n"
             "          vec3 dir = L[b + 7].xyz; ndl = max(0.0, dot(n, dir));\n";
        if (f.local_eye) c += "          ndh = max(0.0, dot(n, nrm3(dir + vpeye)));\n";
        else c += "          ndh = max(0.0, dot(n, L[b + 6].xyz));\n";
        c += "        } else {\n"
             "          vec3 vp = L[b + 10].xyz - epos3; float dist = length(vp);\n"
             "          if (dist <= L[b + 12].x) {\n"
             "            vp = nrm3(vp);\n"
             "            att = 1.0 / (L[b + 11].x + L[b + 11].y * dist + L[b + 11].z * dist * dist);\n"
             "            ndl = max(0.0, dot(n, vp)); ndh = max(0.0, dot(n, nrm3(vp + vpeye)));\n"
             "            if (t == 3) {\n"
             "              float spt = dot(L[b + 9].xyz, vp) + L[b + 9].w;\n"
             "              if (spt <= 0.0) att = 0.0;\n"
             "              else if (spt < 1.0) { float fac = 0.0; vec3 fo = L[b + 8].xyz;\n"
             "                if (spt > -fo.x) { float den = fo.y * spt + fo.z;\n"
             "                  if (den == 0.0) fac = 1.0; else if (den > 0.0) fac = clamp((spt + fo.x) / den, 0.0, 1.0); }\n"
             "                att *= fac; }\n"
             "            }\n"
             "          } else lit = false;\n"
             "        }\n"
             "        if (lit) {\n"
             "        float pf = 0.0;\n"
             "        if (ndl > 0.0 && ndh > -" + sp + ".x) { float den = " + sp + ".y * ndh + " + sp + ".z;\n"
             "          if (den == 0.0) pf = 10000.0; else if (den > 0.0) pf = clamp((ndh + " + sp + ".x) / den, 0.0, 10000.0); }\n";
        const std::string amb = back ? "L[b + 3]" : "L[b + 0]", dif = back ? "L[b + 4]" : "L[b + 1]", spc = back ? "L[b + 5]" : "L[b + 2]";
        c += "        c0.rgb += " + src(f.ambient_src) + ".rgb * " + amb + ".rgb * att + " + src(f.diffuse_src) + ".rgb * " + dif +
             ".rgb * att * ndl;\n"
             "        c1.rgb += " + src(f.specular_src) + ".rgb * " + spc + ".rgb * att * pf;\n"
             "        }\n"
             "      }\n";
        c += "      c0.a = " + alpha + ";\n";
        const std::string d0 = back ? "b0" : "d0", d1 = back ? "b1" : "d1";
        c += "      " + d0 + " = c0; " + d1 + " = c1; }\n";
        (void)B;
        return c;
    };

    s += "void main() {\n";
    s += "    vec4 pos = " + A(0) + ", wt = " + A(1) + ", diffuse = " + A(3) + ", specular = " + A(4) + ";\n";
    s += "    vec4 nrm = vec4(" + A(2) + ".xyz, 0.0);\n";
    if (f.skin_count == 0) {
        s += "    vec4 epos = pos * mv[0]; vec4 en = nrm * imv[0];\n";
    } else {
        s += "    vec4 epos = vec4(0.0), en = vec4(0.0); float rest = 1.0, sw;\n";
        for (int i = 0; i < f.skin_count; ++i) {
            const std::string I = std::to_string(i);
            if (f.skin_mix && i == f.skin_count - 1) s += "    sw = rest;\n";
            else s += "    sw = wt[" + I + "]; rest -= sw;\n";
            s += "    epos += (pos * mv[" + I + "]) * sw; en += (nrm * imv[" + I + "]) * sw;\n";
        }
    }
    s += "    en.w = 0.0;\n";
    if (f.normalize) s += "    en.xyz = nrm3(en.xyz);\n";
    // texture coordinates
    for (int i = 0; i < 4; ++i) {
        const std::string I = std::to_string(i);
        s += "    { vec4 t = " + A(9 + i) + ";\n";
        bool refl = false;
        for (int c = 0; c < 4; ++c) refl |= f.texgen[i][c] == 0x2402 || f.texgen[i][c] == 0x8512;
        if (refl)
            s += std::string("      vec3 u = ") + (f.infinite_viewer ? "vec3(0.0, 0.0, 1.0)" : "nrm3(epos.xyz)") +
                 "; vec3 r = u - 2.0 * dot(en.xyz, u) * en.xyz;\n"
                 "      float m = 2.0 * sqrt(r.x * r.x + r.y * r.y + (r.z + 1.0) * (r.z + 1.0));\n";
        for (int c = 0; c < 4; ++c) {
            const std::string C = std::to_string(c), P = "plane[" + std::to_string(i * 4 + c) + "]";
            const char* comp = "xyzw";
            const std::string tc = std::string("t.") + comp[c];
            switch (f.texgen[i][c]) {
                case 0: break;
                case 0x2400: s += "      " + tc + " = dot(" + P + ", epos);\n"; break;
                case 0x2401: s += "      " + tc + " = dot(" + P + ", pos);\n"; break;
                case 0x2402: if (c < 2) s += "      " + tc + " = m > 0.0 ? r." + comp[c] + " / m + 0.5 : 0.5;\n"; break;
                case 0x8512: if (c < 3) s += "      " + tc + " = r." + comp[c] + ";\n"; break;
                case 0x8511: if (c < 3) s += "      " + tc + " = en." + comp[c] + ";\n"; break;
                default: break;
            }
        }
        if (f.texmat_en[i]) s += "      t = t * texm[" + I + "];\n";
        s += "      vT" + I + " = t; }\n";
    }
    // lighting
    s += "    vec4 d0 = diffuse, d1 = specular, b0 = diffuse, b1 = specular;\n";
    if (f.lighting) {
        s += "    vec3 vpeye = vec3(0.0);\n";
        if (f.local_eye)
            s += "    { float ew = g[3].w != 0.0 ? g[3].w : 1.0, pw = epos.w != 0.0 ? epos.w : 1.0;\n"
                 "      vpeye = nrm3(g[3].xyz / ew - epos.xyz / pw); }\n";
        s += "    vec3 epos3 = epos.xyz / (epos.w != 0.0 ? epos.w : 1.0);\n";
        s += light_code(false);
        if (f.two_sided) s += light_code(true);
    } else if (f.two_sided) {
        if (f.has_back_diffuse) s += "    b0 = " + A(7) + ";\n";
        if (f.has_back_specular) s += "    b1 = " + A(8) + ";\n";
    }
    auto spec_fix = [&](const std::string& c0, const std::string& c1, bool back) {
        if (!f.specular_enable) {
            s += "    " + c1 + " = vec4(0.0, 0.0, 0.0, 1.0);\n";
        } else if (!f.separate_specular) {
            if (f.lighting) s += "    " + c0 + ".rgb += " + c1 + ".rgb;\n";
            s += "    " + c1 + " = " + ((back && !f.lighting && f.has_back_specular) ? A(8) : std::string("specular")) + ";\n";
        }
    };
    spec_fix("d0", "d1", false);
    if (f.two_sided) spec_fix("b0", "b1", true);
    s += "    vD0 = clamp(d0, 0.0, 1.0); vD1 = clamp(d1, 0.0, 1.0);\n";
    s += f.two_sided ? "    vB0 = clamp(b0, 0.0, 1.0); vB1 = clamp(b1, 0.0, 1.0);\n" : "    vB0 = vD0; vB1 = vD1;\n";
    // fog
    if (f.fog) {
        std::string dist;
        switch (f.foggen) {
            case 0: dist = "clamp(specular.a, 0.0, 1.0)"; break;
            case 1: dist = "length(epos.xyz)"; break;
            case 2: dist = "(dot(g[8].xyz, epos.xyz) + g[8].w)"; break;
            case 3: dist = "abs(dot(g[8].xyz, epos.xyz) + g[8].w)"; break;
            case 6: dist = A(5) + ".x"; break;
            default: dist = "0.0"; break;
        }
        s += "    { float fd = " + dist + "; float r;\n";
        switch (f.fog_mode) {
            case 0x2601: case 0x804: s += "      r = g[7].z + fd * g[7].w - 1.0;\n"; break;
            case 0x800: case 0x802: s += "      r = g[7].z + exp2(fd * g[7].w * 16.0) - 1.5;\n"; break;
            case 0x801: case 0x803: s += "      r = g[7].z + exp2(-fd * fd * g[7].w * g[7].w * 32.0) - 1.5;\n"; break;
            default: s += "      r = 1.0;\n"; break;
        }
        if (f.fog_mode == 0x802 || f.fog_mode == 0x803 || f.fog_mode == 0x804) s += "      r = abs(r);\n";
        s += "      vFog = (isinf(fd) || isnan(r)) ? 1.0 : r; }\n";
    } else {
        s += "    vFog = 1.0;\n";
    }
    // position: screen space as the NV2A computes it, then GL clip space
    // (Depth not clamped here, per vertex: with a vertex behind the camera -- a room around it, the final
    // chapter's elevator -- the clamped depth bent the whole triangle's and hid what was behind it. The
    // pipeline's depth clamp does it per pixel instead.)
    s += std::string("    vec4 p = ") + (f.skin_count ? "epos" : "pos") + " * comp;\n";
    s += R"(    float w = p.w;
    if (abs(w) < 5.42101e-20) w = w < 0.0 ? -5.42101e-20 : 5.42101e-20;
    float sx = p.x / w + g[9].x, sy = p.y / w + g[9].y, sz = p.z / w;
    gl_Position = widen(vec4((2.0 * sx / g[10].x - 1.0) * w, (2.0 * sy / g[10].y - 1.0) * w, sz / g[10].z * w, w));
    gl_PointSize = uPointSize;
}
)";
    return s;
}

std::map<std::vector<u32>, std::string> g_ff_vs;  // vertex shader sources by key

dev::Program program_for_ff(const DrawState& d, const FfState& f, u32 cmp_mask) {
    static std::vector<u32> vk;
    ff_vs_key_into(vk, f, cmp_mask);
    static ShaderKey key;
    key.words.clear();
    make_key_into(key, d);
    key.words.push_back(0xFFFFFFFFu);  // separates the vertex shader key
    key.words.insert(key.words.end(), vk.begin(), vk.end());
    static LastLookup<dev::Program> last;
    dev::Program& p = last.get(g_programs, key);
    if (p) return p;
    std::string& vs = g_ff_vs[vk];
    if (vs.empty()) vs = ff_vertex_source(f, cmp_mask);
    p = g_dev->program(vs, fragment_source(make_key(d), d));
    return p;
}

}  // namespace

// Shared GPU-vertex draw: uploads the arrays (attributes in `used`), sets culling,
// binds the program from `program` and the uniform block written by `fill_ubo`.
// (program and fill_ubo are templates, not std::function: their captures are too big for its
// inline storage, so each draw paid two heap allocations.)
template <class ProgramFn, class FillFn>
bool draw_gpu(const DrawState& d, const GpuArrays& arr, const std::vector<u32>& idx, const int* used, int nused,
              size_t ubo_size, const ProgramFn& program, const FillFn& fill_ubo) {
    if (idx.empty()) return true;
    // Upload sizes first: bail out (CPU path) before touching any GL state.
    struct Group { u32 stride, lo, hi; size_t off; };
    Group groups[16];
    int ngroups = 0;
    int group_of[16];
    u32 cmp_mask = 0;
    auto attr_bytes = [](u32 fmt) -> u32 {
        const u32 type = fmt & 0xF, size = (fmt >> 4) & 0xF, n = size == 7 ? 3 : std::min<u32>(size, 4);
        switch (type) {
            case 0: case 4: return 4;
            case 1: case 5: return 2 * n;
            case 6: return 4;
            default: return 4 * n;
        }
    };
    size_t total = 0;
    for (int a = 0; a < 16; ++a) group_of[a] = -1;
    for (int ui = 0; ui < nused; ++ui) {
        const int a = used[ui];
        const auto& at = arr.attr[a];
        if (!at.enabled) continue;
        if ((at.fmt & 0xF) == 6) cmp_mask |= 1u << a;
        const u32 lo = at.base + arr.min_index * at.stride;
        const u32 hi = at.base + arr.max_index * at.stride + attr_bytes(at.fmt);
        int gi = -1;
        for (int g2 = 0; g2 < ngroups; ++g2)
            if (groups[g2].stride == at.stride && lo + 2047 > groups[g2].lo && lo < groups[g2].lo + 2047) { gi = g2; break; }
        if (gi < 0) { gi = ngroups++; groups[gi] = {at.stride, lo, hi, 0}; }
        groups[gi].lo = std::min(groups[gi].lo, lo);
        groups[gi].hi = std::max(groups[gi].hi, hi);
        group_of[a] = gi;
    }
    for (int g2 = 0; g2 < ngroups; ++g2) total += groups[g2].hi - groups[g2].lo + 16;
    total += idx.size() * 4 + ubo_size + 512;
    if (total > (8u << 20)) return false;
    dev::Program prog;
    { FineProf prof(g_prof_lookup); prog = program(cmp_mask); }
    if (!prog) return false;

    poll_readbacks();
    ProfScope prof(g_prof_draw);
    ColorSurface* cs;
    { FineProf prof_t(g_prof_target); cs = bind_target(d.surf); }
    if (!cs) return true;
    smaa_before_overlay(d, cs);
    if (!cs) return true;
    std::optional<ProfScope> ps;
    setup_draw(d, prog);
    trace_subt(d);
    if (hidden_bar(d) || hidden_subtitle(d) || hidden_prompt(d)) return true;
    ps.emplace(g_prof_vbo);

    // Face culling on the GPU (NV2A meaning; the device maps it to its own orientation).
    g_dc.rs.front_ccw = d.front_ccw;
    if (d.cull && !g_no_cull) g_dc.rs.cull = d.cull_face == 0x404 ? dev::kCullFront : d.cull_face == 0x405 ? dev::kCullBack : dev::kCullBoth;

    // Vertex data: one upload per group of attributes sharing a stride and region.
    for (int g2 = 0; g2 < ngroups; ++g2) {
        Group& gr = groups[g2];
        const size_t n = gr.hi - gr.lo;
        std::memcpy(g_dev->stream(n, 16, g_dc.vbuf[g2]), ram(gr.lo), n);
        g_dc.stride[g2] = gr.stride;
    }
    g_dc.nbind = u8(ngroups);
    for (int ui = 0; ui < nused; ++ui) {
        const int a = used[ui];
        const auto& at = arr.attr[a];
        dev::VertexAttr& va = g_dc.attr[g_dc.nattr++];
        va.location = u8(a);
        if (!at.enabled) {
            va.constant = true;
            std::memcpy(va.value, at.constant.data(), sizeof va.value);
            continue;
        }
        const Group& gr = groups[group_of[a]];
        va.binding = u8(group_of[a]);
        va.offset = at.base + arr.min_index * at.stride - gr.lo;
        const u32 type = at.fmt & 0xF, size = (at.fmt >> 4) & 0xF;
        const u8 n = u8(size == 7 ? 3 : std::min<u32>(size, 4));
        switch (type) {
            case 0: va.fmt = dev::kBGRA8; break;
            case 4: va.fmt = u8(dev::kUN8x1 + n - 1); break;
            case 1: va.fmt = u8(dev::kSN16x1 + n - 1); break;
            case 5: va.fmt = u8(dev::kS16x1 + n - 1); break;
            case 6: va.fmt = dev::kU32x1; break;
            default: va.fmt = u8(dev::kF32x1 + n - 1); break;
        }
    }

    // Uniforms
    fill_ubo(g_dev->stream(ubo_size, g_dev->ubo_align(), g_dc.ubo1));

    // Indices
    std::memcpy(g_dev->stream(idx.size() * 4, 4, g_dc.index), idx.data(), idx.size() * 4);
    g_dc.count = u32(idx.size());
    submit_draw();
    if (d.color_mask_bits) cs->gl_dirty = true;
    return true;
}

bool draw_ff(const DrawState& d, const FfState& f, const GpuArrays& arr, const std::vector<u32>& idx) {
    g_trace_path = "ff";
    static const int kUsed[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12};
    return draw_gpu(
        d, arr, idx, kUsed, int(std::size(kUsed)), sizeof(FfUbo),
        [&](u32 cmp) { return program_for_ff(d, f, cmp); },
        [&](u8* dst) {
            // (Built in place, and only the lights in use: the block is 2.9 KB, most of it the
            // eight lights' slots, which the shader reads up to the light count.)
            FfUbo& u = *reinterpret_cast<FfUbo*>(dst);
            for (int i = 0; i < 4; ++i) {
                put_mat(u.mv[i], f.mv[i]);
                put_mat(u.imv[i], f.imv[i]);
                put_mat(u.texm[i], f.texmat[i]);
                for (int c = 0; c < 4; ++c) put4(u.plane[i * 4 + c], f.texplane[i][c]);
            }
            put_mat(u.comp, f.composite);
            put4(u.g[0], f.scene_ambient);
            put4(u.g[1], f.mat_emission);
            put4(u.g[2], f.spec_params);
            put4(u.g[3], f.eye_pos);
            put4(u.g[4], f.back_scene_ambient);
            put4(u.g[5], f.back_emission);
            put4(u.g[6], f.back_spec_params);
            u.g[7][0] = f.mat_alpha; u.g[7][1] = f.back_alpha; u.g[7][2] = f.fog_p0; u.g[7][3] = f.fog_p1;
            put4(u.g[8], f.fog_plane);
            put4(u.g[9], f.vp_off);
            u.g[10][0] = float(d.surf.width); u.g[10][1] = float(d.surf.height);
            u.g[10][2] = d.surf.zeta_fmt == 1 ? 65535.0f : 16777215.0f;
            u.g[10][3] = u.g[11][2] = u.g[11][3] = 0.0f;
            u32 lt = 0;
            for (int i = 0; i < f.nlights; ++i) lt |= u32(f.lights[i].type) << (2 * i);
            u.g[11][0] = float(f.nlights);
            u.g[11][1] = float(lt);
            for (int i = 0; i < f.nlights; ++i) {
                const Light& l = f.lights[i];
                float(*L)[4] = &u.L[i * 13];
                put4(L[0], l.amb); put4(L[1], l.dif); put4(L[2], l.spc);
                put4(L[3], l.bamb); put4(L[4], l.bdif); put4(L[5], l.bspc);
                put4(L[6], l.half);
                Vec4 dn = l.dir;
                const float len = std::sqrt(dn[0] * dn[0] + dn[1] * dn[1] + dn[2] * dn[2]);
                if (len > 0) for (int q = 0; q < 3; ++q) dn[q] /= len;
                put4(L[7], dn);
                put4(L[8], l.falloff); put4(L[9], l.spot_dir); put4(L[10], l.pos); put4(L[11], l.atten);
                L[12][0] = l.range;
                L[12][1] = L[12][2] = L[12][3] = 0.0f;
            }
        });
}

// ---------------------------------------------------------------- vertex programs
// NV2A vertex microcode -> GLSL, mirroring run_program() in pgraph.cpp.
namespace {
inline u32 vfield(const u32* t, int word, int bit, int len) { return (t[word] >> bit) & ((1u << len) - 1); }

// Returns an empty string if the program can't run on the GPU (writes constants).
std::string vp_vertex_source(const u32 (*code)[4], u32 start, u32 cmp_mask, const FfState& f) {
    std::string s = "#version 450\n";
    for (int a = 0; a < 16; ++a) {
        const std::string A = std::to_string(a);
        if (cmp_mask & (1u << a)) s += "layout(location = " + A + ") in uint ic" + A + ";\n";
        else s += "layout(location = " + A + ") in vec4 iv" + A + ";\n";
    }
    s += R"(layout(std140, binding = 1) uniform VP { vec4 c[192]; vec4 g[4]; };
)" + std::string(kDrawBlock) + kVsCommon + R"(vec4 cmpv(uint x) {
    return vec4(float(int(x << 21u) >> 21) / 1023.0, float(int(x << 10u) >> 21) / 1023.0, float(int(x) >> 22) / 511.0, 1.0);
}
float hm(float a, float b) { return (a == 0.0 || b == 0.0) ? 0.0 : a * b; }
vec4 hm4(vec4 a, vec4 b) { return vec4(hm(a.x, b.x), hm(a.y, b.y), hm(a.z, b.z), hm(a.w, b.w)); }
vec4 C(int i) { return (i >= 0 && i < 192) ? c[i] : vec4(0.0); }
#define INF uintBitsToFloat(0x7F800000u)
void main() {
)";
    for (int a = 0; a < 16; ++a) {
        const std::string A = std::to_string(a);
        s += "    vec4 v" + A + " = " + ((cmp_mask & (1u << a)) ? "cmpv(ic" + A + ")" : "iv" + A) + ";\n";
    }
    s += "    vec4 R0 = vec4(0.0), R1 = R0, R2 = R0, R3 = R0, R4 = R0, R5 = R0, R6 = R0, R7 = R0, R8 = R0, R9 = R0, R10 = R0, R11 = R0;\n";
    s += "    vec4 o0 = vec4(0.0, 0.0, 0.0, 1.0), o1 = o0, o2 = o0, o3 = vec4(1.0), o4 = vec4(1.0), o5 = o0, o6 = o0, o7 = o0,\n"
         "         o8 = o0, o9 = o0, o10 = o0, o11 = o0, o12 = o0, o13 = o0, o14 = o0, o15 = o0;\n";
    s += "    int a0 = 0;\n";
    bool writes_b0 = false, writes_b1 = false, writes_pts = false;
    auto read = [&](const u32* t, int mux, int rreg, int negw, int negb, int sww, int swb) -> std::string {
        std::string src;
        switch (mux) {
            case 1: src = rreg == 12 ? "o0" : "R" + std::to_string(rreg < 12 ? rreg : 0); break;
            case 2: src = "v" + std::to_string(vfield(t, 1, 9, 4)); break;
            case 3: {
                const int idx = int(vfield(t, 1, 13, 8));
                if (vfield(t, 3, 1, 1)) src = "C(a0 + " + std::to_string(idx) + ")";
                else src = idx < 192 ? "c[" + std::to_string(idx) + "]" : "vec4(0.0)";
                break;
            }
            default: src = "vec4(0.0)"; break;
        }
        std::string sw = ".";
        for (int i = 0; i < 4; ++i) sw += "xyzw"[vfield(t, sww, swb + 2 * (3 - i), 2)];
        return std::string(vfield(t, negw, negb, 1) ? "-" : "") + "(" + src + ")" + sw;
    };
    auto mask = [](u32 m) {
        std::string r;
        for (int i = 0; i < 4; ++i)
            if (m & (8u >> i)) r += "xyzw"[i];
        return r;
    };
    for (u32 pc = start; pc < 136; ++pc) {
        const u32* t = code[pc];
        const u32 ilu = vfield(t, 1, 25, 3), mac = vfield(t, 1, 21, 4);
        if (ilu || mac) {
            s += "    {\n";
            s += "        vec4 A = " + read(t, int(vfield(t, 2, 26, 2)), int(vfield(t, 2, 28, 4)), 1, 8, 1, 0) + ";\n";
            s += "        vec4 B = " + read(t, int(vfield(t, 2, 11, 2)), int(vfield(t, 2, 13, 4)), 2, 25, 2, 17) + ";\n";
            const int c_reg = int((vfield(t, 2, 0, 2) << 2) | vfield(t, 3, 30, 2));
            s += "        vec4 Cc = " + read(t, int(vfield(t, 3, 28, 2)), c_reg, 2, 10, 2, 2) + ";\n";
            s += "        vec4 m = vec4(0.0), l = vec4(0.0); float x = Cc.x;\n";
            switch (mac) {
                case 1: s += "        m = A;\n"; break;
                case 2: s += "        m = hm4(A, B);\n"; break;
                case 3: s += "        m = A + Cc;\n"; break;
                case 4: s += "        m = hm4(A, B) + Cc;\n"; break;
                case 5: s += "        m = vec4(hm(A.x, B.x) + hm(A.y, B.y) + hm(A.z, B.z));\n"; break;
                case 6: s += "        m = vec4(hm(A.x, B.x) + hm(A.y, B.y) + hm(A.z, B.z) + B.w);\n"; break;
                case 7: s += "        m = vec4(hm(A.x, B.x) + hm(A.y, B.y) + hm(A.z, B.z) + hm(A.w, B.w));\n"; break;
                case 8: s += "        m = vec4(1.0, hm(A.y, B.y), A.z, B.w);\n"; break;
                case 9: s += "        m = min(A, B);\n"; break;
                case 10: s += "        m = max(A, B);\n"; break;
                case 11: s += "        m = vec4(lessThan(A, B));\n"; break;
                case 12: s += "        m = vec4(greaterThanEqual(A, B));\n"; break;
                default: break;
            }
            switch (ilu) {
                case 1: s += "        l = Cc;\n"; break;
                case 2: s += "        l = vec4(1.0 / x);\n"; break;
                case 3: s += "        { float r = 1.0 / x; if (abs(r) < 5.42101e-20) r = r < 0.0 ? -5.42101e-20 : 5.42101e-20;\n"
                             "          if (abs(r) > 1.884467e+19) r = r < 0.0 ? -1.884467e+19 : 1.884467e+19; l = vec4(r); }\n"; break;
                case 4: s += "        l = vec4(x == 0.0 ? INF : (isinf(x) ? 0.0 : 1.0 / sqrt(abs(x))));\n"; break;
                case 5: s += "        l = vec4(exp2(floor(x)), x - floor(x), exp2(x), 1.0);\n"; break;
                case 6: s += "        { float mg = abs(x); if (mg == 0.0) l = vec4(-INF, 1.0, -INF, 1.0);\n"
                             "          else { float e = floor(log2(mg)); l = vec4(e, mg / exp2(e), log2(mg), 1.0); } }\n"; break;
                case 7: s += "        { float sx = max(Cc.x, 0.0), sy = max(Cc.y, 0.0), sw = clamp(Cc.w, -(128.0 - 1.0 / 256.0), 128.0 - 1.0 / 256.0);\n"
                             "          l = vec4(1.0, sx, sx > 0.0 ? exp2(sw * log2(sy)) : 0.0, 1.0); }\n"; break;
                default: break;
            }
            const u32 out_r = vfield(t, 3, 20, 4), mac_mask = vfield(t, 3, 24, 4), ilu_mask = vfield(t, 3, 16, 4);
            const u32 o_mask = vfield(t, 3, 12, 4), orb = vfield(t, 3, 11, 1), out_addr = vfield(t, 3, 3, 8);
            const u32 out_mux = vfield(t, 3, 2, 1);
            auto write_out = [&](const char* val) -> bool {
                if (!o_mask) return true;
                if (orb == 0) return false;  // writes a constant: CPU path
                const u32 o = out_addr & 0xF;
                if (o == 7) writes_b0 = true;
                if (o == 6) writes_pts = true;
                if (o == 8) writes_b1 = true;
                const std::string mk = mask(o_mask);
                s += "        o" + std::to_string(o) + "." + mk + " = " + val + "." + mk + ";\n";
                return true;
            };
            auto write_r = [&](u32 reg, const char* val, u32 m) {
                if (!m) return;
                const std::string mk = mask(m);
                if (reg == 12) s += "        o0." + mk + " = " + val + "." + mk + ";\n";
                else if (reg < 12) s += "        R" + std::to_string(reg) + "." + mk + " = " + val + "." + mk + ";\n";
            };
            // All reads above happen before these writes (paired MAC+ILU semantics).
            if (mac) {
                if (mac == 13) s += "        a0 = int(floor(A.x + 0.001));\n";
                else {
                    write_r(out_r, "m", (ilu && out_r == 1) ? 0 : mac_mask);
                    if (out_mux == 0 && !write_out("m")) return "";
                }
            }
            if (ilu) {
                write_r(mac ? 1 : out_r, "l", ilu_mask);
                if (out_mux == 1 && !write_out("l")) return "";
            }
            s += "    }\n";
        }
        if (vfield(t, 3, 0, 1)) break;
    }
    // Epilogue (as transform() for programs): o0 is in screen space already.
    s += R"(    vec4 p = o0;
    float w = p.w;
    if (abs(w) < 5.42101e-20) w = w < 0.0 ? -5.42101e-20 : 5.42101e-20;
    gl_Position = widen(vec4((2.0 * p.x / g[0].x - 1.0) * w, (2.0 * p.y / g[0].y - 1.0) * w, p.z / g[0].z * w, w));
)";
    // Point size: the program's oPts.x (screen pixels: bubbles, sparks) if it writes one.
    s += writes_pts ? "    gl_PointSize = max(o6.x, 1.0) * uPointScale;\n" : "    gl_PointSize = uPointSize;\n";
    s += R"(    vD0 = clamp(o3, 0.0, 1.0); vD1 = clamp(o4, 0.0, 1.0);
    vT0 = o9; vT1 = o10; vT2 = o11; vT3 = o12;
)";
    s += writes_b0 ? "    vB0 = clamp(o7, 0.0, 1.0);\n" : "    vB0 = vD0;\n";
    s += writes_b1 ? "    vB1 = clamp(o8, 0.0, 1.0);\n" : "    vB1 = vD1;\n";
    if (f.fog) {
        s += "    { float fd = o5.x; float r;\n";
        switch (f.fog_mode) {
            case 0x2601: case 0x804: s += "      r = g[1].x + fd * g[1].y - 1.0;\n"; break;
            case 0x800: case 0x802: s += "      r = g[1].x + exp2(fd * g[1].y * 16.0) - 1.5;\n"; break;
            case 0x801: case 0x803: s += "      r = g[1].x + exp2(-fd * fd * g[1].y * g[1].y * 32.0) - 1.5;\n"; break;
            default: s += "      r = 1.0;\n"; break;
        }
        if (f.fog_mode == 0x802 || f.fog_mode == 0x803 || f.fog_mode == 0x804) s += "      r = abs(r);\n";
        s += "      vFog = (isinf(fd) || isnan(r)) ? 1.0 : r; }\n";
    } else {
        s += "    vFog = 1.0;\n";
    }
    s += "}\n";
    return s;
}

struct VpShader { std::string src; bool tried = false; };  // empty src: not translatable
std::unordered_map<ShaderKey, VpShader, ShaderKeyHash> g_vp_vs;

dev::Program program_for_vp(const DrawState& d, const FfState& f, const VpInfo& vp, u32 cmp_mask) {
    static ShaderKey vk;
    vk.words.clear();
    vk.words.push_back(vp.start);
    vk.words.push_back(cmp_mask);
    vk.words.push_back(f.fog ? (0x10000u | f.fog_mode) : 0u);
    for (u32 pc = vp.start; pc < 136; ++pc) {
        for (int w = 0; w < 4; ++w) vk.words.push_back(vp.code[pc][w]);
        if (vp.code[pc][3] & 1) break;
    }
    static LastLookup<VpShader> last_vs;
    VpShader& sh = last_vs.get(g_vp_vs, vk);
    if (!sh.tried) {
        sh.tried = true;
        sh.src = vp_vertex_source(vp.code, vp.start, cmp_mask, f);
    }
    if (sh.src.empty()) return {};
    static ShaderKey key;
    key.words.clear();
    make_key_into(key, d);
    key.words.push_back(0xFFFFFFFEu);
    key.words.insert(key.words.end(), vk.words.begin(), vk.words.end());
    static LastLookup<dev::Program> last;
    dev::Program& p = last.get(g_programs, key);
    if (!p) p = g_dev->program(sh.src, fragment_source(make_key(d), d));
    return p;
}
}  // namespace

bool draw_vp(const DrawState& d, const FfState& f, const GpuArrays& arr, const std::vector<u32>& idx, const VpInfo& vp) {
    g_trace_path = "vp";
    static const int kAll[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    struct VpUbo { float c[192][4]; float g[4][4]; };
    return draw_gpu(
        d, arr, idx, kAll, 16, sizeof(VpUbo), [&](u32 cmp) { return program_for_vp(d, f, vp, cmp); },
        [&](u8* dst) {  // (written straight into the upload buffer: no 3 KB copy on the stack per draw)
            static_assert(sizeof(vp.consts[0]) == 16);
            std::memcpy(dst + offsetof(VpUbo, c), vp.consts, sizeof(VpUbo::c));
            float g[4][4] = {};
            g[0][0] = float(d.surf.width);
            g[0][1] = float(d.surf.height);
            g[0][2] = d.surf.zeta_fmt == 1 ? 65535.0f : 16777215.0f;
            g[1][0] = f.fog_p0;
            g[1][1] = f.fog_p1;
            std::memcpy(dst + offsetof(VpUbo, g), g, sizeof g);
        });
}

namespace {
}  // namespace

// The AI partner's subtitles (ai_subtitles.h): drawn blended into the shown picture, at the game's scale, as the
// game's own are (their box is see-through).
void draw_picture_subtitles(dev::Tex target, int w, int h, int game_w, int game_h) {
    if (game_w != 640 || game_h != 480 || w <= 0 || h <= 0) return;
    const std::vector<uint8_t>* rgba = nullptr;
    int sw = 0, sh = 0;
    float gx = 0, gy = 0;
    uint64_t ver = 0;
    if (!ai_subtitles::picture(rgba, sw, sh, gx, gy, ver) || !rgba || sw <= 0 || sh <= 0) return;
    static dev::Program prog;
    static dev::Tex tex;
    static int tw = 0, th = 0;
    static uint64_t tver = ~0ull;
    if (!prog) {
        prog = g_dev->program(
            "#version 450\nlayout(std140, binding = 0) uniform B { vec4 uRect; };\n"
            "layout(location = 0) out vec2 vTex;\n"
            "void main() {\n"
            "    const vec2 c[6] = vec2[6](vec2(0,0), vec2(1,0), vec2(0,1), vec2(1,0), vec2(1,1), vec2(0,1));\n"
            "    vec2 q = c[VERTEX_ID];\n"
            "    vTex = q;\n"
            "    gl_Position = vec4(mix(uRect.xy, uRect.zw, q), 0.0, 1.0);\n"
            "}\n",
            "#version 450\nlayout(binding = 4) uniform sampler2D img;\n"
            "layout(location = 0) in vec2 vTex;\nlayout(location = 0) out vec4 oColor;\n"
            "void main() { oColor = texture(img, vTex); }\n");
        if (!prog) return;
    }
    if (!tex || tw != sw || th != sh || tver != ver) {
        if (tex && (tw != sw || th != sh)) g_dev->destroy_texture(tex), tex = dev::Tex{};
        if (!tex) tex = g_dev->create_texture(sw, sh, 1, dev::Fmt::BGRA8);
        std::vector<uint32_t> px(size_t(sw) * size_t(sh));
        for (size_t i = 0; i < px.size(); ++i) {  // premultiplied
            const uint8_t* q = &(*rgba)[i * 4];
            const uint32_t a = q[3];
            px[i] = a << 24 | (q[0] * a / 255) << 16 | (q[1] * a / 255) << 8 | (q[2] * a / 255);
        }
        g_dev->upload(tex, 0, 0, 0, 0, sw, sh, px.data(), px.size() * 4);
        tw = sw, th = sh, tver = ver;
    }
    // (Game pixels to the window's: the 4:3 game picture in the middle of a wider one.)
    const float k = float(h) / 480.0f, w43 = float(h) * 4.0f / 3.0f, off = (float(w) - w43) / 2.0f;
    const float x0 = std::round(off + gx * k), y0 = std::round(gy * k), x1 = x0 + float(sw) * k, y1 = y0 + float(sh) * k;
    g_dev->set_target(target, dev::Tex{}, w, h);
    dev::Slice ubo;
    float* r = reinterpret_cast<float*>(g_dev->stream(16, g_dev->ubo_align(), ubo));
    if (!r) return;
    r[0] = x0 / float(w) * 2.0f - 1.0f;
    r[1] = y0 / float(h) * 2.0f - 1.0f;
    r[2] = x1 / float(w) * 2.0f - 1.0f;
    r[3] = y1 / float(h) * 2.0f - 1.0f;
    dev::DrawCall dc;
    dc.prog = prog;
    dc.ubo0 = ubo;
    dc.tex[0] = tex;
    // (HUD Scale Filtering: point sampling keeps the letters' hard pixels, as the game's own HUD text -- Harry.)
    static const bool sharp = [] { const char* e = std::getenv("HOTD3_HUD_FILTER"); return !e || std::strcmp(e, "linear") != 0; }();
    dc.samp[0].min = dc.samp[0].mag = sharp ? dev::kNearest : dev::kLinear;
    dc.samp[0].mip = dev::kMipNone;
    dc.rs.blend = true;
    dc.rs.blend_src = dev::kOne;
    dc.rs.blend_dst = dev::kOneMinusSrcAlpha;
    dc.first = 0;
    dc.count = 6;
    g_dev->draw(dc);
}

// Copy a displayed surface into the next display slot and publish it for the window.
// Image crosshairs (the game's gun marks, custom images): drawn blended into the shown picture, so their
// soft, partly transparent edges look as in the game (the window overlay can only copy pixels).
void draw_picture_crosshairs(dev::Tex target, int w, int h, int game_w, int game_h) {
    if (game_w != 640 || game_h != 480 || w <= 0 || h <= 0) return;
    static dev::Program prog;
    static dev::Tex tex[2];
    static int tw[2] = {}, th[2] = {};
    static uint64_t tver[2] = {};
    static float tint[2][3] = {{1, 1, 1}, {1, 1, 1}};  // each image's own colour (for its glow)
    bool any = false;
    for (int p = 0; p < 2; ++p) {
        float ax, ay, size;
        if (!crosshair_in_picture(p, ax, ay, size)) continue;
        int sw = 0, sh = 0;
        uint64_t ver = 0;
        const std::vector<uint8_t>* rgba = crosshair::source_rgba(p, sw, sh, ver);
        if (!rgba || sw <= 0 || sh <= 0) continue;
        if (!prog) {
            prog = g_dev->program(
                "#version 450\nlayout(std140, binding = 0) uniform B { vec4 uRect; vec4 uGlow; vec4 uWhite; };\n"
                "layout(location = 0) out vec2 vTex;\nlayout(location = 1) out vec4 vGlow;\n"
                "layout(location = 2) out float vWhite;\n"
                "void main() {\n"
                "    const vec2 c[6] = vec2[6](vec2(0,0), vec2(1,0), vec2(0,1), vec2(1,0), vec2(1,1), vec2(0,1));\n"
                "    vec2 q = c[VERTEX_ID];\n"
                // (The quad is twice the image's size, so a glow has room around it.)
                "    vTex = (q - 0.5) * 2.0 + 0.5;\n"
                "    vGlow = uGlow;\n"
                "    vWhite = uWhite.x;\n"
                "    gl_Position = vec4(mix(uRect.xy, uRect.zw, q), 0.0, 1.0);\n"
                "}\n",
                "#version 450\nlayout(binding = 4) uniform sampler2D img;\n"
                "layout(location = 0) in vec2 vTex;\nlayout(location = 1) in vec4 vGlow;\n"
                "layout(location = 2) in float vWhite;\n"
                "layout(location = 0) out vec4 oColor;\n"
                "vec4 px(vec2 t) { return all(greaterThanEqual(t, vec2(0.0))) && all(lessThanEqual(t, vec2(1.0))) ? texture(img, t) : vec4(0.0); }\n"
                // Glow, as the PlayStation 3 version's looks in a video of it (the mark pulsing from orange to a pale
                // yellow, its edges thicker and the faint fill brighter, a 20-frame cycle): the image added to
                // itself -- vGlow.x more copies of it, added to the picture (premultiplied: alpha unchanged, so the
                // extra light is purely added). vWhite also lifts it towards white.
                "void main() {\n"
                "    vec4 c = px(vTex);\n"
                "    c.rgb = mix(c.rgb, vec3(c.a), vWhite);\n"
                "    c.rgb *= 1.0 + vGlow.x * 2.0;\n"
                "    oColor = c;\n"
                "}\n");
            if (!prog) return;
        }
        if (!tex[p] || tw[p] != sw || th[p] != sh || tver[p] != ver) {
            if (tex[p]) g_dev->destroy_texture(tex[p]);
            tex[p] = g_dev->create_texture(sw, sh, 1, dev::Fmt::BGRA8);
            std::vector<uint32_t> px(size_t(sw) * size_t(sh));
            for (size_t i = 0; i < px.size(); ++i) {  // premultiplied (no dark fringe when filtered)
                const uint8_t* q = &(*rgba)[i * 4];
                const uint32_t a = q[3];
                px[i] = a << 24 | (q[0] * a / 255) << 16 | (q[1] * a / 255) << 8 | (q[2] * a / 255);
            }
            g_dev->upload(tex[p], 0, 0, 0, 0, sw, sh, px.data(), px.size() * 4);
            // Its colour: the average of its coloured pixels (the grey and white ones say nothing), at full strength.
            double sum[3] = {};
            for (size_t i = 0; i < px.size(); ++i) {
                const uint8_t* q = &(*rgba)[i * 4];
                const int hi = std::max({q[0], q[1], q[2]}), lo = std::min({q[0], q[1], q[2]});
                const double wgt = double(hi - lo) * q[3];
                for (int c = 0; c < 3; ++c) sum[c] += q[c] * wgt;
            }
            const double top = std::max({sum[0], sum[1], sum[2]});
            for (int c = 0; c < 3; ++c) tint[p][c] = top > 0 ? float(sum[c] / top) : 1.0f;
            tw[p] = sw;
            th[p] = sh;
            tver[p] = ver;
        }
        // Size: the game's own (the gun marks were cut from a from_h-line picture), else 5% of the height.
        const int from_h = crosshair::source_height(p);
        float k = from_h > 0 ? float(h) / float(from_h) * size : float(h) * 0.05f * size / float(std::max(sw, sh));
        const bool sharp = crosshair::sharp(p);
        // (Same scale as the normal mark, so the reload mark is exactly its size; nearest filtering keeps it sharp.)
        const float qw = float(sw) * k, qh = float(sh) * k;
        const float w43 = float(h) * 4.0f / 3.0f, off = (float(w) - w43) / 2.0f;
        float cx = off + ax * w43 / 640.0f, cy = ay * float(h) / 480.0f;
        float ox = 0, oy = 0;
        crosshair::offset(p, ox, oy);
        cx += ox * k;
        cy += oy * k;
        if (sharp) cx = std::round(cx - qw / 2) + qw / 2, cy = std::round(cy - qh / 2) + qh / 2;
        if (!any) {
            g_dev->set_target(target, dev::Tex{}, w, h);
            any = true;
        }
        dev::Slice ubo;
        float* r = reinterpret_cast<float*>(g_dev->stream(48, g_dev->ubo_align(), ubo));
        if (!r) return;
        // Glowing crosshair (setting crosshair_glow, as in the PlayStation 3 version): 10 frames up to a
        // brighter mark, 10 frames back down, over and over.
        static const bool glow = [] { const char* e = std::getenv("HOTD3_CROSSHAIR_GLOW"); return e && !std::strcmp(e, "on"); }();
        // (Harry's choices, by eye against a video of it: 45% strength -- 0.9 more copies of the mark added at the
        // top -- and 10% towards white.)
        const int gt = int(g_epoch % 20);
        const float gk = glow ? float(gt < 10 ? gt : 20 - gt) / 10.0f : 0.0f;
        r[4] = gk * 0.45f;
        r[8] = gk * 0.10f;
        r[9] = r[10] = r[11] = 0.0f;
        for (int c = 0; c < 3; ++c) r[5 + c] = tint[p][c];
        r[0] = (cx - qw) / float(w) * 2.0f - 1.0f;  // (twice the image's size: room for the glow)
        r[1] = (cy - qh) / float(h) * 2.0f - 1.0f;
        r[2] = (cx + qw) / float(w) * 2.0f - 1.0f;
        r[3] = (cy + qh) / float(h) * 2.0f - 1.0f;
        dev::DrawCall dc;
        dc.prog = prog;
        dc.ubo0 = ubo;
        dc.tex[0] = tex[p];
        dc.samp[0].min = dc.samp[0].mag = sharp ? dev::kNearest : dev::kLinear;
        dc.rs.blend = true;
        dc.rs.blend_src = dev::kOne;
        dc.rs.blend_dst = dev::kOneMinusSrcAlpha;
        dc.first = 0;
        dc.count = 6;
        g_dev->draw(dc);
    }
}

// Contrast Level "Adjusted" (HOTD3_CONTRAST=1): the finished picture, HUD included, through a curve
// like the arcade's CRT showed it -- darker blacks and a steeper low end, the whites barely brighter.
// Points (0-255, in -> out) measured from a reference pair; straight lines between them.
// "Adjusted - Darker" (HOTD3_CONTRAST=2): the same curve's change from the original doubled (Harry: the black
// level adjusted by 50% instead of 25%). "Adjusted - Darkest" (3): Darker's curve with a raised black point -- the
// darkest 12 of 255 go to black and the rest is stretched back to full range, so dark areas look blacker.
int contrast_level() {
    const char* e = std::getenv("HOTD3_CONTRAST");
    return e && *e >= '1' && *e <= '3' ? *e - '0' : 0;
}
bool contrast_on() { return contrast_level() != 0; }
dev::Tex g_contrast_tmp;
int g_contrast_w = 0, g_contrast_h = 0;
void apply_contrast(dev::Tex pic, int w, int h) {
    static dev::Program prog;
    if (!prog) {
        const std::string strength = contrast_level() >= 2 ? "2.0" : "1.0", black = contrast_level() == 3 ? "12.0" : "0.0";
        prog = g_dev->program(
            "#version 450\n"
            "void main() {\n"
            "    vec2 p = vec2((VERTEX_ID << 1) & 2, VERTEX_ID & 2);\n"
            "    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
            "}\n",
            "#version 450\n"
            "layout(binding = 4) uniform sampler2D pic;\n"
            "layout(location = 0) out vec4 oColor;\n"
            "const float X[10] = float[](0.0, 16.0, 47.0, 78.0, 109.0, 137.0, 175.0, 207.0, 242.0, 255.0);\n"
            "const float Y[10] = float[](0.0, 8.5, 35.0, 68.0, 104.0, 136.0, 179.0, 215.0, 246.0, 255.0);\n"
            "float curve(float v) {\n"
            "    float x = clamp(v, 0.0, 1.0) * 255.0;\n"
            "    for (int i = 1; i < 10; ++i)\n"
            "        if (x <= X[i]) { float y = mix(Y[i - 1], Y[i], (x - X[i - 1]) / (X[i] - X[i - 1]));\n"
            "                         y = clamp(x + (y - x) * " + strength + ", 0.0, 255.0);\n"
            "                         return clamp((y - " + black + ") / (255.0 - " + black + "), 0.0, 1.0); }\n"
            "    return 1.0;\n"
            "}\n"
            "void main() {\n"
            "    vec4 c = texelFetch(pic, ivec2(gl_FragCoord.xy), 0);\n"
            "    oColor = vec4(curve(c.r), curve(c.g), curve(c.b), c.a);\n"
            "}\n");
    }
    if (!prog) return;
    if (!g_contrast_tmp || g_contrast_w != w || g_contrast_h != h) {
        if (g_contrast_tmp) g_dev->destroy_texture(g_contrast_tmp);
        g_contrast_tmp = g_dev->create_texture(w, h, 1, dev::Fmt::BGRA8);
        g_contrast_w = w;
        g_contrast_h = h;
    }
    g_dev->copy(pic, g_contrast_tmp, w, h);
    g_dev->set_target(pic, dev::Tex{}, w, h);
    dev::Slice ubo;
    if (!g_dev->stream(16, g_dev->ubo_align(), ubo)) return;
    dev::DrawCall dc;
    dc.prog = prog;
    dc.ubo0 = ubo;
    dc.tex[0] = g_contrast_tmp;
    dc.samp[0].min = dc.samp[0].mag = dev::kNearest;
    dc.samp[0].mip = dev::kMipNone;
    dc.first = 0;
    dc.count = 3;
    g_dev->draw(dc);
    if (g_cur_color_tex) g_dev->set_target(g_cur_color_tex, g_cur_zeta_tex, g_cur_gw, g_cur_gh);
}

void publish(const ColorSurface& cs) {
    Slot& sl = g_slots[g_slot_next];
    const int slot = g_slot_next;
    g_slot_next = (g_slot_next + 1) % kSlots;
    if (static const bool tr = std::getenv("HOTD3_TRACE_HUD_SMOOTH") != nullptr; tr && g_epoch % 120 == 0)
        std::fprintf(stderr, "[hudsmooth] frame %llu publish surf %08x\n", (unsigned long long)g_epoch, cs.desc.color_base);
    int w = cs.gw, h = cs.gh;
    // Smooth HUD over a point sampled scene: the shown picture is made at the size it has in the window.
    const bool scene_now = g_3d_epoch == g_epoch;
    const auto pre = g_prehud.find(cs.desc.color_base);
    const bool have_scene = scene_now && pre != g_prehud.end() && pre->second.tex && pre->second.epoch == g_epoch && pre->second.w == cs.gw &&
                            pre->second.h == cs.gh;
    bool smooth = false;
    if (const u32 win = g_window_px.load(std::memory_order_relaxed); hud_smooth() && win && (have_scene || !scene_now)) {
        const float ww = float(win >> 16), wh = float(win & 0xFFFF), aspect = float(cs.gw) / float(std::max(1, cs.gh));
        const float sc = std::min(ww / aspect, wh);
        const int ow = int(std::lround(aspect * sc)), oh = int(std::lround(sc));
        if (ow >= 64 && oh >= 64 && ow <= 16384 && oh <= 16384) { smooth = true; w = ow; h = oh; }
    }
    // What HUD Scale Filtering did with this picture, a line every 10 seconds or so (at most 40): a report of
    // "it does nothing" (Harry, 4K at 6x) can then be read from the log.
    if (static int n = 0, lines = 0; hud_filter_set() && n++ % 600 == 0 && lines < 40) {
        ++lines;
        const u32 win = g_window_px.load(std::memory_order_relaxed);
        const char* hf = std::getenv("HOTD3_HUD_FILTER");
        const char* sf = std::getenv("HOTD3_SCALE_FILTER");
        std::fprintf(stderr, "[hud-filter] hud %s scale %s: picture %dx%d shown %dx%d window %ux%u, 3D %d, scene kept %d, smooth %d, textures filtered %u\n",
                     hf ? hf : "-", sf ? sf : "-", cs.gw, cs.gh, w, h, win >> 16, win & 0xFFFF, int(scene_now), int(have_scene), int(smooth), g_hud_forced);
        g_hud_forced = 0;
    }
    {
        std::lock_guard lk(g_display_m);
        if (sl.read_fence) {  // the window may still be copying the previous frame in it
            g_dev->gpu_wait(sl.read_fence);
            sl.read_fence = 0;
        }
        // The slot's previous frame is gone after this: forget any record of it.
        for (auto it = g_published.begin(); it != g_published.end();) {
            if (it->second.slot == slot) {
                g_dev->release(it->second.fence);
                it = g_published.erase(it);
            } else {
                ++it;
            }
        }
        // Never resize a slot the window might hold: make a new one.
        if (!sl.tex || sl.w != w || sl.h != h) {
            if (sl.tex) g_dev->destroy_texture(sl.tex);
            sl.tex = g_dev->create_texture(w, h, 1, dev::Fmt::BGRA8);
            sl.w = w;
            sl.h = h;
        }
    }
    // The picture as shown: copied, anti-aliased here (HOTD3_SMAA) unless that was done before
    // its overlays (smaa_before_overlay).
    const auto aa = g_smaa_done.find(cs.desc.color_base);
    const bool aa_done = aa != g_smaa_done.end() && aa->second == g_epoch && !g_smaa_dirty[cs.desc.color_base];
    const bool scene_3d = g_3d_epoch == g_epoch;  // movies, menus, transitions: left alone
    if (smooth) {
        if (!compose_smooth_hud(cs.tex, have_scene ? pre->second.tex : dev::Tex{}, sl.tex, w, h)) g_dev->copy_region(cs.tex, sl.tex, 0, 0, std::min(w, cs.gw), std::min(h, cs.gh));
    } else if (aa_done || !scene_3d || !smaa::apply(*g_dev, cs.tex, sl.tex, w, h)) g_dev->copy(cs.tex, sl.tex, w, h);
    if (contrast_on()) apply_contrast(sl.tex, w, h);
    draw_picture_subtitles(sl.tex, w, h, int(cs.desc.width), int(cs.desc.height));
    draw_picture_crosshairs(sl.tex, w, h, int(cs.desc.width), int(cs.desc.height));
    g_smaa_dirty[cs.desc.color_base] = false;
    const dev::Sync fence = g_dev->fence();  // visible to the window's context/queue
    std::lock_guard lk(g_display_m);
    DisplayFrame& f = g_published[cs.desc.color_base & (mem::kRamSize - 1)];
    g_dev->release(f.fence);  // superseded before the window used it
    f = DisplayFrame{sl.tex, w, h, cs.desc.width, cs.desc.height, slot, fence, cs.bytes(), 0};
    f.at_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Stutter log (always on): a frame that took much longer than 1/60 s is written to the log with the
// time each renderer activity took in it, so a player's log shows where hitches happen and why.
// (Shader building shows as "program", new or changed textures as "tex-decode+upload"; a slow frame
// with little renderer time was spent in the game code or waiting on the window.)
void log_slow_frame() {
    static auto last = std::chrono::steady_clock::now();
    static std::array<std::chrono::nanoseconds, 12> prev{};
    static int logged = 0;
    static u64 frames = 0;
    Prof* const ps[] = {&g_prof_draw, &g_prof_prog, &g_prof_texbind, &g_prof_state, &g_prof_vbo, &g_prof_tex_hash,
                        &g_prof_tex_upload, &g_prof_rt_hash, &g_prof_surf_up, &g_prof_surf_down, &g_prof_rb_wait, &g_prof_submit};
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    ++frames;
    std::array<double, 12> d{};
    for (size_t i = 0; i < 12; ++i) {
        d[i] = std::max(0.0, (ps[i]->t - prev[i]).count() / 1e6);
        prev[i] = ps[i]->t;
    }
    static u64 last_io = 0;
    const u64 io = sched::g_io_ns.load();
    const double io_ms = double(io - last_io) / 1e6;
    last_io = io;
    u64 hold = 0;
    int hold_prio = 0;
    sched::take_max_hold(hold, hold_prio);
    const sched::WaitInfo wait = sched::take_max_wait();
    const double total_run_ms = double(sched::take_total_hold()) / 1e6;
    const std::string threads = sched::take_thread_report();
    u64 gpu_busy = 0, flip_stall = 0, irq_lat = 0;
    u32 irq_isr = 0;
    take_gpu_frame_stats(gpu_busy, flip_stall);
    kernel::ke::take_irq_latency(irq_lat, irq_isr);
    // (Draws that waited for a shader or pipeline met for the first time: ShaderWait, device.h. Issue 32: frames of
    // 100-480 ms with "renderer 380 ms: nothing big" all through a first playthrough on an AMD card.)
    const double shader_wait_ms = double(dev::g_shader_wait_ns.exchange(0, std::memory_order_relaxed)) / 1e6;
    const unsigned shader_waits = dev::g_shader_waits.exchange(0, std::memory_order_relaxed);
    // (Not the first frames, while everything starts up.)
    // (HOTD3_TRACE_HITCH: every frame over 20 ms -- the game's slowdown is frames of 33 ms, two refreshes.)
    static const bool trace = std::getenv("HOTD3_TRACE_HITCH") != nullptr;
    if (frames < 120 || ms < (trace ? 20.0 : 50.0) || logged >= (trace ? 3000 : 300)) return;
    ++logged;
    std::string r;
    double gpu = 0;
    for (size_t i = 1; i < 12; ++i) {  // (draw-submit includes the others)
        gpu += d[i];
        if (d[i] >= 2.0) {
            char b[64];
            std::snprintf(b, sizeof b, " %s %.0f ms", ps[i]->name, d[i]);
            r += b;
        }
    }
    if (shader_wait_ms >= 2.0) {
        char b[96];
        std::snprintf(b, sizeof b, " waiting for %u new shader%s to build %.0f ms", shader_waits, shader_waits == 1 ? "" : "s", shader_wait_ms);
        r += b;
    }
    // Outside the renderer: the game's file reads (host time), and the longest single hold of the guest lock
    // (one guest thread running without a break: the game's own work, or a host call made under the lock).
    char wb[160];
    std::snprintf(wb, sizeof wb, "; longest guest %s %.0f ms (%s %d, timeout %lld ms%s, priority %d)", wait.kind < 0 ? "sleep" : "wait",
                  double(wait.ns) / 1e6, wait.kind < 0 ? "sleep" : "object type", wait.kind, (long long)wait.timeout_ms,
                  wait.timed_out ? ", timed out" : "", wait.priority);
    char gb[160];
    std::snprintf(gb, sizeof gb, "; GPU thread busy %.0f ms, %.0f ms of it waiting at FLIP_STALL; slowest interrupt %.0f ms (ISR %08x)",
                  double(gpu_busy) / 1e6, double(flip_stall) / 1e6, double(irq_lat) / 1e6, irq_isr);
    std::string wbs = std::string(wb) + gb + "; game threads (ms):" + threads;
    std::fprintf(stderr, "[stutter] frame %llu took %.0f ms (renderer %.0f ms:%s; file reads %.0f ms; guest ran %.0f ms in all, longest run %.0f ms, priority %d%s)%s\n",
                 (unsigned long long)g_epoch, ms, d[0], r.empty() ? " nothing big" : r.c_str(), io_ms, total_run_ms, double(hold) / 1e6, hold_prio, wbs.c_str(),
                 d[0] < ms * 0.4 ? " -- mostly outside the renderer" : "");
    if (logged == (trace ? 3000 : 300)) std::fprintf(stderr, "[stutter] (no more stutter lines this run)\n");
}

// HOTD3_TRACE_HITCH: the renderer's time by activity since the last call (activities over 1 ms).
std::string take_load_report() {
    static std::array<std::chrono::nanoseconds, 15> prev{};
    static std::array<u64, 15> prev_n{};
    Prof* const ps[] = {&g_prof_draw, &g_prof_prog, &g_prof_texbind, &g_prof_state, &g_prof_vbo, &g_prof_tex_hash,
                        &g_prof_tex_upload, &g_prof_rt_hash, &g_prof_surf_up, &g_prof_surf_down, &g_prof_rb_wait, &g_prof_submit,
                        &g_prof_dev, &g_prof_target, &g_prof_lookup};
    std::string r;
    for (size_t i = 0; i < 15; ++i) {
        const double ms = std::max(0.0, (ps[i]->t - prev[i]).count() / 1e6);
        const u64 n = ps[i]->n - prev_n[i];
        prev[i] = ps[i]->t;
        prev_n[i] = ps[i]->n;
        if (ms < 1.0) continue;
        char b[96];
        std::snprintf(b, sizeof b, " %s %.0f ms (%llu)", ps[i]->name, ms, (unsigned long long)n);
        r += b;
    }
    // Pictures read back from the GPU into game memory (each one waits for the GPU) and sent up to it.
    static u64 p_fb = 0, p_dlf = 0, p_dls = 0, p_dlr = 0, p_upn = 0, p_upc = 0;
    char b[192];
    std::snprintf(b, sizeof b, "; feedback copies %llu, read back flip %llu sync %llu reshape %llu, sent up new %llu changed %llu",
                  (unsigned long long)(g_n_fb_copy - p_fb), (unsigned long long)(g_n_dl_flip - p_dlf), (unsigned long long)(g_n_dl_sync - p_dls),
                  (unsigned long long)(g_n_dl_reshape - p_dlr), (unsigned long long)(g_n_up_new - p_upn), (unsigned long long)(g_n_up_changed - p_upc));
    p_fb = g_n_fb_copy; p_dlf = g_n_dl_flip; p_dls = g_n_dl_sync; p_dlr = g_n_dl_reshape; p_upn = g_n_up_new; p_upc = g_n_up_changed;
    return r + b;
}

// The AI Partner's depth probe (end of a frame): each asked-for point's depth in the scene's depth buffer, drawn
// into a small colour texture (one pixel each, the depth's 24 bits in its colour bytes, as alias_zeta does) and
// read back without waiting; the result is taken up at a later frame's end. Draws nothing in the picture.
void run_depth_probe() {
    constexpr int kMax = 256;
    static dev::Tex out;
    static u32 rid = 0;
    static std::vector<DepthProbe> in_flight;
    if (rid) {
        if (const void* px = g_dev->read_poll(rid, false)) {
            const u8* b = static_cast<const u8*>(px);
            for (size_t i = 0; i < in_flight.size(); ++i) {
                const u8* q = b + i * 4;  // BGRA8: B = z bits 8-15, G = z bits 0-7, R = z bits 16-23
                in_flight[i].depth = float(u32(q[1]) | u32(q[0]) << 8 | u32(q[2]) << 16) / 16777215.0f;
            }
            g_dev->read_release(rid);
            rid = 0;
            std::lock_guard lk(g_probe_m);
            g_probe_done = std::move(in_flight);
        } else return;  // still on its way
    }
    static u64 probed = ~0ull;  // once a frame: before its first depth clear after the scene, or at its end
    if (probed == g_epoch) return;
    if (!g_ai_active.load(std::memory_order_relaxed) || !g_scene_zeta || g_scene_zeta_epoch != g_epoch) return;
    {
        std::lock_guard lk(g_probe_m);
        in_flight = g_probe_want;
        probed = g_epoch;
    }
    if (in_flight.empty()) return;
    if (in_flight.size() > kMax) in_flight.resize(kMax);
    static dev::Program prog;
    if (!prog)
        prog = g_dev->program(
            "#version 450\n"
            "void main() {\n"
            "    vec2 p = vec2((VERTEX_ID << 1) & 2, VERTEX_ID & 2);\n"
            "    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);\n"
            "}\n",
            "#version 450\n"
            "layout(std140, binding = 0) uniform B { vec4 uPt[256]; };\n"
            "layout(binding = 4) uniform sampler2D depthTex;\n"
            "layout(location = 0) out vec4 oColor;\n"
            "void main() {\n"
            "    int i = clamp(int(gl_FragCoord.x), 0, 255);\n"
            "    ivec2 sz = textureSize(depthTex, 0);\n"
            "    ivec2 at = clamp(ivec2(uPt[i].xy), ivec2(0), sz - 1);\n"
            "    uint z = min(uint(clamp(texelFetch(depthTex, at, 0).r, 0.0, 1.0) * 16777215.0 + 0.5), 16777215u);\n"
            "    oColor = vec4(float((z >> 16) & 255u), float(z & 255u), float((z >> 8) & 255u), 1.0) / 255.0;\n"
            "}\n");
    if (!prog) return;
    if (!out) out = g_dev->create_texture(kMax, 1, 1, dev::Fmt::BGRA8);
    dev::Slice ubo;
    u8* p = g_dev->stream(16 * kMax, g_dev->ubo_align(), ubo);
    if (!p) return;
    float u[4 * kMax] = {};
    for (size_t i = 0; i < in_flight.size(); ++i) {
        // Game pixels to the depth buffer's: the 4:3 picture is in the middle of a widened one.
        u[4 * i] = float(g_scene_zw) * 0.5f + (in_flight[i].x - 320.0f) * float(g_scale);
        u[4 * i + 1] = in_flight[i].y * float(g_scale);
        (void)g_scene_zh;
    }
    std::memcpy(p, u, sizeof u);
    g_dev->set_target(out, dev::Tex{}, kMax, 1);
    dev::DrawCall dc;
    dc.prog = prog;
    dc.ubo0 = ubo;
    dc.tex[0] = g_scene_zeta;
    dc.samp[0].min = dc.samp[0].mag = dev::kNearest;
    dc.samp[0].mip = dev::kMipNone;
    dc.first = 0;
    dc.count = 3;
    const bool ok = g_dev->draw(dc);
    if (g_cur_color_tex) g_dev->set_target(g_cur_color_tex, g_cur_zeta_tex, g_cur_gw, g_cur_gh);  // back to the game's target
    if (ok) rid = g_dev->read_start(out, kMax, 1);
}

void flush() {
    static const bool report = std::getenv("HOTD3_FPS") != nullptr;
    static int frames = 0;
    log_slow_frame();
    if (report && ++frames % 300 == 0) {
        std::string r = "[gl] per 300 frames:";
        for (Prof* p : {&g_prof_draw, &g_prof_prog, &g_prof_texbind, &g_prof_state, &g_prof_vbo, &g_prof_tex_hash, &g_prof_tex_upload, &g_prof_rt_hash, &g_prof_surf_up, &g_prof_surf_down}) {
            char b[96];
            std::snprintf(b, sizeof b, " %s %.0f ms (%llu)", p->name, p->t.count() / 1e6, (unsigned long long)p->n);
            r += b;
            p->t = {};
            p->n = 0;
        }
        std::fprintf(stderr, "%s | feedback copies %llu (%.1f Mpx)", r.c_str(), (unsigned long long)g_n_fb_copy,
                     double(g_fb_copy_px) / 1e6);
        g_n_fb_copy = g_fb_copy_px = 0;
        std::fprintf(stderr, " | dl flip %llu sync %llu reshape %llu | up new %llu changed %llu | surfaces %zu\n",
                     (unsigned long long)g_n_dl_flip, (unsigned long long)g_n_dl_sync, (unsigned long long)g_n_dl_reshape,
                     (unsigned long long)g_n_up_new, (unsigned long long)g_n_up_changed, g_color.size());
        g_n_dl_flip = g_n_dl_sync = g_n_dl_reshape = g_n_up_new = g_n_up_changed = 0;
    }
    if (g_shared)
        for (auto& cs : g_color)
            if (cs.gl_dirty && displayed(cs.desc.color_base & (mem::kRamSize - 1))) {
                // The previous frame's write-back must land before this frame is published:
                // the record's RAM fingerprint is taken from the next write-back, and a late
                // one from the previous frame would look like the CPU overwriting this one.
                finish_readback(cs, true);
                publish(cs);
            }
    for (auto& cs : g_color)
        if (cs.gl_dirty && (g_full_sync || displayed(cs.desc.color_base & (mem::kRamSize - 1)))) {
            ++g_n_dl_flip;
            if (g_full_sync) download_color(cs);
            else start_readback(cs);
        }
    { ProfScope prof(g_prof_submit); g_dev->flush(); }  // end of the guest frame: submit it
    // Zoomed cutscenes: the frame's letterbox bars set the next frames' zoom (no bars: none). The picture
    // between the bars (480 - 2 bars high) is scaled to the screen's height; as the game slides the bars
    // away at a cutscene's end, the zoom eases back out with them.
    if (cutscene_zoom_on()) {
        const float b = g_bar_frame == g_epoch ? g_bar_h_frame : 0.0f;
        g_bar_h.store(b, std::memory_order_relaxed);
        g_cut_zoom.store(b > 0.5f ? std::min(480.0f / (480.0f - 2.0f * b), 1.6f) : 1.0f, std::memory_order_relaxed);
    }
    {
        std::lock_guard lk(g_ai_targets_m);
        if (g_ai_targets_frame == g_epoch) g_ai_targets_last.swap(g_ai_targets_building), g_ai_targets_building.clear();
        else g_ai_targets_last.clear();
        g_ai_targets_last_frame = g_epoch;
    }
    ++g_epoch;
    g_epoch_now.store(g_epoch, std::memory_order_relaxed);
    // Textures not drawn with for two minutes give their GPU copy back (made again from the game's memory if
    // they return). The cache is keyed by where the game loaded each texture, which differs from one chapter
    // load to the next, and nothing was ever freed: a cabinet left running for a day ran out of video memory
    // (loads of several seconds, then VK_ERROR_OUT_OF_DEVICE_MEMORY -- Harry's 24 h log on a Radeon RX 550).
    // HOTD3_TEX_KEEP=frames changes the two minutes (0: keep everything, as before).
    static const u64 keep = [] { const char* e = std::getenv("HOTD3_TEX_KEEP"); return e ? u64(std::atoll(e)) : 7200ull; }();
    // A few entries a frame, at most one freed: freeing all of them at once every 600 frames put a 35-50 ms renderer
    // hitch exactly every 10 seconds in a busy scene (frames 15601, 16201, 17401 in Harry's build 53 log), each
    // freed texture waiting on the draw thread (destroy_texture drains it). A full pass over a few thousand entries
    // still takes well under the two minutes.
    if (keep && !g_textures.empty()) {
        static std::array<u32, 7> resume{};
        static bool have_resume = false;
        static u64 freed_total = 0, last_log = 0;
        auto it = have_resume ? g_textures.lower_bound(resume) : g_textures.begin();
        bool freed = false;
        for (int n = 0; n < 32; ++n) {
            if (it == g_textures.end()) it = g_textures.begin();
            auto& c = it->second;
            if (c.tex && c.epoch != ~0ull && c.epoch + keep < g_epoch) {
                g_dev->destroy_texture(c.tex);
                c.tex = {};
                ++freed_total;
                freed = true;
                ++it;
                break;
            }
            ++it;
        }
        have_resume = it != g_textures.end();
        if (have_resume) resume = it->first;
        if (freed && (!last_log || g_epoch - last_log >= 36000)) {  // (at most a line every ten minutes)
            last_log = g_epoch;
            size_t live = 0;
            for (const auto& [key, c] : g_textures) live += c.tex ? 1 : 0;
            std::fprintf(stderr, "[tex] %zu textures in use, %llu unused ones freed so far (%zu places seen)\n", live,
                         (unsigned long long)freed_total, g_textures.size());
        }
    }
}

void poll() {
    if (g_active) poll_readbacks();
}

void set_share(void* dpy, void* cfg, void* ctx) { dev::gl::set_share(dpy, cfg, ctx); }

void configure() {
    if (const char* e = std::getenv("HOTD3_WIDESCREEN"); e && *e && std::strcmp(e, "0")) {
        double a = 16.0 / 9.0;
        if (!std::strcmp(e, "auto")) {  // match the display's shape (4:3 or narrower: the original)
            SDL_InitSubSystem(SDL_INIT_VIDEO);
            const SDL_DisplayMode* m = SDL_GetDesktopDisplayMode(SDL_GetPrimaryDisplay());
            a = m && m->h > 0 ? double(m->w) / double(m->h) : 4.0 / 3.0;
            std::fprintf(stderr, "[gpu] aspect ratio: %.3f (display %dx%d)\n", std::max(a, 4.0 / 3.0), m ? m->w : 0, m ? m->h : 0);
        } else if (const char* c = std::strchr(e, ':')) {
            a = std::atof(e) / std::max(0.1, std::atof(c + 1));
        } else if (std::atof(e) > 1.34) {
            a = std::atof(e);
        }
        g_wide_k = std::clamp((4.0 / 3.0) / a, 0.3, 1.0);
    }
    if (const char* e = std::getenv("HOTD3_RES_SCALE")) {
        if (!std::strcmp(e, "auto")) {  // match the display: the smallest scale at least as tall as it
            SDL_InitSubSystem(SDL_INIT_VIDEO);
            const SDL_DisplayMode* m = SDL_GetDesktopDisplayMode(SDL_GetPrimaryDisplay());
            // The mode is in desktop units; with Windows display scaling the real pixels are more.
            const double dens = m && m->pixel_density > 0.0f ? double(m->pixel_density) : 1.0;
            const double hpx = m ? double(m->h) * dens : 480.0;
            g_scale = std::clamp(int(std::ceil(hpx / 480.0 - 0.01)), 1, 8);
            std::fprintf(stderr, "[gpu] resolution: %dx (display %dx%d, %.0f pixels tall)\n", g_scale, m ? m->w : 0, m ? m->h : 0, hpx);
        } else {
            const int n = std::atoi(e);
            g_scale = n >= 1 && n <= 8 ? n : 1;
        }
    }
    g_wide_hud = !(std::getenv("HOTD3_WIDE_HUD") && !std::strcmp(std::getenv("HOTD3_WIDE_HUD"), "0"));
}
bool shared() { return g_shared; }
bool widescreen() { return g_wide_k < 1.0; }
double cutscene_zoom() { return cutscene_zoom_on() ? double(g_cut_zoom.load(std::memory_order_relaxed)) : 1.0; }
double widescreen_factor() { return g_wide_k; }
bool game_widens() {
    static const bool on = !(std::getenv("HOTD3_WIDE_CULL") && std::getenv("HOTD3_WIDE_CULL")[0] == '0');
    return on && g_wide_k < 1.0;
}
// The texture is a surface the GPU rendered (an offscreen render target), not a picture.
// 3D (non-flat) draws into each colour target: last frame one happened.
std::map<u32, u64> g_3d_drawn;  // colour base -> last epoch a 3D draw went into it
bool had_3d_this_frame(u32 base) {
    auto it = g_3d_drawn.find(base);
    return it != g_3d_drawn.end() && it->second + 600 >= g_epoch;  // 3D drawn into it in the last 10 s
}
// The mission maps and the game-over static come out of the same buffer, drawn the same
// way. A map is always shown for a while outside gameplay first (the HARD map then
// crossfades into the stage intro, which already draws the HUD); the static only ever
// appears straight after gameplay. So a buffer shown full-screen outside gameplay in the
// last 30 s holds a map and keeps its shape.
std::map<u32, u64> g_shown_outside;
bool shown_outside_gameplay(u32 base, const DrawState& d) {
    const bool gameplay = g_score_seen_epoch != ~0ull && g_score_seen_epoch + 180 >= g_epoch;
    if (!gameplay && d.bx0 <= 2.0f) g_shown_outside[base] = g_epoch;
    auto it = g_shown_outside.find(base);
    return !gameplay || (it != g_shown_outside.end() && it->second + 1800 >= g_epoch);
}
bool rendered_texture(const Texture& t) {
    for (const auto& cs : g_color)
        if ((cs.gl_dirty || cs.pending || cs.sampled) && cs.desc.color_base == t.base && u32(cs.desc.width) == t.w && u32(cs.desc.height) == t.h)
            return true;
    return false;
}
bool samples_wide_target(const Texture& t) {
    if (g_wide_k >= 1.0 || t.cube) return false;
    for (const auto& cs : g_color)
        if (cs.wide && (cs.gl_dirty || cs.pending) && cs.desc.color_base == t.base && u32(cs.desc.width) == t.w &&
            u32(cs.desc.height) == t.h)
            return true;
    return false;
}
void set_hud_triangles(const std::vector<std::array<float, 8>>& bounds, const std::vector<u32>& corners, size_t vertices) {
    g_draw_tris.clear();
    for (const auto& b : bounds) g_draw_tris.push_back({b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]});
    g_draw_corners = corners;
    g_draw_vertices = vertices;
    g_hud_base = 0;
}

bool display_frame(u32 base, DisplayFrame& out) {
    std::lock_guard lk(g_display_m);
    auto it = g_published.find(base & (mem::kRamSize - 1));
    if (it == g_published.end()) return false;
    out = it->second;
    it->second.fence = 0;  // the caller owns (waits on and releases) it now
    return true;
}

s64 published_at_ns(u32 base) {
    std::lock_guard lk(g_display_m);
    auto it = g_published.find(base & (mem::kRamSize - 1));
    return it == g_published.end() ? 0 : it->second.at_ns;
}

void display_done(int slot, dev::Sync fence) {
    std::lock_guard lk(g_display_m);
    if (slot < 0 || slot >= kSlots) { g_dev->release(fence); return; }
    g_dev->release(g_slots[slot].read_fence);
    g_slots[slot].read_fence = fence;
}

u64 sparse_ram_hash(u32 base, u32 bytes) { return sparse_hash(ram(base & (mem::kRamSize - 1)), bytes); }

void shader_warmup_progress(int& done, int& total) { done = dev::shader_store::warm_done.load(); total = dev::shader_store::warm_total.load(); }

void shader_stats(u64& n, u64& ns) { n = dev::shader_store::compile_n.load(); ns = dev::shader_store::compile_ns.load(); }

void set_wide_hud(bool on) { g_wide_hud = on; }
bool wide_hud() { return g_wide_hud; }
u64 ram_writes() { return g_ram_writes.load(std::memory_order_acquire); }
std::mutex& ram_write_mutex() { return g_ram_write_m; }

void note_scanout(u32 phys) {
    phys &= mem::kRamSize - 1;
    if (!phys || displayed(phys)) return;
    g_scanouts[g_scanout_next.fetch_add(1) % kScanouts].store(phys, std::memory_order_relaxed);
}

}  // namespace hotd3::gpu::pgraph::glb

namespace hotd3::gpu::pgraph::glb {
void set_time_attack(bool on) {
    g_time_attack.store(on, std::memory_order_relaxed);
    if (int no = 0; (on || time_attack_mode()) && g_title_swaps_state.compare_exchange_strong(no, 1)) std::thread(load_title_swaps).detach();
}
bool shells_shown(int p) {
    // (Or its RELOAD prompt: the shells are gone while the shotgun is empty, and the crosshair went with them.)
    const u64 now = g_epoch_now.load(std::memory_order_relaxed);
    const u64 at = g_shells_epoch[p & 1].load(std::memory_order_relaxed), rl = g_reload_epoch[p & 1].load(std::memory_order_relaxed);
    return (at != ~0ull && now <= at + 8) || (rl != ~0ull && now <= rl + 30);
}
// The crosshair hides as a cutscene starts: the game still draws the shells for a few frames under the
// letterbox bars, so it showed for up to a fifth of a second (an F9 capture). Hidden for the cutscene's first
// half second, and after that while the shells are gone (letterboxed boss fights keep their shells).
int chapter_grade(int p) {
    const u64 at = g_grade_epoch[p & 1].load(std::memory_order_relaxed);
    return at != ~0ull && g_epoch_now.load(std::memory_order_relaxed) <= at + 2 ? g_grade_seen[p & 1].load(std::memory_order_relaxed) : -1;
}
bool choice_screen_up(int kind) {
    const u64 at = g_screen_epoch[kind & 1].load(std::memory_order_relaxed);
    return at != ~0ull && g_epoch_now.load(std::memory_order_relaxed) <= at + 2;
}
bool end_rank_ss(int p) {
    const u64 at = g_ss_epoch[p & 1].load(std::memory_order_relaxed);
    return at != ~0ull && g_epoch_now.load(std::memory_order_relaxed) <= at + 2;
}
bool bonus_popup() {
    const u64 at = g_bonus_epoch.load(std::memory_order_relaxed);
    return at != ~0ull && g_epoch_now.load(std::memory_order_relaxed) <= at + 2;
}
bool cutscene_hides_crosshair(int p) {
    const u64 now = g_epoch_now.load(std::memory_order_relaxed), cut = g_cutscene_epoch.load(std::memory_order_relaxed),
              start = g_cutscene_start.load(std::memory_order_relaxed), sh = g_shells_epoch[p & 1].load(std::memory_order_relaxed);
    if (start == ~0ull || cut + 2 < now) return false;
    return now - std::min(now, start) < 30 || sh == ~0ull || sh + 2 < now;
}
// For pgraph.cpp, before the vertices are processed: whether this draw's screen bounds are wanted -- a texture the AI
// shoots at (by the content hash of a texture already seen at that place), or a frame HOTD3_TRACE_AI_DRAWS traces.
bool ai_bounds_wanted(const detail::DrawState& d) {
    const auto& tr = ai_trace_frames();
    if (tr[2] && g_epoch >= tr[0] && g_epoch <= tr[1] && (g_epoch - tr[0]) % tr[2] == 0) return true;
    if (!g_ai_active.load(std::memory_order_relaxed) || d.tex_used < 1 || !d.tex[0].enabled || !ai_target_texture(~0ull)) return false;
    const Texture& t = d.tex[0];
    const std::array<u32, 7> key{t.base, t.fmt, t.w, t.h, t.pitch, (t.linear ? 1u : 0u) | (t.cube ? 2u : 0u) | (t.levels << 4) | (t.log_d << 12),
                                 t.fmt == 0x0B ? t.palette : 0u};
    const auto it = g_textures.find(key);
    if (it == g_textures.end()) return false;
    if (it->second.hash == 0x7a7e573b37253118ull) return true;  // (the BOSS bar's red meter: a flat draw)
    return !d.flat2d && (ai_target_texture(it->second.hash) || ai_target_texture(it->second.shape));
}
bool ai_mark_wanted() { return g_ai_active.load(std::memory_order_relaxed) && boss_bar_shown(); }
void set_ai_active(bool on) { g_ai_active.store(on, std::memory_order_relaxed); }
void ai_depth_probe(std::vector<DepthProbe> pts) {
    std::lock_guard lk(g_probe_m);
    g_probe_want = std::move(pts);
}
std::vector<DepthProbe> ai_depth_results() {
    std::lock_guard lk(g_probe_m);
    return g_probe_done;
}
std::vector<AiBox> ai_targets() {
    std::lock_guard lk(g_ai_targets_m);
    return g_ai_targets_last;
}
float boss_red() {
    const u64 now = g_epoch_now.load(std::memory_order_relaxed), at = g_boss_red_epoch.load(std::memory_order_relaxed);
    return at != ~0ull && now <= at + 30 ? g_boss_red.load(std::memory_order_relaxed) : -1.0f;
}
float boss_green() {
    const u64 now = g_epoch_now.load(std::memory_order_relaxed), at = g_boss_green_epoch.load(std::memory_order_relaxed);
    return at != ~0ull && now <= at + 30 ? g_boss_green.load(std::memory_order_relaxed) : -1.0f;
}
int p2_character() { return g_p2_char.load(std::memory_order_relaxed); }
bool boss_bar_shown() {
    const u64 now = g_epoch_now.load(std::memory_order_relaxed), at = g_boss_bar_epoch.load(std::memory_order_relaxed);
    return at != ~0ull && now <= at + 30;  // (half a second: it may blink)
}
bool rescue_coming(int p) {
    const u64 now = g_epoch_now.load(std::memory_order_relaxed), at = g_surv_epoch[p & 1].load(std::memory_order_relaxed),
              st = g_surv_start[p & 1].load(std::memory_order_relaxed);
    return at != ~0ull && now <= at + 6 && st != ~0ull && now <= st + 150;  // (2.5 s at most: the word is up long before)
}
bool twin_shot_shown(int p) {
    const u64 now = g_epoch_now.load(std::memory_order_relaxed), at = g_twin_epoch[p & 1].load(std::memory_order_relaxed);
    return at != ~0ull && now <= at + 6;
}
bool rescue_text_shown() {
    const u64 now = g_epoch_now.load(std::memory_order_relaxed), at = g_rescue_epoch.load(std::memory_order_relaxed);
    return at != ~0ull && now <= at + 6;
}
bool rescue_shown() {
    const u64 now = g_epoch_now.load(std::memory_order_relaxed), at = g_rescue_epoch.load(std::memory_order_relaxed),
              dg = g_danger_epoch.load(std::memory_order_relaxed);
    if (at == ~0ull) return false;
    // RESCUE! (and half a second after, bridging to the DANGER box), then the DANGER box while it is up (it may
    // blink) -- the X stays until play resumes. DANGER only counts after a RESCUE! in the last 15 s.
    return now <= at + 30 || (dg != ~0ull && dg >= at && now <= dg + 8 && now <= at + 900);
}
bool instructions_shown(u64 start_ns) {
    const u64 now = g_epoch_now.load(std::memory_order_relaxed), at = g_instructions_epoch.load(std::memory_order_relaxed);
    if (at == ~0ull) return false;
    if (now <= at + 8) return true;
    // And the tutorial after the banner ("The gun holds 6 shells." boxes: a screenshot): until the next cutscene
    // (the prologue), a start press (skips it) or 90 s.
    const u64 cut = g_cutscene_epoch.load(std::memory_order_relaxed);
    return (cut == ~0ull || cut <= at) && now <= at + 90 * 60 && start_ns < g_instructions_ns.load(std::memory_order_relaxed);
}
u64 board_id_draws() { return g_board_id_draws.load(std::memory_order_relaxed); }
bool ranking_screen() {
    const u64 now = g_epoch_now.load(std::memory_order_relaxed);
    for (const u64 at : {g_four3_epoch.load(std::memory_order_relaxed), g_rankings_epoch.load(std::memory_order_relaxed)})
        if (at != ~0ull && now <= at + 8) return true;
    return false;
}
bool choice_screen() {
    const u64 now = g_epoch_now.load(std::memory_order_relaxed);
    auto ago = [&](u64 at) { return at == ~0ull ? ~0ull : now - std::min(now, at); };
    return ago(g_shells_epoch[0]) > 30 && ago(g_shells_epoch[1]) > 30 && ago(g_cutscene_epoch) > 30;
}
}  // namespace hotd3::gpu::pgraph::glb
