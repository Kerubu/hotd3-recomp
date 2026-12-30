#include "gpu/gl_backend.h"
#include "jvs.h"
#include "hotd3/recomp.h"
#include "det.h"
#include "netplay.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace hotd3::io {

static std::mutex g_m;
static CabinetState g_state;

// Live buttons pass straight through as levels (as on real hardware). The one addition: a
// press already let go before the game's next poll (a click shorter than the gap between
// polls) still shows for that one poll, then clears; nothing is ever held back or queued.
struct LiveButton {
    bool down = false;
    bool tap = false, tap_shown = false;
    bool shown() const { return down || tap; }
    void set(int presses, bool now) {
        if (presses > 0 && !now) {
            tap = true;
            tap_shown = false;
        }
        down = now;
    }
    void poll() {  // a poll starts: a tap the last poll showed is done
        if (tap && tap_shown) tap = false;
        else if (tap) tap_shown = true;
    }
};
struct LiveButtons {
    LiveButton trigger[2], pedal[2], change[2], start[2], coin[2];
};
static LiveButtons g_q;

// Timing for the log: polls (gaps between them) and how long a press takes from the input
// event to the game's next poll.
using StatClock = std::chrono::steady_clock;
static StatClock::time_point g_last_poll{}, g_press_waiting{};
static double g_poll_gap_max = 0, g_press_sum = 0, g_press_max = 0;
static unsigned g_press_n = 0;

// Screen position (0..1 across the 640x480 frame) -> raw 16-bit gun channel.
//
// The game converts raw readings to centred "gun units" as
//   ux = floor(raw_x * 640 / 65536) - 320,   uy = 240 - floor(raw_y * 480 / 65536)
// and then maps units to the screen per axis, piecewise-linearly through the
// five GUN ADJUSTMENT points (LEFT/CENTER/RIGHT for x, TOP/CENTER/BOTTOM for y)
// whose targets are the dots at pixels 15.5 / 319.5 / 623.5 and 15.5 / 239.5 /
// 463.5. The factory DEFAULT calibration is skewed (a real gun's sensor), so a
// plain linear mapping lands up to ~60px off. We invert the default table
// instead, so the cursor sits under the mouse with DEFAULT calibration (and a
// fresh calibration done with the mouse reproduces those defaults).
// HOTD3_GUN_LINEAR=1 switches to the plain linear mapping (ux = px - 320), for
// use with a calibration recorded under it.
namespace {
struct Axis { float px[3]; float unit[3]; };
constexpr Axis kDefX{{15.5f, 319.5f, 623.5f}, {-318.f, -10.f, 242.f}};
constexpr Axis kDefY{{15.5f, 239.5f, 463.5f}, {233.f, 15.f, -204.f}};

float to_unit(const Axis& a, float px) {
    const int i = px < a.px[1] ? 0 : 1;  // segment, extrapolated past the outer dots
    const float t = (px - a.px[i]) / (a.px[i + 1] - a.px[i]);
    return a.unit[i] + t * (a.unit[i + 1] - a.unit[i]);
}

uint16_t to_raw(float v) { return uint16_t(std::clamp(v, 0.0f, 65535.0f)); }
}  // namespace

// Last aim point of each gun on the 640x480 screen (the renderer keeps shot effects there
// inside the 4:3 part in widescreen).
static std::atomic<float> g_aim_px[2][2] = {{320.0f, 240.0f}, {320.0f, 240.0f}};
static void set_aim(GunState& g, float nx, float ny) {
    // The aim point keeps the real place, the widescreen side areas included (aim_extent); the
    // analog value the game reads stays within its 4:3 screen (the side areas reach the game by a hook).
    const float ext = aim_extent() / 640.0f;
    const int gi = &g == &g_state.gun[1] ? 1 : 0;
    g_aim_px[gi][0] = std::clamp(nx, -ext, 1.0f + ext) * 640.0f;
    nx = std::clamp(nx, 0.0f, 1.0f);
    ny = std::clamp(ny, 0.0f, 1.0f);
    g_aim_px[gi][1] = ny * 480.0f;
    static const bool linear = std::getenv("HOTD3_GUN_LINEAR") != nullptr;
    if (linear) {
        g.x = to_raw(nx * 65535.0f);
        g.y = to_raw(ny * 65535.0f);
        return;
    }
    const float ux = to_unit(kDefX, nx * 640.0f), uy = to_unit(kDefY, ny * 480.0f);
    g.x = to_raw((ux + 320.0f + 0.5f) * 65536.0f / 640.0f);  // centre of the unit's raw bucket
    g.y = to_raw((240.0f - uy + 0.5f) * 65536.0f / 480.0f);
}

// Both guns start aimed at the screen centre.
static const bool g_aim_init = [] {
    for (auto& g : g_state.gun) set_aim(g, 0.5f, 0.5f);
    return true;
}();

// Turbo fire: polls the trigger has been held (counted per poll); 2 polls pressed, 2 released
// (~15 pulls a second at the game's 60 polls a second), the first one at once. That is the most the game takes
// through its trigger input: with 1 and 1, 2 and 1 or 1 and 2 it fired once or twice and then nothing more while
// the trigger was held (tried after Harry's video of the PC version firing much faster; going faster would need
// the game's own firing code changed). HOTD3_TURBO_ON / HOTD3_TURBO_OFF, test aids: other counts.
static unsigned turbo_on_polls() {
    static const unsigned n = [] { const char* e = std::getenv("HOTD3_TURBO_ON"); const int v = e ? std::atoi(e) : 2; return unsigned(v >= 1 && v <= 30 ? v : 2); }();
    return n;
}
static unsigned turbo_off_polls() {
    static const unsigned n = [] { const char* e = std::getenv("HOTD3_TURBO_OFF"); const int v = e ? std::atoi(e) : 2; return unsigned(v >= 1 && v <= 30 ? v : 2); }();
    return n;
}
static unsigned g_turbo_polls[2] = {0, 0};
static std::atomic<bool> g_single_shot[2] = {false, false};
void set_single_shot_weapon(int p, bool single) { g_single_shot[p & 1] = single; }
static bool turbo_on() {
    static const bool on = std::getenv("HOTD3_CHEAT_TURBO") && std::atoi(std::getenv("HOTD3_CHEAT_TURBO")) != 0;
    return on;
}
static bool g_ai_on[2] = {false, false}, g_ai_trigger[2] = {false, false}, g_ai_pump[2] = {false, false}, g_ai_start[2] = {false, false};
static bool trigger_held(int p) { return scripted() ? g_state.gun[p].trigger : g_q.trigger[p].shown(); }

// Deterministic mode: what the game sees this frame (det_latch).
static CabinetState g_det_state;
static float g_det_px[2][2] = {{320, 240}, {320, 240}};

CabinetState state() {
    std::lock_guard lk(g_m);
    if (det::g_on) return g_det_state;
    CabinetState st = g_state;
    if (!scripted())  // (test scripts set exact levels per vblank)
        for (int p = 0; p < 2; ++p) {
            st.gun[p].trigger = g_q.trigger[p].shown();
            st.gun[p].pedal = g_q.pedal[p].shown();
            st.gun[p].change = g_q.change[p].shown();
            st.gun[p].start = g_q.start[p].shown();
            st.coin[p] = g_q.coin[p].shown();
        }
    for (int p = 0; p < 2; ++p)
        if (g_ai_on[p]) {  // (the AI player's gun: its own trigger, pump and start)
            st.gun[p].trigger = g_ai_trigger[p];
            st.gun[p].change = g_ai_pump[p];
            st.gun[p].pedal = false;
            st.gun[p].start = g_ai_start[p];
        }
    for (int p = 0; p < 2; ++p)
        if (hotd3::debug_start_pressed(p)) st.gun[p].start = true;  // (debug mode: Stage Selection)
    if (turbo_on())
        for (int p = 0; p < 2; ++p)
            if (st.gun[p].trigger && g_turbo_polls[p] > 0)  // (the shotgun fires once a pull)
                st.gun[p].trigger = (g_turbo_polls[p] - 1) % (turbo_on_polls() + turbo_off_polls()) < turbo_on_polls();
    return st;
}

std::atomic<unsigned long long> g_polls{0};
unsigned long long poll_count() { return g_polls.load(); }

std::string timing_report() {
    std::lock_guard lk(g_m);
    char buf[160];
    std::snprintf(buf, sizeof buf, "longest gap between polls %.0f ms; press to game avg %.0f ms, worst %.0f ms (%u presses)",
                  g_poll_gap_max, g_press_n ? g_press_sum / g_press_n : 0.0, g_press_max, g_press_n);
    g_poll_gap_max = g_press_sum = g_press_max = 0;
    g_press_n = 0;
    return buf;
}

void begin_poll() {
    ++g_polls;
    if (det::g_on) return;  // (taps are latched per frame instead: det_latch)
    std::lock_guard lk(g_m);
    const auto now = StatClock::now();
    if (g_last_poll.time_since_epoch().count())
        g_poll_gap_max = std::max(g_poll_gap_max, std::chrono::duration<double, std::milli>(now - g_last_poll).count());
    g_last_poll = now;
    if (g_press_waiting.time_since_epoch().count()) {
        const double ms = std::chrono::duration<double, std::milli>(now - g_press_waiting).count();
        g_press_sum += ms;
        g_press_max = std::max(g_press_max, ms);
        ++g_press_n;
        g_press_waiting = {};
    }
    for (int p = 0; p < 2; ++p) {
        g_turbo_polls[p] = trigger_held(p) ? g_turbo_polls[p] + 1 : 0;
        g_q.trigger[p].poll();
        g_q.pedal[p].poll();
        g_q.change[p].poll();
        g_q.start[p].poll();
        g_q.coin[p].poll();
    }
}


namespace {
struct ScriptEvent {
    uint64_t at;
    std::string action;
    float a = 0, b = 0;
    int press = -1;  // -1 tap, 1 down, 0 up
};
std::vector<ScriptEvent> load_script() {
    std::vector<ScriptEvent> ev;
    const char* path = std::getenv("HOTD3_INPUT_SCRIPT");
    if (!path) return ev;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        ScriptEvent e;
        std::string arg;
        ss >> e.at >> e.action;
        if (e.action.rfind("aim", 0) == 0) ss >> e.a >> e.b;
        else if (ss >> arg) e.press = arg == "down" ? 1 : 0;
        if (e.press == -1 && e.action.rfind("aim", 0) != 0) {  // tap: expand into down + up
            ScriptEvent up = e;
            e.press = 1;
            up.press = 0;
            up.at += 4;
            ev.push_back(e);
            ev.push_back(up);
            continue;
        }
        ev.push_back(e);
    }
    std::fprintf(stderr, "[input] loaded %zu scripted events\n", ev.size());
    return ev;
}
}  // namespace

void note_test(bool down);  // (below: remembers when TEST went down)

// The first-run "enter the Test Menu?" answer: TEST held for a moment once the game is up
// (counted in game frames, so a slow start-up still gets there first).
static std::atomic<uint64_t> g_test_at{0};
static std::atomic<bool> g_test_forced{false};
void press_test_at(uint64_t frame) { g_test_at = frame; }
void test_tick(uint64_t frame) {
    const uint64_t at = g_test_at.load();
    if (!at || (frame != at && frame != at + 20)) return;
    std::lock_guard lk(g_m);
    g_test_forced = frame == at;
    if (g_test_forced) note_test(true);
    g_state.test = g_test_forced;
    std::fprintf(stderr, "[input] frame %llu: test %s (calibration)\n", (unsigned long long)frame, g_test_forced ? "down" : "up");
    if (!g_test_forced) g_test_at = 0;
}

void script_tick(uint64_t vblank) {
    static std::vector<ScriptEvent> events = load_script();
    if (events.empty()) return;
    std::lock_guard lk(g_m);
    // "offscreen" like a real gun (and the live reload): the screen sensor 3 vblanks ahead of
    // the trigger when pressing, the trigger let go 3 vblanks before the sensor comes back.
    static uint64_t trig_at[2] = {0, 0}, back_at[2] = {0, 0};
    for (int p = 0; p < 2; ++p) {
        if (trig_at[p] == vblank) g_state.gun[p].trigger = true;
        if (back_at[p] == vblank) g_state.gun[p].offscreen = false;
    }
    for (const auto& e : events) {
        if (e.at != vblank) continue;
        const bool down = e.press == 1;
        const std::string& a = e.action;
        const int p = a.back() == '2' ? 1 : 0;
        auto& g = g_state.gun[p];
        if (a.rfind("aim", 0) == 0) set_aim(g, e.a, e.b);
        else if (a.rfind("coin", 0) == 0) g_state.coin[p] = down;
        else if (a.rfind("start", 0) == 0) g.start = down;
        else if (a.rfind("trigger", 0) == 0) g.trigger = down;
        else if (a.rfind("away", 0) == 0) g.offscreen = down;  // aimed off screen, trigger untouched
        else if (a.rfind("offscreen", 0) == 0) {
            if (down) {
                g.offscreen = true;
                trig_at[p] = vblank + 3;
            } else {
                g.trigger = false;
                trig_at[p] = 0;
                back_at[p] = vblank + 3;
            }
        }
        else if (a.rfind("pedal", 0) == 0) g.pedal = down;
        else if (a.rfind("change", 0) == 0) g.change = down;
        else if (a == "test") note_test(down), g_state.test = down;
        else if (a == "service") g_state.service = down;
        else if (a == "service2") g_state.service2 = down;
        std::fprintf(stderr, "[input] vblank %llu: %s %s\n", (unsigned long long)vblank, a.c_str(),
                     a.rfind("aim", 0) == 0 ? "" : (down ? "down" : "up"));
    }
}

void set_ai_gun(int p, bool on, float x, float y, bool trigger, bool pump, bool start) {
    std::lock_guard lk(g_m);
    p &= 1;
    g_ai_on[p] = on;
    if (!on) return;
    GunState& g = g_state.gun[p];
    set_aim(g, x / 640.0f, y / 480.0f);
    g.offscreen = false;
    g_ai_trigger[p] = trigger;
    g_ai_pump[p] = pump;
    g_ai_start[p] = start;
}

void set_player(int p, float x, float y, bool offscreen) {
    std::lock_guard lk(g_m);
    if (g_ai_on[p & 1]) return;
    GunState& g = g_state.gun[p & 1];
    set_aim(g, x / 640.0f, y / 480.0f);
    g.offscreen = offscreen;
}
void set_button(int p, Button b, int presses, bool down, long long press_event_ns, long long now_ns) {
    std::lock_guard lk(g_m);
    const int i = p & 1;
    LiveButton* q[] = {&g_q.trigger[i], &g_q.pedal[i], &g_q.change[i], &g_q.start[i], &g_q.coin[i]};
    q[b]->set(presses, down);
    if (presses > 0 && press_event_ns) {  // input event -> now, then now -> the next poll
        const auto age = std::chrono::nanoseconds(std::max<long long>(0, now_ns - press_event_ns));
        if (!g_press_waiting.time_since_epoch().count()) g_press_waiting = StatClock::now() - age;
    }
}
std::atomic<long long> g_test_press_ns{0};  // when TEST last went down (steady clock)
void note_test(bool down) {
    if (down && !g_state.test)
        g_test_press_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
bool test_pressed_within(double seconds) {
    const long long t = g_test_press_ns.load();
    const long long now = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    return t && double(now - t) / 1e9 < seconds;
}
void set_test_service(bool test, bool service, bool service2) {
    std::lock_guard lk(g_m);
    test = test || g_test_forced;
    note_test(test);
    g_state.test = test;
    g_state.service = service;
    g_state.service2 = service2;
}
bool scripted() { return std::getenv("HOTD3_INPUT_SCRIPT") != nullptr; }

static std::atomic<int> g_wide_aim{-1};  // -1: from HOTD3_WIDE_AIM
void set_wide_aim(bool on) { g_wide_aim = on; }
float aim_extent() {
    if (g_wide_aim < 0) g_wide_aim = !(std::getenv("HOTD3_WIDE_AIM") && !std::strcmp(std::getenv("HOTD3_WIDE_AIM"), "0"));
    const double k = gpu::pgraph::glb::widescreen_factor();  // 4:3 width / picture width (1: no widescreen)
    return !g_wide_aim || k >= 0.999 ? 0.0f : float(320.0 / k - 320.0);
}

// This PC's controls for player p, as a frame (a tap shows in one frame, then clears). (g_m held)
static PadFrame det_local(int p) {
    PadFrame f;
    const GunState& g = g_state.gun[p];
    f.x = g.x;
    f.y = g.y;
    f.px = int16_t(std::lround(g_aim_px[p][0].load()));
    f.py = int16_t(std::lround(g_aim_px[p][1].load()));
    const bool live = !scripted();
    auto take = [&](LiveButton& b, bool scripted_level, uint8_t bit) {
        if (live ? b.shown() : scripted_level) f.bits |= bit;
        b.tap = false;
    };
    take(g_q.trigger[p], g.trigger, kPadTrigger);
    take(g_q.pedal[p], g.pedal, kPadPedal);
    take(g_q.change[p], g.change, kPadChange);
    take(g_q.start[p], g.start, kPadStart);
    take(g_q.coin[p], g_state.coin[p], kPadCoin);
    if (g.offscreen) f.bits |= kPadOffscreen;
    if (g_state.test) f.bits |= kPadTest;
    if (p == 0 ? g_state.service : g_state.service2) f.bits |= kPadService;  // (each side's own SERVICE)
    // (HOTD3_AI_IN_DET, development: the AI's gun and Stage Selection's START presses in deterministic mode, for a
    // test of the AI on a slow machine -- see ai_player.cpp both_mode. Never in netplay.)
    if (static const bool ai_det = std::getenv("HOTD3_AI_IN_DET") != nullptr; ai_det && !netplay::sync_active()) {
        if (g_ai_on[p]) {
            f.bits &= uint8_t(~(kPadTrigger | kPadPedal | kPadChange | kPadStart));
            if (g_ai_trigger[p]) f.bits |= kPadTrigger;
            if (g_ai_pump[p]) f.bits |= kPadChange;
            if (g_ai_start[p]) f.bits |= kPadStart;
        }
        if (hotd3::debug_start_pressed(p)) f.bits |= kPadStart;
    }
    if (netplay::pause_wanted()) {  // (netplay pause menu: this player presses nothing meanwhile)
        f.bits &= kPadOffscreen;
        f.flags |= kPadFlagPause;
    }
    return f;
}

// Netplay: each player's start and reload presses as both games get them (the crosshair shows for a person
// playing: as Player 2 this PC's own presses came in as Player 1's, so Player 2 was never seen as a person).
static std::atomic<Uint64> g_net_start_ns[2]{0, 0}, g_net_reload_ns[2]{0, 0};
Uint64 net_start_ns(int p) { return g_net_start_ns[p & 1].load(); }
Uint64 net_reload_ns(int p) { return g_net_reload_ns[p & 1].load(); }

// Auto start (netplay): once both games are synced, each PC presses its own player's START (6 frames in every
// 40) until the game has begun with that player in it -- the "Game Instructions" banner up and the player's
// lives set. The press goes into the frame this PC sends, so both games see the same presses on the same
// frames whatever each PC decides locally. Once per session; never again after a game over.
// (Harry: "auto start game by pressing 1p and 2p start buttons when both players successfully connect".)
// Netplay auto start: once both games run in step, both players' START buttons are pressed together on
// both PCs, from the first moment the game takes them, until both players are in the game. Applied to the
// controls both PCs agreed on, and decided only from the frame count and the game's memory, so both games
// see exactly the same presses on the same frames. (Harry: "doesnt press each players start button at the
// same time", and "start instantly right as the game shows press start button" -- before, each PC pressed
// its own player's START from 10 s in, and kept pressing when it didn't notice the game had started.)
static void auto_start(PadFrame* f) {
    static uint32_t n = 0;          // frames since the games started in step (the same on both PCs)
    static int done = 0;            // players in: bit per player
    static bool finished = false, out_seen[2] = {false, false}, pressed = false;
    if (finished) return;
    ++n;
    for (int p = 0; p < 2; ++p) {
        const bool in = hotd3::player_in_game(p);
        if (!in) out_seen[p] = true;
        // In the game: lives set after being clear since the presses began (the attract demo's players have
        // lives too; the game clears them as it sets up a real game).
        if (pressed && in && out_seen[p] && !(done & (1 << p))) {
            done |= 1 << p;
            std::fprintf(stderr, "[netplay] auto start: player %d in the game (frame %u)\n", p + 1, n);
        }
    }
    if (done == 3 || n > 90 * 60) {
        finished = true;
        if (done != 3) std::fprintf(stderr, "[netplay] auto start: gave up after 90 s (players in: %d)\n", done);
        return;
    }
    if (n % 12 < 3) {  // (a short press, five times a second: a held button counts once)
        for (int p = 0; p < 2; ++p)
            if (!(done & (1 << p))) f[p].bits |= kPadStart;
        if (!pressed) std::fprintf(stderr, "[netplay] auto start: pressing both START buttons (frame %u)\n", n);
        pressed = true;
        // (Pressed after the lockstep step looked at the controls: tell it the game was played, or the session
        // never ended at the logo screen after the rankings.)
        if (netplay::sync_active()) netplay::sync_mark_played();
    }
}

void det_latch(uint64_t frame) {
    PadFrame f[2];
    {
        std::lock_guard lk(g_m);
        f[0] = det_local(0);
        f[1] = det_local(1);
    }
    if (netplay::sync_active()) {
        // This PC's player plays with this PC's Player 1 controls, whichever side they took.
        const int me = netplay::my_player();
        if (me == 1) {
            const uint8_t cab = f[0].bits & (kPadTest | kPadService);
            f[1] = f[0];
            f[1].bits = uint8_t((f[1].bits & ~(kPadTest | kPadService)) | cab);
        }
        netplay::sync_frame(frame, f);  // (waits for the other player's)
        auto_start(f);  // (Harry: "I wanted it to autostart" -- the "auto start mode" to go was the lobby's countdown)
    }
    if (netplay::sync_active()) {
        static bool was_off[2] = {false, false};
        const Uint64 now = SDL_GetTicksNS();
        for (int p = 0; p < 2; ++p) {
            if (f[p].bits & kPadStart) g_net_start_ns[p] = now;
            // Reload = the shotgun's pump (the reload button, or the off-screen reload's pump: both press Change).
            // (It watched the gun's off-screen flag, which a reload button never sets: in netplay the reload mark
            // only showed during RESCUE!. Harry: "the shotgun reloading crosshair ... is not working".)
            const bool off = f[p].bits & kPadChange;
            if (off && !was_off[p]) g_net_reload_ns[p] = now;
            was_off[p] = off;
        }
    }
    if (static const bool ta = std::getenv("HOTD3_TEST_AUTOSTART") != nullptr; ta && !netplay::sync_active()) auto_start(f);  // (testing)
    static const bool padlog = std::getenv("HOTD3_PAD_LOG") != nullptr;
    if (padlog && frame < 400)
        std::fprintf(stderr, "[padlog] %llu %04x %04x %d %d %02x | %04x %04x %d %d %02x\n", (unsigned long long)frame, f[0].x, f[0].y, f[0].px,
                     f[0].py, f[0].bits, f[1].x, f[1].y, f[1].px, f[1].py, f[1].bits);
    std::lock_guard lk(g_m);
    CabinetState st;
    for (int p = 0; p < 2; ++p) {
        GunState& g = st.gun[p];
        g.x = f[p].x;
        g.y = f[p].y;
        g.trigger = f[p].bits & kPadTrigger;
        g.pedal = f[p].bits & kPadPedal;
        g.change = f[p].bits & kPadChange;
        g.start = f[p].bits & kPadStart;
        g.offscreen = f[p].bits & kPadOffscreen;
        st.coin[p] = f[p].bits & kPadCoin;
        g_det_px[p][0] = f[p].px;
        g_det_px[p][1] = f[p].py;
    }
    // TEST / SERVICE: the host's (netplay), else either.
    const uint8_t cab = netplay::sync_active() ? f[netplay::game_role() == netplay::Role::Host ? netplay::my_player() : netplay::remote_player()].bits
                                               : uint8_t(f[0].bits | f[1].bits);
    st.test = cab & kPadTest;
    // SERVICE: each side's own (player 2's: individual coin chutes); netplay keeps the host's, on player 1's side.
    st.service = netplay::sync_active() ? bool(cab & kPadService) : bool(f[0].bits & kPadService);
    st.service2 = !netplay::sync_active() && (f[1].bits & kPadService);
    g_det_state = st;
}

void aim_point(int gun, float& x, float& y) {
    if (det::g_on) {
        std::lock_guard lk(g_m);
        x = g_det_px[gun & 1][0];
        y = g_det_px[gun & 1][1];
        return;
    }
    x = g_aim_px[gun & 1][0].load(std::memory_order_relaxed);
    y = g_aim_px[gun & 1][1].load(std::memory_order_relaxed);
}

void aim_point_local(float& x, float& y) {
    x = g_aim_px[0][0].load(std::memory_order_relaxed);
    y = g_aim_px[0][1].load(std::memory_order_relaxed);
}

}  // namespace hotd3::io
