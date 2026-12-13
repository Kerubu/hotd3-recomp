// Game-specific hooks for The House of the Dead III.
//
// Two ways game code reaches here:
// - guest_hook(c, entry): the recompiler emits a call on entry to every guest function
//   listed in config/hotd3_hooks.txt (regenerate with --hooks-file after editing).
// - per_vblank(): once per guest vblank, from the NV2A (gpu/nv2a.cpp).
//
// Everything that reads or writes fixed guest addresses depends on the exact executable
// these were found in (game.h: kXbeSha1). Known so far: the players' lives and shells
// (cheats, crosshair, recoil outputs). The generic developer tools (RAM poke / watch / dump) are below. Virtua Cop 3's versions of the features
// below (cheats, recoil/lamp outputs, free play, widescreen aim and culling) are kept in
// docs/vc3-hooks-reference.cpp as a guide to what to look for: the same engine family,
// different addresses.
//
// TODO(hotd3), roughly in order:
//   - free play (HOTD3_FREEPLAY): the credit library's coin settings block.
//   - widescreen: the camera's culling aspect, and the gun aim calibration (wide aim).
#include <SDL3/SDL.h>
#include <miniz.h>

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <deque>
#include <mutex>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "log.h"
#include "kernel/ps.h"
#include "kernel/kernel.h"
#include "platform.h"
#include "scheduler.h"
#include "hotd3/helpers.h"
#include "hotd3/recomp.h"
#include "hotd3/memory.h"
#include "gpu/gl_backend.h"
#include "gpu/crosshair_image.h"
#include "io/input.h"
#include "io/jvs.h"
#include "io/outputs.h"
#include "det.h"
#include "staff_credits.h"
#include "kernel/mm.h"

namespace hotd3 {

std::atomic<unsigned long> g_vblanks{0};  // per_vblank calls (for logs)

// Section skipping (testing): not available for this game yet.
void request_scene_skip() {}

// ---- Player data (hod3xb.xbe GDX-0001, found by RAM snapshots during scripted play):
// per player, 0x22C apart: lives (u8) at 0x276714 (P2 0x276940), shells in the shotgun (u8,
// 6 = full) at 0x276760 (P2 0x27698C). Lives are 0 while not playing (attract, continue).
namespace {
constexpr uint32_t kLives = 0x00276714, kAmmo = 0x00276760, kPlayerStride = 0x22C;
// The reload (pump) animation is playing (u8, 1 for its 22 frames; Harry's HOTD3_TRACE_RELOAD run): P1 0x27676C.
constexpr uint32_t kReloading = 0x0027676C;
constexpr uint8_t kShells = 6;
int env_int(const char* name) {
    const char* e = std::getenv(name);
    return e ? std::atoi(e) : 0;
}
}  // namespace

// (Time Attack takes no lives: when its time is up they stay set, through the screens after the game and into the
// attract loop. Out of the game from then until the next new game -- game_mode_start.)
namespace { std::atomic<bool> g_time_up{false}; }
bool player_in_game(int p) { return !g_time_up.load(std::memory_order_relaxed) && rd<uint8_t>(kLives + uint32_t(p & 1) * kPlayerStride) > 0; }

// A person playing, not the attract demo (whose players have lives too): the player pressed their start
// button since they were last out of the game (a game or a continue), within the last 2 minutes, and their
// lives haven't run out since. (It used to need the lives within 15 s of start: a player who took longer
// over the mode and difficulty menus lost their crosshair for the whole game.)
namespace { std::atomic<bool> g_person[2]{false, false}; std::atomic<uint64_t> g_went_out_ns[2]{0, 0}, g_played_ns[2]{0, 0}; }
// When the player last ran out of lives (SDL ticks, ns; 0 never): a start press older than that began the game
// that has ended -- the CONTINUE? and game over screens, where nothing is shot at.
uint64_t went_out_ns(int p) { return g_went_out_ns[p & 1].load(std::memory_order_relaxed); }
// The screens after a game, by the game's state (0x2764A4; its handlers' table is at 0x18C7C0): 11-12 the PLAYER
// RANKING (each player's ranks, score and title), 13-14 the NAME ENTRY. (From a run of the ending with the state
// logged beside pictures of the window.)
bool player_ranking_screen() { const uint32_t gs = rd<uint32_t>(0x002764A4); return gs == 11 || gs == 12; }
bool name_entry_screen() { const uint32_t gs = rd<uint32_t>(0x002764A4); return gs == 13 || gs == 14; }
// A person played as this player in the last three minutes -- the name entry, where the game is over (and the
// rankings' banner has already ended it for person_playing), is still theirs to shoot at.
bool played_lately(int p) {
    const uint64_t at = g_played_ns[p & 1].load(std::memory_order_relaxed);
    return at && SDL_GetTicksNS() - at < 180'000'000'000ull;
}
bool person_playing(int p) {
    static const bool test = std::getenv("HOTD3_TEST_PERSON") != nullptr;  // (testing: scripted input counts as a person)
    return (g_person[p & 1] || test) && player_in_game(p);
}
void track_people() {
    static bool was[2] = {false, false};
    static Uint64 out_since[2] = {0, 0}, in_since[2] = {0, 0}, went_out[2] = {0, 0};
    static bool was_person[2] = {false, false};
    const Uint64 now = SDL_GetTicksNS();
    // The name entry and rankings screens end a game: no one is playing until a new start press. (After clearing
    // the game the lives stay set through them into the attract demo, so its player kept the person's mark and
    // the crosshair showed in the demo; and a start press there, confirming a name, counted for the demo.)
    const bool ranking = gpu::pgraph::glb::ranking_screen();
    for (int p = 0; p < 2; ++p) {
        if (ranking) {
            g_person[p] = false;
            was_person[p] = false;
            out_since[p] = in_since[p] = now;
            went_out[p] = 0;
        }
        const bool in = player_in_game(p);
        if (person_playing(p)) g_played_ns[p].store(now, std::memory_order_relaxed);
        if (in && !was[p]) {
            const Uint64 st = io::input::last_start_ns(p);
            // Out of the game only for a moment (the game clears the lives while it sets up the next
            // game, after the start press): the same person, and their start press still counts.
            const bool blip = went_out[p] && now - went_out[p] < 3'000'000'000ull;
            g_person[p] = (st && (st >= out_since[p] || blip) && now - st < 120'000'000'000ull) || (blip && was_person[p]);
            in_since[p] = now;
        }
        if (in) {
            // Reloading during the game: only a person does that (the attract demo presses nothing).
            // (Only after a start press since the player was last out of a game: reloading -- a right click -- while
            // the attract demo played marked its player as a person, and the crosshair showed in the demo.)
            const Uint64 rl = io::input::last_reload_ns(p), st0 = io::input::last_start_ns(p);
            if (!g_person[p] && rl && rl >= in_since[p] && st0 && st0 >= out_since[p]) g_person[p] = true;
            // Or pressing start: from the attract tutorial the game goes straight into a real game, with the
            // player never out of the game in between, so the start press wasn't seen and the crosshair stayed
            // hidden until the first reload.
            const Uint64 st = io::input::last_start_ns(p);
            if (!g_person[p] && st && st >= in_since[p]) g_person[p] = true;
            was_person[p] = g_person[p];
        }
        if (!in) {
            if (was[p]) {
                went_out[p] = now;
                g_went_out_ns[p].store(now, std::memory_order_relaxed);
                // A real stay out of the game (continue screen, game over) starts the wait for a new start press.
                out_since[p] = now;
            }
            if (went_out[p] && now - went_out[p] >= 3'000'000'000ull) was_person[p] = false;
            g_person[p] = false;
        }
        was[p] = in;
    }
}

namespace {
// Cheats (launcher: Cheats), each vblank for players in a game.
constexpr uint32_t kShowScore = 0x279F98;

void cheats() {
    static const bool ammo = env_int("HOTD3_CHEAT_AMMO") != 0, lives = env_int("HOTD3_CHEAT_LIVES") != 0;
    // Show score: the flag the attract-screen code (one credit, then P1 P1 P2 P2 P1 P2 P1 triggers at
    // "PRESS START") sets; the score is drawn in the top corner during play.
    // Time Attack ends with its game: the attract loop is the arcade's. (The game clears the mode itself only at
    // the instructions; the logos, opening movie and title before them -- scenes 3-5 at 0x27A410 -- kept it, and
    // the demo picker reads it.)
    if (rd<uint32_t>(0x0027A3E0) == 1) {
        const uint32_t scene = rd<uint32_t>(0x0027A410);
        if (scene >= 3 && scene <= 5) wr<uint32_t>(0x0027A3E0, 0);
    }
    gpu::pgraph::glb::set_time_attack(rd<uint32_t>(0x0027A3E0) == 1);  // (its clock's pieces: gl_backend.cpp)
    static const bool score = env_int("HOTD3_CHEAT_SHOW_SCORE") != 0;
    if (score && rd<uint8_t>(kShowScore) != 1) wr<uint8_t>(kShowScore, 1);
    if (!ammo && !lives) return;
    static uint8_t start_lives[2] = {0, 0};
    for (int p = 0; p < 2; ++p) {
        const uint32_t off = uint32_t(p) * kPlayerStride;
        const uint8_t n = rd<uint8_t>(kLives + off);
        if (!n) {  // not playing: the next game's lives are taken as its starting lives
            start_lives[p] = 0;
            continue;
        }
        if (!start_lives[p] || n > start_lives[p]) start_lives[p] = n;
        if (lives && n < start_lives[p]) wr<uint8_t>(kLives + off, start_lives[p]);
        if (ammo && rd<uint8_t>(kAmmo + off) < kShells) wr<uint8_t>(kAmmo + off, kShells);
    }
}

// Outputs for recoil / force-feedback tools (io/outputs.h), from the players' lives and shells each
// vblank, for a person playing (not the attract demo, so a gun's solenoid stays quiet there): a shot is
// the shells going down, a hit a life lost. Pulses (recoil, damage) stay on a few vblanks; a shot while
// one is on turns it off for one vblank first, so every shot is its own pulse. Read before the cheats
// refill the shells and lives, and the shells remembered after them (remember_outputs).
struct OutPlayer {
    int shells = -1, lives = -1;  // as the vblank started (-1: not playing)
    int recoil = 0, damaged = 0;  // vblanks left on
    bool recoil_again = false;
};
OutPlayer g_out[2];
// Pulse lengths in vblanks (60 a second): settings "Recoil output length" / "Damage output length" (issue #18),
// 50 ms and 250 ms by default.
int pulse_vblanks(const char* env, int def_ms) {
    const char* e = std::getenv(env);
    const int ms = e && *e ? std::atoi(e) : def_ms;
    return std::clamp((std::clamp(ms, 1, 5000) * 60 + 500) / 1000, 1, 300);
}
const int kRecoilVblanks = pulse_vblanks("HOTD3_OUTPUTS_RECOIL_MS", 50), kDamageVblanks = pulse_vblanks("HOTD3_OUTPUTS_DAMAGE_MS", 250);

void game_outputs() {
    namespace o = io::outputs;
    static const bool trace = std::getenv("HOTD3_TRACE_OUTPUTS") != nullptr;
    for (int p = 0; p < 2; ++p) {
        OutPlayer& s = g_out[p];
        const auto id = [p](o::Id p1) { return o::Id(p1 + p); };  // P1_x, P2_x are next to each other
        const uint32_t off = uint32_t(p) * kPlayerStride;
        const bool playing = person_playing(p);
        const int shells = playing ? rd<uint8_t>(kAmmo + off) : 0;
        const int raw_lives = rd<uint8_t>(kLives + off);
        const int lives = playing ? raw_lives : 0;
        const bool shot = playing && s.shells >= 0 && shells < s.shells && s.shells - shells <= 2;
        // (the last life: the player is out of the game the same vblank)
        const bool hit = s.lives > 0 && raw_lives < s.lives;
        s.shells = playing ? shells : -1;
        s.lives = playing ? lives : -1;
        // (Recoil only in play -- the player's shells or RELOAD prompt on screen: not for the shots that pick an
        // entrance, a floor or the letters of a name on the menu screens. Harry.)
        const bool recoil_shot = shot && gpu::pgraph::glb::shells_shown(p);
        if (recoil_shot) {
            if (s.recoil > 0) s.recoil_again = true, s.recoil = 0;
            else s.recoil = kRecoilVblanks;
        } else if (s.recoil > 0) --s.recoil;
        else if (s.recoil_again) s.recoil_again = false, s.recoil = kRecoilVblanks;
        if (hit) s.damaged = kDamageVblanks;
        else if (s.damaged > 0) --s.damaged;
        o::set(id(o::P1_CtmRecoil), s.recoil > 0);
        o::set(id(o::P1_Damaged), s.damaged > 0);
        o::set(id(o::P1_Ammo), shells);
        o::set(id(o::P1_Clip), shells > 0);
        o::set(id(o::P1_Life), lives);
        io::input::set_shells(p, playing ? shells : -1);
        if (shot || hit) io::input::feedback(p, shot, hit);  // gamepad vibration
        if (trace && shot) std::fprintf(stderr, "[outputs] P%d shot (%d left)%s\n", p + 1, shells, recoil_shot ? "" : ", no recoil: not in play");
        if (trace && hit) std::fprintf(stderr, "[outputs] P%d hit (%d lives)\n", p + 1, lives);
    }
}
// The shells as the next vblank starts from (after infinite ammo refilled them).
void remember_outputs() {
    for (int p = 0; p < 2; ++p)
        if (g_out[p].shells >= 0) g_out[p].shells = rd<uint8_t>(kAmmo + uint32_t(p) * kPlayerStride);
}
}  // namespace

namespace {
std::vector<uint32_t> hex_list(const char* env) {
    std::vector<uint32_t> v;
    if (const char* e = std::getenv(env))
        for (const char* p = e; *p;) {
            char* end;
            v.push_back(uint32_t(std::strtoul(p, &end, 16)));
            p = *end ? end + 1 : end;
        }
    return v;
}
}  // namespace

// ---- Debug mode: Stage Selection (HOTD3_DEBUG_STAGE=0-5, HOTD3_DEBUG_START_AS=1/2/3 players).
// The game's chapter counter is the word at 0x2CB5AC (0 the prologue .. 5 the final chapter; it picks the
// chapter title movie, table 0x1E2090), the stage being played the word at 0x27A118 (0 prologue, 1-4 the
// routes, 5 the final chapter, 6 the ending), and 0x276B58 the stage played in each chapter. A new game
// (fn 0xA78C0) sets the chapter from the stage; at its entry the stage is set to the chosen chapter's.
namespace {
int debug_stage() {
    static const int s = [] {
        const char* e = std::getenv("HOTD3_DEBUG_STAGE");
        return e && *e ? std::clamp(std::atoi(e), 0, 6) : -1;  // (6: the ending only)
    }();
    return s;
}
// Game mode (launcher: Game > Game mode, HOTD3_GAME_MODE). The home versions' Time Attack is in the arcade program,
// unused: the mode at 0x27A3E0 (0 arcade, 1 Time Attack) is only ever cleared -- at start-up and each time the
// attract loop begins (0x84FD2, 0xAEA2A) -- and with it at 1 the play state (fn 0x78960) counts the clock at
// 0x276C40 down each frame of play and draws it (fn 0x77D70: the ring and digits of the "time" sprite set, which
// the arcade's name entry also uses), a hit takes time instead of a life, and the items and rescues give BONUS
// TIME (fn 0xA45D0 types 1 and 5; fn 0x92760 adds the frames). A new game (fn 0x792B0) sets the clock to 30 s
// whatever the mode and reads the mode as it sets up (fn 0x77BC0, called from 0x7930B), so the mode is set as that
// call begins. (Not at fn 0x792B0's own entry: the state table's jump goes into its body, past an entry hook.)
// (Found from the "time" set's unused BONUS TIME / TIME'S UP! pictures and the rescue event's "dispBonusTime".)
void game_mode_start(Cpu& c) {
    static const bool time_attack = [] {
        const char* e = std::getenv("HOTD3_GAME_MODE");
        return e && !std::strcmp(e, "time_attack");
    }();
    if (rd<uint32_t>(c.esp) != 0x00079310u) return;
    g_time_up.store(false, std::memory_order_relaxed);
    if (!time_attack) return;
    wr<uint32_t>(0x0027A3E0, 1);
    std::fprintf(stderr, "[game] a new game begins in Time Attack mode (vblank %lu)\n", (unsigned long)g_vblanks.load());
}
// Time Attack's own end. The arcade game still has the home versions' "time is up" states (game states 5 and 6, fns
// 0x78DA0 and 0x78DE0: the play stops, a picture is shown, and then the PLAYER RANKING follows), but nothing leads
// to them any more: with the clock at zero the players are out, and the play state (fn 0x78960) goes to the arcade's
// CONTINUE? countdown (state 3) -- whose pictures Time Attack does not load. fn 0x78810 is called by each of these
// states every frame; by its return address:
//   0x789F7, the play state, right after it chose state 3: state 5 instead.
//   0x78DE5, state 6: how long its picture stays (0x2762F4, frames) is 1 in the arcade game; three seconds here.
// The PLAYER RANKING (game states 11-12, fn 0x98520 sets it up) in Time Attack is the home versions' one-player
// screen: Player 1's panel on the left, the TIME LEFT / bonus panel and then Dr. Curien's analysis on the right,
// where Player 2's panel goes -- with two players, Player 2's results were never shown (Harry). The time bonus is
// added to every player in the set-up; from then on, with both players in the game (a player's state, 0x276708,
// isn't 9), the screen runs as the Arcade one (mode 0: a panel for each player) and Time Attack is back for the
// NAME ENTRY after it.
std::atomic<bool> g_ta_two_results{false};
void time_attack_frame(Cpu& c) {
    const uint32_t gs = rd<uint32_t>(0x002764A4);
    if (g_ta_two_results.load(std::memory_order_relaxed) && gs != 11 && gs != 12) {
        g_ta_two_results.store(false, std::memory_order_relaxed);
        wr<uint32_t>(0x0027A3E0, 1);
    }
    if (rd<uint32_t>(0x0027A3E0) != 1) return;
    if (gs == 12 && rd<uint32_t>(0x00276708) != 9 && rd<uint32_t>(0x00276708 + kPlayerStride) != 9) {
        g_ta_two_results.store(true, std::memory_order_relaxed);
        wr<uint32_t>(0x0027A3E0, 0);
        std::fprintf(stderr, "[game] Time Attack: two players, so the PLAYER RANKING shows both (vblank %lu)\n",
                     (unsigned long)g_vblanks.load());
        return;
    }
    const uint32_t ret = rd<uint32_t>(c.esp);
    if (ret == 0x000789F7u) {
        if (rd<uint32_t>(0x002764A4) != 3) return;
        wr<uint32_t>(0x002764A4, 5);
        g_time_up.store(true, std::memory_order_relaxed);
        std::fprintf(stderr, "[game] Time Attack: the time is up (vblank %lu)\n", (unsigned long)g_vblanks.load());
    } else if (ret == 0x00078DE5u) {
        if (rd<uint32_t>(0x002762F4) == 1) wr<uint32_t>(0x002762F4, 180);
    }
}
std::atomic<int> g_dbg_started{0};          // games started at the chosen chapter
std::atomic<int> g_dbg_in{0};               // players in the game (bits)
std::atomic<bool> g_dbg_pressing{false}, g_dbg_pressing_seen{false}, g_dbg_return{false}, g_dbg_chapter_seen{false};
// The chapters that were not played get a route for the map shown after the game (game over, or after the NAME
// ENTRY): the path segments passed in each stage are listed at 0x2CB7B0 (16 bytes a stage, ended by 0xFF; a new
// game empties them), and the map draws them stage by stage. With none listed for a stage it read its tables at
// index -1 and never finished drawing: the map stayed until a start press. As the game's own start at a later
// stage does (fn 0xA78C0, at 0xA7968): segment 0 alone for each stage before it.
void debug_skipped_routes(int stages) {
    for (int i = 0; i < stages; ++i) {
        wr<uint8_t>(0x002CB7B0 + uint32_t(i) * 16, 0);
        wr<uint8_t>(0x002CB7B1 + uint32_t(i) * 16, 0xFF);
    }
}
void debug_stage_start(Cpu& c) {
    const int s = debug_stage();
    // A new game (game state 0, fn 0x792B0: chapter and stage 0) sets up its stage with fn 0x791E0 (return address
    // 0x793EB), which also makes the stage after it the next one (0x2CB578 = stage + 1), and then goes on to play
    // (state 2). Instead, the game is sent to the end of chapter N-1 (state 8, its counter 0x2762F8 at 1): on the
    // next frame the game's own chapter change runs (chapter + 1; the stage becomes the next one, or the final
    // chapter's at chapter 5), then sets up that stage (state 1) and plays it -- as after clearing a chapter.
    if (s <= 0 || g_dbg_started.load() > 0 || rd<uint32_t>(c.esp) != 0x000793EBu || !g_dbg_pressing_seen.load()) return;
    if (s == 6) {
        // The ending only: as if the final chapter was just cleared -- game state 9 (fn 0x4F6C0, table 0x18C7C0) picks the
        // ending and plays it. Each chapter's route as the first one (the ending the game picks from them: Auto).
        wr<uint16_t>(0x0027A118, 5);
        wr<uint16_t>(0x002CB5AC, 5);
        for (int i = 0; i < 6; ++i) wr<uint8_t>(0x00276B58 + uint32_t(i), uint8_t(i));
        debug_skipped_routes(6);
        wr<uint32_t>(0x002764A4, 8);  // (+1 when this returns: state 9)
        g_dbg_started.fetch_add(1);
        std::fprintf(stderr, "[debug] stage selection: new game sent straight to the ending\n");
        return;
    }
    wr<uint16_t>(0x0027A118, uint16_t(s - 1));
    wr<uint16_t>(0x002CB5AC, uint16_t(s - 1));
    for (int i = 0; i < s; ++i) wr<uint8_t>(0x00276B58 + uint32_t(i), uint8_t(i));
    debug_skipped_routes(s);
    // Chapters 2-4: the stage's direction. The route choice after a chapter (fn 0x68AA0, table 0x1E1A58: {stage,
    // first path segment} per choice, two sets of three) sets the next stage, its first segment (0x279EA0, made the
    // segment 0x277134 when the chapter before ends) and its flag 0x279E90[stage] (segment 0, or for stage 3 not 0).
    // Reversed: the choice starting at segment 0; normal: the other one (stage 2 at 8, 3 at 8, 4 at 13).
    // (It was the other way around at first -- Harry: "it should be the other way around".)
    if (s >= 2 && s <= 4) {
        const char* e = std::getenv("HOTD3_DEBUG_REVERSED");
        const bool rev = e && !std::strcmp(e, "on");
        static const uint16_t kRevSeg[5] = {0, 0, 8, 8, 13};
        const uint16_t seg = rev ? 0 : kRevSeg[s];
        const bool flag = s == 3 ? seg != 0 : seg == 0;
        wr<uint16_t>(0x00279EA0, seg);
        wr<uint16_t>(0x00277134, seg);
        wr<uint8_t>(0x00279E90 + uint32_t(s), uint8_t(flag));
        std::fprintf(stderr, "[debug] stage selection: stage %d %s (segment %u)\n", s, rev ? "reversed" : "normal", unsigned(seg));
    }
    wr<uint32_t>(0x002762F8, 1);
    wr<uint32_t>(0x002764A4, 7);  // (+1 when this returns: state 8)
    g_dbg_started.fetch_add(1);
    std::fprintf(stderr, "[debug] stage selection: new game sent to the end of chapter %d (chapter %d next)\n", s - 1, s);
}
void debug_stage_tick(unsigned long vb) {
    const int s = debug_stage();
    if (s < 0 || g_dbg_return) return;
    static const int want = [] {
        const char* e = std::getenv("HOTD3_DEBUG_START_AS");
        const int v = e ? std::atoi(e) : 1;
        return v >= 1 && v <= 3 ? v : 1;
    }();
    static unsigned long first = 0;
    static bool out_seen[2] = {false, false}, gave_up = false, logged_end = false;
    if (!first) first = vb;
    int in = g_dbg_in.load();
    for (int p = 0; p < 2; ++p) {
        const bool now_in = player_in_game(p);
        if (!now_in) out_seen[p] = true;
        if (g_dbg_pressing && now_in && out_seen[p] && !(in & (1 << p)) && (want & (1 << p))) {
            in |= 1 << p;
            std::fprintf(stderr, "[debug] stage selection: player %d in the game\n", p + 1);
        }
    }
    g_dbg_in = in;
    // (The chosen chapter reached and playing: from here, the chapter counter moving on ends the run.)
    if (rd<int16_t>(0x002CB5AC) == s && rd<uint32_t>(0x002764A4) == 2) g_dbg_chapter_seen = true;
    if ((in & want) != want && !gave_up) {
        if (vb - first > 90 * 60) gave_up = true, std::fprintf(stderr, "[debug] stage selection: START presses gave up after 90 s\n");
        g_dbg_pressing = !gave_up;
        if (g_dbg_pressing) g_dbg_pressing_seen = true;
    } else {
        g_dbg_pressing = false;
    }
    // The chapter is over: the game leaves play (state 2) for the chapter's results (state 3 on), or the counter moved
    // on, or the ending (stage 6) began. (Harry: "at the results screen, end the game instantly".)
    static const bool keep_playing = [] {
        const char* e = std::getenv("HOTD3_DEBUG_STAGE_RETURN");
        return e && !std::strcmp(e, "off");
    }();
    if (!keep_playing && s < 6 && (g_dbg_started.load() > 0 || s == 0) && in && g_dbg_chapter_seen) {
        const int ch = rd<int16_t>(0x002CB5AC), st = rd<int16_t>(0x0027A118);
        const uint32_t gs = rd<uint32_t>(0x002764A4);
        if ((gs >= 3 || ch > s || st == 6) && !logged_end) {
            logged_end = true;
            std::fprintf(stderr, "[debug] stage selection: chapter %d over (game state %u, chapter %d, stage %d): back to the launcher\n", s, gs,
                         ch, st);
            g_dbg_return = true;
        }
    }
    // "Ending only": after the ending, back to the launcher as the rankings come up (Harry: "quit the game when it
    // loads the ranking display after the ending cutscene").
    static bool ending_seen = false;
    if (s == 6 && rd<int16_t>(0x0027A118) == 7) ending_seen = true;
    if (!keep_playing && s == 6 && ending_seen && gpu::pgraph::glb::ranking_screen() && !logged_end) {
        logged_end = true;
        std::fprintf(stderr, "[debug] stage selection: the ending is over (rankings): back to the launcher\n");
        g_dbg_return = true;
    }
}
}  // namespace

bool debug_start_pressed(int p) {
    if (!g_dbg_pressing || (g_dbg_in.load() & (1 << (p & 1)))) return false;
    static const int want = [] {
        const char* e = std::getenv("HOTD3_DEBUG_START_AS");
        const int v = e ? std::atoi(e) : 1;
        return v >= 1 && v <= 3 ? v : 1;
    }();
    if (!(want & (1 << (p & 1)))) return false;
    return g_vblanks.load(std::memory_order_relaxed) % 12 < 3;  // (a short press, five times a second)
}
bool debug_stage_return_due() { return g_dbg_return.load(); }

namespace {
// Debug mode: Stage Selection's Ending choice (HOTD3_DEBUG_ENDING 2-5). The ending starts in game state 9 (fn 0x4F6C0):
// it sets the stage to 7 and picks the ending, 0x276400 (2-5: the event table's ending scripts, list at EVTBL+0x1C;
// from the score, the players and the route taken in chapter 4, 0x276B5C), then calls fn 0xAA500 (return 0x4F82B).
// There the choice replaces the game's.
void debug_ending(Cpu& c) {
    if (rd<uint32_t>(c.esp) != 0x0004F82Bu) return;
    static const int want = [] {
        const char* e = std::getenv("HOTD3_DEBUG_ENDING");
        const int v = e ? std::atoi(e) : 0;
        return v >= 2 && v <= 5 ? v : 0;
    }();
    const int game = rd<int16_t>(0x00276400);
    if (want) wr<uint16_t>(0x00276400, uint16_t(want));
    std::fprintf(stderr, "[debug] ending: the game picked %d%s\n", game, want ? (", played " + std::to_string(want)).c_str() : "");
}
}  // namespace

static void model_lists_periodic(unsigned long vb);
void per_vblank() {
    const unsigned long vb = g_vblanks.fetch_add(1, std::memory_order_relaxed) + 1;
    track_people();
    game_outputs();
    cheats();
    remember_outputs();
    debug_stage_tick(vb);
    model_lists_periodic(vb);
    staff_credits::per_vblank();
    if (static const bool ta = std::getenv("HOTD3_TRACE_AMMO") != nullptr; ta) {
        static int last[2] = {-1, -1};
        for (int p = 0; p < 2; ++p) {
            const int a = rd<uint8_t>(kAmmo + uint32_t(p) * kPlayerStride);
            if (a != last[p]) std::fprintf(stderr, "[ammo] vblank %lu p%d %d\n", g_vblanks.load(), p + 1, a), last[p] = a;
        }
    }
    // HOTD3_TRACE_RELOAD=1 (dev: finding the reload animation): for 3 s after each reload press, every byte of
    // that player's data (0x22C bytes around the lives and shells) that changes, each vblank, with the shells.
    if (static const bool tr = std::getenv("HOTD3_TRACE_RELOAD") != nullptr; tr) {
        constexpr uint32_t kFrom = kLives - 0x100, kLen = kPlayerStride + 0x100;
        static std::vector<uint8_t> prev[2];
        static Uint64 seen[2] = {0, 0}, until[2] = {0, 0};
        const Uint64 now = SDL_GetTicksNS();
        for (int p = 0; p < 2; ++p) {
            const uint32_t base = kFrom + uint32_t(p) * kPlayerStride;
            const Uint64 r = io::input::last_reload_ns(p);
            if (r != seen[p]) {
                seen[p] = r;
                until[p] = now + 3'000'000'000ull;
                std::fprintf(stderr, "[reload] vblank %lu p%d press, shells %d\n", vb, p + 1, rd<uint8_t>(kAmmo + uint32_t(p) * kPlayerStride));
                prev[p].clear();
            }
            if (now > until[p]) continue;
            std::vector<uint8_t> cur(kLen);
            for (uint32_t i = 0; i < kLen; ++i) cur[i] = rd<uint8_t>(base + i);
            if (prev[p].size() == kLen) {
                std::string line;
                for (uint32_t i = 0; i < kLen; ++i)
                    if (cur[i] != prev[p][i]) {
                        char b[40];
                        std::snprintf(b, sizeof b, " %06X:%u>%u", base + i, prev[p][i], cur[i]);
                        line += b;
                    }
                if (!line.empty()) std::fprintf(stderr, "[reload] vblank %lu p%d shells %d%s\n", vb, p + 1, rd<uint8_t>(kAmmo + uint32_t(p) * kPlayerStride), line.c_str());
            }
            prev[p] = std::move(cur);
        }
    }
    // Reloading: the reload mark (an X in the gun mark's ring), as the home versions show it, while the game's
    // reload (pump) animation plays: the player's reload flag (kReloading), 1 for its 22 frames, with a full gun too.
    // (It used to follow the reload press until the shells were back, at least 250 ms: Harry, "almost as if it is
    // on a timer".)
    for (int p = 0; p < 2; ++p) {
        // (Only in play, shells up: a reload press on the route choice screen showed the X mark -- Harry, "you
        // should only be able to see the reloading crosshair when you are actually in game".)
        const bool reloading = player_in_game(p) && gpu::pgraph::glb::shells_shown(p) && !gpu::pgraph::glb::choice_screen() &&
                               rd<uint8_t>(kReloading + uint32_t(p) * kPlayerStride) != 0;
        // (Also while the RESCUE! popup is up: no shooting until it goes.)
        gpu::crosshair::set_reload(p, reloading || (player_in_game(p) && gpu::pgraph::glb::rescue_shown()));
    }
    // HOTD3_RAM_POKE=ADDR=VAL@VBLANK,... (hex address, decimal value): write a guest byte at that
    // vblank, or every vblank from it with @VBLANK+ (dev: finding variables).
    struct Poke { uint32_t addr; uint8_t val; unsigned long from; bool keep; };
    static const std::vector<Poke> pokes = [] {
        std::vector<Poke> v;
        if (const char* e = std::getenv("HOTD3_RAM_POKE"))
            for (const char* p = e; *p;) {
                char* end;
                Poke k{uint32_t(std::strtoul(p, &end, 16)), 0, 0, false};
                if (*end == '=') k.val = uint8_t(std::strtoul(end + 1, &end, 10));
                if (*end == '@') k.from = std::strtoul(end + 1, &end, 10);
                if (*end == '+') k.keep = true, ++end;
                v.push_back(k);
                p = *end ? end + 1 : end;
            }
        return v;
    }();
    for (const Poke& k : pokes)
        if (vb == k.from || (k.keep && vb > k.from)) wr<uint8_t>(k.addr, k.val);
    // HOTD3_RAM_WATCH=ADDR,ADDR,... (hex): log changes of those guest bytes per vblank (dev).
    static const std::vector<uint32_t> watch = hex_list("HOTD3_RAM_WATCH");
    static std::vector<int> last(watch.size(), -1);
    for (size_t i = 0; i < watch.size(); ++i)
        if (const int b = rd<uint8_t>(watch[i]); b != last[i]) {
            std::fprintf(stderr, "[watch] vblank %lu %#x: %d -> %d\n", vb, watch[i], last[i], b);
            last[i] = b;
        }
    // HOTD3_RAM_HASH=N (netplay determinism work): every N vblanks, a hash of guest RAM in the log, per
    // 4 MiB block, to compare two runs and find the first frame (and region) where they differ.
    if (static const long hash_every = std::getenv("HOTD3_RAM_HASH") ? std::atol(std::getenv("HOTD3_RAM_HASH")) : 0;
        hash_every > 0 && vb % static_cast<unsigned long>(hash_every) == 0) {
        std::string line = "[det] vblank " + std::to_string(vb) + ":";
        for (uint32_t blk = 0; blk < mem::kRamSize; blk += 4u << 20) {
            uint64_t h = 1469598103934665603ull;
            for (uint32_t pg = blk; pg < blk + (4u << 20); pg += 4096) {
                if (det::gpu_page(pg >> 12)) continue;  // (render targets: renderer-dependent)
                const auto* w = reinterpret_cast<const uint64_t*>(host_ptr(pg));
                for (size_t i = 0; i < 512; ++i) h = (h ^ w[i]) * 1099511628211ull;
            }
            char b[24];
            std::snprintf(b, sizeof b, " %08x", uint32_t(h ^ (h >> 32)));
            line += b;
        }
        std::fprintf(stderr, "%s\n", line.c_str());
    }
    // HOTD3_RAM_DUMP=N,N,...: save guest RAM (first HOTD3_RAM_DUMP_MB MiB, default 16) at those
    // vblanks to work/ramdump/N.bin (dev: diff two dumps to find a variable).
    static const char* dump = std::getenv("HOTD3_RAM_DUMP");
    if (dump)
        for (const char* p = dump; *p;) {
            char* end;
            const unsigned long n = std::strtoul(p, &end, 10);
            if (n == vb) {
                std::filesystem::create_directories("work/ramdump");
                if (std::FILE* f = std::fopen(("work/ramdump/" + std::to_string(n) + ".bin").c_str(), "wb")) {
                    const char* mb = std::getenv("HOTD3_RAM_DUMP_MB");
                    std::fwrite(host_ptr(0), 1, size_t(mb ? std::atoi(mb) : 16) << 20, f);
                    std::fclose(f);
                }
                if (std::FILE* f = std::fopen(("work/ramdump/" + std::to_string(n) + ".gpu").c_str(), "wb")) {  // (render-target pages)
                    for (uint32_t pg = 0; pg < (mem::kRamSize >> 12); ++pg) std::fputc(det::gpu_page(pg) ? 1 : 0, f);
                    std::fclose(f);
                }
            }
            p = *end ? end + 1 : end;
        }
}

// The game's own copy loops, done natively: the loader decompresses with them, a byte at a time,
// which recompiled (a memory access and a loop check per byte) took tens of milliseconds a load
// and froze the game over screen. Same results as the game's code: registers, overlap and all.
// HOTD3_NATIVE_COPY=0: off.
// fn_00119070(dst, dst_size, src, src_size): the loader's one-shot inflate (raw deflate, Mark Adler's
// inflate.c: all state on its stack, output through a flush that fails past dst_size). Recompiled it
// took 30-50 ms a load (the game over screen's remaining freeze); done natively here with miniz.
// The first calls run both ways and compare (any difference: native off for the session, logged);
// a stream miniz can't decode, or that doesn't fit, runs the game's code. HOTD3_NATIVE_INFLATE=0: off.
static thread_local bool t_inflate_bypass = false;
static bool native_inflate(Cpu& c) {
    static const bool on = !(std::getenv("HOTD3_NATIVE_INFLATE") && !std::strcmp(std::getenv("HOTD3_NATIVE_INFLATE"), "0"));
    static std::atomic<int> verified{0};
    static std::atomic<bool> broken{false};
    constexpr int kVerify = 24;
    if (t_inflate_bypass || !on || broken.load()) return false;
    const uint32_t dst = rd<uint32_t>(c.esp + 4), dst_size = rd<uint32_t>(c.esp + 8);
    const uint32_t src = rd<uint32_t>(c.esp + 12), src_size = rd<uint32_t>(c.esp + 16);
    if (uint64_t(dst) + dst_size > mem::kRamSize || uint64_t(src) + src_size > mem::kRamSize) return false;
    std::vector<uint8_t> out(dst_size);
    size_t n = dst_size ? tinfl_decompress_mem_to_mem(out.data(), dst_size, host_ptr(src), src_size, 0) : 0;
    if (dst_size && n == TINFL_DECOMPRESS_MEM_TO_MEM_FAILED)  // (in case it has a zlib header after all)
        n = tinfl_decompress_mem_to_mem(out.data(), dst_size, host_ptr(src), src_size, TINFL_FLAG_PARSE_ZLIB_HEADER);
    const bool ok = dst_size && n != TINFL_DECOMPRESS_MEM_TO_MEM_FAILED;
    GuestFunc game = lookup_function(0x00119070);
    auto run_game = [&] { t_inflate_bypass = true; game(c); t_inflate_bypass = false; };  // (does its own ret)
    if (verified.load() < kVerify) {
        std::vector<uint8_t> before(host_ptr(dst), host_ptr(dst) + dst_size);
        run_game();
        if (!ok) {  // (nothing to compare: the game's result stands)
            static std::atomic<int> logged{0};
            if (logged++ < 3) std::fprintf(stderr, "[inflate] miniz couldn't decode a stream the game's code returned %u for\n", c.eax);
            return true;
        }
        const bool same = c.eax == 0 && std::memcmp(host_ptr(dst), out.data(), n) == 0 &&
                          std::memcmp(host_ptr(dst) + n, before.data() + n, dst_size - n) == 0;
        if (!same) {
            broken = true;
            std::fprintf(stderr, "[inflate] native result differs (game returned %u, %u of %u bytes): native inflate off\n", c.eax, unsigned(n), dst_size);
        } else if (++verified == kVerify) {
            std::fprintf(stderr, "[inflate] native inflate matched the game's %d times: native from now on\n", kVerify);
        }
        return true;
    }
    if (!ok) { run_game(); return true; }
    std::memcpy(host_ptr(dst), out.data(), n);
    c.eax = 0;
    c.esp += 4;
    return true;
}

// A guest address that lands in RAM through one of its mirrors (n bytes from it).
static bool in_ram(uint32_t a, uint32_t n) {
    for (const uint32_t m : mem::kRamMirrors)
        if (a >= m && uint64_t(a - m) + n <= mem::kRamSize) return true;
    return false;
}

// The heap free (heap, flags, block): a block (or heap) pointer outside RAM is refused, as the
// real heap would fail it, instead of the read of its header taking the game down. Seen once on
// the way into Chapter 4 (block a9680000); logged with the guest return addresses for a trace.
// Chapter 4 crash hunt: the chapter's model table (32-byte slots from 0x27AAD0: +0x18 entry count,
// +0x1C entries of 0x18 bytes, models at +4 and +8) still held a model whose memory had been reused,
// found when Chapter 3 unloaded. A heap free of a block that a table entry still points into is
// logged with who freed it (the free itself goes ahead, as the game asked).
static std::atomic<int> g_list_busy[78];  // (a list inside its own unload or resize: its frees are expected)
static void check_live_model_free(Cpu& c, uint32_t block) {
    if (!in_ram(block - 0x10, 0x10)) return;
    const uint32_t size = (rd<uint8_t>(block - 0x10 + 5) & 0x08) ? 0x00100000u : uint32_t(rd<uint16_t>(block - 0x10)) * 8u;
    // (the chapter unload's own frees, 0xB0170: from 0xB01CE/0xB01E7 and the entry list at 0xB0241)
    for (uint32_t sp = c.esp; sp < c.esp + 0x100 && in_ram(sp, 4); sp += 4) {
        const uint32_t v = rd<uint32_t>(sp);
        if (v == 0x000b01d3 || v == 0x000b01ec || v == 0x000b0246 ||  // (and the loader's tidy, 0xAF7A0)
            v == 0x000af8dd || v == 0x000af8f6 || v == 0x000af956 || v == 0x000af8b8 || v == 0x000afa1f)
            return;
    }
    static std::atomic<int> logged{0};
    for (uint32_t idx = 0; idx < 78; ++idx) {
        const uint32_t slot = 0x27AAD0u + idx * 32;
        const uint32_t cnt = rd<uint32_t>(slot + 0x18), arr = rd<uint32_t>(slot + 0x1C);
        if (!arr || cnt == 0 || cnt > 4096 || !in_ram(arr, cnt * 0x18) || g_list_busy[idx].load(std::memory_order_relaxed)) continue;
        const bool arr_freed = arr >= block && arr < block + size;
        for (uint32_t i = 0; i < cnt; ++i)
            for (const uint32_t off : {4u, 8u}) {
                const uint32_t m = rd<uint32_t>(arr + i * 0x18 + off);
                if (!(arr_freed || (m && m >= block && m < block + size))) continue;
                if (logged.fetch_add(1, std::memory_order_relaxed) >= 24) return;
                std::string chain;
                int n = 0;
                for (uint32_t sp = c.esp; sp < c.esp + 0x800 && n < 14 && in_ram(sp, 4); sp += 4) {
                    const uint32_t v = rd<uint32_t>(sp);
                    if (v < 0x00011000 || v >= 0x00170000) continue;
                    char b[16];
                    std::snprintf(b, sizeof b, " %08x", v);
                    chain += b;
                    ++n;
                }
                std::fprintf(stderr, "[heap] %.1f s: free of block %08x (%u bytes) while model slot %u entry %u+%u still uses it (%08x%s); thread %08x; stack:%s\n",
                             log::uptime(), block, size, idx, i, off, m, arr_freed ? ", the entry list itself" : "",
                             kernel::ps::current_kthread(), chain.c_str());
                if (arr_freed) return;
            }
    }
}

static bool guarded_heap_free(Cpu& c) {
    const uint32_t heap = rd<uint32_t>(c.esp + 4), block = rd<uint32_t>(c.esp + 12);
    if (block) check_live_model_free(c, block);
    if (block == 0 || (in_ram(block - 0x10, 0x10) && in_ram(heap, 0x600))) return false;
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
        char chain[160] = "";
        int n = 0;
        size_t at = 0;
        for (uint32_t sp = c.esp; sp < c.esp + 0x400 && n < 8 && in_ram(sp, 4); sp += 4) {
            const uint32_t v = rd<uint32_t>(sp);
            if (v < 0x00011000 || v >= 0x00170000) continue;  // return addresses into the game's code
            at += std::snprintf(chain + at, sizeof chain - at, " %08x", v);
            ++n;
        }
        std::fprintf(stderr, "[heap] free of a pointer outside RAM refused: heap %08x block %08x thread %08x; stack:%s\n",
                     heap, block, kernel::ps::current_kthread(), chain);
    }
    c.eax &= 0xFFFFFF00u;  // FALSE
    c.esp += 16;            // ret 0x0C
    return true;
}

// The Chapter 4 crash (twice on the way out of Chapter 3, after its boss's ending scene was skipped): when the
// chapter's model lists were unloaded (0xB0610 -> 0xB0170, with the loader idle), an entry of a list pointed
// at memory that no longer held a model (once a child node with a mesh pointer of 0x09000000, once a node
// full of random data), and the texture release pass (0x10B000) followed it. 
// The cause, from the record below (the third log): the loader thread shrank an enemy type's list from 2
// entries to 1 (0xAF7A0) while the main thread, which outranks it and cuts in whenever it wakes, was removing
// enemies. The shrink copies the entries in use to a new list, then frees the models of the ones not in use;
// an enemy that gave its entry back between those two steps had it both kept (in the new list, still marked
// as its own) and freed. A second later the kept model's memory held something else. On the console the
// loader gets to such a job long after the scene change that asks for it; here loads are instant, so it lands
// in the very frames the enemies are removed (sooner still after a skipped scene).
// The fix: the loader's resize and unload of a list run at the top priority, so the main thread can't cut in
// (set_current_priority in model_list_call). Kept as well:
//  - every model of a list is checked before the list is unloaded, and a broken one is left out (logged,
//    its entry cleared: a small leak instead of a crash, a hang, or frees of junk pointers);
//  - the lists are also checked twice a second while the loader is idle, so the log says when one broke;
//  - the last few hundred things done to the lists (jobs posted, list resizes, unloads, frees of a block a
//    list still uses) are kept and written out with the first findings.
// The lists: 78 slots of 32 bytes from 0x27AAD0 (+0 flags, +0x14 wanted entries, +0x18 entries, +0x1C the
// entries, 0x18 bytes each: +0 in use, +4 and +8 models, +0xC..+0x14 other data). A model is a tree of nodes
// (+0x94 mesh count, +0x98 up to 28 mesh pointers, +0x108 first child, +0x10C next sibling); a mesh has a
// count at +0x24 and its items at +0x28.
constexpr uint32_t kModelSlots = 0x0027AAD0u, kModelSlotCount = 78;
static std::mutex g_mlog_mu;
static std::deque<std::string> g_mlog;
static void mlog(const char* fmt, ...) {
    char b[400];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    char line[460];
    std::snprintf(line, sizeof line, "%.2f s thread %08x: %s", log::uptime(), kernel::ps::current_kthread(), b);
    static const bool live = std::getenv("HOTD3_MODEL_LIST_LOG") != nullptr;  // (dev: every line as it happens)
    if (live) std::fprintf(stderr, "[models] %s\n", line);
    std::lock_guard<std::mutex> lk(g_mlog_mu);
    g_mlog.emplace_back(line);
    if (g_mlog.size() > 1200) g_mlog.pop_front();
}
static void mlog_dump() {
    static std::atomic<int> dumps{0};
    if (dumps++ >= 2) return;
    std::lock_guard<std::mutex> lk(g_mlog_mu);
    std::fprintf(stderr, "[models] the last %zu things done to the model lists:\n", g_mlog.size());
    for (const std::string& l : g_mlog) std::fprintf(stderr, "[models]   %s\n", l.c_str());
    g_mlog.clear();
}
static std::string callers(const Cpu& c, int most) {
    std::string chain;
    int n = 0;
    for (uint32_t sp = c.esp; sp < c.esp + 0x1400 && n < most && in_ram(sp, 4); sp += 4) {
        const uint32_t v = rd<uint32_t>(sp);
        if (v < 0x00011000 || v >= 0x00170000) continue;
        char b[16];
        std::snprintf(b, sizeof b, " %08x", v);
        chain += b;
        ++n;
    }
    return chain;
}
static std::string words(uint32_t a, int n) {
    std::string s;
    for (int i = 0; i < n; ++i) {
        char b[16];
        if (in_ram(a + 4 * uint32_t(i), 4)) std::snprintf(b, sizeof b, " %08x", rd<uint32_t>(a + 4 * uint32_t(i)));
        else std::snprintf(b, sizeof b, " --------");
        s += b;
    }
    return s;
}
// Empty if the model at `node` (and its children) looks like one; else what is wrong with it.
static std::string model_fault(uint32_t node, int depth, int& budget) {
    char b[200];
    for (; node; ) {
        if (--budget < 0 || depth > 64) return {};  // (too big to check: taken as fine)
        if (!in_ram(node, 0x110) || node < 0x10000) {
            std::snprintf(b, sizeof b, "node %08x is outside RAM", node);
            return b;
        }
        const uint32_t n = rd<uint32_t>(node + 0x94);
        if (n > 28) {
            std::snprintf(b, sizeof b, "node %08x has a mesh count of %u; its start:%s; from +0x90:%s", node, n, words(node, 6).c_str(),
                          words(node + 0x90, 8).c_str());
            return b;
        }
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t m = rd<uint32_t>(node + 0x98 + 4 * i);
            if (!m) continue;
            bool bad = !in_ram(m, 0x2C) || m < 0x10000;
            if (!bad) {
                const uint32_t k = rd<uint32_t>(m + 0x24), items = rd<uint32_t>(m + 0x28);
                bad = int32_t(k) > 0 && (k > 100000 || !in_ram(items, 0xE8) || items < 0x10000);
            }
            if (bad) {
                std::snprintf(b, sizeof b, "node %08x (depth %d) mesh %u of %u is %08x; the node's start:%s; from +0x90:%s", node, depth, i, n, m,
                              words(node, 6).c_str(), words(node + 0x90, 10).c_str());
                return b;
            }
        }
        if (const uint32_t child = rd<uint32_t>(node + 0x108)) {
            std::string f = model_fault(child, depth + 1, budget);
            if (!f.empty()) return f;
        }
        if (depth == 0) break;  // (the top node's sibling link isn't walked by the game either)
        node = rd<uint32_t>(node + 0x10C);
    }
    return {};
}
struct ModelFault { uint32_t slot, entry, off, model; std::string what; };
static std::vector<ModelFault> slot_faults(uint32_t idx) {
    std::vector<ModelFault> out;
    const uint32_t slot = kModelSlots + idx * 32;
    const uint32_t cnt = rd<uint32_t>(slot + 0x18), arr = rd<uint32_t>(slot + 0x1C);
    if (!arr || int32_t(cnt) <= 0) return out;
    if (cnt > 4096 || !in_ram(arr, cnt * 0x18) || arr < 0x10000) {
        char b[96];
        std::snprintf(b, sizeof b, "the entry list itself: %u entries at %08x", cnt, arr);
        out.push_back({idx, 0, 0, arr, b});
        return out;
    }
    for (uint32_t i = 0; i < cnt; ++i)
        for (const uint32_t off : {4u, 8u}) {
            const uint32_t m = rd<uint32_t>(arr + i * 0x18 + off);
            if (!m) continue;
            int budget = 20000;
            std::string f = model_fault(m, 0, budget);
            if (!f.empty()) out.push_back({idx, i, off, m, std::move(f)});
        }
    return out;
}
static std::string slot_line(uint32_t idx) {
    const uint32_t slot = kModelSlots + idx * 32;
    char b[160];
    std::snprintf(b, sizeof b, "list %u (flags %08x, wants %u, has %u at %08x)", idx, rd<uint32_t>(slot), rd<uint32_t>(slot + 0x14),
                  rd<uint32_t>(slot + 0x18), rd<uint32_t>(slot + 0x1C));
    return b;
}
static void report_fault(const char* when, const ModelFault& f) {
    const uint32_t arr = rd<uint32_t>(kModelSlots + f.slot * 32 + 0x1C);
    std::fprintf(stderr, "[models] %.1f s, %s: %s entry %u+%u, model %08x: %s; the entry:%s; before the model:%s\n", log::uptime(), when,
                 slot_line(f.slot).c_str(), f.entry, f.off, f.model, f.what.c_str(), words(arr + f.entry * 0x18, 6).c_str(),
                 words(f.model - 0x10, 4).c_str());
}
// Twice a second, with the loader idle (its job count at 0x2CBF48+0xD000): a fault seen on two checks running
// is reported once (the first could be a list caught half way through a change).
static void model_lists_periodic(unsigned long vb) {
    if (vb % 30 != 0) return;
    static std::vector<uint64_t> last, told;
    std::vector<uint64_t> now;
    if (rd<uint32_t>(0x002CBF48u + 0xD000u) == 0) {
        for (uint32_t idx = 0; idx < kModelSlotCount; ++idx)
            for (const ModelFault& f : slot_faults(idx)) {
                const uint64_t key = uint64_t(f.model) << 32 | (f.slot << 20 | f.entry << 4 | f.off);
                now.push_back(key);
                if (std::find(last.begin(), last.end(), key) == last.end()) continue;
                if (std::find(told.begin(), told.end(), key) != told.end() || told.size() >= 12) continue;
                told.push_back(key);
                report_fault("found by the regular check", f);
                mlog("the regular check found list %u entry %u+%u model %08x broken", f.slot, f.entry, f.off, f.model);
                mlog_dump();
            }
    }
    last.swap(now);
}

static thread_local uint32_t t_model_list_bypass = 0;  // (the entry whose own code this thread is being sent on to)
static bool model_list_call(Cpu& c, uint32_t entry) {
    if (t_model_list_bypass == entry) {
        t_model_list_bypass = 0;
        return false;
    }
    const uint32_t self = c.ecx;
    if (entry == 0x000b02e0) {  // the unload job: its "no entry in use" check and the unload it leads to, as one
        static const bool boost = !(std::getenv("HOTD3_MODEL_LIST_BOOST") && !std::strcmp(std::getenv("HOTD3_MODEL_LIST_BOOST"), "0"));
        const int was = boost ? kernel::ps::set_current_priority(15) : 0;
        if (const uint32_t job = rd<uint32_t>(c.esp + 4); in_ram(job, 8) && rd<uint32_t>(job + 4) < kModelSlotCount)
            mlog("unload job starts on %s", slot_line(rd<uint32_t>(job + 4)).c_str());
        t_model_list_bypass = entry;
        lookup_function(entry)(c);
        if (was) kernel::ps::set_current_priority(was);
        return true;
    }
    if (entry == 0x000b0170) {  // unload a list (this, list index)
        const uint32_t idx = rd<uint32_t>(c.esp + 4);
        if (idx < kModelSlotCount) {
            const uint32_t slot = kModelSlots + idx * 32;
            if (rd<uint32_t>(slot + 0x1C)) mlog("unload of %s from%s", slot_line(idx).c_str(), callers(c, 4).c_str());
            const std::vector<ModelFault> faults = slot_faults(idx);
            for (const ModelFault& f : faults) {
                report_fault("as its list is unloaded (left out of the unload)", f);
                if (f.what.rfind("the entry list itself", 0) == 0) {
                    wr<uint32_t>(slot + 0x18, 0);
                    wr<uint32_t>(slot + 0x1C, 0);
                } else {  // (the whole entry: its other data went the same way as its models)
                    for (const uint32_t off : {4u, 8u, 0xCu, 0x10u, 0x14u}) wr<uint32_t>(rd<uint32_t>(slot + 0x1C) + f.entry * 0x18 + off, 0);
                }
            }
            if (!faults.empty()) mlog_dump();
        }
    } else {  // 0xAF7A0: the loader resizes the list its object points at
        const uint32_t slot = rd<uint32_t>(self + 0x10);
        const uint32_t idx = (slot - kModelSlots) / 32;
        if (idx < kModelSlotCount) mlog("resize of %s", slot_line(idx).c_str());
    }
    const uint32_t list = entry == 0x000b0170 ? rd<uint32_t>(c.esp + 4) : (rd<uint32_t>(self + 0x10) - kModelSlots) / 32;
    if (list < kModelSlotCount) ++g_list_busy[list];
    // Not to be cut into by the main thread (see above): the top priority for the length of the call.
    static const bool boost = !(std::getenv("HOTD3_MODEL_LIST_BOOST") && !std::strcmp(std::getenv("HOTD3_MODEL_LIST_BOOST"), "0"));
    const int was = boost ? kernel::ps::set_current_priority(15) : 0;
    t_model_list_bypass = entry;
    lookup_function(entry)(c);  // (does its own ret)
    if (list < kModelSlotCount) --g_list_busy[list];
    if (entry == 0x000af7a0 && list < kModelSlotCount) {
        mlog("  resized: %s, result %u", slot_line(list).c_str(), c.eax & 0xFF);
        // (the proof the fix holds: nothing kept by a resize is broken or listed twice straight after it)
        const uint32_t slot = kModelSlots + list * 32, cnt = rd<uint32_t>(slot + 0x18), arr = rd<uint32_t>(slot + 0x1C);
        bool told = false;
        for (const ModelFault& f : slot_faults(list)) {
            report_fault("straight after its list was resized", f);
            told = true;
        }
        if (arr && cnt <= 4096 && in_ram(arr, cnt * 0x18))
            for (uint32_t i = 0; i < cnt; ++i)
                for (uint32_t j = i + 1; j < cnt; ++j)
                    if (const uint32_t m = rd<uint32_t>(arr + i * 0x18 + 4); m && m == rd<uint32_t>(arr + j * 0x18 + 4)) {
                        std::fprintf(stderr, "[models] %.1f s: after a resize, %s lists model %08x twice (entries %u and %u)\n", log::uptime(),
                                     slot_line(list).c_str(), m, i, j);
                        told = true;
                    }
        if (told) mlog_dump();
    }
    if (was) kernel::ps::set_current_priority(was);
    return true;
}
// (guest_hook) the other things done to the lists, for the record above.
static void model_list_event(Cpu& c, uint32_t entry) {
    switch (entry) {
        case 0x0007a1d0: {  // a loader job is posted (type, what, parameter, flag)
            const uint32_t type = rd<uint32_t>(c.esp + 4), what = rd<uint32_t>(c.esp + 8), param = rd<uint32_t>(c.esp + 12);
            mlog("job posted: type %u, %s (%u), parameter %08x, %u waiting; from%s", type, what == 1 ? "load" : what == 2 ? "unload" : "update",
                 what, param, rd<uint32_t>(c.ecx + 0xD000), callers(c, 5).c_str());
            return;
        }
        case 0x0007a100:
            mlog("all waiting jobs dropped (%u waiting); from%s", rd<uint32_t>(c.ecx + 0xD000), callers(c, 4).c_str());
            return;
        case 0x000af5e0: {  // (list index, wanted entries)
            const uint32_t idx = rd<uint32_t>(c.esp + 4), want = rd<uint32_t>(c.esp + 8);
            if (idx < kModelSlotCount && rd<uint32_t>(kModelSlots + idx * 32 + 0x14) != want)
                mlog("list %u: wanted entries %u -> %u; from%s", idx, rd<uint32_t>(kModelSlots + idx * 32 + 0x14), want, callers(c, 3).c_str());
            return;
        }
        case 0x000b0e80: case 0x000b0c40: case 0x000b02e0: {  // the loader's update / load / unload job for a list, one step
            if (rd<uint32_t>(c.ecx) != 0) return;  // (a later step of one already started)
            const uint32_t job = rd<uint32_t>(c.esp + 4);
            const uint32_t idx = in_ram(job, 8) ? rd<uint32_t>(job + 4) : ~0u;
            mlog("%s job starts on %s", entry == 0x000b0e80 ? "update" : entry == 0x000b0c40 ? "load" : "unload",
                 idx < kModelSlotCount ? slot_line(idx).c_str() : "list ?");
            return;
        }
    }
}

// "Show the gun" (issue #24: the shotgun on screen during play, as the home versions show it with a gamepad).
// fn 0x118B0 (player) tells the game what kind of controller a player has: in the arcade game it only returns 2,
// a light gun. The gun view's update (the object with vtable 0x191908, one per player; it calls from 0x956C7,
// return 0x956CC) keeps the gun up -- +2 "raised", its height +0x10 eased up to -1.7 -- only for kind 0 or through
// the reload's pump; for any other kind it clears "raised" once the pump is over, and the gun sinks to -3.7 and is
// hidden. The Xbox version has the same code and a real answer here: the gun shows with a gamepad, not with a light
// gun. With the setting on, that one caller is told 0; every other caller still gets 2.
static void instant_reload(uint32_t gun);
static bool cheat_instant_reload();
static bool gun_pump_reshaped();
static bool gun_kind(Cpu& c) {
    static const bool show = [] { const char* e = std::getenv("HOTD3_SHOW_GUN"); return e && !std::strcmp(e, "1"); }();
    const bool view = show && rd<uint32_t>(c.esp) == 0x000956CCu;
    if (view) {
        static bool said = false;
        if (!said) std::fprintf(stderr, "[game] show the gun: the gun view is told the player uses a gamepad\n");
        said = true;
        // (The gun swings to its middle-of-the-screen pose while it reloads, as the game does it for a gamepad. It
        // was kept following the aim for a while, and the pump's last frames cut: both made the pump look wrong --
        // Harry: "the reloading doesnt look normal". Only the Instant Reload cheat keeps the gun still.)
        if (cheat_instant_reload()) wr<uint8_t>(c.esi + 5, 0);
    }
    if (rd<uint32_t>(c.esp) == 0x000956CCu) instant_reload(c.esi);
    c.eax = view ? 0u : 2u;
    c.esp += 4;
    return true;
}

// Show the gun: the gun's pose follows the player's aim. While the aim is off the screen (a reload) the game
// aims the gun at 0,0 instead, which made it jump for a frame (Harry: "it still moves up for one frame"). Keep
// the last pose from an aim on the screen until the aim is back.
static void gun_pose(Cpu& c) {
    static const bool show = [] { const char* e = std::getenv("HOTD3_SHOW_GUN"); return e && !std::strcmp(e, "1"); }();
    if (!show || rd<uint32_t>(c.esp) != 0x00095A09u) return;
    const uint32_t gun = c.esi;
    const int p = int8_t(rd<uint8_t>(gun));
    if (p < 0 || p > 1) return;
    static const bool trace = std::getenv("HOTD3_TRACE_GUN") != nullptr;
    if (trace && p == 0) {
        auto f = [](uint32_t a) { float v; uint32_t u = rd<uint32_t>(a); std::memcpy(&v, &u, 4); return v; };
        const uint32_t an = rd<uint32_t>(gun + 0xA0);
        std::fprintf(stderr, "[gun] f=%u raised=%u vis=%u rel=%u r5=%u h=%.2f t=%.1f/%.1f aim=%.1f,%.1f kick=%.2f on=%u pos=%.2f,%.2f,%.2f\n",
                     rd<uint32_t>(0x00279F88u), rd<uint8_t>(gun + 2), rd<uint8_t>(gun + 3), rd<uint8_t>(gun + 4), rd<uint8_t>(gun + 5),
                     f(gun + 0x10), an ? f(an + 0x18) : -1.f, an ? f(an + 0x1C) : -1.f, f(gun + 0x54), f(gun + 0x58), f(gun + 0x48),
                     rd<uint8_t>(0x002CB5E0u + uint32_t(p) * 0x34u + 0x10u), f(gun + 0x0C), f(gun + 0x10), f(gun + 0x14));
    }
    static uint32_t good[2][4];  // the pose's two numbers and the gun's eased aim
    static bool have[2] = {false, false};
    if (!cheat_instant_reload()) return;  // (the still gun only)
    const bool on_screen = rd<uint8_t>(0x002CB5E0u + uint32_t(p) * 0x34u + 0x10u) != 0;
    if (on_screen) {
        good[p][0] = rd<uint32_t>(c.esp + 4);
        good[p][1] = rd<uint32_t>(c.esp + 8);
        good[p][2] = rd<uint32_t>(gun + 0x54);
        good[p][3] = rd<uint32_t>(gun + 0x58);
        have[p] = true;
    } else if (have[p]) {
        wr<uint32_t>(c.esp + 4, good[p][0]);
        wr<uint32_t>(c.esp + 8, good[p][1]);
        wr<uint32_t>(gun + 0x54, good[p][2]);
        wr<uint32_t>(gun + 0x58, good[p][3]);
    }
}

// Show the gun: a reload is drawn with other models than the gun at rest -- an animated hand and gun (the pump),
// rolled over further every frame, and moved by an extra (-1.0, -1.7, -2.4) eased in and out. The arcade only
// shows the gun for those 21 frames, rising into view, so nothing joins the two up: with the gun always shown it
// jumps to another place when the reload starts and back when it ends (Harry: "the gun moves up, then back down
// after reloading"; "the gun still goes up by one frame"). With the Instant Reload cheat a reloading gun is
// drawn as the gun at rest: the extra move is left out, and for the length of its drawing the gun says it isn't
// reloading. Without the cheat the pump is drawn as the game draws it.
// (Tried for a pump without the jump: with the extra move held at its full size all through, the pumping gun
// is below the screen -- the game only shows it while that move eases in and out.)
static bool cheat_instant_reload() {
    static const bool on = [] { const char* e = std::getenv("HOTD3_CHEAT_INSTANT_RELOAD"); return e && *e && std::strcmp(e, "0") != 0; }();
    return on;
}
// (The still gun belongs to the Instant Reload cheat -- Harry: "keep it in as a cheat". Without the cheat the pump
// animation plays.)
static bool gun_still() { return cheat_instant_reload(); }
// Instant Reload (cheat): a reload is the 21 frames of the pump animation, with the shells put back at frame 6 and
// the player free to fire again at the end. Called at the start of each update of a gun view: a reload under way
// has its clock put forward -- to frame 6 first, where the game's own code refills the shotgun and plays the pump
// sound, and to the end on the next frame. So a reload takes two frames, all of them the game's own steps.
static void instant_reload(uint32_t gun) {
    if (!cheat_instant_reload() || rd<uint8_t>(gun + 4) != 1) return;
    const uint32_t a = rd<uint32_t>(gun + 0xA0), b = rd<uint32_t>(gun + 0xA4);
    if (!a || !b) return;
    if (!rd<uint8_t>(gun + 6)) {
        float t; uint32_t u = rd<uint32_t>(a + 0x18);
        std::memcpy(&t, &u, 4);
        if (t < 6.0f) { wr<uint32_t>(a + 0x18, 0x40C00000u); wr<uint32_t>(b + 0x18, 0x40C00000u); }
    } else {
        wr<uint32_t>(a + 0x18, rd<uint32_t>(a + 0x1C));
        wr<uint32_t>(b + 0x18, rd<uint32_t>(b + 0x1C));
    }
}
// Show the gun, without the Instant Reload cheat: the pump, put right after the Xbox version (Harry's video of it:
// the gun rises from where it rests, is pumped held at a slant, then turns level and sinks back to rest).
// The animated gun on its own goes from the resting gun's place up to standing on end (by step 3), is pumped, and
// swings back down to the resting gun's place over the last five steps. On top of that the game rolls it over,
// which lays it at a slant for the pump, and shifts it sideways by up to 1.1. The Xbox code runs all of this on a
// 45 step clock: shift and roll both ease in over 20 steps, hold to 30 and ease out by 45, so the pump starts and
// ends as the gun at rest. The arcade cut the clock to 21 steps: it squeezed the shift (in by 7, out from 15 to
// 20) but left the roll on the 45 step timeline, where it only ever grows -- a third of the way over in the middle
// of the pump, and at its largest on the last step, with the animation already back at rest. That swings the gun
// high up the screen for a frame before it snaps down (Harry: "it still appears higher for one frame, right before
// ending its reloading animation"), and the gun stands nearly on end all through the pump instead of at the
// Xbox's slant. The arcade never shows the end: its gun has dropped under the screen by then.
// Here the roll has the Xbox's shape, fitted to the arcade animation's own swings (see gun_roll).
static float gun_env(const char* name, float none) {
    const char* e = std::getenv(name);
    return e && *e ? float(std::atof(e)) : none;
}
static bool gun_pump_reshaped() {
    static const bool on = [] {
        const char* e = std::getenv("HOTD3_SHOW_GUN");
        return e && !std::strcmp(e, "1") && !std::getenv("HOTD3_GUN_PUMP_ORIGINAL");
    }();
    return on && !gun_still();
}
static float gun_clock(uint32_t gun) {
    const uint32_t a = rd<uint32_t>(gun + 0xA0);
    if (!a) return 0.0f;
    float t; uint32_t u = rd<uint32_t>(a + 0x18);
    std::memcpy(&t, &u, 4);
    return t;
}
// The console versions' reload animation (Harry, comparing with videos of the PC and Xbox versions: "it looks like
// its not swinging/moving around enough in my game"). The arcade's animation table still lists it, unused: entries
// 0x1A/0x1B, 46 frames, next to the arcade's own 0x1C/0x1D of 21. With Show the gun on, the gun view's two
// animation objects are pointed at the console entries for the drawing only, at the same fraction of the way
// through, and put back before the game's next update: reload timing stays the arcade's (or the cheat's).
struct GunPoseSave { uint32_t part = 0; uint32_t f[6] = {}; };
static GunPoseSave g_gun_pose[2][2];
static const uint32_t kPoseField[6] = {0x0C, 0x10, 0x14, 0x18, 0x1C, 0x20};
static bool gun_console_anim() {
    static const bool on = !std::getenv("HOTD3_GUN_ANIM_ARCADE");
    return on;
}
// The console animation's data: the arcade program never loads it (motion group 2: entry 1 of DYN.AFS, which the
// arcade disc still carries, the same bytes as the PC version's). Read here once into guest memory of our own, and entered in the game's table of
// loaded motions (0x2241C0: flags, data; the game clears the table when it reloads its own) as the game's loader
// would: the file starts with one offset per motion of the group.
static bool gun_console_data() {
    static uint32_t base = 0;
    static bool tried = false;
    if (!tried) {
        tried = true;
        if (FILE* f = std::fopen("work/fs/FS/DYN.AFS", "rb")) {
            uint8_t hd[24];
            if (std::fread(hd, 1, 24, f) == 24 && !std::memcmp(hd, "AFS", 3)) {
                uint32_t off, size; std::memcpy(&off, hd + 16, 4); std::memcpy(&size, hd + 20, 4);
                std::vector<uint8_t> d(size);
                if (size >= 16 && size < (4u << 20) && !std::fseek(f, long(off), SEEK_SET) && std::fread(d.data(), 1, size, f) == size) {
                    uint32_t o0, o1; std::memcpy(&o0, d.data(), 4); std::memcpy(&o1, d.data() + 4, 4);
                    if (o0 < size && o1 < size)
                        if (const uint32_t at = hotd3::kernel::mm::alloc_pages(size + 64)) {
                            for (uint32_t i = 0; i < size; ++i) wr<uint8_t>(at + i, d[i]);
                            base = at;
                        }
                }
            }
            std::fclose(f);
        }
        std::fprintf(stderr, "[gun] console reload animation: %s\n", base ? "loaded from DYN.AFS" : "not found, the arcade's is shown");
    }
    if (!base) return false;
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t slot = 0x002241C0u + (0x1Au + i) * 8;
        if ((rd<uint32_t>(slot) & 0x60000000u) == 0x40000000u) continue;
        wr<uint32_t>(slot + 4, base + rd<uint32_t>(base + 4 * i));
        wr<uint32_t>(slot, 0xC0000000u);
    }
    return true;
}
static void gun_console_restore(uint32_t gun) {
    const int p = rd<uint8_t>(gun) & 1;
    for (int k = 0; k < 2; ++k) {
        GunPoseSave& s = g_gun_pose[p][k];
        if (!s.part) continue;
        if (rd<uint32_t>(gun + 0xA0 + 4 * k) == s.part)
            for (int i = 0; i < 6; ++i) wr<uint32_t>(s.part + kPoseField[i], s.f[i]);
        s.part = 0;
    }
}
static void gun_console_pose(uint32_t gun) {
    gun_console_restore(gun);
    if (!gun_console_data()) return;
    const int p = rd<uint8_t>(gun) & 1;
    for (int k = 0; k < 2; ++k) {
        const uint32_t part = rd<uint32_t>(gun + 0xA0 + 4 * k);
        if (!part) continue;
        const uint32_t id = rd<uint32_t>(part + 0x14);
        if (id != 0x1C && id != 0x1D) continue;
        GunPoseSave& s = g_gun_pose[p][k];
        s.part = part;
        for (int i = 0; i < 6; ++i) s.f[i] = rd<uint32_t>(part + kPoseField[i]);
        const uint32_t entry = 0x001DE588u + (id - 2) * 24;
        float t, end; std::memcpy(&t, &s.f[3], 4); std::memcpy(&end, &s.f[4], 4);
        const float nend = float(int32_t(rd<uint32_t>(entry + 0x10)));
        float u = end > 0.0f ? t / end * 45.0f : 0.0f;
        u = std::clamp(u, 0.0f, 45.0f);
        uint32_t uu, ue; std::memcpy(&uu, &u, 4); std::memcpy(&ue, &nend, 4);
        wr<uint32_t>(part + 0x0C, entry);
        wr<uint32_t>(part + 0x10, rd<uint32_t>(entry + 0x0C));
        wr<uint32_t>(part + 0x14, id - 2);
        wr<uint32_t>(part + 0x18, uu);
        wr<uint32_t>(part + 0x1C, ue);
        wr<uint32_t>(part + 0x20, rd<uint32_t>(entry + 0x08));
    }
}
static bool gun_console_clock(uint32_t gun) {
    const uint32_t a = rd<uint32_t>(gun + 0xA0);
    return a && rd<uint32_t>(a + 0x14) == 0x1A;
}
static void gun_reload_lift(Cpu& c) {
    if (rd<uint32_t>(c.esp) != 0x00095CD4u) return;
    if (static const bool trace = std::getenv("HOTD3_TRACE_GUN") != nullptr; trace) {
        float v[3]; for (int k = 0; k < 3; ++k) { uint32_t u = rd<uint32_t>(c.esp + 4 + 4 * k); std::memcpy(&v[k], &u, 4); }
        std::fprintf(stderr, "[gun] lift t=%.2f v=%.2f,%.2f,%.2f\n", gun_clock(c.esi), v[0], v[1], v[2]);
    }
    if (!gun_still()) {
        // (Console animation: the sideways shift on the Xbox's timeline too -- in by 20 of 45, held to 30, out by 45.
        // The game's own, on the arcade clock, is in by 7, held to 15 and out by 20 of 21.)
        if (!gun_pump_reshaped() || !gun_console_anim() || !gun_console_data()) return;
        const float t = gun_clock(c.esi);
        const float sa = t < 7.0f ? t / 7.0f : t < 15.0f ? 1.0f : t < 20.0f ? (20.0f - t) / 5.0f : 0.0f;
        const float u = t / 21.0f * 45.0f;
        const float sx = u < 20.0f ? u / 20.0f : u < 30.0f ? 1.0f : u < 45.0f ? (45.0f - u) / 15.0f : 0.0f;
        static float unit[2][3] = {};
        const int p = rd<uint8_t>(c.esi) & 1;
        float v[3]; for (int k = 0; k < 3; ++k) { uint32_t w = rd<uint32_t>(c.esp + 4 + 4 * k); std::memcpy(&v[k], &w, 4); }
        if (sa > 0.05f) for (int k = 0; k < 3; ++k) unit[p][k] = v[k] / sa;
        for (int k = 0; k < 3; ++k) { const float n = unit[p][k] * sx; uint32_t w; std::memcpy(&w, &n, 4); wr<uint32_t>(c.esp + 4 + 4 * k, w); }
        return;
    }
    wr<uint32_t>(c.esp + 4, 0);
    wr<uint32_t>(c.esp + 8, 0);
    wr<uint32_t>(c.esp + 12, 0);
}
static void gun_roll(Cpu& c) {
    if (rd<uint32_t>(c.esp) != 0x00094B0Au || !gun_pump_reshaped()) return;
    const float t = gun_clock(c.esi);
    if (static const bool trace = std::getenv("HOTD3_TRACE_GUN") != nullptr; trace)
        std::fprintf(stderr, "[gun] roll t=%.2f %d vb=%lu\n", t, int32_t(rd<uint32_t>(c.esp + 4)), g_vblanks.load());
    const float k = rd<uint8_t>(c.esi) == 0 ? -6144.0f : 6144.0f;  // (the game's own, for each player)
    // (In step with the animation's own swings, read off slowed-down runs with no roll at all: it has the gun on
    // end by step 1, and brings it down again from step 17, back at rest by step 20. A roll that left earlier
    // than that stood the gun up again on its way back -- Harry: "its like it reverses itself back to its default
    // position".)
    // (With the console animation swapped in for the drawing -- see gun_console_pose -- the clock read here is
    // already on its 45 step timeline: the Xbox's roll as it is, in by 20, held to 30, out by 45.)
    float sc;
    if (gun_console_clock(c.esi)) {
        sc = t < 20.0f ? t / 20.0f : t < 30.0f ? 1.0f : t < 45.0f ? (45.0f - t) / 15.0f : 0.0f;
    } else if (t < 1.2f) sc = t / 1.2f;
    else if (t < 17.0f) sc = 1.0f;
    else if (t < 20.2f) sc = 1.0f - std::pow((t - 17.0f) / 3.2f, 1.2f);
    else sc = 0.0f;
    wr<uint32_t>(c.esp + 4, uint32_t(int32_t(k * sc)));
}
// Slower reloading (a light cheat; Harry: "just have a checkbox like the other cheat settings named "Slower
// reloading""): a reload lasts as long as
// the pump animation's clock takes to reach its end -- 21 steps, one a frame, in the arcade. The home versions take
// longer: the Xbox code's clock has 45 steps and moves 1.125 a frame, 40 frames; the PC program's is the same code
// with a 46 step animation, 41 frames. (A side by side video shows a "PC and PS3" reload a little quicker than
// that, about 33 frames; a choice for it was built and dropped again, as the PC code doesn't bear it out and
// there is no PS3 code to read.)
// With the cheat on the arcade's clock moves about 21/33 of a step a frame, so the pump, the shells going back in
// and the wait before the next shot all take that much longer. Called at the start of each update of a gun view,
// before the game moves the clock on by one. Not with Instant Reload.
// (HOTD3_GUN_SLOW=N, a test aid: N times slower instead, to see every step of the pump.)
static void gun_reload_speed(uint32_t gun) {
    static const float n = [] {
        const float aid = gun_env("HOTD3_GUN_SLOW", 0.0f);
        if (aid > 1.0f) return aid;
        const char* e = std::getenv("HOTD3_CHEAT_SLOW_RELOAD");
        if (!e || !*e || !std::strcmp(e, "0") || cheat_instant_reload()) return 0.0f;
        // (Harry, with the Xbox's 40 frames: "The reloading animation is slowed down too much". 33 frames, the
        // "PC and PS3" speed of the side by side video. A quarter of a frame under, so that rounding can't add one.)
        return 32.75f / 21.0f;
    }();
    if (n <= 1.0f || rd<uint8_t>(gun + 1) != 1 || rd<uint8_t>(gun + 4) != 1) return;
    for (int k = 0; k < 2; ++k)
        if (const uint32_t part = rd<uint32_t>(gun + 0xA0 + 4 * k)) {
            float t, end; uint32_t u = rd<uint32_t>(part + 0x18), ub = rd<uint32_t>(part + 0x1C);
            std::memcpy(&t, &u, 4);
            std::memcpy(&end, &ub, 4);
            if (t >= end - 0.001f) continue;  // (the game ends the reload on this update)
            // (The game moves the clock on by 1 a frame -- or by 0.5 in one state of its own, 0x277104 set and
            // the word at 0x276458 at 2. Taking a fixed amount off there would all but stop the clock.)
            const float step = rd<uint32_t>(0x00277104u) != 0 && rd<uint16_t>(0x00276458u) == 2 ? 0.5f : 1.0f;
            t -= step * (1.0f - 1.0f / n);
            std::memcpy(&u, &t, 4);
            wr<uint32_t>(part + 0x18, u);
        }
}
static uint32_t g_gun_drawn_still = 0;  // the gun whose reload flag is down for its drawing
static void gun_draw(Cpu& c) {
    const uint32_t gun = c.ecx;
    if (gun_pump_reshaped() && gun_console_anim() && rd<uint8_t>(gun + 1) == 1 && rd<uint8_t>(gun + 4) == 1) gun_console_pose(gun);
    // (Reshaped pump: the step the reload starts on has no move in its matrix yet -- drawn as the gun at rest.)
    if (!gun_still() && !(gun_pump_reshaped() && gun_clock(gun) < 0.5f)) return;
    if (rd<uint8_t>(gun + 1) != 1 || !rd<uint8_t>(gun + 3) || rd<uint8_t>(gun + 4) != 1) return;
    wr<uint8_t>(gun + 4, 0);
    g_gun_drawn_still = gun;
}
static void gun_draw_end(Cpu& c) {
    if (!g_gun_drawn_still || rd<uint32_t>(c.esp) != 0x00094B8Cu) return;
    wr<uint8_t>(g_gun_drawn_still + 4, 1);
    g_gun_drawn_still = 0;
}

bool guest_replace(Cpu& c, uint32_t entry) {
    if (entry == 0x000118b0) return gun_kind(c);
    if (entry == 0x00119070) return native_inflate(c);
    if (entry == 0x000af7a0 || entry == 0x000b0170 || entry == 0x000b02e0) return model_list_call(c, entry);
    if (entry == 0x000bbcd7) return guarded_heap_free(c);
    static const bool on = !(std::getenv("HOTD3_NATIVE_COPY") && !std::strcmp(std::getenv("HOTD3_NATIVE_COPY"), "0"));
    if (!on) return false;
    const uint32_t dst = rd<uint32_t>(c.esp + 4), src = rd<uint32_t>(c.esp + 8), n = rd<uint32_t>(c.esp + 12);
    switch (entry) {
        case 0x000f9530: {  // copy n bytes forward, one at a time; returns n
            if (n == 0) { c.eax = 0; c.ecx = 0; c.cf = false; c.zf = true; c.esp += 4; return true; }
            if (uint64_t(dst) + n > mem::kRamSize || uint64_t(src) + n > mem::kRamSize) return false;
            uint8_t* d = host_ptr(dst);
            const uint8_t* sp = host_ptr(src);
            if (dst > src && dst < src + n) {  // overlapping forwards: repeats the pattern, as the byte loop does
                for (uint32_t i = 0; i < n; ++i) d[i] = sp[i];
            } else {
                std::memmove(d, sp, n);
            }
            c.eax = n; c.ecx = n;
            c.edx = (c.edx & 0xFFFFFF00u) | rd<uint8_t>(dst + n - 1);
            c.cf = false; c.zf = false;
            c.esp += 4;
            return true;
        }
        case 0x000f9560: {  // copy n/4 dwords forward; returns dst + 4 * (n/4)
            const uint32_t k = n >> 2;
            c.edx = k; c.eax = dst;
            if (k == 0) { c.cf = false; c.zf = true; c.esp += 4; return true; }
            if (uint64_t(dst) + 4ull * k > mem::kRamSize || uint64_t(src) + 4ull * k > mem::kRamSize) return false;
            if (dst > src && dst < src + 4 * k) {
                for (uint32_t i = 0; i < k; ++i) wr<uint32_t>(dst + 4 * i, rd<uint32_t>(src + 4 * i));
            } else {
                std::memmove(host_ptr(dst), host_ptr(src), size_t(k) * 4);
            }
            c.ecx = src - dst; c.eax = dst + 4 * k; c.edx = 0;
            c.cf = false; c.zf = true;
            c.esp += 4;
            return true;
        }
    }
    return false;
}

// Load trace (stutter log): while the game waits for its loads (main thread's Sleep(1) loop at
// 0x7B000), which of the loading functions ran when, on which thread. Up to 120 lines a load.
static std::atomic<uint32_t> g_loader_thread{0};  // kthread of the loader's worker (thread proc 0x7AF10)
static void load_trace(Cpu& c, uint32_t entry) {
    static const bool on = std::getenv("HOTD3_LOAD_TRACE") && !std::strcmp(std::getenv("HOTD3_LOAD_TRACE"), "1");
    if (!on) return;
    const int64_t now = std::chrono::steady_clock::now().time_since_epoch().count();
    static int64_t episode_start = 0, last_seen = 0;
    static int lines = 0;
    const int64_t until = kernel::g_loading_until_ns.load(std::memory_order_relaxed);
    if (now >= until || entry == 0x0007a480) return;
    if (now - last_seen > 100'000'000) { episode_start = now; lines = 0; }
    last_seen = now;
    if (++lines > 120) return;
    std::fprintf(stderr, "[load] +%.1f ms %08x thread %08x ret %08x arg %08x\n", double(now - episode_start) / 1e6, entry,
                       kernel::ps::current_kthread(), rd<uint32_t>(c.esp), rd<uint32_t>(c.esp + 4));
}

// Model trace (final chapter lift): which models the game's event objects ask for and copy, and
// whether the model was there yet (a null one gives an object with nothing to draw).
// On by default for the final chapter's st5_ models; HOTD3_MODEL_TRACE=all: every model, =0: off.
static std::string model_name(uint32_t model) {
    if (!model || model + 0x14 >= mem::kRamSize) return "(none)";
    const uint32_t n = rd<uint32_t>(model + 0x10);
    if (!n || n + 40 >= mem::kRamSize) return "?";
    std::string s;
    for (uint32_t i = 0; i < 40; ++i) {
        const char ch = char(rd<uint8_t>(n + i));
        if (!ch) break;
        s += (ch >= 32 && ch < 127) ? ch : '?';
    }
    return s;
}
static void model_trace(Cpu& c, uint32_t entry) {
    static const char* const e = std::getenv("HOTD3_MODEL_TRACE");
    static const bool off = e && !std::strcmp(e, "0");
    static int lines = 0;
    if (off || lines >= 3000) return;
    // Every request and copy once the final chapter's models are loaded (slot 2744, st5_start): the
    // test16 trace (st5_ names only) logged nothing at all there, so the lift's objects ask some other way.
    const bool all = (e && !std::strcmp(e, "all")) || (rd<uint32_t>(0x2FDF44u + 12 * 2744 + 4) & 0xC0000000u) == 0xC0000000u;
    const uint32_t ret = rd<uint32_t>(c.esp), arg = rd<uint32_t>(c.esp + 4);
    if (entry == 0x00086450) {  // (model index)
        const uint32_t slot = arg < 5000 ? 0x2FDF44u + 12 * arg : 0;
        const uint32_t model = slot ? rd<uint32_t>(slot + 8) : 0;
        const std::string nm = model_name(model);
        if (!all && nm.rfind("st5_", 0) != 0 && model) return;
        if (!all && !model && !(arg >= 2700 && arg <= 2800)) return;
        ++lines;
        std::fprintf(stderr, "[model] %.1f s: object asks for model %u: %s (flags %08x) from %08x\n", log::uptime(), arg, nm.c_str(),
                     slot ? rd<uint32_t>(slot + 4) : 0, ret);
    } else {  // 0x109AB0 (model, ?, ?)
        const std::string nm = model_name(arg);
        if (!all && nm.rfind("st5_", 0) != 0 && arg) return;
        int slot = -1;  // (which slot of the model table holds it)
        for (int i = 2600; i < 3000 && arg; ++i)
            if (rd<uint32_t>(0x2FDF44u + 12 * uint32_t(i) + 8) == arg) { slot = i; break; }
        ++lines;
        std::fprintf(stderr, "[model] %.1f s: copy of %s (%08x, slot %d) from %08x\n", log::uptime(), nm.c_str(), arg, slot, ret);
    }
}

// Custom Board ID text (settings "Board ID text" shown, and its two lines filled in): the game prints the lines
// under the SEGA and WOW logos with fn 0x83F80, through the system font's print (0xF9CD0) with the formats
// "MAIN  BD ID %s\n" (0x18D3FC) and "MEDIA BD ID %s\n" (0x18D3EC). A print with one of those formats is pointed
// at the player's own line instead, written in spare RAM (0x07F00000: above the kernel's data, below the GPU's).
static void board_id_text(Cpu& c) {
    static const std::string line[2] = {[] { const char* e = std::getenv("HOTD3_BOARD_ID_LINE1"); return std::string(e ? e : ""); }(),
                                        [] { const char* e = std::getenv("HOTD3_BOARD_ID_LINE2"); return std::string(e ? e : ""); }()};
    if (line[0].empty() && line[1].empty()) return;
    const uint32_t fmt = rd<uint32_t>(c.esp + 4);
    const int i = fmt == 0x0018D3FCu ? 0 : fmt == 0x0018D3ECu ? 1 : -1;
    if (i < 0 || line[i].empty()) return;
    constexpr uint32_t kBuf = 0x07F00000u;
    std::string s;
    for (char ch : line[i].substr(0, 40)) {
        if (ch < 32 || ch > 126) continue;
        if (ch == '%') s += '%';  // (it's a format)
        s += ch;
    }
    s += '\n';
    const uint32_t at = kBuf + 0x100u * uint32_t(i);
    for (size_t k = 0; k <= s.size(); ++k) wr<uint8_t>(at + uint32_t(k), k < s.size() ? uint8_t(s[k]) : 0);
    wr<uint32_t>(c.esp + 4, at);
}

// The Japan region's start-up warning ("W A R N I N G ... THIS GAME IS TO BE USED ONLY IN JAPAN"): fn 0x84050 runs
// each frame, prints the lines (their list at 0x18D22C, null-ended) and counts frames at this+8; past 600 it moves on.
// Skipped (Harry): an empty list and the count at its end, so the first frame moves on with nothing shown.
static void japan_warning(Cpu& c) {
    // (read each time: a netplay game, which skips it, can be followed by a single player one in the same run)
    const char* e = std::getenv("HOTD3_JAPAN_WARNING");
    const bool skip = e && !std::strcmp(e, "0");
    wr<uint32_t>(0x0018D22Cu, skip ? 0u : 0x0018D1C0u);  // (the list's first line, as in the executable)
    if (!skip) return;
    static bool said = false;
    wr<uint32_t>(c.ecx + 8, 0x258);
    if (!said) std::fprintf(stderr, "[game] the Japan warning screen skipped\n");
    said = true;
}

// The USA region's age rating screen (the start-up boot table at 0x1E90B8 picks it, fn 0x845E0 sets it up): fn 0x840B0
// runs each frame, fades the picture in and out by its frame count at this+8 and moves on past 300. Skipped: the
// count at 300 (the picture fully faded out), so the first frame moves on with nothing shown.
static void rating_screen(Cpu& c) {
    const char* e = std::getenv("HOTD3_RATING_SCREEN");
    if (!e || std::strcmp(e, "0")) return;
    if (rd<uint32_t>(c.ecx + 8) < 300) wr<uint32_t>(c.ecx + 8, 300);
    static bool said = false;
    if (!said) std::fprintf(stderr, "[game] the age rating screen skipped\n");
    said = true;
}

// Widescreen shooting (issue #10). Each frame fn 0x79E80 turns each gun's raw position into a screen position
// through its calibration (fn 0x79DE0) into the gun's block (0x2CB5E0, 0x34 apart): +4/+6 the aim, s16, centred on
// the 4:3 screen (x -320..319), +0x10 "on screen" (cleared outside -320..319), +0x11 the sensor sees the screen.
// fn 0x961F0 (ecx 0x2D9064; [esp+4] the player, [esp+8] the gun's block) copies the aim to the player for the shot,
// whose ray is x / focal length (fn 0x945B0): the widened camera keeps that focal length, so an aim past the 4:3 edge
// is a ray into the side area. On entry: with the aim point in a side area, the block gets that aim and "on screen".
static void wide_aim(Cpu& c) {
    if (io::aim_extent() <= 0.0f) return;
    if (rd<uint32_t>(c.ecx) == 1) return;  // (a recorded demo's aim)
    const uint32_t blk = rd<uint32_t>(c.esp + 8);
    if (blk != 0x002CB5E0u && blk != 0x002CB614u) return;
    if (!rd<uint8_t>(blk + 0x11)) return;  // aimed off the screen: the game's own (reload)
    float ax, ay;
    io::aim_point(blk == 0x002CB5E0u ? 0 : 1, ax, ay);
    if (ax >= 0.0f && ax < 640.0f) return;  // on the 4:3 screen: the game's own result
    // Only over the game's own reading of this gun, which is then at that edge of the 4:3 screen. The How to Play
    // demo after the start button puts its own recorded aim in the block (not marked as a demo's, unlike the attract
    // one): with the player's crosshair resting in a side area, every shot of it went to that edge and missed
    // (Harry: "the shotgun blasts were all the way to the far left, not hitting any of the zombies").
    if (const int gx = rd<int16_t>(blk + 4); ax < 0.0f ? gx > -272 : gx < 271) return;
    const float ext = io::aim_extent();
    ax = std::clamp(ax, -ext, 639.0f + ext);
    wr<int16_t>(blk + 4, int16_t(std::lround(ax) - 320));
    wr<uint8_t>(blk + 0x10, 1);
    static bool said = false;
    if (!said) std::fprintf(stderr, "[game] widescreen shooting: an aim in a side area\n");
    said = true;
}

void guest_hook(Cpu& c, uint32_t entry) {
    if (entry == 0x0003b2a0) { gun_pose(c); return; }
    if (entry == 0x000f7fa0) { gun_reload_lift(c); return; }
    if (entry == 0x00094a60) { gun_draw(c); return; }
    if (entry == 0x000f8770) { gun_roll(c); return; }
    if (entry == 0x000955a0) { gun_console_restore(c.ecx); gun_reload_speed(c.ecx); return; }
    if (entry == 0x00085550) { gun_draw_end(c); return; }
    switch (entry) {
        case 0x000961f0:  // a gun's aim to its player, for the shot: widescreen shooting
            wide_aim(c);
            return;
        case 0x000840b0:  // the USA region's age rating screen, each frame
            rating_screen(c);
            return;
        case 0x00084050:  // the Japan region's start-up warning, each frame
            japan_warning(c);
            return;
        case 0x000f9cd0:  // the system font's print: the Board ID lines' custom text
            board_id_text(c);
            return;
        case 0x000791e0:  // a stage is set up and loaded (debug mode: Stage Selection)
            debug_stage_start(c);
            return;
        case 0x00077bc0:  // a new game's set-up (called as fn 0x792B0 begins): the Game mode setting
            game_mode_start(c);
            return;
        case 0x00078810:  // each frame of the game's states: Time Attack's own end
            time_attack_frame(c);
            return;
        case 0x00069080:  // the staff roll: wider in widescreen, and the recompilation team's entry
            staff_credits::roll_hook(c);
            return;
        case 0x000aa500:  // (from the ending's start, 0x4F82B) debug mode: Stage Selection's Ending choice
            debug_ending(c);
            return;
        case 0x00086450: case 0x00109ab0:
            model_trace(c, entry);
            return;
        case 0x0007a1d0: case 0x0007a100: case 0x000af5e0: case 0x000b0e80: case 0x000b0c40: case 0x000b02e0:
            model_list_event(c, entry);
            return;
        case 0x0007a480:  // the loader thread's pass over its jobs: remember which thread it is
            g_loader_thread.store(kernel::ps::current_kthread(), std::memory_order_relaxed);
            load_trace(c, entry);
            return;
        case 0x000bf440:
            // A sound library file read starts: its file server also runs every 1 ms for a while
            // (objects.cpp), so the read doesn't move on only once a screen refresh.
            kernel::g_loading_until_ns.store(std::chrono::steady_clock::now().time_since_epoch().count() + 20'000'000,
                                                 std::memory_order_relaxed);
            load_trace(c, entry);
            return;
        case 0x000bcae0: case 0x000c75e0: case 0x00117d10:
            load_trace(c, entry);
            return;
        case 0x000f9130: {
            // fn_000F9130(fov, aspect, near, far) builds the camera's projection matrix, which the
            // game also culls scenery against. In widescreen, widen its aspect to the displayed
            // width, so the side areas aren't culled (things popping in at the old 4:3 edge). The
            // picture stays the same: gpu::pgraph::glb::game_widens() tells the renderer not to
            // narrow those draws itself. HOTD3_WIDE_CULL=0 (testing): off.
            const double k = gpu::pgraph::glb::widescreen_factor();
            static const bool trace = std::getenv("HOTD3_TRACE_PROJ") != nullptr;
            if (trace) {
                static std::vector<uint64_t> seen;
                const uint32_t ret = rd<uint32_t>(c.esp);
                const float fov = rd<float>(c.esp + 4), asp = rd<float>(c.esp + 8);
                uint64_t key = uint64_t(ret) << 32 | uint32_t(int(asp * 1000)) << 16 | uint32_t(int(fov * 100)) & 0xFFFF;
                if (std::find(seen.begin(), seen.end(), key) == seen.end() && seen.size() < 200) {
                    seen.push_back(key);
                    std::fprintf(stderr, "[proj] from %#x fov %g aspect %g near %g far %g\n", ret, fov, asp,
                                 rd<float>(c.esp + 12), rd<float>(c.esp + 16));
                }
            }
            if (k < 1.0 && gpu::pgraph::glb::game_widens()) {
                const uint32_t arg = c.esp + 8;  // [esp] return address, +4 fov, +8 aspect
                wr<float>(arg, float(double(rd<float>(arg)) / k));
                // Zoomed cutscenes: a narrower field of view (the fov is an angle in 65536ths of a turn), so
                // the picture between the letterbox bars fills the screen; 1 outside cutscenes.
                const double z = gpu::pgraph::glb::cutscene_zoom();
                if (z > 1.0001) {
                    const int32_t fov = int32_t(rd<uint32_t>(c.esp + 4));
                    if (fov > 0 && fov < 32768) {
                        const double a = double(fov) * (2.0 * 3.14159265358979 / 65536.0);
                        const double na = 2.0 * std::atan(std::tan(a / 2.0) / z);
                        wr<uint32_t>(c.esp + 4, uint32_t(int32_t(std::lround(na * 65536.0 / (2.0 * 3.14159265358979)))));
                    }
                }
            }
            break;
        }
        default: break;
    }
}

}  // namespace hotd3
