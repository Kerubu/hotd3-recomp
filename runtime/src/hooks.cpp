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
#include <optional>
#include <random>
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

#include "gpu/ai_subtitles.h"
#include "audio/custom_music.h"
#include "audio/pad_speaker.h"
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
#include "netplay.h"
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
// Out of the title screen and the attract demo (both game state 2, as play is): the menus after a start press that
// began a game (3 and on). A start press with no credit leaves it at 2.
bool past_title() { return rd<uint32_t>(0x002764A4) != 2; }
// A game's own states, from its menus after the start press to the ending (3 to 10).
bool game_states() { const uint32_t gs = rd<uint32_t>(0x002764A4); return gs >= 3 && gs <= 10; }
// A person played as this player in the last three minutes -- the name entry, where the game is over (and the
// rankings' banner has already ended it for person_playing), is still theirs to shoot at.
bool played_lately(int p) {
    const uint64_t at = g_played_ns[p & 1].load(std::memory_order_relaxed);
    return at && SDL_GetTicksNS() - at < 180'000'000'000ull;
}
namespace ai { bool plays(int p); int last_side(); bool plays_both(); bool sloth_fight(); bool sloth_idle(); bool sloth_lunge(); bool tree_drawn(); bool tree_fight_on(); bool tree_claw(); bool tree_head(); bool tree_spit(); bool knife_guards(); bool zombies_hanging(); bool rescue_on(); }
namespace kernel { int game_voice(uint32_t& n); }
bool debug_stage_player(int p);  // (below)
bool debug_ending_player(int p);  // (below)
bool person_playing(int p) {
    static const bool test = std::getenv("HOTD3_TEST_PERSON") != nullptr;  // (testing: scripted input counts as a person)
    // (The AI Partner counts as one: its crosshair shows, so where it shoots can be seen.)
    return (g_person[p & 1] || test || ai::plays(p)) && player_in_game(p);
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
    // (And after them, no one until a new game begins (game state 3 to 10: the menus after a start press that began
    // one, and on) or they're out of the game: with the lives still set after the ending, Stage Selection's player, or a press
    // after the name entry, marked them again -- the crosshair stayed up on the GAME OVER, the rankings and the
    // attract demo after it. Harry, with captures: game state 1 and 0 there.)
    static bool game_done[2] = {false, false};
    const uint32_t gs_now = rd<uint32_t>(0x002764A4);
    for (int p = 0; p < 2; ++p) {
        if (ranking) {
            g_person[p] = false;
            was_person[p] = false;
            out_since[p] = in_since[p] = now;
            went_out[p] = 0;
            game_done[p] = true;
        } else if (gs_now >= 3 && gs_now <= 10) game_done[p] = false;  // (3-10: a game's own states -- its menus, the
        // ending (9) too: Stage Selection's "Ending only" goes straight there, and with the lives still set from the game
        // before, the player stayed "done" -- no crosshair, speaker or light, Harry)
        const bool in = player_in_game(p);
        if (person_playing(p) || debug_ending_player(p)) g_played_ns[p].store(now, std::memory_order_relaxed);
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
            // Or Stage Selection put them in: its own START presses aren't the player's, so with the cutscenes
            // watched through, not skipped with START, the crosshair never showed (Harry: "It will only appear
            // after pressing Start button again").
            if (!g_person[p] && debug_stage_player(p)) g_person[p] = true;
            if (game_done[p]) g_person[p] = false;
            was_person[p] = g_person[p];
        }
        if (!in) {
            game_done[p] = false;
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
        // (The DualSense speaker: someone else at this player -- the AI Partner, or netplay's other side -- and whether
        // the person here has joined: in the game, or a start press since they were last out of one.)
        const Uint64 st_any = io::input::last_start_ns(p);
        const bool joined = !ranking && (person_playing(p) || (st_any && st_any >= out_since[p] && now - st_any < 120'000'000'000ull));
        const bool someone_else = ai::plays(p) || (netplay::game_role() != netplay::Role::None && netplay::remote_player() == p);
        audio::pad_speaker::set_player_state(p, someone_else, joined);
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
        const bool playing = person_playing(p) && !ai::plays(p);  // (no recoil or rumble for the AI's gun)
        const int shells = playing ? rd<uint8_t>(kAmmo + off) : 0;
        const int raw_lives = rd<uint8_t>(kLives + off);
        const int lives = playing ? raw_lives : 0;
        const bool shot = playing && s.shells >= 0 && shells < s.shells && s.shells - shells <= 2;
        // (the last life: the player is out of the game the same vblank)
        const bool hit = s.lives > 0 && raw_lives < s.lives;
        const bool reloaded = playing && s.shells >= 0 && shells > s.shells, life_up = playing && s.lives > 0 && raw_lives > s.lives;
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
        // (The DualSense speaker: what the player just did, for the sounds the game starts with it.)
        if (playing) {
            if (shot) audio::pad_speaker::note(p, recoil_shot ? audio::pad_speaker::kShot : audio::pad_speaker::kSelect);
            if (reloaded) audio::pad_speaker::note(p, audio::pad_speaker::kReload);
            if (hit) audio::pad_speaker::note(p, audio::pad_speaker::kHurt);
            if (life_up) audio::pad_speaker::note(p, audio::pad_speaker::kLifeUp);
        }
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
// (Each new game, for the AI Partner's once-a-game lines: a continue isn't one -- Harry: "if the AI uses a continue,
// the voice line will play again".)
namespace { std::atomic<uint32_t> g_new_games{0}; }
void game_mode_start(Cpu& c) {
    static const bool time_attack = [] {
        const char* e = std::getenv("HOTD3_GAME_MODE");
        return e && !std::strcmp(e, "time_attack");
    }();
    if (rd<uint32_t>(c.esp) != 0x00079310u) return;
    g_time_up.store(false, std::memory_order_relaxed);
    g_new_games.fetch_add(1, std::memory_order_relaxed);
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
// The AI partner's extra lines (Harry: "we should probably do the extra dialogue part for the AI now"): lines the
// game has in VOICE_US.AFS but never plays, played by the recomp (custom_music.cpp play_voice) with a subtitle of
// its own (gpu/ai_subtitles.cpp).
// Daniel: P2 in Chapter 5, known by his arm and hand on P2's side (gl_backend.cpp p2_character; the chapter word
// alone said Chapter 5 in a part where P2 was still G -- Harry: "it activated when P2 was G").
// (Only when the AI Partner plays him: Harry, "it is set to only play if its the ai right?")
// Who each player is: in Chapter 0, the prologue, Thomas Rogan and Dan Taylor (Harry: "on Chapter 0, it reads Player 2
// as Dan Taylor, the other playable character in chapter 0 ... so itll use his voice lines"; "read Player 1 as Thomas
// Rogan in chapter 0"); after it Lisa, and G or Daniel by their arms.
enum class Who { unknown, lisa, g, daniel, rogan, dan };
Who who(int p) {
    const bool prologue = rd<int16_t>(0x002CB5AC) == 0;  // (the chapter word, as Stage Selection reads it)
    if ((p & 1) == 0) return prologue ? Who::rogan : Who::lisa;
    if (prologue) return Who::dan;
    const int c = ::hotd3::gpu::pgraph::glb::p2_character();
    return c == 2 ? Who::daniel : c == 1 ? Who::g : Who::unknown;
}
const char* who_name(Who w) {
    switch (w) {
        case Who::lisa: return "Lisa";
        case Who::g: return "G";
        case Who::daniel: return "Daniel";
        case Who::rogan: return "Thomas Rogan";
        case Who::dan: return "Dan Taylor";
        default: return "not known";
    }
}
// (Only when the AI Partner plays them.)
bool ai_as(int p, Who w) { return ai::plays(p & 1) && who(p) == w; }
bool daniel(int p) { return (p & 1) == 1 && ai_as(p, Who::daniel); }
// (A random pick of n for the lines: seeded from the clock -- std::rand() was never seeded, so each run
// picked the same lines in the same order. Harry: "it doesnt seem like the dialogue in the elevator is random".)
int roll(int n) {
    static std::mt19937 rng{uint32_t(std::chrono::steady_clock::now().time_since_epoch().count()) ^ uint32_t(std::random_device{}())};
    return int(rng() % uint32_t(n));
}
bool elevator_mode();  // (below)
void extra_lines(uint32_t gs) {
    if (static const bool tr = std::getenv("HOTD3_TRACE_GS") != nullptr; tr) {
        static uint32_t was = ~0u;
        if (gs != was) std::fprintf(stderr, "[gs] %.1f s: game state %u -> %u\n", log::uptime(), was, gs), was = gs;
    }
    // (The Cheats page's "AI dialogue", on unless it's turned off: off, the partner says none of these lines.)
    static const bool talk = [] { const char* e = std::getenv("HOTD3_AI_DIALOGUE"); return !e || std::atoi(e) != 0; }();
    // (Who each person plays as, for their lines on their DualSense's speaker -- Harry: "All, with Voice Dialogue".)
    {
        const auto letter = [](int p) -> char {
            if (debug_ending_player(p)) return p == 0 ? 'l' : 'g';  // ("Ending only": Lisa and G)
            if (ai::plays(p) || !person_playing(p)) return 0;
            if (elevator_mode()) return p == 0 ? 'j' : 'y';  // (the HOTD2 Elevator: James Taylor and Gary Stewart)
            switch (who(p)) {
                case Who::lisa: return 'l';
                case Who::g: return 'g';
                case Who::daniel: return 'd';
                case Who::rogan: return 'r';
                case Who::dan: return 'n';
                default: return 0;
            }
        };
        audio::pad_speaker::set_characters(letter(0), letter(1));
    }
    if (!talk) return;
    static uint8_t lives_was[2] = {0, 0};
    if (ai::plays(0) || ai::plays(1)) ::hotd3::gpu::ai_subtitles::preload();
    for (int p = 0; p < 2; ++p)
        if (static Who was[2] = {Who::unknown, Who::unknown}; gs == 2 && player_in_game(p) && who(p) != was[p]) {
            was[p] = who(p);
            std::fprintf(stderr, "[lines] P%d plays as %s (chapter %d)\n", p + 1, who_name(was[p]), int(rd<int16_t>(0x002CB5AC)));
        }
    static bool hit_said = false;  // (once a game)
    using Clock = std::chrono::steady_clock;
    struct Line { Clock::time_point at; int id; const char* text; double seconds; bool after_game = false; int gap_ms = 250; };
    static std::optional<Line> say_at;
    // (Half a second after the hit, the subtitle with it -- Harry: "can you add a delay to the voice dialogue too? by
    // about 0.5 seconds".)
    // (Lines that follow another: each said as the one before it ends -- Harry's picks for one moment, two or more.)
    static std::deque<Line> then;
    const auto say = [&](int id, const char* text, double seconds) { say_at = Line{Clock::now() + std::chrono::milliseconds(500), id, text, seconds}; then.clear(); };
    const auto say2 = [&](int id, const char* text, double seconds, int id2, const char* text2, double seconds2) {
        say(id, text, seconds);
        then.push_back(Line{Clock::time_point{}, id2, text2, seconds2});
    };
    const auto say_in = [&](int ms, int id, const char* text, double seconds, bool keep) {
        say_at = Line{Clock::now() + std::chrono::milliseconds(ms), id, text, seconds, keep};
        then.clear();
    };
    // (The AI's own hits in Chapter 0: when it last spoke, how many lines so far, and their order this game.)
    struct Hurt { int id; const char* text; double s; };
    struct HurtState { std::optional<Clock::time_point> said; size_t n = 0; std::vector<int> order; };
    static HurtState hurt[2], answer[2];  // (by the AI's side)
    // (Between one line and the next: 20 s in Chapter 0, 50 s after -- Harry: "with a delay of 20 seconds in the
    // prologue, and 50 seconds in the other chapters".)
    const auto gap = std::chrono::seconds(rd<int16_t>(0x002CB5AC) == 0 ? 20 : 50);
    // (The next of a set of lines: each once, in a random order, `gap` after the last, then no more.)
    const auto next_line = [&](HurtState& h, const std::vector<Hurt>& lines, const char* what, Who w) {
        if (h.n >= lines.size() || (h.said && Clock::now() - *h.said < gap)) return;
        h.said = Clock::now();
        if (h.n == 0) {
            h.order.resize(lines.size());
            for (size_t i = 0; i < lines.size(); ++i) h.order[i] = int(i);
            std::shuffle(h.order.begin(), h.order.end(), std::mt19937(uint32_t(Clock::now().time_since_epoch().count())));
        }
        const Hurt& l = lines[size_t(h.order[h.n++])];
        std::fprintf(stderr, "[lines] %s (AI) %s: line %d in 0.5 s\n", who_name(w), what, l.id);
        say(l.id, l.text, l.s);
    };
    bool any = false;
    // (Time Attack: a hit takes time, not a life. Each hit sets the player's 3 s of safety, 0x276744 + player * 0x22C, to
    // 180 frames -- fn 0x92AF0, at 0x92C09 -- so a hit is that count jumping up.)
    const bool ta = rd<uint32_t>(0x0027A3E0) == 1;
    static int32_t safe_was[2] = {0, 0};
    static bool ta_hit_said = false;  // (G's 265, once a game)
    static bool lisa_daniel_said = false, lisa_g_said = false, lisa_final_said = false, daniel_final_said = false, daniel_final2_said = false;  // (Lisa's lines said first or last, once a game)
    static bool sloth_hit_said = false, sloth_idle_said = false;  // (the sloth boss's lines, once a game)
    for (int p = 0; p < 2; ++p) {
        const uint8_t lives = rd<uint8_t>(kLives + uint32_t(p) * kPlayerStride);
        any = any || lives > 0;
        const int32_t safe = rd<int32_t>(0x00276744 + uint32_t(p) * kPlayerStride);
        // (Only once the player has been in play for 2 s: the safety is set as the player starts too, and Lisa
        // said "No way..." as Time Attack began in Chapter 1 -- Harry.)
        // (Its log: the hit came as Stage Selection's new game reached Chapter 1, so a new chapter starts the 2 s again.)
        static std::optional<Clock::time_point> in_play_since[2];
        static int16_t chapter_was[2] = {-1, -1};
        const int16_t chapter_now = rd<int16_t>(0x002CB5AC);
        if (chapter_now != chapter_was[p]) in_play_since[p].reset(), chapter_was[p] = chapter_now;
        if (gs == 2 && lives > 0) { if (!in_play_since[p]) in_play_since[p] = Clock::now(); }
        else in_play_since[p].reset();
        const bool settled = in_play_since[p] && Clock::now() - *in_play_since[p] >= std::chrono::seconds(2);
        const bool ta_hit = ta && settled && safe >= 170 && safe > safe_was[p] + 30;
        safe_was[p] = safe;
        const bool lost = lives < lives_was[p] || ta_hit;
        // A LIFE BONUS for the AI (a life item, a rescue's bonus life): its lives go up in play -- that character's
        // "Yes!" (Harry: "when obtained a LIFE BONUS, use the \"Yes!\" dialogue for that specific character"; the
        // lines from his list of the unused ones). Not with Infinite lives, which puts lives back after each hit.
        static const bool inf_lives = env_int("HOTD3_CHEAT_LIVES") != 0;
        // (Only in play, its shells up -- not the LIFE BONUS of the chapter's RESULT screen; Harry: "this should only be
        // given when youre actually in gameplay".)
        // (Up in the last 3 s: they're hidden through a RESCUE! popup, whose bonus life is in play.)
        static Clock::time_point shells_at[2];
        if (::hotd3::gpu::pgraph::glb::shells_shown(p)) shells_at[p] = Clock::now();
        const bool in_play = Clock::now() - shells_at[p] <= std::chrono::seconds(3) && ::hotd3::gpu::pgraph::glb::chapter_grade(0) < 0 &&
                             ::hotd3::gpu::pgraph::glb::chapter_grade(1) < 0;
        // (Nor a RESCUE!'s BONUS LIFE CHANCE: no "Yes!" for that life -- Harry. Its popup, or its DANGER box, up in the
        // last 20 s: the life comes as the survivor is saved.)
        static std::optional<Clock::time_point> rescue_at;
        if (p == 0 && ::hotd3::gpu::pgraph::glb::rescue_shown()) rescue_at = Clock::now();
        const bool after_rescue = rescue_at && Clock::now() - *rescue_at <= std::chrono::seconds(20);
        if (gs == 2 && settled && in_play && !after_rescue && !inf_lives && lives_was[p] > 0 && lives > lives_was[p] && ai::plays(p)) {
            static const int kYes[][2] = {{488, 3}, {233, 6}, {113, 3}, {782, 5}};  // Lisa, G, Daniel, Rogan: first line, how many
            const Who w = who(p);
            const int set = w == Who::lisa ? 0 : w == Who::g ? 1 : w == Who::daniel ? 2 : w == Who::rogan ? 3 : -1;
            if (set >= 0) {
                const int id = kYes[set][0] + roll(kYes[set][1]);
                std::fprintf(stderr, "[lines] %s (AI) got a LIFE BONUS (%u -> %u lives): line %d in 0.5 s\n", who_name(w), lives_was[p], lives, id);
                say(id, "Yes!", 1.0);
            }
        }
        // A TWIN SHOT by the AI (its rating up on the AI's side): that character's "Yeah!" (Harry's list of the unused
        // lines; Dan Taylor has none). At most one every 50 s (Harry: "a 50 second delay between each \"Yeah\" dialogue").
        {
            static bool twin_was[2] = {false, false};
            static std::optional<Clock::time_point> twin_said[2];
            const bool twin = ::hotd3::gpu::pgraph::glb::twin_shot_shown(p);
            if (gs == 2 && twin && !twin_was[p] && ai::plays(p) && (!twin_said[p] || Clock::now() - *twin_said[p] >= std::chrono::seconds(50))) {
                static const int kYeah[][2] = {{485, 3}, {229, 4}, {110, 3}, {777, 5}};  // Lisa, G, Daniel, Rogan: first line, how many
                const Who w = who(p);
                const int set = w == Who::lisa ? 0 : w == Who::g ? 1 : w == Who::daniel ? 2 : w == Who::rogan ? 3 : -1;
                if (set >= 0) {
                    const int id = kYeah[set][0] + roll(kYeah[set][1]);
                    twin_said[p] = Clock::now();
                    std::fprintf(stderr, "[lines] %s (AI) made a TWIN SHOT: line %d in 0.5 s\n", who_name(w), id);
                    say(id, "Yeah!", 1.0);
                }
            }
            twin_was[p] = twin;
        }
        // Daniel's first hit: "So they mean to attack me too?" (line 88; Harry: "when being hit for the first time
        // make him say his unused voice line").
        if (lives < lives_was[p] && p == 1)
            std::fprintf(stderr, "[lines] P2 lost a life (%u -> %u, game state %u, P2 %s, said %d)\n", lives_was[p], lives, gs,
                         who_name(who(1)), int(hit_said));
        bool first_hit_now = false;  // (Daniel's 88 this time: his other hit lines wait for the next hit)
        // (Not with the final boss up: his own line for it goes first -- Harry: "when the boss attacks curien hes
        // supposed to say his special dialogue for the boss fight"; his first hit there had said 88.)
        const bool final_boss = rd<int16_t>(0x002CB5AC) == 5 && ::hotd3::gpu::pgraph::glb::boss_bar_shown();
        if (gs == 2 && lives > 0 && lost && daniel(p) && !hit_said && !final_boss) {
            hit_said = first_hit_now = true;
            hurt[p].said = Clock::now();
            std::fprintf(stderr, "[lines] player %d (Daniel) hit for the first time: line 88 in 0.5 s\n", p + 1);
            say(88, "So they mean to attack me too?", 2.5);
        }
        // The AI answers the person on the other side being hit: each of its lines once, in a random order, `gap`
        // apart, then no more. Rogan (player 1, Chapter 0): "Don't let your guard down." (line 766; Harry: "when
        // player is attacked, make the AI (thomas rogan) play voice id 766"). Dan Taylor (player 2, Chapter 0): 679 and 669
        // (Harry: "use ID 679", "also use ID 669 too"). G (player 2, Chapters 1 to 5): Harry's six. (Harry: "once per
        // voice line* with a delay of 20 seconds in the prologue, and 50 seconds in the other chapters".)
        if (gs == 2 && lost && !ai::plays(p) && ai::plays(p ^ 1) && player_in_game(p ^ 1)) {
            static const std::vector<Hurt> kAnswer[3] = {
                {{766, "Don't let your guard down.", 2.0}},
                {{679, "We're running out of time, let's hurry!", 2.5}, {669, "Watch out!", 1.5}},
                {{191, "Lisa! Get a hold of yourself!", 2.5},
                 {190, "Lisa! Are you okay?", 2.0},
                 {301, "Are you okay?", 1.5},
                 {207, "We won't make it at this rate!", 2.0},
                 {307, "We can't go down!", 1.5},
                 {318, "Stay focused. Let's keep moving!", 2.5}},
            };
            const Who w = who(p ^ 1);
            const int set = w == Who::rogan ? 0 : w == Who::dan ? 1 : w == Who::g ? 2 : -1;
            // (The sloth boss's fight: the person's first hit in it gets its own answer, whatever the gap since the last
            // line (with the usual 0.5 s delay -- Harry: "there should be [a delay] there") and before any other, once a game -- Harry: G to Lisa "Shooting the body isn't doing it! Take out the ends of its arms
            // and legs!" (273), Lisa to G "We need to pull him away from the netting!" (531), "set the hit dialogue
            // delay to 0 and make this the first hit dialogue"; after the fight, the usual answers.)
            const bool sloth_g = w == Who::g && who(p) == Who::lisa, sloth_lisa = w == Who::lisa && who(p) == Who::g;
            bool sloth_now = false;
            if (!sloth_hit_said && (sloth_g || sloth_lisa) && ai::sloth_fight()) {
                sloth_hit_said = sloth_now = true;
                answer[p ^ 1].said = Clock::now();
                std::fprintf(stderr, "[lines] %s (AI) answers a hit in the sloth boss's fight: line %d in 0.5 s\n", who_name(w), sloth_g ? 273 : 531);
                if (sloth_g) say(273, "Shooting the body isn't doing it! Take out the ends of its arms and legs!", 4.0);
                else say(531, "We need to pull him away from the netting!", 2.5);
            } else if (set >= 0) next_line(answer[p ^ 1], kAnswer[set], "answers", w);
            // Lisa (the AI on player 1, Chapters 1 to 5; Harry's picks): first the one to whoever it is -- "G! Watch out!"
            // (435) or "Daniel! Are you okay?" (439) -- then her six for anyone, in a random order (Harry: "when G is
            // attacked, lisa doesnt say her special lines first"). Each once a game, `gap` apart.
            if (w == Who::lisa && !sloth_now) {
                static const std::vector<Hurt> kLisaAnswer = {
                    {436, "Are you okay?", 1.5},
                    {470, "I guess I wasn't ready for this...", 2.5},
                    {472, "Oh no...", 1.5},
                    {521, "I won't make the same mistake next time!", 2.5},
                    {522, "I let my guard down...", 2.0},
                    {549, "Watch out!", 1.5},
                };
                HurtState& h = answer[p ^ 1];
                const bool ready = !h.said || Clock::now() - *h.said >= gap;
                if (ready && daniel(p) && !lisa_daniel_said) {
                    lisa_daniel_said = true, h.said = Clock::now();
                    std::fprintf(stderr, "[lines] Lisa (AI) answers Daniel's hit: line 439 in 0.5 s\n");
                    say(439, "Daniel! Are you okay?", 2.0);
                } else if (ready && who(p) == Who::g && !lisa_g_said) {
                    lisa_g_said = true, h.said = Clock::now();
                    std::fprintf(stderr, "[lines] Lisa (AI) answers G's hit: line 435 in 0.5 s\n");
                    say(435, "G! Watch out!", 1.5);
                } else if (h.n < kLisaAnswer.size()) {
                    next_line(h, kLisaAnswer, "answers", w);
                }
            }
        }
        // The AI hit itself (the person on the other side): one of its lines, in a random order, each once a
        // game and `gap` apart, then no more. Rogan on player 1: 749, 757 and 754 (Harry: "if ai gets attacked,
        // play voice id 749, then dont play again for another 20 seconds", "randomise the dialogue too, when all 3
        // have played, dont play anymore dialogue for when he gets hurt"). Dan Taylor on player 2: 676, 677 and 681
        // (Harry: "for the lines that dan taylor uses when attacked"). G on player 2 in Chapters 1 to 5: Harry's 12 (192 and
        // 193 his "192" twice; 208 and 205 taken out -- 205's for the result screen now). (The words: Harry.)
        const Who hw = who(p);
        const int set = hw == Who::rogan ? 0 : hw == Who::dan ? 1 : hw == Who::g ? 2 : hw == Who::lisa ? 3 : hw == Who::daniel ? 4 : -1;
        if (gs == 2 && lost && set >= 0 && !first_hit_now && ai::plays(p) && !ai::plays(p ^ 1) && player_in_game(p ^ 1)) {
            static const std::vector<Hurt> kHurt[5] = {
                {{749, "Watch it!", 1.5},
                 {757, "This used to be so easy... I must be getting old.", 3.5},
                 {754, "These guys never change.", 2.5}},
                {{676, "This is just embarrassing...", 2.0},
                 {677, "Damn... If only the rest of the squad were here.", 2.5},
                 {681, "What are they trying to stop us from getting to?", 2.5}},
                {{192, "Ohh, that's going to leave a mark...", 2.5},
                 {193, "Got to be more careful.", 2.0},
                 {206, "Damn. They're tougher than I thought...", 2.5},
                 {214, "Oh no...", 1.5},
                 {247, "Oh no you don't!", 2.0},
                 {252, "That's enough!", 1.5},
                 {254, "Hey, no pushing!", 2.0},
                 {262, "I'm glad Rogan wasn't here to see that...", 2.5},
                 {263, "Ugh... Damn!", 2.0},
                 {302, "Unbelievable...", 1.5},
                 {304, "No...", 1.5},
                 {320, "Damn!", 1.5}},
                // (Lisa, the AI on player 1: Harry's 12.)
                {{437, "This is tough!", 1.5},
                 {438, "Can't give up!", 1.5},
                 {454, "G's so good, I know I can do better!", 2.5},
                 {469, "I can't let it end here!", 2.0},
                 {473, "You must be kidding me!", 2.0},
                 {474, "No way...", 1.5},
                 {507, "No! Get off me!", 2.0},
                 {511, "No, my gun!", 1.5},
                 {512, "Hey! Watch it!", 1.5},
                 {517, "Hey! That was sexual harassment!", 2.5},
                 {518, "I can't die yet!", 1.5},
                 {524, "I have to pull it together!", 2.0}},
                // (Daniel, the AI on player 2: Harry's 3, after his first-hit line, 88.)
                {{76, "We've got to keep going!", 1.5},
                 {81, "I wish father hadn't made them quite so strong.", 2.5},
                 {86, "I need to stop the wheel of fate!", 2.5}},
            };
            // (Time Attack, G: first "Damn! We lost time there! Let's hurry!" (265), once, before the rest -- Harry: "when G
            // gets hit, use these dialogue IDs only in Time Attack, and prioritise them over the other 'hit' dialogue".)
            // (Lisa hit with the final boss up -- Chapter 5, his health bar on screen: "But I made it this far..." (471),
            // once, before any other -- Harry.)
            // (And Daniel, the AI on player 2, the same way: "Don't you recognise me!?" (90) -- Harry.)
            if (hw == Who::daniel && !daniel_final_said && rd<int16_t>(0x002CB5AC) == 5 && ::hotd3::gpu::pgraph::glb::boss_bar_shown()) {
                daniel_final_said = true;
                hurt[p].said = Clock::now();
                std::fprintf(stderr, "[lines] Daniel (AI) hit by the final boss: line 90 in 0.5 s\n");
                say(90, "Don't you recognise me!?", 2.0);
            } else if (hw == Who::daniel && daniel_final_said && !daniel_final2_said && rd<int16_t>(0x002CB5AC) == 5 &&
                       ::hotd3::gpu::pgraph::glb::boss_bar_shown()) {
                // (His second for the final boss, `gap` after the first: "This isn't good enough! We can't defeat him like
                // this!" (83) -- Harry.)
                if (!hurt[p].said || Clock::now() - *hurt[p].said >= gap) {
                    daniel_final2_said = true;
                    hurt[p].said = Clock::now();
                    std::fprintf(stderr, "[lines] Daniel (AI) hit by the final boss again: line 83 in 0.5 s\n");
                    say(83, "This isn't good enough! We can't defeat him like this!", 4.0);
                }
            } else if (hw == Who::lisa && !lisa_final_said && rd<int16_t>(0x002CB5AC) == 5 && ::hotd3::gpu::pgraph::glb::boss_bar_shown()) {
                lisa_final_said = true;
                hurt[p].said = Clock::now();
                std::fprintf(stderr, "[lines] Lisa (AI) hit by the final boss: line 471 in 0.5 s\n");
                say(471, "But I made it this far...", 2.0);
            } else if (ta && hw == Who::g && !ta_hit_said) {
                if (!hurt[p].said || Clock::now() - *hurt[p].said >= gap) {
                    ta_hit_said = true;
                    hurt[p].said = Clock::now();
                    std::fprintf(stderr, "[lines] G (AI) hit in Time Attack: line 265 in 0.5 s\n");
                    say(265, "Damn! We lost time there! Let's hurry!", 3.0);
                }
            } else {
                next_line(hurt[p], kHurt[set], "hit", hw);
            }
        }
        lives_was[p] = lives;
    }
    // The sloth boss's last part: as it first idles before a lunge (before its orange meter fills), the partner's
    // word on it, straight away, once a game -- Harry: G "Oh he's a tough one! We got to drop him in that hole!" (274),
    // Lisa "Ngh, I can't take this smell anymore!" (532). (With the usual 0.5 s delay: "can you add a delay to both
    // dialogue? since they both start too early".)
    if (gs == 2 && !sloth_idle_said && ai::sloth_idle()) {
        const bool g_ai = ai::plays(1) && !ai::plays(0) && who(1) == Who::g, lisa_ai = ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa;
        if (g_ai || lisa_ai) {
            sloth_idle_said = true;
            std::fprintf(stderr, "[lines] %s (AI): the sloth boss idles before a lunge: line %d in 0.5 s\n", g_ai ? "G" : "Lisa", g_ai ? 274 : 532);
            if (g_ai) say(274, "Oh he's a tough one! We got to drop him in that hole!", 3.5);
            else say(532, "Ngh, I can't take this smell anymore!", 2.5);
        }
    }
    // And each lunge in that last part, G the AI: "Watch out!" (178) or "Die!" (219), at random, 0.15 s after its
    // mark shows -- 0.25 s before the AI's first shot at it, 0.4 s after the mark (Harry: "play the dialogue 0.25
    // seconds before the ai starts shooting the weak point", "when it lunges on the final phase").
    {
        static bool lunge_was = false;
        // (One lunge, one line: a new lunge needs 150 vblanks, 2.5 s, with none first -- its lunges come 7 s apart --
        // so a weak point that goes out of sight for a moment mid-lunge is still the same lunge.)
        static unsigned long lunge_last_vb = 0;
        const unsigned long vb_l = g_vblanks.load(std::memory_order_relaxed);
        const bool lunge_raw = ai::sloth_lunge();
        const bool lunge = lunge_raw && (lunge_was || !lunge_last_vb || vb_l > lunge_last_vb + 150);
        if (lunge_raw) lunge_last_vb = vb_l;
        // ("Die!" once a game, as Lisa's "G, over there!" below: it was picked anew at each lunge, three or more a
        // fight -- Harry: "G will keep saying "Die!" even though its supposed to play once".)
        static bool die_said = false;
        static uint32_t die_game = ~0u;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != die_game) die_game = g, die_said = false;
        if (gs == 2 && lunge && !lunge_was && ai::plays(1) && !ai::plays(0) && who(1) == Who::g) {
            const bool die = !die_said && roll(2) == 1;
            die_said = die_said || die;
            std::fprintf(stderr, "[lines] G (AI): the sloth boss lunges: line %d in 0.15 s\n", die ? 219 : 178);
            if (die) say_in(150, 219, "Die!", 1.0, false);
            else say_in(150, 178, "Watch out!", 1.5, false);
        }
        // (Lisa the AI: "Watch out!" (549) or "G, over there!" (554) -- Harry. The second once a game: "theres no limit
        // on her saying it once".)
        static bool there_said = false;
        static uint32_t there_game = ~0u;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != there_game) there_game = g, there_said = false;
        if (gs == 2 && lunge && !lunge_was && ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa) {
            const bool there = !there_said && roll(2) == 1;
            there_said = there_said || there;
            std::fprintf(stderr, "[lines] Lisa (AI): the sloth boss lunges: line %d in 0.15 s\n", there ? 554 : 549);
            if (there) say_in(150, 554, "G, over there!", 1.5, false);
            else say_in(150, 549, "Watch out!", 1.5, false);
        }
        lunge_was = lunge;
    }
    // Chapter 1's boss (Death): as its BOSS meter comes up, the partner's line, once a game -- Harry: G "Aim for its
    // weak point!" (321), Lisa "We don't have time to be playing tag!" (541).
    {
        static bool said = false;
        static uint32_t said_game = ~0u;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != said_game) said_game = g, said = false;
        if (gs == 2 && !said && rd<int16_t>(0x002CB5AC) == 1 && ::hotd3::gpu::pgraph::glb::boss_bar_shown()) {
            const bool g_ai = ai::plays(1) && !ai::plays(0) && who(1) == Who::g, lisa_ai = ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa;
            if (g_ai || lisa_ai) {
                said = true;
                std::fprintf(stderr, "[lines] %s (AI): Chapter 1's BOSS meter is up: line %d in 0.5 s\n", g_ai ? "G" : "Lisa", g_ai ? 321 : 541);
                if (g_ai) say(321, "Aim for its weak point!", 1.5);
                else say(541, "We don't have time to be playing tag!", 2.5);
            }
        }
    }
    // Chapter 4's boss (Death again, the Information Systems department), on the stage's normal way (its flag
    // 0x279E90[4] clear; 1 the reversed way, as Stage Selection sets it): G, the AI on player 2, "Stay on him!" (314)
    // as its BOSS meter comes up for the 5th time -- Harry; on the reversed way too (the 6th was "too late, it needs to
    // be one before"). (A meter gone under a second and back is the same one.)
    {
        static int bars = 0;
        static bool bar_was = false, said = false;
        static std::optional<Clock::time_point> bar_off;
        static uint32_t game = ~0u;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != game) game = g, bars = 0, bar_was = said = false, bar_off.reset();
        const bool ch4 = rd<int16_t>(0x002CB5AC) == 4, reversed = rd<uint8_t>(0x00279E90u + 4) != 0;
        const bool bar = ch4 && gs == 2 && ::hotd3::gpu::pgraph::glb::boss_bar_shown();
        if (bar && !bar_was && (!bar_off || Clock::now() - *bar_off > std::chrono::seconds(1))) {
            ++bars;
            std::fprintf(stderr, "[lines] Chapter 4's BOSS meter up (%d, %s way)\n", bars, reversed ? "reversed" : "normal");
            // (Lisa, the AI on player 1 -- Harry: at its 3rd on the normal way (as G's 281), "You must be kidding me!" (473);
            // at its 5th, both ways (as G's 314), "Let's keep after him!" (556).)
            const bool lisa_ai = ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa;
            if (bars == 3 && !reversed && lisa_ai) {
                std::fprintf(stderr, "[lines] Lisa (AI): Chapter 4's BOSS meter up the 3rd time: line 473 in 0.5 s\n");
                say(473, "You must be kidding me!", 2.0);
            }
            if (bars == 5 && lisa_ai) {
                std::fprintf(stderr, "[lines] Lisa (AI): Chapter 4's BOSS meter up the 5th time: line 556 in 0.5 s\n");
                say(556, "Let's keep after him!", 1.5);
            }
            // (On the normal way, Lisa, the AI on player 1, at its 6th: "G, behind you!" (553), at once -- Harry: "with no delay".)
            if (bars == 6 && !reversed && ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa) {
                std::fprintf(stderr, "[lines] Lisa (AI): Chapter 4's BOSS meter up the 6th time: line 553 now\n");
                say_in(0, 553, "G, behind you!", 1.5, false);
            }
            // (And on the normal way, at its 3rd: "He's got an overdeveloped sense of responsibility." (281) -- Harry.)
            if (bars == 3 && !reversed && ai::plays(1) && !ai::plays(0) && who(1) == Who::g) {
                std::fprintf(stderr, "[lines] G (AI): Chapter 4's BOSS meter up the 3rd time: line 281 in 0.5 s\n");
                say(281, "He's got an overdeveloped sense of responsibility.", 3.0);
            }
            if (bars == 5 && !said && ai::plays(1) && !ai::plays(0) && who(1) == Who::g) {
                said = true;
                std::fprintf(stderr, "[lines] G (AI): Chapter 4's BOSS meter up the %dth time: line 314 in 0.5 s\n", bars);
                say(314, "Stay on him!", 1.2);
            }
            // (G, the AI on player 2, at its 8th: "Go back to hell!" (222) -- Harry.)
            if (bars == 8 && ai::plays(1) && !ai::plays(0) && who(1) == Who::g) {
                std::fprintf(stderr, "[lines] G (AI): Chapter 4's BOSS meter up the 8th time: line 222 in 0.5 s\n");
                say(222, "Go back to hell!", 1.4);
            }
        }
        // (Beaten: its green health bar, the boss's whole life, run down to nothing while it's up -- G, the AI on player
        // 2, "Try to stay dead this time." (197) -- Harry. Down from some health in the same showing, so a bar that
        // fills up from empty as it comes up isn't taken for it; and once low, no green drawn for a fifth of a second
        // in a frame that's up counts as empty.)
        {
            static bool beaten_said = false, up_was = false;
            static uint32_t beaten_game = ~0u;
            static float peak = 0.0f, last_green = 1.0f;
            static std::optional<Clock::time_point> no_green;
            if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != beaten_game) beaten_game = g, beaten_said = false;
            if (bar && !up_was) peak = 0.0f, last_green = 1.0f, no_green.reset();
            up_was = bar;
            bool empty = false;
            if (bar) {
                const float green = ::hotd3::gpu::pgraph::glb::boss_green();
                if (green >= 0.0f) {
                    last_green = green, no_green.reset(), peak = std::max(peak, green);
                    empty = peak >= 0.05f && green <= 0.01f;
                } else if (!no_green) no_green = Clock::now();
                else empty = peak >= 0.05f && last_green < 0.15f && Clock::now() - *no_green > std::chrono::milliseconds(200);
            }
            if (!beaten_said && ch4 && gs == 2 && empty) {
                beaten_said = true;
                std::fprintf(stderr, "[lines] Chapter 4's boss beaten (its health bar empty, meter %d)\n", bars);
                if (ai::plays(1) && !ai::plays(0) && who(1) == Who::g) {
                    std::fprintf(stderr, "[lines] G (AI): Chapter 4's boss beaten: line 197 in 0.5 s\n");
                    say(197, "Try to stay dead this time.", 2.6);
                }
            }
        }
        if (bar) bar_off.reset();
        else if (bar_was) bar_off = Clock::now();
        bar_was = bar;
    }
    // Chapter 4, the knife-carrying guards coming down the corridor after the rescue: G, the AI on player 2, "Oh no,
    // it's you guys again..." (218) -- Harry's F9 captures: path segment 0x277134 at 9 on the reversed way, 23 on the
    // normal way (crawling out under the shutter). Once a game, as they first show in that segment.
    {
        static bool said = false;
        static uint32_t game = ~0u;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != game) game = g, said = false;
        const bool reversed = rd<uint8_t>(0x00279E90u + 4) != 0;
        // (Development: each new path segment in Chapter 4, to place lines by it.)
        static int seg_was = -1;
        if (const int seg = rd<uint16_t>(0x00277134); rd<int16_t>(0x002CB5AC) == 4 && seg != seg_was)
            std::fprintf(stderr, "[lines] Chapter 4 (%s way): path segment %d\n", reversed ? "reversed" : "normal", seg), seg_was = seg;
        if (!said && gs == 2 && rd<int16_t>(0x002CB5AC) == 4 && rd<uint16_t>(0x00277134) == (reversed ? 9 : 23) && ai::knife_guards() &&
            ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa) {
            // (Lisa, the AI on player 1: "Don't underestimate me just because I'm a girl!" (444) -- Harry.)
            said = true;
            std::fprintf(stderr, "[lines] Lisa (AI): Chapter 4's knife guards: line 444 in 0.5 s\n");
            say(444, "Don't underestimate me just because I'm a girl!", 3.3);
        }
        if (!said && gs == 2 && rd<int16_t>(0x002CB5AC) == 4 && rd<uint16_t>(0x00277134) == (reversed ? 9 : 23) && ai::knife_guards() &&
            ai::plays(1) && !ai::plays(0) && who(1) == Who::g) {
            said = true;
            std::fprintf(stderr, "[lines] G (AI): Chapter 4's knife guards (segment %d): line 218 in 0.5 s\n", reversed ? 9 : 23);
            say(218, "Oh no, it's you guys again...", 3.0);
        }
    }
    // The elevators, Chapter 0's (Rogan and Dan Taylor) and Chapter 5's on the way to the last boss (Lisa and Daniel):
    // the zombies hanging on to it (health 10000: Harry's F9 capture) all shot off, at once, the AI
    // partner's "Goodnight!" -- Harry. Once a chapter a game.
    {
        struct Night { Who w; int id; const char* text; double s; };
        // (Harry's picks: Rogan 787 or 788 at random; Dan Taylor has none -- "use ID 673". Not Lisa's or Daniel's in
        // Chapter 5 -- Harry: "Daniel is talking during that moment".)
        static const std::vector<Night> kNight = {
            {Who::rogan, 787, "Goodnight!", 0.9}, {Who::rogan, 788, "Goodnight!", 1.2}, {Who::dan, 673, "That was for my buddies...", 1.3},
        };
        static bool said[6] = {};
        static uint32_t game = ~0u;
        static bool hung = false;
        static std::optional<Clock::time_point> gone;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != game) game = g, std::fill(std::begin(said), std::end(said), false), hung = false, gone.reset();
        const int ch = rd<int16_t>(0x002CB5AC);
        if (ch == 0 && gs == 2 && !said[ch]) {
            // (No wait -- Harry: "remove the delay": as soon as the last is off.)
            if (ai::zombies_hanging()) hung = true, gone.reset();
            else if (hung && !gone) gone = Clock::now();
            if (hung && gone) {
                hung = false, gone.reset(), said[ch] = true;
                std::fprintf(stderr, "[lines] Chapter %d: the zombies hanging on are all off\n", ch);
                const int side = ai::plays(0) && !ai::plays(1) ? 0 : ai::plays(1) && !ai::plays(0) ? 1 : -1;
                std::vector<const Night*> mine;
                if (side >= 0)
                    for (const Night& n : kNight)
                        if (who(side) == n.w) mine.push_back(&n);
                if (!mine.empty()) {
                    const Night& n = *mine[size_t(roll(int(mine.size())))];
                    std::fprintf(stderr, "[lines] %s (AI): Goodnight, line %d now\n", who_name(n.w), n.id);
                    say_in(0, n.id, n.text, n.s, false);
                }
            }
        } else hung = false, gone.reset();
    }
    // The Bio Lab (stage 3), its first RESCUE! event over (G grabbed and saved on the normal way, Lisa on the
    // reversed way -- Harry's F9 captures): Lisa, the AI on player 1, "The further we go, the thicker the
    // foliage gets..." (536, unused in the game) 5.5 s on -- Harry ("a 2.5 second delay", then "5.5 seconds"), including the reverse stage
    // too". Once a game.
    {
        // (Its end: the rescued one's thanks, the game's line 261 (G's, the normal way) or 518 (Lisa's, the reversed
        // way, where she was the one grabbed -- Harry's log of each), or the event's end as the AI sees it.)
        static bool said = false, was = false;
        static uint32_t game = ~0u, seen = 0;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != game) game = g, said = was = false;
        const bool bio = rd<int16_t>(0x0027A118) == 3, on = bio && ai::rescue_on();
        uint32_t vn = 0;
        const int v = kernel::game_voice(vn);
        const bool thanks = vn != seen && (v == 261 || v == 518);
        seen = vn;
        if (((was && !on) || thanks) && !said && bio && gs == 2) {
            said = true;
            std::fprintf(stderr, "[lines] the Bio Lab's first RESCUE! event is over\n");
            if (ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa && player_in_game(1)) {
                std::fprintf(stderr, "[lines] Lisa (AI): after the Bio Lab's first rescue: line 536 in 5.5 s\n");
                say_in(5500, 536, "The further we go, the thicker the foliage gets...", 2.76, false);
            }
        }
        was = on;
    }
    // The Bio Lab's boss (The Sun, the tree boss), G the AI on player 2 with Lisa (Harry's picks), each once a game:
    // as its fight begins, its BOSS meter up, "The Face! Aim for the face on the surface!" (277); as its tentacles
    // first come at the players, "Watch out for the tentacles!" (278) and "Aim for its weak point!" (321); and as its
    // head comes down (at half health, the tentacles pulled back), "Hmm... That's a big one." (267) and "Lisa! Go for
    // the head!" (269). (Known by the AI's own view of the boss: ai_player.cpp's tree boss parts.)
    {
        static bool fight = false, claws = false, head = false;
        static uint32_t said_game = ~0u;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != said_game) said_game = g, fight = claws = head = false;
        // (Its state in hotd3.log as it changes: the BOSS bar, the boss's parts drawn, its fight, a claw coming, its
        // head out -- Harry's run where none of the lines came.)
        {
            static int was = -1;
            const int now = int(::hotd3::gpu::pgraph::glb::boss_bar_shown()) | int(ai::tree_drawn()) << 1 | int(ai::tree_fight_on()) << 2 |
                            int(ai::tree_claw()) << 3 | int(ai::tree_head()) << 4;
            if (now != was && (now & 3) != 0 && rd<int16_t>(0x002CB5AC) == 3)
                std::fprintf(stderr, "[lines] tree boss: bar %d parts %d fight %d claw %d head %d\n", now & 1, now >> 1 & 1, now >> 2 & 1, now >> 3 & 1, now >> 4 & 1);
            was = now;
        }
        if (gs == 2 && ai::plays(1) && !ai::plays(0) && who(1) == Who::g && who(0) == Who::lisa) {
            if (!fight && ai::tree_fight_on()) {
                fight = true;
                std::fprintf(stderr, "[lines] G (AI): The Sun's fight begins: line 277 in 0.5 s\n");
                say(277, "The Face! Aim for the face on the surface!", 3.2);
            } else if (fight && !claws && ai::tree_claw()) {
                claws = true;
                std::fprintf(stderr, "[lines] G (AI): The Sun's tentacles come: lines 278 and 321 in 0.5 s\n");
                say2(278, "Watch out for the tentacles!", 1.7, 321, "Aim for its weak point!", 1.5);
            } else if (fight && !head && ai::tree_head()) {
                head = claws = true;
                std::fprintf(stderr, "[lines] G (AI): The Sun's head is out: lines 267 and 269 now\n");
                // (At once -- Harry: "make the dialogue have no delay".)
                say_in(0, 267, "Hmm... That's a big one.", 2.9, false);
                then.push_back(Line{Clock::time_point{}, 269, "Lisa! Go for the head!", 1.9});
            }
        }
    }
    // And Lisa the AI on player 1 with G (Harry's picks; nothing on the way into the room, nor as the fight begins):
    // as the tentacles first come, "Just, stay, away, from me!" (480); as its head comes down, "Remember, even the
    // prettiest of roses has its thorns." (395); and as it first spits the white stuff, after that line, "G, above
    // you!" (552).
    {
        static bool claws = false, head = false, spit = false;
        static Clock::time_point head_at;
        static uint32_t said_game = ~0u;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != said_game) said_game = g, claws = head = spit = false;
        if (gs == 2 && ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa && who(1) == Who::g && ai::tree_fight_on()) {
            if (!claws && !head && ai::tree_claw()) {
                claws = true;
                std::fprintf(stderr, "[lines] Lisa (AI): The Sun's tentacles come: line 480 in 0.5 s\n");
                say(480, "Just, stay, away, from me!", 4.5);
            } else if (!head && ai::tree_head()) {
                head = claws = true, head_at = Clock::now();
                std::fprintf(stderr, "[lines] Lisa (AI): The Sun's head is out: line 395 now\n");
                say_in(0, 395, "Remember, even the prettiest of roses has its thorns.", 5.0, false);  // (at once: as G's)
            } else if (head && !spit && ai::tree_spit() && Clock::now() >= head_at + std::chrono::milliseconds(5800)) {
                spit = true;
                std::fprintf(stderr, "[lines] Lisa (AI): The Sun spits: line 552 in 0.5 s\n");
                say(552, "G, above you!", 1.8);
            }
        }
    }
    // The chapter RESULT screen in arcade play, G the AI on player 2 and Lisa the person on player 1: once its grades
    // are up, G's word on them (Harry's picks): on his own grade, or on Lisa's if hers is the better one ("if Lisa
    // gets A rank, but G (AI) got B rank, play ID 262"). Grades 0 S to 5 E (gl_backend.cpp's chapter_grade).
    // (Said as the LIFE BONUS popup comes up over the grades -- Harry: "the dialogue should also start playing when it
    // shows the LIFE BONUS or TIME BONUS popup"; or 5 s after the AI's grade, if no popup is seen.) And the same for
    // Lisa, the AI on player 1, with G the person on player 2 (Harry's picks for her).
    {
        static bool said = false;
        static int grade[2] = {-1, -1};  // (the last letters seen on this screen, by player)
        static std::optional<Clock::time_point> ai_seen, last_up;
        const int now_grade[2] = {::hotd3::gpu::pgraph::glb::chapter_grade(0), ::hotd3::gpu::pgraph::glb::chapter_grade(1)};
        const bool popup = ::hotd3::gpu::pgraph::glb::bonus_popup();
        if (now_grade[0] >= 0 || now_grade[1] >= 0 || popup) last_up = Clock::now();
        if (last_up && Clock::now() - *last_up > std::chrono::seconds(2)) said = false, ai_seen.reset(), last_up.reset(), grade[0] = grade[1] = -1;
        for (int p = 0; p < 2; ++p)
            if (now_grade[p] >= 0) grade[p] = now_grade[p];
        // (Not on the PLAYER RANKING or the NAME ENTRY after a game: the ranking shows grade letters too, and the
        // chapter's line came up there -- Harry: "the AI spoke and its still allowed on the rankings screen".)
        const bool end_screens = gs >= 11 && gs <= 14;
        const int a = end_screens ? -1 : ai::plays(1) && !ai::plays(0) && who(1) == Who::g ? 1 : ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa ? 0 : -1;
        if (a >= 0 && grade[a] >= 0 && !ai_seen) ai_seen = Clock::now();
        if (a >= 0 && grade[a] >= 0 && !said && (popup || Clock::now() - *ai_seen > std::chrono::seconds(5))) {
            said = true;
            const int ag = grade[a], pg = grade[a ^ 1];  // (the AI's grade, the person's)
            static const Hurt kNone = {0, nullptr, 0};
            static const Hurt kG[6][2] = {
                {{187, "Hm... What do you think, Rogan?", 3.0}, {195, "Should've stayed out of my own way.", 2.5}},
                {{196, "Reminds me of my younger days...\nGuess I'm not too old just yet.", 4.5}, {194, "Alright, let's keep this up.", 2.5}},
                {{202, "Hm... Good enough for government work...", 3.0}, {202, "Hm... Good enough for government work...", 3.0}},
                {{205, "They're tougher than I thought!\nI need to take this more seriously...", 4.5}, {205, "They're tougher than I thought!\nI need to take this more seriously...", 4.5}},
                {{207, "We won't make it at this rate!", 2.0}, {207, "We won't make it at this rate!", 2.0}},
                {{208, "Rogan would laugh if he saw me like this...", 3.0}, {208, "Rogan would laugh if he saw me like this...", 3.0}},
            };
            // (G on Lisa's better grade, S to D.)
            static const Hurt kGOnLisa[5] = {
                {259, "Good job!", 1.5},
                {262, "I'm glad Rogan wasn't here to see that...", 3.0},
                {318, "Stay focused... Let's keep moving!", 2.5},
                {266, "That was embarrassing...", 2.0},
                {302, "Unbelievable...", 1.5},
            };
            // (Time Attack, G: on the better grade of the two -- "for time attack ranks when AI is G"; none for S or E.)
            static const Hurt kGTA[6][2] = {
                {kNone, kNone},
                {{203, "Rogan probably could have done this\nabout 5 seconds faster...", 4.0}, {203, "Rogan probably could have done this\nabout 5 seconds faster...", 4.0}},
                {{201, "Looks like we managed to save a little bit of time...", 3.5}, {200, "I know we can do this faster!", 2.5}},
                {{209, "We're moving too slowly!\nI'm getting too old for this...", 4.0}, {209, "We're moving too slowly!\nI'm getting too old for this...", 4.0}},
                {{211, "We should be able to do this faster!", 2.5}, {211, "We should be able to do this faster!", 2.5}},
                {kNone, kNone},
            };
            // (Lisa, S to E.)
            static const Hurt kLisa[6][2] = {
                {{443, "Yeah! I'm pretty good at this!", 2.5}, {443, "Yeah! I'm pretty good at this!", 2.5}},
                {{447, "I'm on a roll!", 1.5}, {448, "This is getting kind of fun!", 2.0}},
                {{449, "We can still make it, just barely...", 2.5}, {449, "We can still make it, just barely...", 2.5}},
                {{462, "Hmph, maybe I should've practiced some more...", 3.0}, {462, "Hmph, maybe I should've practiced some more...", 3.0}},
                {{463, "What will I tell Mom if I can't find Dad on time?", 3.0}, {463, "What will I tell Mom if I can't find Dad on time?", 3.0}},
                {{470, "I guess I wasn't ready for this...", 2.5}, {473, "You must be kidding me!", 2.0}},
            };
            // (Lisa on G's better grade: S has no line yet; A or B, and C or D.)
            static const Hurt kLisaOnG[5][2] = {
                {{516, "Thanks! I can see how you and Dad made a good team!", 3.5}, {516, "Thanks! I can see how you and Dad made a good team!", 3.5}},
                {{454, "G's so good, I know I can do better!", 2.5}, {454, "G's so good, I know I can do better!", 2.5}},
                {{454, "G's so good, I know I can do better!", 2.5}, {454, "G's so good, I know I can do better!", 2.5}},
                {{437, "This is tough!", 1.5}, {470, "I guess I wasn't ready for this...", 2.5}},
                {{437, "This is tough!", 1.5}, {470, "I guess I wasn't ready for this...", 2.5}},
            };
            // (Time Attack, Lisa: S to D; none for E.)
            static const Hurt kLisaTA[6][2] = {
                {{457, "Okay, this isn't a bad pace!", 2.0}, {459, "Okay, this isn't a bad pace!", 2.0}},
                {{449, "We can still make it! Just barely!", 2.5}, {458, "Okay, this isn't a bad pace.", 2.0}},
                {{450, "We've still got some time, but we better hurry!", 3.0}, {453, "I can do this faster! I know I can...", 2.5}},
                {{461, "I can't afford to slow down! I need to find Dad!", 3.0}, {464, "That took too long,\nbut we can still make up for it!", 3.0}},
                {{466, "We're taking too much time...", 2.0}, {467, "We need to pick up the pace\nif we're going to survive this!", 3.0}},
                {kNone, kNone},
            };
            const bool ta_screen = rd<uint32_t>(0x0027A3E0) == 1;
            const int r = roll(2);
            const Hurt* l = nullptr;
            // (In Time Attack, on the better of the two grades -- Harry: "check if the players rank is higher than the
            // AIs rank ... use whoever had the highest rank and respond to that corresponding rank".)
            const int tg = pg >= 0 && pg < ag ? pg : ag;
            // (And where Time Attack has no line for a grade -- G's S and E, Lisa's E -- the Arcade one for it: Harry,
            // "just use the Arcade mode dialogue in that case".)
            if (a == 1) l = ta_screen ? (kGTA[tg][r].text ? &kGTA[tg][r] : &kG[tg][r]) : pg >= 0 && pg < ag ? &kGOnLisa[pg] : &kG[ag][r];
            else if (ta_screen) l = kLisaTA[tg][r].text ? &kLisaTA[tg][r] : &kLisa[tg][r];
            else if (pg >= 0 && pg < ag && kLisaOnG[pg][r].text) l = &kLisaOnG[pg][r];
            else l = &kLisa[ag][r];
            const char* const ai_name = a == 1 ? "G" : "Lisa";
            if (!l->text) {
                std::fprintf(stderr, "[lines] result screen: %s (AI) %c, no line for it\n", ai_name, "SABCDE"[ag]);
            } else {
                std::fprintf(stderr, "[lines] result screen (%s): %s (AI) %c, the person %c: line %d in 0.5 s\n", popup ? "bonus popup" : "no popup seen",
                             ai_name, "SABCDE"[ag], pg >= 0 ? "SABCDE"[pg] : '-', l->id);
                say_at = Line{Clock::now() + std::chrono::milliseconds(500), l->id, l->text, l->s, true};
            }
        }
    }
    // The end ranking after the ending (the agent level): Lisa, the AI on player 1, at SS -- "I guess finding Dad took
    // the weight off my shoulders!" (446; Harry). Once a game.
    {
        static bool ss_said = false;
        static uint32_t ss_game = 0;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != ss_game) ss_game = g, ss_said = false;
        if (!ss_said && ai::plays(0) && !ai::plays(1) && ::hotd3::gpu::pgraph::glb::end_rank_ss(0) && rd<int16_t>(0x002CB5AC) != 0) {
            ss_said = true;
            std::fprintf(stderr, "[lines] Lisa (AI) at SS on the end ranking: line 446 in 0.5 s\n");
            say_at = Line{Clock::now() + std::chrono::milliseconds(500), 446, "I guess finding Dad took the weight off my shoulders!", 3.0, true};
        }
    }
    // Time Attack: the clock turns red (under 10 s, 600 frames -- Harry's F9 capture at 09"16, the clock 550), and the AI
    // says it's running out of time (Harry: "you should play the "We're running out of time!" dialogue when it goes
    // red"). Once each time it goes red: again only after time is added back.
    {
        static bool red_said = false;
        const int32_t clock = rd<int32_t>(0x00276C40);
        if (rd<uint32_t>(0x0027A3E0) != 1 || clock > 660) red_said = false;
        else if (gs == 2 && clock > 0 && clock < 600 && !red_said) {
            red_said = true;
            for (int p = 0; p < 2; ++p) {
                if (!ai::plays(p) || ai::plays(p ^ 1) || !player_in_game(p) || !player_in_game(p ^ 1)) continue;
                static const Hurt kRogan = {759, "We can't let everyone's death be in vain.", 3.5};
                static const Hurt kDan = {679, "We're running out of time, let's hurry!", 2.5};
                // (G: one of three -- Harry: "when timer goes red, play either".)
                static const Hurt kG[3] = {{212, "Hurry! There's no time!", 2.0}, {213, "Damn! There's not enough time!", 2.5}, {293, "Let's move!", 1.5}};
                static const Hurt kLisa[4] = {{466, "We're taking too much time.", 2.0}, {468, "We can't get slowed down here!", 2.0},
                                              {469, "I can't let it end here!", 2.0}, {542, "Dad! Where are you!?", 2.0}};
                const Who w = who(p);
                // (Daniel: one of five -- Harry's picks.)
                static const Hurt kDaniel[5] = {{76, "We've got to keep going!", 1.5}, {80, "This isn't fast enough! We need more time!", 3.5},
                                                {84, "We need more time!", 1.5}, {85, "This is taking more time than I planned...", 2.5},
                                                {87, "So, I guess you win, father...", 3.0}};
                const Hurt* l = w == Who::rogan ? &kRogan : w == Who::dan ? &kDan : w == Who::g ? &kG[roll(3)] : w == Who::lisa ? &kLisa[roll(4)]
                              : w == Who::daniel ? &kDaniel[roll(5)] : nullptr;
                if (!l) continue;
                // (At once, with no half second first -- Harry: "when the TIME ATTACK wheel goes red, make sure there is no
                // delay for all voices".)
                std::fprintf(stderr, "[lines] Time Attack clock red (%d frames): %s (AI) line %d now\n", int(clock), who_name(w), l->id);
                say_in(0, l->id, l->text, l->s, false);
            }
        }
    }
    // The choice screens, G the AI on player 2 (Harry's picks). The elevator's floor choice: "Figure out where we're
    // going.", "Where are we going?" or "I'll leave it up to you." a quarter of a second after it comes up ("with a 0.25
    // second delay from when the floor select screen appears"); its third time in a game, when the one floor left is
    // taken for the players, "So this is our only choice..." or "Looks like we have no choice...". (A game started at a
    // later chapter -- Debug mode -- has passed one choice for each route chapter before it.) Chapter 1's approach
    // (ENTRANCE or PARKING): "Which way?".
    {
        static bool floor_was = false, approach_was = false;
        static int floors = 0, start_chapter = -1;
        static uint32_t floors_game = 0;
        if (gs == 2 && start_chapter < 0) start_chapter = rd<int16_t>(0x002CB5AC);
        const bool floor = ::hotd3::gpu::pgraph::glb::choice_screen_up(0), approach = ::hotd3::gpu::pgraph::glb::choice_screen_up(1);
        // (Player 2 is G in Chapters 1 to 4 even before his arm has been drawn: the approach choice comes up first
        // thing in Chapter 1, before he is known by it, and G said nothing there -- Harry: "isnt G supposed to say
        // something on the approach screen?")
        const int ch = rd<int16_t>(0x002CB5AC);
        const bool p2_g = who(1) == Who::g || (who(1) == Who::unknown && ch >= 1 && ch <= 4);
        const bool g_ai = ai::plays(1) && !ai::plays(0) && p2_g && player_in_game(0);
        const bool lisa_ai = ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa && player_in_game(1);
        static int floor_nth = 0;
        if (floor && !floor_was) floor_nth = floors + 1 + std::max(0, start_chapter - 1);
        // (Lisa: on the floor choice, one of Harry's five; on the floor taken, one of his four as the screen goes;
        // on the one floor left, "This is the only floor that we can get to." (560).)
        if (lisa_ai && floor && !floor_was) {
            static const Hurt kLook[5] = {{445, "Maybe we should've asked one of them for directions?", 3.0}, {519, "Now THAT was scary!", 2.0},
                                          {561, "This place gives me the creeps!", 2.0}, {570, "Now THAT was the low point of my life.", 3.0},
                                          {574, "This place is depressing...", 2.0}};
            static const Hurt kOnly = {560, "This is the only floor that we can get to.", 3.0};
            const Hurt& l = floor_nth >= 3 ? kOnly : kLook[roll(5)];
            std::fprintf(stderr, "[lines] Lisa (AI) on the floor choice: line %d in 0.25 s\n", l.id);
            say_in(250, l.id, l.text, l.s, true);
        }
        if (lisa_ai && !floor && floor_was && floor_nth < 3) {
            static const Hurt kPick[4] = {{546, "Okay, we'll go here.", 2.0}, {547, "Okay... here!", 1.5}, {548, "Okay, let's try this...", 2.0}, {551, "Okay!", 1.0}};
            const Hurt& l = kPick[roll(4)];
            std::fprintf(stderr, "[lines] Lisa (AI) on the floor taken: line %d in 0.25 s\n", l.id);
            say_in(250, l.id, l.text, l.s, true);
        }
        if (floor && !floor_was) {
            ++floors;
            const int nth = floors + std::max(0, start_chapter - 1);
            std::fprintf(stderr, "[lines] floor choice %d this game (chapter %d, started at %d)%s\n", nth, int(rd<int16_t>(0x002CB5AC)), start_chapter,
                         g_ai ? "" : ", no AI G");
            if (g_ai) {
                static const Hurt kPick[3] = {{289, "Figure out where we're going.", 2.5}, {290, "Where are we going?", 2.0}, {291, "I'll leave it up to you.", 2.0}};
                static const Hurt kOnly[2] = {{322, "So this is our only choice...", 2.5}, {327, "Looks like we have no choice...", 2.5}};
                const Hurt& l = nth >= 3 ? kOnly[roll(2)] : kPick[roll(3)];
                std::fprintf(stderr, "[lines] G (AI) on the floor choice: line %d in 0.25 s\n", l.id);
                say_in(250, l.id, l.text, l.s, true);
            }
        }
        if (approach && !approach_was && g_ai && rd<int16_t>(0x002CB5AC) == 1) {
            std::fprintf(stderr, "[lines] G (AI) on the approach choice: line 306 in 0.5 s\n");
            say_in(500, 306, "Which way?", 1.5, true);
        }
        floor_was = floor, approach_was = approach;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != floors_game) floors_game = g, floors = 0, start_chapter = -1;
    }
    // The game ended in Chapter 0, and the end ranking (the agent level) comes up: the AI's last word, Rogan's 759 or
    // Dan's 679, once (Harry: "for the out of time dialogue, that should still be used by rogan and taylor", "that is
    // if the game ends on chapter 0, which then the game takes you to the end ranking screen").
    static bool ranking_was = false, ranking_said = false;
    const bool ranking = gs == 11 || gs == 12;
    if (ranking && !ranking_was && !ranking_said && rd<int16_t>(0x002CB5AC) == 0 && !ai::plays_both())
        for (int p = 0; p < 2; ++p) {
            if (!ai::plays(p)) continue;
            const Who w = who(p);
            const Hurt* l = nullptr;
            static const Hurt kRogan = {759, "We can't let everyone's death be in vain.", 3.5};
            static const Hurt kDan = {679, "We're running out of time, let's hurry!", 2.5};
            if (w == Who::rogan) l = &kRogan;
            else if (w == Who::dan) l = &kDan;
            if (!l) continue;
            ranking_said = true;
            std::fprintf(stderr, "[lines] the game ended in Chapter 0: %s (AI) says line %d at the end ranking\n", who_name(w), l->id);
            say_at = Line{Clock::now() + std::chrono::milliseconds(500), l->id, l->text, l->s, true};
        }
    ranking_was = ranking;
    // Lines after a cutscene, known by the game's own line in it (kernel/io.cpp game_voice: its number, the same in
    // every language): as the cutscene ends and play is back, the partner's line, 1.6 s on (Harry's timing). Harry: Chapter 1's boss,
    // its last part, on the last stretch to the button that closes the gate -- Lisa "That button..." (529), G "Let's
    // move!" (293).
    {
        struct After { int game_line; int lisa_id; const char* lisa; double lisa_s; int g_id; const char* g; double g_s; };
        static const After kAfter[] = {
            {285, 529, "That button...", 1.5, 293, "Let's move!", 1.0},  // (the Entrance's cutscene: "We can't go this way!")
        };
        static uint32_t seen_n = 0, kitchen_n = 0;
        static const After* armed = nullptr;
        static bool daniel_armed = false, daniel_wheel_armed = false;  // (Chapter 5's lines 456 and 79: below)
        static bool button_said = false;  // (Chapter 1's last stretch to the button: by one cue or the other, once a game)
        static bool cut_was = false;
        uint32_t n = 0;
        const int gv = kernel::game_voice(n);
        if (n != seen_n) {
            seen_n = n;
            for (const After& a : kAfter)
                if (a.game_line == gv) armed = &a;
            if (gv == 456) daniel_armed = true;
            if (gv == 79) daniel_wheel_armed = true;
        }
        const bool cut = ::hotd3::gpu::pgraph::glb::cutscene_hides_crosshair(1);
        // (Chapter 5: after the cutscene where Lisa asks "What is it that they're trying to protect?" (the game's line
        // 456), Daniel, the AI on player 2, says 122 to 126 one after the other -- Harry: "Play 122, then after that
        // play 123, then 124, then 125 and finally 126".)
        if (daniel_armed && cut_was && !cut && gs == 2) {
            daniel_armed = false;
            if (ai::plays(1) && !ai::plays(0) && who(1) == Who::daniel && player_in_game(1)) {
                std::fprintf(stderr, "[lines] Daniel (AI) after the cutscene with the game's line 456: lines 122 to 126 in 0.5 s\n");
                // (Each 0.5 s after the one before ends, and the last 2 s after -- Harry's timing. The lengths are the
                // clips' own.)
                say(122, "They were built with 3 orders imprinted in their brains.", 2.39);
                then.push_back(Line{Clock::time_point{}, 123, "The first is self-defence...", 1.46, false, 500});
                then.push_back(Line{Clock::time_point{}, 124, "...the second was don't let anyone come near this building...", 2.80, false, 500});
                then.push_back(Line{Clock::time_point{}, 125, "...and finally, don't attack me.", 1.86, false, 500});
                then.push_back(Line{Clock::time_point{}, 126, "I guess I'm not very high on their priorities though...", 2.06, false, 2000});
            }
        }
        // (Chapter 5: after the cutscene where Daniel says "The accursed Wheel of Fate... Just wait." (the game's line 79 --
        // Harry), Daniel, the AI on player 2: "I didn't realise there were so
        // many of them now..." (89) 1.5 s on -- Harry: "begin 1.5 seconds after the cutscene ends".)
        if (daniel_wheel_armed && cut_was && !cut && gs == 2) {
            daniel_wheel_armed = false;
            if (ai::plays(1) && !ai::plays(0) && who(1) == Who::daniel && player_in_game(1)) {
                std::fprintf(stderr, "[lines] Daniel (AI) after the cutscene with the game's line 79: line 89 in 1.5 s\n");
                say_in(1500, 89, "I didn't realise there were so many of them now...", 2.5, false);
            }
        }
        // (The DBR Institute stage's kitchen: as Lisa's "Ugh, terrible..." (the game's line 573, 1.37 s long) ends, the
        // partner's line -- Harry: Lisa, the AI on player 1, "Dinner time is over!" (386) 1.5 s on; G, the AI on
        // player 2, "You know, eating people isn't a very good habit." (272) 1 s on.)
        static std::optional<Clock::time_point> kitchen_at, claws_at;
        if (n != kitchen_n) {
            kitchen_n = n;
            if (gv == 573) kitchen_at = Clock::now() + std::chrono::milliseconds(1370);
            if (gv == 278 && !::hotd3::gpu::pgraph::glb::boss_bar_shown()) claws_at = Clock::now() + std::chrono::milliseconds(1210);
        }
        // (The Bio Lab, the tentacle claws' first coming: as G's "Watch out for the tentacles!" (the game's line 278,
        // 1.21 s) ends, Lisa, the AI on player 1, "What the hell are these things?" (543, unused in the game) 0.5 s on
        // -- Harry: "supposed to be used when the tentacle claws first appear, after G says ...".)
        if (claws_at && Clock::now() >= *claws_at) {
            claws_at.reset();
            if (ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa && player_in_game(1)) {
                std::fprintf(stderr, "[lines] Lisa (AI) after the game's line 278 (the tentacle claws): line 543 in 0.5 s\n");
                say(543, "What the hell are these things?", 1.71);
            }
        }
        if (kitchen_at && Clock::now() >= *kitchen_at) {
            kitchen_at.reset();
            if (ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa && player_in_game(1)) {
                std::fprintf(stderr, "[lines] Lisa (AI) after the game's line 573 (the kitchen): line 386 in 1.5 s\n");
                say_in(1500, 386, "Dinner time is over!", 1.38, false);
            } else if (ai::plays(1) && !ai::plays(0) && who(1) == Who::g && player_in_game(0)) {
                std::fprintf(stderr, "[lines] G (AI) after the game's line 573 (the kitchen): line 272 in 1.0 s\n");
                say_in(1000, 272, "You know, eating people isn't a very good habit.", 2.38, false);
            }
        }
        if (armed && cut_was && !cut && gs == 2) {
            const bool g_ai = ai::plays(1) && !ai::plays(0) && player_in_game(0), lisa_ai = ai::plays(0) && !ai::plays(1) && player_in_game(1);
            if (g_ai || lisa_ai) {
                std::fprintf(stderr, "[lines] %s (AI) after the cutscene with the game's line %d: line %d in 1.6 s\n", g_ai ? "G" : "Lisa", armed->game_line,
                             g_ai ? armed->g_id : armed->lisa_id);
                if (g_ai) say_in(1600, armed->g_id, armed->g, armed->g_s, false);
                else say_in(1600, armed->lisa_id, armed->lisa, armed->lisa_s, false);
                button_said = true;  // (the Parking cue below not as well)
            }
            armed = nullptr;
        }
        // (Chapter 5's start: as its opening cutscene ends, the one where Lisa says "I'm not going to stop until I find
        // my Dad!" (the game's line 451), and Lisa and G walk out of the elevator, Lisa, the AI on player 1, "How many
        // of you are there?" (478) -- Harry.)
        {
            static bool armed451 = false;
            static uint32_t n451 = 0;
            if (n != n451) {
                n451 = n;
                if (gv == 451) armed451 = true;
            }
            if (armed451 && cut_was && !cut && gs == 2) {
                armed451 = false;
                if (ai::plays(0) && !ai::plays(1) && who(0) == Who::lisa && player_in_game(1)) {
                    std::fprintf(stderr, "[lines] Lisa (AI) after the cutscene with the game's line 451: line 478 in 0.5 s\n");
                    say(478, "How many of you are there?", 1.58);
                }
            }
        }
        cut_was = cut;
        // (The Parking approach has no cutscene there: 1.6 s after Death's BOSS meter goes away for the 3rd time in
        // Chapter 1 -- Harry's timing. Gone 0.3 s before it counts as gone, so a flicker isn't taken for it.)
        static int bars = 0;
        static bool bar_was = false;
        static std::optional<Clock::time_point> bar_off;
        static uint32_t bars_game = ~0u;
        if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != bars_game) bars_game = g, bars = 0, bar_was = button_said = false, bar_off.reset();
        const bool bar = rd<int16_t>(0x002CB5AC) == 1 && ::hotd3::gpu::pgraph::glb::boss_bar_shown();
        if (bar && !bar_was && (!bar_off || Clock::now() - *bar_off > std::chrono::seconds(1))) ++bars;
        if (bar) bar_off.reset();
        else if (bar_was) bar_off = Clock::now();
        bar_was = bar;
        // (Not where a cutscene comes up after the meter -- the Entrance's, whose own cue is above, and whose meter
        // also goes away 3 times: so the whole 1.6 s is waited out with no cutscene and no line 285 armed.)
        static bool cut_since_off = false;
        if (bar || !bar_off) cut_since_off = false;
        else if (cut || armed) cut_since_off = true;
        if (!button_said && !cut_since_off && bars == 3 && !bar && bar_off && Clock::now() - *bar_off >= std::chrono::milliseconds(1600) && gs == 2) {
            button_said = true;
            const bool g_ai = ai::plays(1) && !ai::plays(0) && player_in_game(0), lisa_ai = ai::plays(0) && !ai::plays(1) && player_in_game(1);
            if (g_ai || lisa_ai) {
                std::fprintf(stderr, "[lines] %s (AI): Death's BOSS meter gone the 3rd time 1.6 s ago: line %d now\n", g_ai ? "G" : "Lisa", g_ai ? 293 : 529);
                if (g_ai) say_in(0, 293, "Let's move!", 1.0, false);
                else say_in(0, 529, "That button...", 1.5, false);
            }
        }
    }
    // (Not over a cutscene: stopped as one begins, and a line waiting its half second is dropped -- Harry's video,
    // where it ran on into one, over the cutscene's own dialogue and subtitles.)
    static bool in_cutscene = false;
    const bool cutscene = ::hotd3::gpu::pgraph::glb::cutscene_hides_crosshair(1);
    // (Lines for the screens between chapters stay: some count as cutscenes.)
    if (cutscene && !in_cutscene) {
        if (!say_at || !say_at->after_game) say_at.reset(), then.clear();
        ::hotd3::gpu::ai_subtitles::cut();
    }
    in_cutscene = cutscene;
    // (Nothing on the NAME ENTRY: a line still waiting is dropped there.)
    if (gs == 13 || gs == 14) say_at.reset(), then.clear();
    if (say_at && Clock::now() >= say_at->at) {
        const Line l = *say_at;
        say_at.reset();
        if ((any || l.after_game) && ::hotd3::audio::custom_music::play_voice(l.id)) ::hotd3::gpu::ai_subtitles::show(l.text, l.seconds, l.id);
        if (!then.empty()) {
            say_at = then.front();
            say_at->at = Clock::now() + std::chrono::milliseconds(int(l.seconds * 1000.0) + say_at->gap_ms);
            then.pop_front();
        }
    }
    // (Said once a game: only a new game says it again, not a continue -- Harry.)
    static uint32_t game_seen = 0;
    // (A set of lines, once all said, says no more until a new game -- Harry: "if it has played all the voice lines for
    // that event, dont play it anymore".)
    if (const uint32_t g = g_new_games.load(std::memory_order_relaxed); g != game_seen) game_seen = g, hit_said = false, ta_hit_said = false, sloth_hit_said = sloth_idle_said = false, lisa_daniel_said = lisa_g_said = lisa_final_said = daniel_final_said = daniel_final2_said = false, ranking_said = false, say_at.reset(), then.clear(), hurt[0] = {}, hurt[1] = {}, answer[0] = {}, answer[1] = {};
}

void time_attack_frame(Cpu& c) {
    const uint32_t gs = rd<uint32_t>(0x002764A4);
    extra_lines(gs);
    // Whether there is a NAME ENTRY at all is the game's own decision, made once a game is over: fn 0x97F40 and the
    // one at 0x98875 call here, then -- with the byte at 0x276D44 set -- ask fn 0x8DC00 whether anyone has a place in
    // the table, and go to the NAME ENTRY (game state 13) if so. That routine leaves out a side whose state word
    // (0x276708, 0x22C apart) is 9, one that never joined: the AI's sides are made that here, just before it asks,
    // so a game played only by the AI has no NAME ENTRY, and one with a person in it asks about the person alone.
    // (Harry, of the AI on both sides after a whole game: "it still gets prompted to enter a name on the name entry
    // screen, it should not allow the AI to have the ability to enter their name" -- his picture had "P1 1st" and
    // "P2 2nd" with a cursor each; the places were only dropped once the screen was up, too late.)
    if (static const bool tr = std::getenv("HOTD3_TRACE_GS") != nullptr; tr) {  // (development: each game state, who calls here in it, the flag)
        static uint32_t was_gs = ~0u, was_ret = 0, was_flag = ~0u;
        const uint32_t ret = rd<uint32_t>(c.esp), flag = rd<uint8_t>(0x00276D44u);
        if (gs != was_gs || ret != was_ret || flag != was_flag)
            std::fprintf(stderr, "[gs] vb %lu: game state %u, called from %08x, ranking-done flag %u, scores %u %u, states %u %u\n", (unsigned long)g_vblanks.load(), gs, ret, flag,
                         rd<uint32_t>(0x0027671Cu), rd<uint32_t>(0x0027671Cu + kPlayerStride), rd<uint32_t>(0x00276708u), rd<uint32_t>(0x00276708u + kPlayerStride)),
                was_gs = gs, was_ret = ret, was_flag = flag;
    }
    // (Development, with HOTD3_TEST_SCORE: the PLAYER RANKING counts as done 5 s in -- a run of the AI on both sides
    // straight to the ending starts a new game from it before it has.)
    if (static const bool ts = std::getenv("HOTD3_TEST_SCORE") != nullptr; ts) {
        static unsigned long since = 0;
        if (gs != 12) since = 0;
        else if (!since) since = g_vblanks.load();
        else if (g_vblanks.load() > since + 300 && !rd<uint8_t>(0x00276D44u)) wr<uint8_t>(0x00276D44u, 1), std::fprintf(stderr, "[test] PLAYER RANKING: counted as done\n");
    }
    if (const uint32_t ret = rd<uint32_t>(c.esp); (ret == 0x00097F45u || ret == 0x0009887Au) && rd<uint8_t>(0x00276D44u)) {
        // (Development: HOTD3_TEST_SCORE gives both sides a score for the table, to get a NAME ENTRY with places.)
        if (static const char* ts = std::getenv("HOTD3_TEST_SCORE"); ts)
            for (uint32_t q = 0; q < 2; ++q) wr<uint32_t>(0x0027671Cu + q * kPlayerStride, uint32_t(std::atoi(ts)) - q);
        if (!std::getenv("HOTD3_TEST_NAME_ENTRY_OLD"))
            for (uint32_t q = 0; q < 2; ++q)
                if (const uint32_t sw = 0x00276708u + q * kPlayerStride; (ai::plays_both() || ai::last_side() == int(q)) && rd<uint32_t>(sw) != 9) {
                    std::fprintf(stderr, "[ai] name entry: player %u is the AI's (score %u), left out of the game's check for one\n", q + 1, rd<uint32_t>(0x0027671Cu + q * kPlayerStride));
                    wr<uint32_t>(sw, 9);
                }
    }
    // The NAME ENTRY (state 14; its set-up, fn 0x8ED90, has just worked out each player's place in the table --
    // fn 0x8DC00, a byte each at 0x1F7798, negative for none -- and calls here as its first frame begins): the AI
    // Partner's side takes no place and enters no name, and the person's place moves up one if the AI's was above
    // it. (Harry: "can you make it not allow the AI to enter a name?")
    {
        static bool done = false;
        if (gs != 14) done = false;
        else if (!done) {
            done = true;
            // (The AI on both sides: neither enters a name -- Harry: "having the ai play on both sides, it still sent
            // it to the rankings screen". That run is on a copy of the saves.)
            if (ai::plays_both()) {
                std::fprintf(stderr, "[ai] name entry: both sides are the AI's (places %d and %d, left out)\n",
                             int(int8_t(rd<uint8_t>(0x001F7798u))), int(int8_t(rd<uint8_t>(0x001F7799u))));
                wr<uint8_t>(0x001F7798u, 0xFF);
                wr<uint8_t>(0x001F7799u, 0xFF);
            }
            const int a = ai::last_side();
            if (a >= 0) {
                const int8_t ra = int8_t(rd<uint8_t>(0x001F7798u + uint32_t(a))), rh = int8_t(rd<uint8_t>(0x001F7798u + uint32_t(1 - a)));
                if (ra >= 0) {
                    wr<uint8_t>(0x001F7798u + uint32_t(a), 0xFF);
                    wr<uint32_t>(0x0027671Cu + uint32_t(a) * kPlayerStride, 0);  // (its score: never one for the table)
                    if (rh > ra) wr<uint8_t>(0x001F7798u + uint32_t(1 - a), uint8_t(rh - 1));
                }
                std::fprintf(stderr, "[ai] name entry: player %d is the AI's (place %d, left out); player %d place %d\n", a + 1, int(ra), 2 - a, int(rh));
            }
        }
    }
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
std::atomic<bool> g_dbg_ending{false};      // "Ending only": the game sent straight to the ending (no one in it)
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
bool elevator_mode();
void debug_stage_start(Cpu& c) {
    const int s = debug_stage();
    // A new game (game state 0, fn 0x792B0: chapter and stage 0) sets up its stage with fn 0x791E0 (return address
    // 0x793EB), which also makes the stage after it the next one (0x2CB578 = stage + 1), and then goes on to play
    // (state 2). Instead, the game is sent to the end of chapter N-1 (state 8, its counter 0x2762F8 at 1): on the
    // next frame the game's own chapter change runs (chapter + 1; the stage becomes the next one, or the final
    // chapter's at chapter 5), then sets up that stage (state 1) and plays it -- as after clearing a chapter.
    if (s <= 0 || g_dbg_started.load() > 0 || rd<uint32_t>(c.esp) != 0x000793EBu || !g_dbg_pressing_seen.load() || elevator_mode()) return;
    if (s == 6) {
        // The ending only: as if the final chapter was just cleared -- game state 9 (fn 0x4F6C0, table 0x18C7C0) picks the
        // ending and plays it. Each chapter's route as the first one (the ending the game picks from them: Auto).
        wr<uint16_t>(0x0027A118, 5);
        wr<uint16_t>(0x002CB5AC, 5);
        for (int i = 0; i < 6; ++i) wr<uint8_t>(0x00276B58 + uint32_t(i), uint8_t(i));
        debug_skipped_routes(6);
        wr<uint32_t>(0x002764A4, 8);  // (+1 when this returns: state 9)
        g_dbg_started.fetch_add(1);
        g_dbg_ending.store(true);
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
    // Normal: stage 2 at 8, 3 at 0, 4 at 13; reversed: the other choice.
    // (It was the other way around at first -- Harry: "it should be the other way around".)
    if (s >= 2 && s <= 4) {
        const char* e = std::getenv("HOTD3_DEBUG_REVERSED");
        const bool rev = e && !std::strcmp(e, "on");
        // (The table's two sets are {2 at 8, 3 at 0, 4 at 13} and {2 at 0, 3 at 8, 4 at 0}: stage 3 runs the other
        // way from its segment 0 -- reversed there starts at 8; Harry: "the chapter 3 stage is reversed when
        // selecting the normal stage layout". Its flag, 1 for reversed, follows.)
        static const uint16_t kNormalSeg[5] = {0, 0, 8, 0, 13}, kRevSeg[5] = {0, 0, 0, 8, 0};
        const uint16_t seg = rev ? kRevSeg[s] : kNormalSeg[s];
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
// Game mode "HOTD2 Elevator" (HOTD3_GAME_MODE=hotd2_elevator): the Xbox version's one-time lead-in to its bundled The
// House of the Dead 2 -- the ride down in the elevator, its doors opening onto scenes of both games. Its menu entry
// is gone from the arcade program (five of its top-level mode slots, table 0x1F61D0, are empty), but its event
// script is still in the event table: EVTBL.BIN's header lists one script set per stage, and its 10th (stage 9, at
// 0x2560) loads the elevator's camera path cp_dead2 (event 85, file 17). A new game is sent to stage 9 as its stage
// is set up (fn 0x791E0 from 0x793EB); when it's over, straight back to the launcher (Harry: "when it gets to the
// end of the elevator sequence, exit back to the launcher").
bool elevator_mode() {
    static const bool on = [] {
        const char* e = std::getenv("HOTD3_GAME_MODE");
        return e && !std::strcmp(e, "hotd2_elevator");
    }();
    return on;
}
std::atomic<int> g_elev_started{0};
void elevator_start(Cpu& c) {
    if (!elevator_mode() || g_elev_started.load() || rd<uint32_t>(c.esp) != 0x000793EBu) return;
    wr<uint16_t>(0x0027A118, 9);
    g_elev_started = 1;
    std::fprintf(stderr, "[elevator] new game sent to stage 9, the HOTD2 elevator (vblank %lu)\n", (unsigned long)g_vblanks.load());
}
void elevator_tick() {
    if (!elevator_mode() || g_dbg_return) return;
    const int st = rd<int16_t>(0x0027A118), ch = rd<int16_t>(0x002CB5AC);
    const uint32_t gs = rd<uint32_t>(0x002764A4), mode = rd<uint32_t>(0x0027A410);
    static int lst = -100, lch = -100;
    static uint32_t lgs = ~0u, lmode = ~0u;
    if (st != lst || ch != lch || gs != lgs || mode != lmode)
        std::fprintf(stderr, "[elevator] stage %d chapter %d game state %u mode %u (vblank %lu)\n", st, ch, gs, mode, (unsigned long)g_vblanks.load());
    lst = st, lch = ch, lgs = gs, lmode = mode;
    static bool playing = false;
    if (st == 9 && gs == 2) playing = true;
    if (playing && (st != 9 || gs >= 3)) {
        // (Harry, later: not out to the launcher, and then not the rankings either -- "is it possible for the game to
        // instead return back to the title screen?". The scene request at 0x27A190 (fn 0x3E2D0; every game over asks
        // for scene 11, which leads to the rankings) is set to scene 5, the title -- the attract loop is 3 logos, 4
        // opening movie, 5 title, by the next-scene table 0x16EF78 -- with the players' lives cleared, so no one is
        // left in a game. HOTD3_ELEVATOR_END=quit: the launcher; =gameover: the game's own game over and rankings.
        // A new game is the elevator again.)
        static const std::string how = [] { const char* e = std::getenv("HOTD3_ELEVATOR_END"); return std::string(e ? e : ""); }();
        playing = false;
        if (how == "quit") {
            std::fprintf(stderr, "[elevator] over (stage %d, game state %u, mode %u): back to the launcher\n", st, gs, mode);
            g_dbg_return = true;
        } else if (how != "gameover") {
            std::fprintf(stderr, "[elevator] over (stage %d, game state %u, mode %u): back to the title screen\n", st, gs, mode);
            for (int p = 0; p < 2; ++p) wr<uint8_t>(kLives + uint32_t(p) * kPlayerStride, 0);
            wr<int32_t>(0x0027A190, 5);
            g_elev_started = 0;
            // (Netplay: back to the netplay menu, as at the logos after a game -- Harry.)
            if (netplay::sync_active()) netplay::sync_mark_game_end();
        } else {
            std::fprintf(stderr, "[elevator] over (stage %d, game state %u, mode %u): game over\n", st, gs, mode);
            wr<uint32_t>(0x002764A4, 4);
            wr<int32_t>(0x002CB5B4, 0);
            g_elev_started = 0;
        }
    }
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

bool debug_stage_player(int p) { return (g_dbg_in.load() & (1 << (p & 1))) != 0; }

// "Ending only": no one is in the game (no lives) through the ending and the screens after it, so the players chosen
// to start count as playing there -- their lines on their controllers, the light bar, the NAME ENTRY's crosshair
// (Harry: "when i set the game to load the ending, the crosshair, controller speaker and lights stop working"). Until
// the game leaves them (game state 8-14).
bool debug_ending_player(int p) {
    if (!g_dbg_ending.load(std::memory_order_relaxed)) return false;
    const uint32_t gs = rd<uint32_t>(0x002764A4);
    if (gs < 8 || gs > 14) { g_dbg_ending.store(false); return false; }
    static const int want = [] {
        const char* e = std::getenv("HOTD3_DEBUG_START_AS");
        const int v = e ? std::atoi(e) : 1;
        return v >= 1 && v <= 3 ? v : 1;
    }();
    return (want & (1 << (p & 1))) != 0;
}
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

// Set credits (launcher, Coin settings: HOTD3_SET_CREDITS 1-9; the credits themselves are baseboard.cpp's). Harry:
// with no credits left a player out of lives gets GAME OVER at once, not the CONTINUE? countdown, and after the
// game the program quits instead of going back to the SEGA logo.
// - A player's own countdown (the other one still playing): the player's state (0x276708 + p*0x22C) is 4 and its
//   timer at +0x44 runs from 0x9FFF down by 0x2D a frame (fn 0x93440); at 0 or below the player's game is over.
//   The timer at 0 ends it the next frame, the game's own way.
// - Everyone out (game state 0x2764A4 = 4, fn 0x78B60): the timer at 0x2CB5B4, the same way; at 0 the game goes
//   on to its end (state 11).
// - Credits: the game's copy of the credit library's, 16 bytes a chute from 0x276410 (fn 0x49780): chute 0 for
//   both players with a common chute, a chute each with individual ones (0x2CB57F set).
namespace { std::atomic<bool> g_set_credits_quit{false}; }
bool set_credits_quit_due() { return g_set_credits_quit.load(); }
static int set_credits_n() {
    static const int set = [] {
        const char* e = std::getenv("HOTD3_SET_CREDITS");
        const int n = e && *e ? std::atoi(e) : 0;
        return n >= 1 && n <= 9 ? n : 0;
    }();
    return set;
}
static uint32_t set_credits_left(int p) {
    const bool own = rd<uint8_t>(0x002CB57F) != 0;
    return rd<uint32_t>(0x00276410 + (own ? uint32_t(p & 1) * 16 : 0));
}
static bool set_credits_none() { return set_credits_left(0) == 0 && set_credits_left(1) == 0; }
void set_credits_tick() {
    if (!set_credits_n()) return;
    const uint32_t gs = rd<uint32_t>(0x002764A4);
    if (gs == 4) {
        // Everyone out with no credits: the game's own CONTINUE? pause, the game held still, shown as a big GAME OVER
        // in the middle (set_credits_sprite) for 1 s, then the game's GAME OVER scene (the player falling on
        // black, scene 0xB) as when the count runs out. (Harry: "seems like it lasts around a second long?")
        constexpr int32_t kGameOverPause = 60 * 0x2D;
        if (set_credits_none() && rd<int32_t>(0x002CB5B4) > kGameOverPause) {
            wr<int32_t>(0x002CB5B4, kGameOverPause);
            std::fprintf(stderr, "[credits] no credits left: GAME OVER in the middle (no CONTINUE?)\n");
        }
    } else {
        // A player's own countdown with no credits ends at once only while the other player plays on (their side
        // shows GAME OVER and the game goes on, as for anyone out of credits). Otherwise the game's own everyone-out
        // pause (game state 4) follows, above. Whether a player is out: the play state's own test, a word per
        // player state at 0x1F78F8 + state * 32 (fn 0x78960).
        auto out = [](int p) {
            const uint32_t st = rd<uint32_t>(0x00276708 + uint32_t(p) * kPlayerStride);
            return st >= 32 || rd<uint32_t>(0x001F78F8 + st * 32) != 0;
        };
        for (int p = 0; p < 2; ++p) {
            const uint32_t base = 0x00276708 + uint32_t(p) * kPlayerStride;
            if (rd<uint32_t>(base) == 4 && set_credits_left(p) == 0 && !out(p ^ 1) && rd<int32_t>(base + 0x44) > 0) {
                wr<int32_t>(base + 0x44, 0);
                std::fprintf(stderr, "[credits] player %d: no credits left: game over (no CONTINUE?)\n", p + 1);
            }
        }
    }
    // After the game: the launcher again (main.cpp), but only when the rankings screen (game states 11 and 12)
    // came with no credits left (Harry: "ONLY do that if there are 0 credits remaining on the rankings screen").
    // With credits left the game goes on as it would. It happens once back at the SEGA / WOW logos (the board ID
    // lines under them drawn again after none for 5 s).
    // (The rankings: the name entry's (game states 11 and 12) or the attract loop's after it, by its banner: a game
    // whose score made no place goes straight to the latter. Test 145 looked only at the first.)
    static bool none_at_rankings = false;
    if (gs == 11 || gs == 12 || gpu::pgraph::glb::ranking_screen()) {
        static bool told = false;
        none_at_rankings = set_credits_none();
        if (!told && none_at_rankings) {
            told = true;
            std::fprintf(stderr, "[credits] rankings with no credits left: the launcher next\n");
        }
    }
    static uint64_t last_draws = gpu::pgraph::glb::board_id_draws();
    static uint32_t quiet = 0;
    const uint64_t d = gpu::pgraph::glb::board_id_draws();
    if (d != last_draws) {
        last_draws = d;
        const bool played = io::input::last_start_ns(0) || io::input::last_start_ns(1);
        if (played && none_at_rankings && quiet >= 300 && !g_set_credits_quit.exchange(true))
            std::fprintf(stderr, "[credits] the game is over and back at the logos: the launcher again (Set credits)\n");
        quiet = 0;
    } else if (quiet < 1000000) {
        ++quiet;
    }
}

// Set credits, the sprites (fn 0xAAD40: a sprite drawn (id, x, y, z, sx, sy, ...), from its caller's return):
// - the CONTINUE? pause with no credits (game state 4, fn 0x78B60): GAME OVER (0x8B, the in-game one) at twice its
//   size in the middle in place of CONTINUE? (0xDC), and its count (0xDD+n) put off the screen (Harry's video);
// - the credit line at the bottom (fn 0x49900) with no credits: INSERT COIN(S) (0x4B) not drawn, CREDIT(S) 0 alone.
static bool sprite_loaded(uint32_t id) {
    const uint32_t d = rd<uint32_t>(rd<uint32_t>(0x002766E8) + id * 4);
    const int n = rd<int16_t>(d + 4);
    if (n <= 0 || n > 16) return false;
    const uint32_t parts = rd<uint32_t>(d + 8), tex = rd<uint32_t>(0x0027649C);
    for (int k = 0; k < n; ++k)
        if (!(rd<uint32_t>(tex + 8 * uint32_t(rd<int16_t>(parts + 10 * uint32_t(k)))) & 0x40000000u)) return false;
    return true;
}
// HOTD3_GUN_ADJUST=1 or 2 (with HOTD3_TEST_MODE): the Test Menu opens straight on that player's GUN
// ADJUSTMENT, with no button presses. The Test Menu object keeps its screen as a member function pointer at
// +8 (0xAD3B0 the main menu, 0xACF10 entering GUN SETTING, which makes the GUN SETTING object at 0x30CF70);
// that object's state at +0 is what its menu picks (table 0x1F9E40: 4 PLAYER1, 8 PLAYER2 GUN ADJUSTMENT).
// When the adjustment ends (its own state back to 0), GUN SETTING's EXIT (12) and then the main menu's EXIT
// (0xAD390: the settings are saved and the game restarts) follow, and HalReturnToFirmware goes back to the
// launcher (kernel/misc.cpp).
static int gun_adjust_boot_stage = -1;  // -1 unread, 0 off/done, 1 open GUN SETTING, 2 pick the adjustment,
                                        // 3 adjusting, 4 leave GUN SETTING, 5 leave the Test Menu
static int gun_adjust_boot_player() {
    static const int p = [] {
        const char* tm = std::getenv("HOTD3_TEST_MODE");
        const char* e = std::getenv("HOTD3_GUN_ADJUST");
        if (!tm || !std::atoi(tm) || !e) return 0;
        const int v = std::atoi(e);
        return v == 1 || v == 2 ? v : 0;
    }();
    return p;
}
static void set_test_menu_screen(uint32_t self, uint32_t fn) {
    wr<uint32_t>(self + 8, fn);
    wr<uint32_t>(self + 12, 0);
    wr<uint32_t>(self + 16, 0);
}
static void gun_adjust_boot(Cpu& c, uint32_t entry) {
    if (gun_adjust_boot_stage < 0) gun_adjust_boot_stage = gun_adjust_boot_player() ? 1 : 0;
    if (!gun_adjust_boot_stage) return;
    if (entry == 0x000ad3b0) {  // the main menu
        if (gun_adjust_boot_stage == 1) {  // first frame: on to GUN SETTING
            set_test_menu_screen(c.ecx, 0x000acf10);
            gun_adjust_boot_stage = 2;
        } else if (gun_adjust_boot_stage == 4) {  // back from GUN SETTING: EXIT (save, restart)
            set_test_menu_screen(c.ecx, 0x000ad390);
            gun_adjust_boot_stage = 0;
            std::printf("[test menu] gun adjustment done: leaving the Test Menu\n");
        }
        return;
    }
    // GUN SETTING (entry 0xACE20)
    const uint32_t gs = rd<uint32_t>(0x0030cf70);
    if (!gs) return;
    const uint32_t state = rd<uint32_t>(gs);
    if (gun_adjust_boot_stage == 2 && state <= 1) {  // first frame: the adjustment
        wr<uint32_t>(gs, gun_adjust_boot_player() == 2 ? 8u : 4u);
        std::printf("[test menu] opened on PLAYER%d GUN ADJUSTMENT\n", gun_adjust_boot_player());
        gun_adjust_boot_stage = 3;
    } else if (gun_adjust_boot_stage == 3 && state <= 1) {  // the adjustment ended (memorized or cancelled)
        wr<uint32_t>(gs, 12u);
        gun_adjust_boot_stage = 4;
    }
}

static void set_credits_sprite(Cpu& c) {
    if (!set_credits_n()) return;
    const uint32_t ret = rd<uint32_t>(c.esp);
    auto setf = [&](uint32_t at, float v) { uint32_t u; std::memcpy(&u, &v, 4); wr<uint32_t>(c.esp + at, u); };
    if ((ret == 0x00078C8Cu || ret == 0x00078CCCu) && rd<uint32_t>(0x002764A4) == 4 && set_credits_none()) {
        if (ret == 0x00078CCCu || !sprite_loaded(0x8B)) { setf(0x08, -4096.0f); return; }  // (the count; CONTINUE? itself)
        // GAME OVER (0x8B, 184x32) twice its size, 368x64, in the middle where CONTINUE? (272x40 at 184,184) was.
        wr<uint32_t>(c.esp + 4, 0x8B);
        setf(0x08, 320.0f - 184.0f);
        setf(0x0C, 204.0f - 32.0f);
        setf(0x14, 2.0f);
        setf(0x18, 2.0f);
        return;
    }
    // INSERT COIN(S) with no credits: not drawn (Harry: "have the "INSERT COIN(S)" text removed like in the video").
    if (ret == 0x000499B1u && rd<uint32_t>(c.esp + 4) == 0x4B && set_credits_none()) setf(0x08, -4096.0f);
}

namespace {
// Debug mode: Stage Selection's Ending choice (HOTD3_DEBUG_ENDING 2-5). The ending starts in game state 9 (fn 0x4F6C0):
// it sets the stage to 7 and picks the ending, 0x276400 (2-5: the event table's ending scripts, list at EVTBL+0x1C;
// from the score, the players and the route taken in chapter 4, 0x276B5C), then calls fn 0xAA500 (return 0x4F82B).
// There the choice replaces the game's.
void debug_ending(Cpu& c) {
    // (fn 0xAA500 is also the first call of the NAME ENTRY's set-up, fn 0x8ED90 (return 0x8EDB0), before it works out
    // each player's place (fn 0x8DC00, which leaves out a side whose state word, 0x276708 and 0x22C on, is 9 -- one
    // that never joined). The AI Partner's side is made one of those there, so the game itself leaves it out: no
    // place, no "3rd" and no cursor for it on the screen -- Harry's picture of the NAME ENTRY with "P1 3rd" for the AI.)
    if (rd<uint32_t>(c.esp) == 0x0008EDB0u) {
        // (The AI on both sides: both, the same way. Dropping their places once the NAME ENTRY was up, the state-14
        // step in time_attack_frame, came too late -- after a whole game by the AI the screen still had "P1 1st" and
        // "P2 2nd" with a cursor each, Harry's picture and his log's "both sides are the AI's (places 0 and 1, left
        // out)": "it should not allow the AI to have the ability to enter their name".)
        // (Development: HOTD3_TEST_SCORE gives both sides a score for the table, to get a NAME ENTRY with places.)
        if (static const char* ts = std::getenv("HOTD3_TEST_SCORE"); ts)
            for (uint32_t q = 0; q < 2; ++q) wr<uint32_t>(0x0027671Cu + q * kPlayerStride, uint32_t(std::atoi(ts)) - q);
        if (ai::plays_both() && !std::getenv("HOTD3_TEST_NAME_ENTRY_OLD")) {
            for (uint32_t q = 0; q < 2; ++q)
                if (const uint32_t sw = 0x00276708u + q * kPlayerStride; rd<uint32_t>(sw) != 9) {
                    wr<uint32_t>(sw, 9);
                    std::fprintf(stderr, "[ai] name entry: player %u is the AI's, left out of it\n", q + 1);
                }
            return;
        }
        const int p = ai::last_side();
        const uint32_t st = 0x00276708u + uint32_t(p) * kPlayerStride;
        if (p >= 0 && rd<uint32_t>(st) != 9) {
            wr<uint32_t>(st, 9);
            std::fprintf(stderr, "[ai] name entry: player %d is the AI's, left out of it\n", p + 1);
        }
        return;
    }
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
namespace ai { void tick(); }
void per_vblank() {
    const unsigned long vb = g_vblanks.fetch_add(1, std::memory_order_relaxed) + 1;
    track_people();
    game_outputs();
    cheats();
    remember_outputs();
    debug_stage_tick(vb);
    set_credits_tick();
    elevator_tick();
    model_lists_periodic(vb);
    staff_credits::per_vblank();
    ai::tick();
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
    // (Always on in the HOTD2 Elevator -- Harry: "have the instant reload cheat enabled when playing this mode, cuz
    // that how it was in the home version".)
    static const bool on = [] {
        const char* e = std::getenv("HOTD3_CHEAT_INSTANT_RELOAD");
        const char* gm = std::getenv("HOTD3_GAME_MODE");
        return (e && *e && std::strcmp(e, "0") != 0) || (gm && !std::strcmp(gm, "hotd2_elevator"));
    }();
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
        // (And the elevators' models, ho2_ -- the year drums ho2_y_reel01-04, slots 2837-2840, never drawn: Harry, "the
        // models for the text that says the year doesnt appear in the elevator".)
        const bool lift = nm.rfind("ho2_", 0) == 0 || (arg >= 2827 && arg <= 2840);
        if (!all && !lift && nm.rfind("st5_", 0) != 0 && model) return;
        if (!all && !lift && !model && !(arg >= 2700 && arg <= 2800)) return;
        ++lines;
        std::fprintf(stderr, "[model] %.1f s: object asks for model %u: %s (flags %08x) from %08x\n", log::uptime(), arg, nm.c_str(),
                     slot ? rd<uint32_t>(slot + 4) : 0, ret);
    } else {  // 0x109AB0 (model, ?, ?)
        const std::string nm = model_name(arg);
        if (!all && nm.rfind("st5_", 0) != 0 && nm.rfind("ho2_", 0) != 0 && arg) return;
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

// The HOTD2 Elevator's year counter (Harry: "the models for the text that says the year doesnt appear in the
// elevator"; it "should be showing at the right where the 4 black cutouts are"). The panel is part of the
// elevator's own model, ho2_y_mini_start (slot 0xB14); its four drums are ho2_y_reel01 (0xB15, ten faces with the
// digits 0-9 round it), loaded with the stage -- but the arcade program has no code that draws them: nothing in it
// names slots 0xB15-0xB18. The Xbox program has an object for them (its draw at 0xAABC0, update 0xAAA80, set up
// at 0xB1190) that went with the mode's menu entry. This is that object, step for step, on the arcade's own
// matrix and model calls (each 0x14BA0 below the Xbox's):
//  - update: the camera path's frame (the float at +0xD8 of the current path, table 0x27A424 here, 0x284740 there)
//    picks the year from a timetable -- 2019 until frame 920, down to 2015 by 1010, 2010 by 1660, 2005 by 2310,
//    2000 by 2960 -- and each drum turns 655 angle units a frame (65536 a turn, 6553 a digit) until it is within
//    half a step of its digit;
//  - draw: from (-9.4383, 14.7636, 14.957), the thousands, each next drum 0.6763 further along -x, turned about
//    x by minus its angle.
// Drawn just before the elevator's model, where the scenery pass has the matrix at identity. The click the Xbox
// plays as a drum lands (sound 0x2AA9) is left out: its bank, 0x2A, is not one the arcade program uses.
static void year_drums(Cpu& c) {
    if (rd<uint32_t>(c.esp) != 0x000141E7u || rd<uint32_t>(c.esp + 4) != 0xB14u || rd<int16_t>(0x0027A118) != 9) return;
    static const bool off = [] { const char* e = std::getenv("HOTD3_YEAR_DRUMS"); return e && !std::strcmp(e, "0"); }();
    if (off || (rd<uint32_t>(0x002FDF44u + 12 * 0xB15u + 4) & 0xC0000000u) != 0xC0000000u) return;
    struct Leg { int16_t y0, y1, t0, t1; };
    static const Leg kLegs[] = {{2019, 2015, 920, 1010}, {2015, 2010, 1550, 1660}, {2010, 2005, 2200, 2310},
                                {2005, 2000, 2850, 2960}, {2000, 2000, 9999, 19999}};
    static int32_t angle[4];
    static int year = 0, last_t = 1 << 30;
    const uint32_t paths = rd<uint32_t>(0x0027A424);
    int t = 0;
    if (in_ram(paths, 0x14)) {
        const uint32_t at = paths + rd<uint32_t>(paths + 0x10) * 0x490u + 0xD8u;
        if (in_ram(at, 4)) { float f; const uint32_t u = rd<uint32_t>(at); std::memcpy(&f, &u, 4); t = int(f); }
    }
    if (!year || t < last_t) {  // a new ride: the drums start on 2019
        year = 2019;
        for (int i = 3, y = year; i >= 0; --i, y /= 10) angle[i] = (y % 10) * 0x1999;
        std::fprintf(stderr, "[elevator] year counter: drawn on the panel, from 2019 (path frame %d)\n", t);
    }
    last_t = t;
    int leg = 0;
    if (t >= 1010) do ++leg; while (leg < 4 && t >= kLegs[leg].t1);
    if (const Leg& l = kLegs[leg]; t >= l.t0 && t <= l.t1) {
        const float k = float(t - l.t0) / float(l.t1 - l.t0);
        year = int((1.0f - k) * float(l.y0) + float(l.y1) * k + 0.5f);
    }
    for (int i = 3, y = year; i >= 0; --i, y /= 10)
        if (int16_t((y % 10) * 0x1999 - angle[i]) < -327) angle[i] -= 655;

    const uint32_t eax = c.eax, ecx = c.ecx, edx = c.edx;
    auto call = [&c](uint32_t fn, std::initializer_list<uint32_t> args) {  // (cdecl)
        const uint32_t sp = c.esp;
        for (auto it = std::rbegin(args); it != std::rend(args); ++it) hotd3::push32(c, *it);
        hotd3::call_indirect(c, fn, 0x000141E2u);
        c.esp = sp;
    };
    call(0x000F7FF0, {});                                       // identity
    call(0x000F7FA0, {0xC117033Bu, 0x416C3795u, 0x416F5014u});  // to the first window
    for (int i = 0; i < 4; ++i) {
        call(0x000F79E0, {0});                                  // push
        call(0x000F86A0, {uint32_t(-angle[i])});                // turn about x
        call(0x00085550, {0xB15u});                             // the drum
        call(0x000F7990, {1});                                  // pop
        call(0x000F7FA0, {0xBF2D2168u, 0, 0});                  // the next window
    }
    call(0x000F7FF0, {});
    c.eax = eax, c.ecx = ecx, c.edx = edx;
}

// Issue #28, the "Full zombie shadows" setting: a zombie's spawn data (+0xA4) says what shadow it gets (+0x16): 0 its
// body's own shadow volumes (SHA.AFS), 2 and 3 a round one (0.8 and 0.4 its size) -- the crowded scenes'. (1 another
// kind, not seen; 4 and up none at all -- a ze01 in Chapter 1 -- both left as they are.) Its shadow set goes by its model (+0x38, under 0x1F: the zombies) in the table at 0x1718D8: 0-3 the sets of
// SHA.AFS, 4 none (ze02, round whatever this says). Read by the constructor right after this call (fn 0x567E7).
void full_shadows(Cpu& c) {
    static const bool on = [] { const char* e = std::getenv("HOTD3_FULL_SHADOWS"); return e && !std::strcmp(e, "on"); }();
    static const bool trace = std::getenv("HOTD3_TRACE_SHADOWS") != nullptr;
    const uint32_t self = c.ecx;
    const int model = int16_t(rd<uint16_t>(self + 0x38));
    if (model < 0 || model >= 0x1F) return;
    const uint32_t spawn = rd<uint32_t>(self + 0xA4);
    if (!spawn) return;
    const uint16_t kind = rd<uint16_t>(spawn + 0x16);
    const int set = int8_t(rd<uint8_t>(0x001718D8 + uint32_t(model)));
    if (trace) std::fprintf(stderr, "[shadows] %.1f s: zombie model %d (set %d), shadow kind %u%s\n", log::uptime(), model, set, kind,
                            on && (kind == 2 || kind == 3) && set >= 0 && set <= 3 ? ": full" : "");
    if (on && (kind == 2 || kind == 3) && set >= 0 && set <= 3) wr<uint16_t>(spawn + 0x16, 0);
}

void guest_hook(Cpu& c, uint32_t entry) {
    if (entry == 0x00053840) { full_shadows(c); return; }
    if (entry == 0x0003b2a0) { gun_pose(c); return; }
    if (entry == 0x000f7fa0) { gun_reload_lift(c); return; }
    if (entry == 0x00094a60) { gun_draw(c); return; }
    if (entry == 0x000f8770) { gun_roll(c); return; }
    if (entry == 0x000955a0) { gun_console_restore(c.ecx); gun_reload_speed(c.ecx); return; }
    if (entry == 0x00085550) { gun_draw_end(c); year_drums(c); return; }
    if (entry == 0x000aad40) { set_credits_sprite(c); return; }
    if (entry == 0x000ad3b0 || entry == 0x000ace20) { gun_adjust_boot(c, entry); return; }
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
        case 0x000791e0:  // a stage is set up and loaded (debug mode: Stage Selection; the HOTD2 Elevator game mode)
            elevator_start(c);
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
