// Cabinet controls as seen by the JVS I/O board, fed by io/input.cpp (configurable
// bindings) or an input script. TEST/SERVICE (F2/F3) are the filter-board buttons (base
// board PINSA bits 7/6).
#pragma once
#include <SDL3/SDL.h>

#include <cstdint>
#include <string>

namespace hotd3::io {

struct GunState {
    uint16_t x = 0x8000, y = 0x8000;  // analog position, 0..0xFFFF across the screen
    bool trigger = false, offscreen = false, pedal = false, change = false, start = false;
};

struct CabinetState {
    GunState gun[2];
    bool coin[2] = {}, test = false, service = false;
    bool service2 = false;  // player 2's SERVICE (the JVS switch on player 2's side: individual coin chutes)
};

// Where gun 0/1 is aimed, in 640x480 screen pixels.
void aim_point(int gun, float& x, float& y);
// Netplay: where this PC's player aims right now (this PC's Player 1 controls), before the input delay.
void aim_point_local(float& x, float& y);
// Netplay: when each player last pressed start / reloaded, from the controls both games get (SDL ns).
Uint64 net_start_ns(int p);
Uint64 net_reload_ns(int p);
// Widescreen shooting: how far (game pixels) a gun may aim beyond each side of the 4:3 screen -- the
// widescreen side areas (0 without widescreen, or with HOTD3_WIDE_AIM=0). The aim point (aim_point)
// keeps the real place; the game is told about it through a hook (hooks.cpp, wide_aim).
float aim_extent();
void set_wide_aim(bool on);  // (the pause menu)
// Turbo fire cheat (HOTD3_CHEAT_TURBO): while the trigger is held, the game sees it pressed and
// released over and over -- for a weapon that fires once per pull (set each vblank from the game).
void set_single_shot_weapon(int p, bool single);

// Scripted input for testing (HOTD3_INPUT_SCRIPT=file). Lines: "<vblank> <action> [args]"
//   coin1|coin2|start1|start2|test|service|service2|pedal1|change1|trigger1|trigger2|offscreen1 [down|up]  (no arg = 4-frame press)
//   aim1|aim2 <x 0..1> <y 0..1>
// Called once per vblank from the video timing thread.
void script_tick(uint64_t vblank);
void press_test_at(uint64_t frame);  // hold TEST briefly at that game frame (opens the Test Menu)
void test_tick(uint64_t frame);       // (each game frame)
CabinetState state();  // thread-safe snapshot (buttons: what the game is being shown)
// The game polls the controls (one I/O board message).
void begin_poll();
unsigned long long poll_count();  // polls so far (for the log)

// The AI player (ai_player.cpp) drives gun `p`: its aim (640x480 pixels), trigger, the shotgun's pump (reload) and
// its start button. While on,
// live input for that player is ignored. on=false gives the gun back.
void set_ai_gun(int p, bool on, float x, float y, bool trigger, bool pump, bool start = false);
// Live input (io/input.cpp). Aim in 640x480 screen pixels (off-screen positions allowed).
void set_player(int p, float x, float y, bool offscreen);
// A button's level now and how often it was pressed since the last call (a press already let
// go still shows for the game's next poll).
enum Button { kTrigger, kPedal, kChange, kStart, kCoin };
// press_event_ns: when the first of those presses happened, now_ns: now (SDL_GetTicksNS
// clock; 0 = unknown), for the timing in the log.
void set_button(int p, Button b, int presses, bool down, long long press_event_ns = 0, long long now_ns = 0);
std::string timing_report();  // input timing since the last call, for the log
void set_test_service(bool test, bool service, bool service2 = false);
// TEST went down within the last `seconds` (the game reboots for its test menu after TEST).
bool test_pressed_within(double seconds);
bool scripted();  // an input script is running: live input stays off

// Deterministic mode (det.h): the game sees a copy of the controls latched once per vblank (on both
// PCs the same, in netplay), never the live state.
struct PadFrame {
    uint16_t x = 0x8000, y = 0x8000;  // the gun's analog values
    int16_t px = 320, py = 240;       // the aim point (aim_point), whole game pixels
    uint8_t bits = 0;                 // kPad* below
    uint8_t flags = 0;                // kPadFlag* (netplay, not game input)
};
enum : uint8_t { kPadFlagPause = 1 };  // this player has the pause menu open (both games freeze)
enum : uint8_t { kPadTrigger = 1, kPadPedal = 2, kPadChange = 4, kPadStart = 8, kPadCoin = 16, kPadOffscreen = 32, kPadTest = 64, kPadService = 128 };
// Each vblank: latch the controls for the frame (netplay: exchanged with the other PC first).
void det_latch(uint64_t frame);

}  // namespace hotd3::io
