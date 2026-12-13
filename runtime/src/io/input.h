// Host input -> cabinet controls, configurable per player (settings / launcher).
//
// Each player has an aim device and bindings for the cabinet's buttons:
//   aim:      "mouse"     the system mouse (cursor)
//             "raw:NAME"  one specific mouse, lightgun or Wiimote, read on its own, so two
//                         mice/guns don't share a cursor (Linux: evdev, needs read access to
//                         /dev/input; Windows: Raw Input for mice / guns, HID for Wiimotes)
//             "pad"       the player's gamepad, right stick (left stick: "pad_left")
//             "none"
//   pad:      which gamepad belongs to the player: "1", "2", ... (connection order)
//   bindings: comma-separated inputs per action (trigger, reload, pedal, change, start, coin):
//             "sc:NAME"    keyboard key by its place (SDL scancode name, e.g. "Space", "5"; "sc:#N" for
//                          scancode N, used for keys whose name has a comma): works on any layout
//             "key:NAME"   keyboard key that types NAME on this layout (older settings, defaults)
//             "mouse:BTN"  the player's mouse / lightgun button: left, right, middle, x1, x2
//             "joy:N"      button N of the aim device's own joystick (a lightgun such as the AimTrak is
//                          a mouse and a joystick: paired with its mouse by USB ids)
//             "pad:BTN"    the player's gamepad: a, b, x, y, back, start, leftshoulder,
//                          rightshoulder, lefttrigger, righttrigger, leftstick, rightstick,
//                          dpup, dpdown, dpleft, dpright
//   Reload points the gun off screen (the cabinet's screen sensor; the game reloads from it).
// The controller API (Windows: XInput / DirectInput / Raw Input) is an SDL setting applied
// before gamepads are opened (input_api()).
#pragma once
#include <SDL3/SDL.h>

#include <string>
#include <vector>

namespace hotd3::io::input {

// SDL hints for the chosen controller API; call before SDL_Init(SDL_INIT_GAMEPAD).
void apply_api_hints();
// Reads the bindings (settings / environment) and opens devices. Call after SDL video init.
void init();
// Window events (mouse, keyboard, gamepad hot-plug).
void handle_event(const SDL_Event& e);
// Once per main-loop iteration: gamepad sticks, raw devices -> cabinet state.
void update();
// How long the last update()'s controller feedback (rumble, DualSense trigger effects) took, in ns (the log).
uint64_t last_feedback_ns();
// The pause menu's key / button (setting "pause"): this event presses it.
bool is_pause_event(const SDL_Event& e);
// Forget held keys and buttons (events missed while the pause menu had them).
void release_held();
// Swaps the two players' controls (aim device, gamepad, buttons), in the settings and at once in play.
void swap_players();
// Controller feedback for player p's gamepad (any thread; done on the next update): a shot (a short click of
// vibration) and/or a hit (a heavy one). Setting "pad_rumble".
void feedback(int p, bool shot, bool hit);
// The shells in each player's gun (-1: not playing): an empty gun's DualSense trigger is weak.
void set_shells(int p, int shells);
// DualSense adaptive triggers back to normal (before the program exits).
void reset_feedback();

// Player p's aim (game pixels) and whether they have a working aim device (crosshair).
// The longest gap between input updates (window loop) since the last call, for the log.
double take_loop_gap_ms();
bool crosshair(int p, float& x, float& y);
// The Off Screen Reload cheat is on and player p aims in the edge area (reloads; crosshair hidden).
bool offscreen_reload_area(int p);
// When player p's start button was last pressed or held (SDL_GetTicksNS clock; 0 never).
Uint64 last_start_ns(int p);
// When player p last pressed reload (SDL ns; 0: never).
Uint64 last_reload_ns(int p);

// Devices for the launcher.
struct Device {
    std::string id;     // value for an aim setting ("mouse", "raw:NAME", "pad", ...)
    std::string label;  // shown to the player
};
std::vector<Device> aim_devices();
// Raw mice / lightguns found, and whether /dev/input could be read (Linux).
std::vector<std::string> raw_device_names(bool* access_ok = nullptr);

// Launcher, binding capture: a button of the separate device `aim` ("raw:NAME") pressed since the last
// call (bit as in "mouse:" names: 0 left, 1 right, 2 middle, 3 x1, 4 x2; -1 none). Read with Raw Input,
// so a gun's click counts wherever it points (an off-screen reload jumps the cursor out of the window).
int take_raw_press(const std::string& aim);
// The joystick that is the same USB device as the separate mouse `aim` (a lightgun's side buttons):
// its name ("" none), and its id.
std::string paired_joystick(const std::string& aim, SDL_JoystickID* id = nullptr);

// Default bindings per player and action (for the launcher's reset).
std::string default_binding(int player, const char* action);
extern const char* const kActions[6];        // trigger, reload, pedal, change, start, coin
extern const char* const kActionLabels[6];

}  // namespace hotd3::io::input
