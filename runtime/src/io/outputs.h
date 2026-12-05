// Game outputs for recoil / force-feedback / lamp tools (MAMEHooker, QMamehook, ...), sent the
// way MAME sends them, so those tools work with a "hotd3" profile:
// - TCP on this PC (127.0.0.1 / ::1, port 8000): "mame_start = hotd3", then "name = value"
//   lines (each ends in '\r'), "pause = 1/0", "mame_stop = 1" (MAME's "output network").
// - Windows: MAME's window-message protocol (a hidden "MAMEOutput" window; clients register,
//   get "MAMEOutputUpdateState" messages and ask for names with "MAMEOutputGetIDString").
// Off with HOTD3_OUTPUTS=0.
#pragma once

#include <cstddef>
#include <cstdint>

namespace hotd3::io::outputs {

enum Id : int {
    P1_LmpStart, P2_LmpStart,
    P1_CtmRecoil, P2_CtmRecoil,  // 1 for a moment at each shot fired
    P1_Ammo, P2_Ammo,            // rounds in the magazine
    P1_Clip, P2_Clip,            // 1: rounds left, 0: empty (reload)
    P1_Life, P2_Life,            // lives left
    P1_Damaged, P2_Damaged,      // 1 for a moment when hit
    Lamp2, Lamp3, Lamp5, Lamp6,  // the cabinet's other lamp outputs (they flash when a player is hit)
    kCount
};

void start();
void stop();
void set(Id id, int value);
void set_paused(bool paused);
// For the debug overlay: an output's name, current value, when it last changed (SDL ticks, ms; 0 never) and how
// many times it went from 0 to non-zero.
const char* name(Id id);
int value(Id id);
uint64_t changed_ms(Id id);
unsigned rises(Id id);
bool paused();
// The game's JVS general outputs (first byte: start lamps 0x80 P1, 0x10 P2; the others lamps).
void jvs_general(const uint8_t* data, size_t n);

}  // namespace hotd3::io::outputs
