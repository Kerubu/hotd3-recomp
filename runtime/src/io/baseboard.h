// Chihiro Type-1 base board, as seen from the Xbox side: two USB functions
// on USB0 (Cypress AN2131 microcontrollers running Sega firmware).
//   port 0: AN2131QC  (class 0x60/0) - JVS bus bridge + EEPROMs
//   port 1: AN2131SC  (class 0x60/1) - serial/MIDI ports
// Behind the JVS bridge sits a Sega 837-13551 JVS I/O board.
// Protocol details follow MAME's chihiro driver (src/mame/sega/chihiro.cpp).
#pragma once
#include <string>

namespace hotd3::io::baseboard {

void init();  // loads EEPROM dumps, attaches both functions to USB0
// Launcher, "Reset Aim Calibration to Default": the saved base board EEPROM (work/hdd) gets the default gun
// adjustment for both guns again (the rest of the game's settings block kept). False: the file couldn't be written.
bool reset_gun_adjustment();
// The region "From your system" picks on this PC: "japan", "usa" or "export".
const char* system_region();
// Netplay: the board as if work/bios had no EEPROM dumps, the same on both PCs.
void forget_dumps();
// Launcher, Game page: the Arcade or the Time Attack rankings back to the game's own first table (TFF 80000 ...),
// in the save (work/hdd). Issue #22 asked for an editor; Harry: high scores have to be earned, so a reset only.
// False with why: no save yet, or it couldn't be written.
bool reset_rankings(bool time_attack, std::string& why);

}  // namespace hotd3::io::baseboard
