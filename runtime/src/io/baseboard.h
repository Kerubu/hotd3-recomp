// Chihiro Type-1 base board, as seen from the Xbox side: two USB functions
// on USB0 (Cypress AN2131 microcontrollers running Sega firmware).
//   port 0: AN2131QC  (class 0x60/0) - JVS bus bridge + EEPROMs
//   port 1: AN2131SC  (class 0x60/1) - serial/MIDI ports
// Behind the JVS bridge sits a Sega 837-13551 JVS I/O board.
// Protocol details follow MAME's chihiro driver (src/mame/sega/chihiro.cpp).
#pragma once
#include <cstdint>
#include <string>

namespace hotd3::io::baseboard {

void init();  // loads EEPROM dumps, attaches both functions to USB0
// Launcher, "Reset Aim Calibration to Default": the saved base board EEPROM (work/hdd) gets the default gun
// adjustment for both guns again (the rest of the game's settings block kept). False: the file couldn't be written.
bool reset_gun_adjustment(int player = -1);  // -1 both, else 0/1
// The region "From your system" picks on this PC: "japan", "usa" or "export".
const char* system_region();
// "english", "german", "french", "spanish" or "italian": the system's language if the game has it, else English.
const char* system_language();
// Netplay: the board as if work/bios had no EEPROM dumps, the same on both PCs.
void forget_dumps();
// Launcher, Game page: a rankings table back to the game's own first one (TFF 80000 ...), in the save (work/hdd):
// 0 Arcade, 1 Time Attack, 2 Arcade with cheats, 3 Time Attack with cheats. Issue #22 asked for an editor; Harry:
// the concern is people cheating their scores, so a reset only. False with why: no save yet, or it couldn't be written.
bool reset_rankings(int table, std::string& why);
// Launcher, Cheats page: the cheat rankings can be edited (Harry, later: "you can change the score in the cheats menu,
// but make sure it saves it to the cheat ranking table"). Only tables 2 (Arcade with cheats) and 3 (Time Attack with
// cheats): the real rankings are never written from here. Ten rows, best first.
struct RankRow {
    char name[4] = "AAA";  // three letters, A-Z
    int rank = 6;          // 0 SS, 1 S, 2 A, 3 B, 4 C, 5 D, 6 E
    uint32_t score = 0;
    int minutes = 0, seconds = 0, hundredths = 0;  // the clear time
};
bool read_cheat_rankings(int table, RankRow rows[10], std::string& why);
bool write_cheat_rankings(int table, const RankRow rows[10], std::string& why);

}  // namespace hotd3::io::baseboard
