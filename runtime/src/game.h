// Everything that names the game this runtime runs: one place to change.
//
// The Chihiro hardware layer (kernel, NV2A, APU, JVS, media board) is shared with
// vcop3-recomp; what is specific to The House of the Dead III lives here, in
// config/hotd3_*.txt and in runtime/src/hooks.cpp.
#pragma once
#include <cstdlib>

namespace hotd3::game {

// Names shown to the player and used for folders.
inline constexpr const char* kTitle = "The House of the Dead III";
inline constexpr const char* kWindowTitle = "The House of the Dead 3 Recompilation";
inline constexpr const char* kWindowTitleDebug = "The House of the Dead 3 Recompilation (Debug)";
// Debug mode (--debug-mode on the command line, kept for restarts as HOTD3_DEBUG_MODE=1): the launcher's
// Debug page, the F6-F9 developer keys, "(Debug)" in the window title.
inline bool debug_mode() {
    const char* e = std::getenv("HOTD3_DEBUG_MODE");
    return e && *e == '1';
}
inline const char* window_title() { return debug_mode() ? kWindowTitleDebug : kWindowTitle; }
inline constexpr const char* kProject = "hotd3-recomp";  // per-user data folder, user agent
inline constexpr const char* kMameName = "hotd3";        // MAME set name, outputs profile name

// MAME set (src/mame/sega/chihiro.cpp, "The House of the Dead III (GDX-0001)").
inline constexpr const char* kMameZip = "hotd3.zip";
inline constexpr const char* kPicName = "317-0348-com.data";
inline constexpr const char* kPicSha1 = "40dbbc092bc9f99b8d2ae67fbefacd62184f90ec";
inline constexpr const char* kChdName = "gdx-0001.chd";
inline constexpr const char* kChdSha1 = "e41a2b236ec26db2d8b07643b8222e64440d1f31";  // CHD data SHA-1
inline constexpr const char* kGdName = "GDX-0001";

// Net boot image: the already decrypted game image (FATX) the media board would load.
// Accepted in place of the CHD + PIC. Its SHA-1 isn't checked (dumps differ in padding);
// the executable inside it is.
inline constexpr const char* kNetbootExt = ".bin";

// The game executable inside the image (boot.id names it at +0xA0; acdemoT.xbe next to it
// is the small attract-demo launcher), and the SHA-1 of the one config/hotd3_*.txt and
// hooks.cpp were written against (GDX-0001, V1.004). Empty SHA-1: any executable is accepted.
inline constexpr const char* kXbeName = "hod3xb.xbe";
inline constexpr const char* kXbeSha1 = "aecfeb5133a5355b9a3755f8e8bcb3ba7b12b7dd";

// Updates: GitHub repository "owner/name" to check for releases; empty turns the
// updater off.
inline constexpr const char* kUpdateRepo = "Kerubu/hotd3-recomp";

}  // namespace hotd3::game
