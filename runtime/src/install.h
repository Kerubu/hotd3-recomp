// Game file import: the player's own dump -> the files the recompiled game runs from.
// Either of the two dump formats works:
//
//   MAME set:  hotd3.zip (the security PIC data, 317-0348-com.data; the loose .data file
//              works too) + gdx-0001.chd (the GD-ROM). Both are checked by SHA-1 (the PIC
//              file, and the CHD's own data hash), the game file is read from the disc's
//              high-density area (ISO 9660) and decrypted (DES, key from the PIC).
//   Net boot:  the decrypted game image (.bin, a FATX file system), used as it is.
//
// Board dumps found next to them (base board EEPROMs ic10_g24lc64.bin, ic11_24lc024.bin,
// pc20_g24lc64.bin; media board flash fpr21042_m29w160et.bin) are copied to work/bios.
//
// The FATX file system is then unpacked to work/fs, and the executable's SHA-1 checked
// against the one the code was recompiled from (game.h). Nothing is ever written next to
// the dumps, and nothing of them ships with the program.
#pragma once
#include <atomic>
#include <mutex>
#include <string>

namespace hotd3::install {

struct Files {
    std::string pic;  // zip (or .data file) with the PIC data
    std::string chd;
    std::string netboot;  // a decrypted net boot image (.bin); used instead of pic + chd
};
// Looks next to the program, in its roms folder (and the MAME layout roms/hotd3/) for the files.
Files find();
// The roms folder: next to the program (the .AppImage file, or the executable).
std::string roms_dir();
// Where the game is installed (work/ and its caches live there): the chosen folder or, when
// none is chosen, the per-user data folder. use_location() makes it the current directory.
std::string default_location();
void set_default_location(const std::string& dir);  // main: where it starts (a project tree in development)
std::string location();  // from the settings (install_dir) or the default
bool use_location(const std::string& dir);

// A file holds a decrypted net boot image (FATX).
bool is_netboot_image(const std::string& path);
// The installed game executable: its name in work/fs, and its path ("work/fs/<name>").
std::string xbe_name();
std::string xbe_path();

// The game is installed and is the version this build was recompiled from.
bool installed(std::string* problem = nullptr);

// Import in the background (start) or on this thread (run: returns false on failure).
struct Progress {
    std::atomic<int> state{0};  // 0 idle, 1 working, 2 done, 3 failed
    std::atomic<float> fraction{0};
    std::mutex m;
    std::string message;  // current step / error (guarded by m)
    std::atomic<int> bad_input{0};  // after a failure: 1 the PIC file was the wrong one, 2 the disc / net boot image, 0 neither
};
Progress& progress();
void start(const Files& f);  // into location()
bool run(const Files& f);
// A launcher's setup step ("--setup", main.cpp): each step is also printed as a "progress <0-1> <text>" line on the
// real standard output, which RecompLauncher shows under its setup screen.
void print_progress(bool on);

}  // namespace hotd3::install
