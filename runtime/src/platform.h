// Small platform differences (Linux / Windows) shared by several files.
#pragma once
#include <chrono>
#include <filesystem>
#include <string>
#include <vector>

namespace hotd3::platform {

// The running program's own file (Linux: /proc/self/exe; Windows: GetModuleFileName).
std::filesystem::path exe_path();
// The folder the player sees the program in (Linux AppImage: the .AppImage file's folder, not
// its temporary mount).
std::filesystem::path program_dir();
// The default data folder, computed without creating it. Windows: the program's own folder
// (portable), or %APPDATA%\hotd3-recomp\hotd3-recomp if that folder can't be written. Linux:
// $XDG_DATA_HOME (~/.local/share)/hotd3-recomp/hotd3-recomp.
std::filesystem::path user_data_dir();
// Started by RecompLauncher (RECOMPLAUNCHER=1): it installs and updates the program, so the program never updates
// itself, and Play goes straight to the game. launcher_data_dir(): the one folder it gives the game for everything
// it writes (RECOMPLAUNCHER_DATA, "recompdata" in the game's folder: settings, game files, saves, logs), which it
// backs up and moves with the game; empty when not given. user_data_dir() is that folder then.
bool under_launcher();
std::filesystem::path launcher_data_dir();
// The per-user folder older builds used (Windows %APPDATA%\hotd3-recomp\hotd3-recomp).
std::filesystem::path legacy_user_data_dir();
// Windows, once: moves what older builds kept in %APPDATA% (settings, game files, logs) beside the
// program, when nothing is there yet. Returns a line for the log ("" if nothing moved).
std::string migrate_legacy_data();
#ifdef _WIN32
// Set an open file's size without writing the new part: marked sparse first (unwritten
// parts take no space and read as zeros, like Linux), then the end moved.
bool set_file_size(int fd, long long size);
#endif
// Hard-disk images: mark an open file sparse (Windows; Linux files are), and give back the space of
// a range that now holds only zeros (it keeps reading as zeros). False if the drive can't (FAT32).
bool make_sparse(int fd);
bool free_zero_range(int fd, long long off, long long len);
// Process setup: on Windows, 1 ms timer precision (the default rounds every short sleep
// and timed wait up to ~15.6 ms: laggy input and stutter). Nothing elsewhere.
void init_process();
// Precise sleeps. Windows rounds ordinary sleeps up to whole milliseconds and overshoots
// (Sleep(1) is often 2 ms), which adds up across the many short waits in a game frame;
// here they use a high-resolution waitable timer instead. Linux: std::this_thread.
// HOTD3_COARSE_SLEEP=1 (testing, Linux): sleep the way Windows' default timer does.
void sleep_until(std::chrono::steady_clock::time_point t);
void sleep_for(std::chrono::nanoseconds d);
bool coarse_sleep();  // the testing switch above
#ifdef _WIN32
// Auto-reset Win32 events for fast thread wake-ups (scheduler, kernel waits), without
// pulling windows.h into files whose names clash with it. wait_event: ms ~0u = forever.
void* make_event();
void set_event(void* e);
void wait_event(void* e, unsigned ms);
#endif
// The program's command line (main), and a restart of the program with it -- the launcher skipped,
// HOTD3_TEST_MODE set or cleared -- the way the cabinet reboots into or out of its test menu.
// Returns only if the restart failed.
void set_args(int argc, char** argv);
std::vector<std::string> args();
void relaunch(bool test_mode);
// A window opened by a relaunched copy (Exit to launcher) to the front: Windows keeps a new program's window
// behind the others unless it is let through (Harry: "it puts the window behind everything else"). hwnd: the
// native window (HWND); nothing elsewhere.
void bring_to_front(void* hwnd);
void relaunch_launcher();  // the same, into the launcher (netplay: back to the lobby)
// Run this program again with `args` and wait for it (at most timeout_ms; then it is ended).
// Its exit code, or -1 if it couldn't start or was ended.
int run_self_and_wait(const std::vector<std::string>& args, unsigned timeout_ms);
// The calling thread's scheduling priority: kTimeCritical for the small threads whose timing the
// game depends on (its vblank timer, the USB controller's 1 ms frames), kBackground for helpers
// that may wait (shader compile workers). Windows only; elsewhere the defaults stay (raising needs
// privileges on Linux, and the Steam Deck's timing is proven as is).
// Compatibility mode for a GPU (both renderers; logged). HOTD3_GPU_SAFE=1/0 sets it; left to itself it is on for
// AMD integrated graphics on Windows and after a run that lost the graphics device on this GPU and driver
// (gpu_lost_note, called when that happens). On: the Vulkan device works as v1.0.0's did (vk_device.h) and the
// monitor's vblanks are not watched (the compositor's timing is used, as v1.0.0 did).
bool gpu_compat(const char* gpu_name, const char* driver, bool amd, bool integrated);
void gpu_lost_note();
enum class Priority { kTimeCritical, kBackground };
void set_thread_priority(Priority p);
#ifdef _WIN32
// The desktop compositor's (DWM) timing, read without waiting: the time of its latest refresh
// (steady clock, ns), its refresh period (ns) and refresh count. False if there is no compositor.
bool dwm_timing(long long& vblank_ns, long long& period_ns, unsigned long long& count);
// The vertical blanks of the monitor the window (HWND) is on, from the display driver: false until a few have been
// seen (the first call for a monitor starts watching it); monitor_timing_failed: the driver can't say.
bool monitor_timing(void* hwnd, long long& vblank_ns, long long& period_ns, unsigned long long& count);
bool monitor_timing_failed();
// The share (0-1) of that monitor's recent vblanks that came more than 10% off its usual interval: near 0 on a
// fixed refresh, high on a variable one (G-Sync / FreeSync), whose refreshes follow the presents.
// mean_ns: the average interval between them, every one counted (well above the mode's own on a variable refresh).
double monitor_irregular(double& mean_ns);
// The monitor (HMONITOR) a window (HWND) is mostly on.
void* monitor_of(void* hwnd);
#endif
// setenv(name, value, overwrite=1) / unsetenv (Windows: _putenv_s).
void set_env(const char* name, const char* value);
void unset_env(const char* name);

}  // namespace hotd3::platform
