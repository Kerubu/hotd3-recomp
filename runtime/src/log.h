#pragma once
// hotd3.log: everything the program prints, for players to attach to bug reports. It holds
// what's needed to look into a problem (version, OS, CPU, GPU and driver, display mode,
// settings, what the game was doing, slow frames, crashes) and nothing that identifies
// the player: no names, folder paths, computer name or clock times (lines carry the time
// since start). See privacy.h.
#include <string>

namespace hotd3::log {
// Send stdout/stderr to <dir>/hotd3.log (the run before is kept as hotd3.prev.log) and set up
// crash reports.
// base: the file name (the gun mark helper run, a second copy of the program started while the game's
// own log is still open, writes hotd3.gunmarks.log -- it used to take over hotd3.log and file the
// running game's log as hotd3.crash.log).
void start(const std::string& dir, const std::string& base = "hotd3");
// Version, system and settings: once the settings are final.
void header();
// A crash report (what happened, the call stack on Linux), once; then the program dies.
void crashed(const char* what);
// Extra detail for crash reports: `fn` is called (once, in the crashing thread) after the [crash] line.
void on_crash(void (*fn)());
// The last line: how the session ended.
void end(const char* how);
// Continue the log in another folder (the data folder moved): the log so far (and hotd3.prev.log)
// is moved there.
void move_to(const std::string& dir);
// The folder hotd3.log is in (empty: no log).
std::string folder();
// Seconds since start, for log lines.
double uptime();
}  // namespace hotd3::log
