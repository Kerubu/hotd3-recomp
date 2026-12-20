#include "pause.h"

#include <atomic>
#include <cstdio>

#include "audio/apu.h"
#include "io/outputs.h"
#include "kernel/ke.h"
#include "kernel/ps.h"
#include "log.h"
#include "netplay.h"

namespace hotd3::pause {

namespace {
std::atomic<bool> g_active{false};
std::atomic<bool> g_held{false};
}

bool active() { return g_active.load(std::memory_order_relaxed); }

std::atomic<unsigned> g_resumes{0};
unsigned resumes() { return g_resumes.load(); }

bool held() { return g_held.load(std::memory_order_relaxed); }
void hold(bool on) {
    if (on == held() || active() || netplay::sync_active()) return;
    if (on) {
        kernel::ke::pause_clock(true);
        g_held = true;
        audio::apu::set_paused(true);
        kernel::ps::pause_threads(true);
    } else {
        kernel::ps::pause_threads(false);
        audio::apu::set_paused(false);
        g_held = false;
        kernel::ke::pause_clock(false);
        ++g_resumes;
    }
}

void set(bool paused) {
    if (paused == active()) return;
    if (paused && held()) g_held = false;  // (the pause menu over a held frame: its own freeze takes over)
    if (netplay::sync_active()) {
        // Netplay: both games freeze together at the frame the pause reaches the other PC (netplay sync_frame);
        // the clocks, sound and threads aren't stopped here (that would make this PC's game differ).
        g_active = paused;
        netplay::set_pause_wanted(paused);
        if (!paused) ++g_resumes;
        std::fprintf(stderr, "[pause] %.1f s: %s (netplay)\n", log::uptime(), paused ? "paused" : "resumed");
        return;
    }
    if (paused) {
        kernel::ke::pause_clock(true);  // clocks first: nothing that still runs sees time pass
        g_active = true;
        audio::apu::set_paused(true);
        kernel::ps::pause_threads(true);
    } else {
        kernel::ps::pause_threads(false);
        audio::apu::set_paused(false);
        g_active = false;
        kernel::ke::pause_clock(false);
        ++g_resumes;
    }
    io::outputs::set_paused(paused);
    std::fprintf(stderr, "[pause] %.1f s: %s\n", log::uptime(), paused ? "paused" : "resumed");
}

// Netplay session over: everything stops here and now (set() in netplay only asks both PCs to pause together,
// which can't happen once the other PC is gone -- Harry: the game kept running behind the message).
void freeze_now() {
    kernel::ke::pause_clock(true);
    audio::apu::set_paused(true);
    kernel::ps::pause_threads(true);
    io::outputs::set_paused(true);
    g_active = true;
    std::fprintf(stderr, "[pause] %.1f s: stopped (the session is over)\n", log::uptime());
}

}  // namespace hotd3::pause
