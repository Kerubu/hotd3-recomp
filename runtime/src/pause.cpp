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
}

bool active() { return g_active.load(std::memory_order_relaxed); }

std::atomic<unsigned> g_resumes{0};
unsigned resumes() { return g_resumes.load(); }

void set(bool paused) {
    if (paused == active()) return;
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

}  // namespace hotd3::pause
