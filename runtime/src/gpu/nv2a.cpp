#include "log.h"
#include "io/jvs.h"
#include "io/input.h"
#ifdef HOTD3_HAVE_VULKAN
#include "gpu/vk_present.h"
#endif
#include "nv2a.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

#include <epoxy/gl.h>

#include "gpu/gl_backend.h"
#include "gpu/pgraph.h"
#include "gpu/device.h"
#include "io/input.h"
#include "platform.h"
#include "pause.h"
#include "pause_menu.h"
#include "gpu/crosshair_image.h"
#include "gpu/name_tags.h"
#include "io/jvs.h"
#include "kernel/ke.h"
#include "kernel/kernel.h"
#include "mmio.h"
#include "profiler.h"
#include "scheduler.h"
#include "hotd3/helpers.h"
#include "hotd3/memory.h"
#include "netplay.h"
#include "det.h"

namespace hotd3 { uint64_t went_out_ns(int p); bool player_in_game(int p); bool player_ranking_screen(); bool name_entry_screen(); bool played_lately(int p); bool past_title(); bool game_states(); }  // hooks.cpp
namespace hotd3::gpu {
bool crosshair_wanted(int p);  // (below)
void game_aim(int p, float& ax, float& ay);  // (below)

// HOTD3_FAST_UNTIL (testing): set when fast-forward should end early (HOTD3_FAST_STOP_FRAME, hooks.cpp).
std::atomic<bool> g_fast_stop{false};
std::atomic<bool> g_fast_hold{false};  // the fast-forward key is held (set_fast_forward)
std::atomic<unsigned long long> g_step_stop_at{0};  // (frame step: vblanks stop at this picture; stop_vblanks_at_flip)
std::atomic<bool> g_step_stopped{false};
std::mutex g_step_m;                  // (the GPU waiting at a frame step's picture)
std::condition_variable g_step_cv;

namespace {

using Clock = std::chrono::steady_clock;

constexpr u32 kBase = 0xFD000000;
constexpr u32 kRaminSize = 0x100000;
constexpr u32 kRaminRamOffset = mem::kRamSize - kRaminSize;  // PRAMIN = top 1 MiB of RAM
constexpr u32 kIrqVector = 0x33;                              // IRQ 3

// Block offsets
constexpr u32 PMC = 0x000000, PBUS = 0x001000, PFIFO = 0x002000, PTIMER = 0x009000, PFB = 0x100000,
              PGRAPH = 0x400000, PCRTC = 0x600000, PRMCIO = 0x601000, PRAMDAC = 0x680000, PRAMIN = 0x700000,
              USER = 0x800000;

bool trace() {
    static const bool on = std::getenv("HOTD3_TRACE_GPU") != nullptr;
    return on;
}

struct Subchannel {
    u32 handle = 0, instance = 0, cls = 0;
};

struct State {
    std::recursive_mutex m;
    std::condition_variable_any cv;
    std::unordered_map<u32, u32> regs;  // generic register file, keyed by offset from kBase

    // PMC / PCRTC / PGRAPH interrupt state
    u32 pmc_intr = 0, pmc_intr_en = 0;
    u32 pcrtc_intr = 0, pcrtc_intr_en = 0, pcrtc_start = 0;
    u32 pgraph_intr = 0, pgraph_intr_en = 0;
    // PGRAPH FIFO access (0x400720 bit 0). D3D's interrupt handler clears it on entry
    // and sets it again when it's done with a trapped method; the pusher stays
    // stalled until then, not just until the interrupt bit is acknowledged.
    bool fifo_access = true;
    bool irq_raised = false;

    // Channel 0 (the only one D3D uses)
    // Push buffer pointers: shared between the CPU (registers) and the GPU thread,
    // which renders without holding `m` so register access never waits on rendering.
    std::atomic<u32> dma_put{0}, dma_get{0}, ref{0};
    // CACHE1_DMA_SUBROUTINE: return offset | 1 while a push-buffer `call` is active.
    // D3D reads it to locate the GPU when DMA_GET points into a called sub-buffer.
    std::atomic<u32> subroutine{0};
    std::array<Subchannel, 8> sub{};
    std::vector<u32> call_stack;

    // Kelvin (NV097) method state, captured for the renderer
    std::array<u32, 0x2000 / 4> kelvin{};
    u32 semaphore_offset = 0, report_value = 0;
    u32 flip_read = 0, flip_write = 0, flip_modulo = 0;

    std::mutex counts_m;                                 // guards method_counts (trace only)
    std::map<std::pair<u32, u32>, u64> method_counts;  // (class, method) -> count
    u64 frames = 0;
    std::atomic<u64> flips{0};
} g;

const Clock::time_point g_epoch = Clock::now();

u32 ram32(u32 phys) { return rd<u32>(phys & (mem::kRamSize - 1)); }
u32 ramin32(u32 off) { return rd<u32>(kRaminRamOffset + (off & (kRaminSize - 1))); }

// ------------------------------------------------------------------ interrupts
void update_irq() {
    if (g.pcrtc_intr & g.pcrtc_intr_en) g.pmc_intr |= 1u << 24; else g.pmc_intr &= ~(1u << 24);
    if (g.pgraph_intr & g.pgraph_intr_en) g.pmc_intr |= 1u << 12; else g.pmc_intr &= ~(1u << 12);
    // Level-triggered: deliver while asserted (deliveries are deduplicated), so a
    // cause that appears while the ISR is running is not lost.
    const bool active = (g.pmc_intr & 0x7FFFFFFF) && (g.pmc_intr_en & 1);
    if (active) kernel::ke::raise_interrupt(kIrqVector);
    g.irq_raised = active;
}

// ------------------------------------------------------------------ objects
// DMA object in RAMIN: w0 = class/flags (adjust in bits 20-31), w1 = limit, w2 = frame | flags.
u32 dma_base(u32 instance_off) {
    if (!instance_off) return 0;
    const u32 w0 = ramin32(instance_off), w2 = ramin32(instance_off + 8);
    return (w2 & 0xFFFFF000u) + ((w0 >> 20) & 0xFFF);
}

// RAMHT lookup (PFIFO_RAMHT at 0x2210: base in bits 4-8 (x4 KiB), size in bits 16-17 (4 KiB << n)).
u32 ramht_lookup(u32 handle) {
    const u32 reg = g.regs[PFIFO + 0x210];
    const u32 base = ((reg >> 4) & 0x1F) << 12;
    const u32 size = 0x1000u << ((reg >> 16) & 3);
    const u32 bits = __builtin_ctz(size) - 1;  // entries are 8 bytes
    u32 hash = 0;
    for (u32 h = handle; h; h >>= bits) hash ^= h & ((1u << bits) - 1);
    // channel 0: no channel term
    u32 e = base + hash * 8;
    if (ramin32(e) != handle) {
        for (u32 o = base; o < base + size; o += 8)
            if (ramin32(o) == handle) { e = o; break; }
    }
    if (ramin32(e) != handle) {
        std::fprintf(stderr, "[nv2a] RAMHT: handle %08x not found\n", handle);
        return 0;
    }
    return (ramin32(e + 4) & 0xFFFF) << 4;
}
// HOTD3_TRACE_HITCH=1: frame times as the display sees them (vblanks at which the
// picture changed: a new display buffer, or a new frame written into it). Logs every frame longer than
// 20 ms with what happened meanwhile, and a summary every 5 s.
extern std::atomic<u64> g_gpu_busy_total_ns, g_gpu_wait_total_ns, g_gpu_trap_wait_ns, g_gpu_traps;
// Without it, the log still gets a performance line every minute and frames over 100 ms
// (the first 50), for bug reports.
void note_frame_light() {
    static auto last = Clock::now(), report = Clock::now();
    static u64 n = 0, over20 = 0, over33 = 0, logged = 0;
    static double worst = 0, sum = 0;
    const auto now = Clock::now();
    static unsigned resumes = 0;
    if (pause::resumes() != resumes) {  // the first frame after the pause menu: not a slow frame
        resumes = pause::resumes();
        last = now;
        return;
    }
    const double ms = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    if (ms > 100.0 && logged < 50 && log::uptime() > 15.0) {  // (not while starting up)
        ++logged;
        std::fprintf(stderr, "[perf] %.0f s: one frame took %.0f ms\n", log::uptime(), ms);
    }
    ++n;
    sum += ms;
    worst = std::max(worst, ms);
    over20 += ms > 20.0;
    over33 += ms > 33.0;
    if (now - report > std::chrono::seconds(60)) {
        static unsigned long long last_polls = 0;
        const unsigned long long polls = io::poll_count();
        const double secs = std::chrono::duration<double>(now - report).count();
        std::fprintf(stderr, "[perf] %.0f s: last minute %llu frames, avg %.1f ms, worst %.0f ms, over 20 ms: %llu, over 33 ms: %llu; I/O polls %.1f/s\n",
                     log::uptime(), (unsigned long long)n, sum / double(n), worst, (unsigned long long)over20,
                     (unsigned long long)over33, double(polls - last_polls) / secs);
        last_polls = polls;
        double h_avg, h_max;
        unsigned long long h_n;
        sched::take_handoff_stats(h_avg, h_max, h_n);
        std::fprintf(stderr, "[perf] input: %s; longest window-loop gap %.0f ms; thread handoffs %.0f/s, avg %.0f us, worst %.0f us\n",
                     io::timing_report().c_str(), io::input::take_loop_gap_ms(), double(h_n) / secs, h_avg, h_max);
        report = now;
        n = over20 = over33 = 0;
        worst = sum = 0;
    }
}
void note_frame() {
    static const bool on = std::getenv("HOTD3_TRACE_HITCH") != nullptr;
    if (!on) {
        note_frame_light();
        return;
    }
    static auto last = Clock::now(), report = Clock::now();
    static u64 last_busy = 0, last_sn = 0, last_sns = 0, n = 0, over20 = 0, over33 = 0;
    static double worst = 0, sum = 0;
    const auto now = Clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    u64 sn, sns;
    pgraph::glb::shader_stats(sn, sns);
    const u64 busy = g_gpu_busy_total_ns.load();
    static u64 last_io = 0;
    const u64 io = sched::g_io_ns.load();
    u64 hold;
    int hold_prio;
    sched::take_max_hold(hold, hold_prio);
    if (ms > 20.0)
        std::fprintf(stderr, "[hitch] frame at vblank %llu (flip %llu): %.1f ms (gpu thread busy %.1f ms, %llu shaders %.1f ms, file reads %.1f ms, longest lock hold %.1f ms by p%d)\n",
                     (unsigned long long)g.frames, (unsigned long long)g.flips.load(), ms, double(busy - last_busy) / 1e6,
                     (unsigned long long)(sn - last_sn), double(sns - last_sns) / 1e6, double(io - last_io) / 1e6,
                     double(hold) / 1e6, hold_prio);
    last_io = io;
    last_busy = busy;
    last_sn = sn;
    last_sns = sns;
    ++n;
    sum += ms;
    worst = std::max(worst, ms);
    over20 += ms > 20.0;
    over33 += ms > 33.0;
    if (now - report > std::chrono::seconds(5)) {
        std::fprintf(stderr, "[hitch] %llu frames, avg %.2f ms, worst %.1f ms, >20 ms: %llu, >33 ms: %llu\n",
                     (unsigned long long)n, sum / double(n), worst, (unsigned long long)over20, (unsigned long long)over33);
        // Where the 5 s went, also when every frame made it: the GPU thread's busy time and each game thread's
        // run time with where it ran (for the slowdown on slower PCs -- Harry: "on my computer it runs at 60").
        {
            static u64 load_busy = 0, load_wait = 0, load_run = 0;
            const u64 run_all = sched::total_hold_all();
            const u64 b = g_gpu_busy_total_ns.load(), w = g_gpu_wait_total_ns.load();
            const double work = double((b - load_busy) - std::min(b - load_busy, w - load_wait)) / 1e6;
            static u64 load_trap = 0, load_traps = 0;
            const u64 tw = g_gpu_trap_wait_ns.load(), tn = g_gpu_traps.load();
            std::fprintf(stderr, "[load] 5 s: GPU thread worked %.0f ms (+ %.0f ms waiting on the game, %.0f ms of it for %llu traps); renderer:%s; game code ran %.0f ms in all%s\n",
                         work, double(w - load_wait) / 1e6, double(tw - load_trap) / 1e6, (unsigned long long)(tn - load_traps), pgraph::glb::take_load_report().c_str(), double(run_all - load_run) / 1e6,
                         pgraph::take_cpu_report().c_str());
            load_run = run_all;
            load_trap = tw;
            load_traps = tn;
            load_busy = b;
            load_wait = w;
        }
        report = now;
        n = over20 = over33 = 0;
        worst = sum = 0;
    }
}


// ------------------------------------------------------------------ methods
// HOTD3_FLIP_STALL=0: old behaviour (never stall on a full flip queue).
std::atomic<u64> g_flip_stall_ns_frame{0};  // stutter log: GPU time waiting at FLIP_STALL
std::atomic<u64> g_gpu_trap_wait_ns{0}, g_gpu_traps{0};  // of it: software-method traps answered by the game (HOTD3_TRACE_HITCH)
std::atomic<u64> g_gpu_wait_total_ns{0};  // same and the waits for the game's GPU interrupt handler, never reset (HOTD3_TRACE_HITCH)
const bool g_flip_stall = !(std::getenv("HOTD3_FLIP_STALL") && !std::strcmp(std::getenv("HOTD3_FLIP_STALL"), "0"));
// Deterministic mode: the GPU runs only while the guest waits for it (det_drain), so everything it
// writes to guest memory lands at fixed points. A FLIP_STALL that would block parks it (the guest
// carries on; the vblank handler frees it, and the next drain runs on).
std::mutex g_get_m;  // DMA_GET progress, for a game thread waiting on it (wait_get_progress)
std::condition_variable g_get_cv;
std::atomic<int> g_get_waiters{0};
std::condition_variable_any g_drain_cv;  // (with g.m)
bool g_det_flip_parked = false;
bool g_det_draining = false;  // (under g.m) the GPU may run only while a drain waits for it
bool g_det_trap_parked = false;  // (under g.m) stalled at a software method until the ISR acknowledges
s64 gpu_clock_ns() {
    return det::g_on ? det::now_ns() : s64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - g_epoch).count());
}

void kelvin_method(u32 method, u32 data) {
    g.kelvin[method / 4] = data;
    pgraph::method(method, data);
    switch (method) {
        case 0x0110: break;  // WAIT_FOR_IDLE
        // Flip queue (NV_PGRAPH_SURFACE READ_3D/WRITE_3D/MODULO_3D). Present queues a
        // buffer (INCREMENT_WRITE) and FLIP_STALL makes the GPU wait while the queue is
        // full (read == write) until D3D's vblank handler has shown one and advanced
        // READ_3D through NV_PGRAPH_INCREMENT. Without the stall the GPU could finish
        // two frames inside one vblank, and D3D would only ever display the newer one.
        case 0x0120: { std::lock_guard lk(g.m); g.flip_read = data; break; }
        case 0x0124: { std::lock_guard lk(g.m); g.flip_write = data; break; }
        case 0x0128: { std::lock_guard lk(g.m); g.flip_modulo = data; break; }
        case 0x012C: {  // FLIP_INCREMENT_WRITE
            std::lock_guard lk(g.m);
            if (g.flip_modulo) g.flip_write = (g.flip_write + 1) % g.flip_modulo;
            break;
        }
        case 0x0130: {  // FLIP_STALL
            std::unique_lock lk(g.m);
            if (det::g_on && g.flip_modulo) {
                if (g.flip_read == g.flip_write) {
                    g_det_flip_parked = true;
                    g_drain_cv.notify_all();
                    g.cv.wait(lk, [] { return g.flip_read != g.flip_write && g_det_draining; });
                    g_det_flip_parked = false;
                }
            } else if (g.flip_modulo && g_flip_stall) {
                const auto fs0 = Clock::now();
                const bool ok = g.cv.wait_for(lk, std::chrono::milliseconds(100), [] { return g.flip_read != g.flip_write; });
                const u64 fs_ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - fs0).count());
                g_flip_stall_ns_frame += fs_ns;
                g_gpu_wait_total_ns += fs_ns;
                if (!ok) {
                    static int n = 0;
                    if (n++ < 3) std::fprintf(stderr, "[nv2a] FLIP_STALL timed out (read %u write %u modulo %u)\n", g.flip_read, g.flip_write, g.flip_modulo);
                }
            }
            ++g.flips;
            io::test_tick(g.flips.load());
            // HOTD3_SCRIPT_BY_FLIP: the input script counts game frames instead of vblanks
            // (identical input timing for renderers of any speed).
            if (static const bool by_flip = std::getenv("HOTD3_SCRIPT_BY_FLIP") != nullptr; by_flip) io::script_tick(g.flips.load());
            // A frame step (F4, F9 while held): at the picture it waits for, no more vblanks, and the GPU itself waits
            // here until the next step (or play). Stopping the vblanks alone still let a second picture out: the game
            // keeps one frame queued, which needs no vblank to be shown (Harry's log: 2 pictures a step every time).
            if (const u64 at = g_step_stop_at.load(); at && g.flips.load() >= at) {
                g_step_stopped = true;
                lk.unlock();
                std::unique_lock sl(g_step_m);
                g_step_cv.wait(sl, [] { const u64 a = g_step_stop_at.load(); return !a || a > g.flips.load(); });
            }
            break;
        }
        case 0x17C8: g.report_value = 0; break;  // CLEAR_REPORT_VALUE
        case 0x17CC: break;                      // SET_ZPASS_PIXEL_COUNT_ENABLE
        case 0x17D0: {                           // GET_REPORT(offset | type << 24): {u64 time, u32 value, u32 status=0}
            const u32 addr = (dma_base(g.kelvin[0x01A8 / 4]) + (data & 0xFFFFFF)) & (mem::kRamSize - 1);
            const u64 ns = u64(gpu_clock_ns());
            wr<u64>(addr, ns);
            wr<u32>(addr + 8, g.report_value);  // z-pass pixel count (no rasteriser yet: 0)
            wr<u32>(addr + 12, 0);
            if (trace()) std::fprintf(stderr, "[nv2a] GET_REPORT %08x -> dma inst %05x base %08x addr %08x\n", data, g.kelvin[0x01A8 / 4], dma_base(g.kelvin[0x01A8 / 4]), addr);
            break;
        }
        case 0x1D6C: g.semaphore_offset = data; break;
        case 0x1D70: {       // BACK_END_WRITE_SEMAPHORE_RELEASE
            const u32 dma = g.kelvin[0x01A4 / 4];  // SET_CONTEXT_DMA_SEMAPHORE (instance after binding)
            const u32 addr = dma_base(dma) + g.semaphore_offset;
            if (trace()) std::fprintf(stderr, "[nv2a] SEMAPHORE_RELEASE %08x -> %08x\n", data, addr);
            wr<u32>(addr & (mem::kRamSize - 1), data);
            break;
        }
        default: break;
    }
}

void method(int subch, u32 m, u32 data) {
    auto& s = g.sub[size_t(subch)];
    if (m == 0) {  // SET_OBJECT
        s.handle = data;
        s.instance = ramht_lookup(data);
        s.cls = ramin32(s.instance) & 0xFF;
        if (trace()) std::fprintf(stderr, "[nv2a] subch %d <- object %08x class %02x (inst %05x)\n", subch, data, s.cls, s.instance);
        return;
    }
    if (trace()) {
        std::lock_guard lk(g.counts_m);
        ++g.method_counts[{s.cls, m}];
    }
    // HOTD3_GPU_DUMP=N: write the method stream of the Nth frame (FLIP_STALL to FLIP_STALL) to work/gpu_frame.txt.
    static const long dump_frame = std::getenv("HOTD3_GPU_DUMP") ? std::atol(std::getenv("HOTD3_GPU_DUMP")) : -1;
    static long flips = 0;
    static std::FILE* dump = nullptr;
    if (dump_frame >= 0) {
        if (flips == dump_frame && !dump) dump = std::fopen("work/gpu_frame.txt", "w");
        if (dump && flips == dump_frame) std::fprintf(dump, "%d %02x %04x %08x\n", subch, s.cls, m, data);
        if (s.cls == 0x97 && m == 0x130 && ++flips > dump_frame && dump) { std::fclose(dump); dump = nullptr; }
    }
    if (m == 0x50) { g.ref = data; return; }  // SET_REFERENCE (any object)
    if (s.cls == 0x97 && m == 0x100 && data) {
        // NO_OPERATION with a parameter is D3D's software method: trap it to the CPU
        // (PGRAPH error interrupt) and stall until the ISR acknowledges.
        std::unique_lock lk(g.m);
        g.regs[PGRAPH + 0x704] = (u32(subch) << 16) | m;  // TRAPPED_ADDR
        g.regs[PGRAPH + 0x708] = data;                     // TRAPPED_DATA_LOW
        g.regs[PGRAPH + 0x108] = 1;                        // NSOURCE: notification
        g.pgraph_intr |= 1u << 20;                         // INTR_ERROR
        update_irq();
        auto acked = [] { return !(g.pgraph_intr & (1u << 20)) && g.fifo_access; };
        if (det::g_on && !acked()) {  // (deterministic mode: parked until the ISR answers and a drain lets it go on)
            g_det_trap_parked = true;
            g_drain_cv.notify_all();
            g.cv.wait(lk, [&] { return acked() && g_det_draining; });
            g_det_trap_parked = false;
        } else {
            const auto w0 = Clock::now();
            g.cv.wait(lk, acked);
            const u64 ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - w0).count());
            g_gpu_wait_total_ns += ns;
            g_gpu_trap_wait_ns += ns;
            ++g_gpu_traps;
        }
        return;
    }
    // Context DMA handles are resolved to instances when set (methods 0x180-0x1FC).
    if (m >= 0x180 && m < 0x200 && data) data = ramht_lookup(data);
    if (s.cls == 0x97) kelvin_method(m, data);
}

// ------------------------------------------------------------------ pusher
// Runs on the GPU thread without g.m held. A command is fully executed before
// DMA_GET moves past it, so the CPU never sees progress that hasn't happened.
void run_pusher(u32 base) {
    int guard = 0;
    u32 get = g.dma_get.load();
    u32 published = get;  // last value we stored into DMA_GET
    while (get != g.dma_put.load() && guard++ < 1 << 22) {
        // The guest may write DMA_GET itself (D3D does when it resets the push
        // buffer). That write wins: continue from there rather than overwriting it.
        if (const u32 cur = g.dma_get.load(); cur != published) {
            get = published = cur;
            g.call_stack.clear();
            g.subroutine.store(0);
            continue;
        }
        const u32 cmd = ram32(base + get);
        get += 4;
        if ((cmd & 3) == 1) {  // jump
            get = cmd & ~3u;
        } else if ((cmd & 3) == 2) {  // call
            g.call_stack.push_back(get);
            g.subroutine.store(get | 1);
            get = cmd & ~3u;
        } else if (cmd == 0x00020000) {  // return
            if (!g.call_stack.empty()) { get = g.call_stack.back(); g.call_stack.pop_back(); }
            g.subroutine.store(g.call_stack.empty() ? 0 : (g.call_stack.back() | 1));
        } else if ((cmd & 0xE0000003) == 0x20000000) {  // old jump
            get = cmd & 0x1FFFFFFC;
        } else if ((cmd & 0xE0030003) == 0 || (cmd & 0xE0030003) == 0x40000000) {  // (non-)increasing methods
            const bool inc = (cmd & 0xE0030003) == 0;
            u32 m = cmd & 0x1FFC;
            const int subch = int((cmd >> 13) & 7);
            const u32 count = (cmd >> 18) & 0x7FF;
            for (u32 i = 0; i < count; ++i) {
                method(subch, m, ram32(base + get));
                get += 4;
                if (inc) m += 4;
            }
        } else if (cmd == 0) {
            // nop
        } else {
            std::fprintf(stderr, "[nv2a] unknown push buffer command %08x at %08x\n", cmd, get - 4);
            get = g.dma_put.load();
        }
        // Publish progress unless the guest moved DMA_GET meanwhile (checked above next time).
        if (g.dma_get.compare_exchange_strong(published, get)) {
            published = get;
            if (g_get_waiters.load(std::memory_order_relaxed)) { std::lock_guard lk(g_get_m); g_get_cv.notify_all(); }
        }
    }
    // The guard only bounds one pass (the rest is processed next time); hitting it on a
    // big batch is normal, so it's reported only when tracing.
    if (guard >= 1 << 22 && trace()) {
        static int n = 0;
        if (n++ < 5) {
            std::fprintf(stderr, "[nv2a] pusher pass limit reached: get=%08x put=%08x base=%08x cmd@get=%08x", get, g.dma_put.load(), base, ram32(base + get));
            for (int i = -4; i < 4; ++i) std::fprintf(stderr, " %08x", ram32(base + get + 4 * i));
            std::fprintf(stderr, " subroutine=%08x callstack=%zu\n", g.subroutine.load(), g.call_stack.size());
        }
    }
}

std::atomic<u64> g_gpu_busy_ns{0};  // time the pusher spent processing (HOTD3_FPS)
std::atomic<u64> g_gpu_busy_total_ns{0};  // same, never reset (HOTD3_TRACE_HITCH)
std::atomic<bool> g_pusher_busy{false};
std::atomic<u64> g_gpu_busy_ns_frame{0};  // stutter log
u64 g_vb_missed_busy = 0, g_vb_missed_idle = 0;  // vblanks without a new frame, by GPU thread state


void gpu_thread() {
    for (;;) {
        u32 base;
        {
            std::unique_lock lk(g.m);
            // Wake at least every millisecond to finish pending surface write-backs.
            while (!g.cv.wait_for(lk, std::chrono::milliseconds(1), [] { return g.dma_get.load() != g.dma_put.load() && (!det::g_on || g_det_draining); })) {
                if (det::g_on) continue;  // (deterministic mode: write-backs finish inside a drain, below)
                lk.unlock();
                pgraph::glb::poll();
                lk.lock();
            }
            base = dma_base((g.regs[PFIFO + 0x122C] & 0xFFFF) << 4);  // CACHE1_DMA_INSTANCE
        }
        // HOTD3_TEST_GPU_STALL=T:D (testing): once, after T s of run time, the GPU thread stops for D ms -- like
        // the NVIDIA Windows driver compiling for seconds on the first draws after a new program file.
        if (static const char* st = std::getenv("HOTD3_TEST_GPU_STALL"); st && std::strchr(st, ':')) {
            static bool done = false;
            if (!done && log::uptime() >= std::atof(st)) {
                done = true;
                std::fprintf(stderr, "[test] GPU thread stalls for %s ms\n", std::strchr(st, ':') + 1);
                std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(std::strchr(st, ':') + 1)));
            }
        }
        const auto t0 = Clock::now();
        g_pusher_busy = true;
        run_pusher(base);
        if (det::g_on) pgraph::glb::poll();  // (pending surface write-backs to guest memory: at a fixed point)
        g_pusher_busy = false;
        if (det::g_on) { std::lock_guard lk(g.m); g_drain_cv.notify_all(); }
        const u64 busy_ns = u64(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
        g_gpu_busy_ns += busy_ns;
        g_gpu_busy_total_ns += busy_ns;
        g_gpu_busy_ns_frame += busy_ns;
    }
}

// HOTD3_SHOT_EVERY=N: write the scan-out buffer to work/shots/frame_NNNNN.ppm every N frames.
// HOTD3_FLIPSHOT=N: save the displayed picture once the guest has flipped N+2 times
// (work/flipshot.ppm) -- the same game frame whatever the renderer's speed.
void maybe_flipshot() {
    static const long at = std::getenv("HOTD3_FLIPSHOT") ? std::atol(std::getenv("HOTD3_FLIPSHOT")) : -1;
    static bool done = false;
    if (at < 0 || done || long(g.flips.load()) < at + 2) return;
    done = true;
    const u32 start = g.pcrtc_start & (mem::kRamSize - 1);
    std::FILE* f = std::fopen("work/flipshot.ppm", "wb");
    if (!f) return;
    std::fprintf(f, "P6\n640 480\n255\n");
    for (u32 y = 0; y < 480; ++y)
        for (u32 x = 0; x < 640; ++x) {
            const u8* p = host_ptr(start + y * 2560 + x * 4);
            const u8 rgb[3] = {p[2], p[1], p[0]};
            std::fwrite(rgb, 1, 3, f);
        }
    std::fclose(f);
    std::fprintf(stderr, "[flipshot] wrote work/flipshot.ppm at flip %llu\n", (unsigned long long)g.flips.load());
}

void maybe_screenshot() {
    maybe_flipshot();
    static const long every = std::getenv("HOTD3_SHOT_EVERY") ? std::atol(std::getenv("HOTD3_SHOT_EVERY")) : 0;
    if (every <= 0 || g.frames % u64(every) != 0) return;
    // Optional capture window (vblank numbers), e.g. for recording a video.
    static const u64 from = std::getenv("HOTD3_SHOT_FROM") ? std::strtoull(std::getenv("HOTD3_SHOT_FROM"), nullptr, 10) : 0;
    static const u64 to = std::getenv("HOTD3_SHOT_TO") ? std::strtoull(std::getenv("HOTD3_SHOT_TO"), nullptr, 10) : ~0ull;
    if (g.frames < from || g.frames > to) return;
    const u32 start = g.pcrtc_start & (mem::kRamSize - 1);
    if (!start) return;
    std::filesystem::create_directories("work/shots");
    char name[64];
    std::snprintf(name, sizeof name, "work/shots/frame_%05llu.ppm", (unsigned long long)g.frames);
    std::FILE* f = std::fopen(name, "wb");
    if (!f) return;
    std::fprintf(f, "P6\n640 480\n255\n");
    for (u32 y = 0; y < 480; ++y)
        for (u32 x = 0; x < 640; ++x) {
            const u8* p = host_ptr(start + y * 2560 + x * 4);
            const u8 rgb[3] = {p[2], p[1], p[0]};
            std::fwrite(rgb, 1, 3, f);
        }
    std::fclose(f);
}

// ------------------------------------------------------------------ display timing
// The guest's vblank comes from a steady 60 Hz host timer; nothing the display
// does can delay it (a compositor hiccup must never cost a game frame). When the
// window's display refreshes at a whole multiple of 60 Hz (60/120/180/240) and
// presents measurably keep pace with it, the timer is phase-locked to the display:
// every k-th refresh reports its time, and the timer's phase and period are nudged
// toward it, so each game frame lands on its own refresh without drift. The tick is
// steered to halfway between two refreshes: the present loop takes the newest picture
// right after each present returns, and a tick close to that moment (it used to be 1 ms
// after) races it -- jitter of a millisecond decided whether a picture was shown on this
// refresh or the next, so pictures were shown twice and skipped at random: judder that
// looks like ghosting with VSync on (issue #12). Missing
// reports just leave the timer free-running. HOTD3_VSYNC=0 / HOTD3_VSYNC_LOCK=0 turn
// this off.
std::atomic<bool> g_vs_locked{false};
std::atomic<s64> g_vs_report_ns{0};  // time of the latest locked refresh (steady clock, ns)
std::atomic<u64> g_vs_reports{0};
std::atomic<int> g_vs_per_vblank{1};    // display refreshes per guest vblank while lockable
// Like the CRTC, the picture shown during a refresh is latched at vblank: the
// window presents the buffer that was being scanned out at the last guest vblank.
std::atomic<u64> g_display_seq{0};
// Every flip the game's vblank handler makes (NV_PCRTC_START written with a new buffer), in order: the presenter
// shows them one per tick (present: the jitter buffer). Guarded by g.m.
std::array<u32, 8> g_flip_ring{};
std::array<s64, 8> g_flip_ring_ns{};  // when each flip came (steady clock, ns)
u64 g_flip_n = 0;
u64 g_stale_drops = 0;
u64 g_late_drops = 0;  // queued flips dropped as older than the picture just shown (see present())
u64 g_back_steps = 0, g_same_again = 0;  // new pictures older than / the same as the one before (see present())
std::atomic<s64> g_phase_nudge_ns{0};     // the vblank timer's next tick is moved by this much, once (phase_guard)
u64 g_phase_hist[4] = {}, g_phase_none = 0, g_phase_nudges = 0;  // where in a refresh new pictures went up (minute line)
std::atomic<s64> g_repeat_due_ns{0};      // when the second present of the picture on screen is due (0: none)
bool g_repeat_present = false;            // this present shows the last picture again (variable refresh)
u64 g_vrr_repeats = 0, g_vrr_missed = 0;  // variable refresh: second presents made / missed (presenter's minute line)
double g_vrr_late_max = 0;               // the latest a second present came after its half-frame mark (ms)  // queued flips dropped: their buffer already held a newer frame (presenter's minute line)
double g_flip_late_min = 1e9, g_flip_late_max = 0;  // (under g.m)
u64 g_flip_late_hist[8] = {};  // (2 ms steps; the last one: 14 ms and later)
std::atomic<double> g_due_ms{1.5};  // steady presents: how long after its tick each picture goes up
u64 g_tick_waited = 0;  // ticks with no flip queued at the due time
std::atomic<s64> g_tick_ns{0};  // when the latest vblank tick happened (steady clock, ns): the presenter's pace
u32 g_display_start = 0;             // under g.m

s64 to_ns(Clock::time_point t) { return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count(); }

void vblank_tick();
// Deterministic mode: the GPU catches up with the guest's commands (see g_drain_cv).
std::atomic<u64> g_det_drains{0};  // (timing report)
void det_drain() {
    std::unique_lock lk(g.m);
    if (g.dma_get.load() == g.dma_put.load() && !g_pusher_busy) return;
    auto stalled = [] {  // (waiting on the guest: the vblank handler's flip, or the ISR's answer to a trap)
        return (g_det_flip_parked && g.flip_read == g.flip_write) || (g_det_trap_parked && ((g.pgraph_intr & (1u << 20)) || !g.fifo_access));
    };
    if (stalled()) return;
    g_det_draining = true;
    g_det_drains.fetch_add(1, std::memory_order_relaxed);
    g.cv.notify_all();
    // (a parked FLIP_STALL that can go on first leaves the parked state, then runs to PUT or the next stall)
    auto done = [&] { return (g.dma_get.load() == g.dma_put.load() && !g_pusher_busy) || stalled(); };
    while (!g_drain_cv.wait_for(lk, std::chrono::seconds(2), done))
        std::fprintf(stderr, "[det] GPU drain waiting: get %08x put %08x busy %d parked %d read %u write %u modulo %u\n", g.dma_get.load(),
                     g.dma_put.load(), int(g_pusher_busy.load()), int(g_det_flip_parked), g.flip_read, g.flip_write, g.flip_modulo);
    g_det_draining = false;
}
void det_drain_hook() { det_drain(); }
void det_vblank(u64 n) {  // vblank n at n/60 s of virtual time
    det::schedule(s64(n * 1'000'000'000ull / 60), [n] {
        // Timing report (every 600 vblanks, netplay or HOTD3_DET_TIMING): where the wall time went -- the
        // GPU catching up, the other PC's controls, the vblank handler, sleeping to keep pace, and the rest
        // (the game's own threads); and how far the game fell behind real time.
        using C = std::chrono::steady_clock;
        static int64_t drain_ns = 0, latch_ns = 0, tick_ns = 0;
        static C::time_point since = C::now();
        auto ns = [](C::time_point a, C::time_point b) { return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count(); };
        const auto t0 = C::now();
        det_drain();
        const auto t1 = C::now();
        io::det_latch(n);  // the controls the game sees this frame (netplay: both players', may wait)
        const auto t2 = C::now();
        vblank_tick();
        const auto t3 = C::now();
        drain_ns += ns(t0, t1); latch_ns += ns(t1, t2); tick_ns += ns(t2, t3);
        if (n % 600 == 0) {
            const bool report = std::getenv("HOTD3_DET_TIMING") != nullptr || netplay::sync_active();
            int64_t sleep_ns = 0, behind_ns = 0;
            det::take_timing(sleep_ns, behind_ns);
            const int64_t wall = ns(since, t3);
            const int64_t post_ns = det::take_post_ns();
            const std::string calls = kernel::take_det_calls();
            if (report && n)
                std::fprintf(stderr, "[det] vblanks %llu-%llu: %.1f s; GPU %.0f ms (+%.0f ms between frames, %llu drains), controls %.0f ms, vblank %.0f ms, pacing "
                             "sleep %.0f ms, game threads/other %.0f ms; %s; fell behind %.0f ms\n",
                             (unsigned long long)(n - 600), (unsigned long long)n, double(wall) / 1e9, drain_ns / 1e6, post_ns / 1e6, (unsigned long long)g_det_drains.exchange(0), latch_ns / 1e6,
                             tick_ns / 1e6, sleep_ns / 1e6, (wall - drain_ns - post_ns - latch_ns - tick_ns - sleep_ns) / 1e6, calls.c_str(), behind_ns / 1e6);
            drain_ns = latch_ns = tick_ns = 0;
            since = t3;
        }
        det_vblank(n + 1);
    });
}

// The main thread waits here between presents, woken by a vblank tick or the game's flip, so a new
// picture goes up within microseconds of being ready rather than at the next 1 ms poll.
std::mutex g_wake_m;
std::condition_variable g_wake_cv;
u64 g_wake_n = 0;
void wake_presenter() {
    { std::lock_guard lk(g_wake_m); ++g_wake_n; }
    g_wake_cv.notify_all();
}

void vblank_thread() {
    platform::set_thread_priority(platform::Priority::kTimeCritical);  // a late tick is a late game frame
    constexpr double kPeriod = 1e9 / 60.0;
    double period = kPeriod;
    auto next = Clock::now();
    u64 seen_reports = 0;
    for (;;) {
        if (pause::active() || pause::held() || g_step_stopped.load()) {  // the pause menu (or a held frame): no vblanks (the game stands still)
            platform::sleep_for(std::chrono::milliseconds(5));
            next = Clock::now();
            continue;
        }
        // Phase-locked loop: steer the tick to fall halfway between two display refreshes.
        if (g_vs_locked.load(std::memory_order_relaxed)) {
            const u64 r = g_vs_reports.load(std::memory_order_acquire);
            if (r != seen_reports) {
                seen_reports = r;
                const double target = double(g_vs_report_ns.load(std::memory_order_relaxed)) +
                                      period / double(g_vs_per_vblank.load(std::memory_order_relaxed)) / 2;
                double err = std::fmod(target - double(to_ns(next)), period);  // where the next tick should move
                if (err > period / 2) err -= period;
                if (err < -period / 2) err += period;
                next += std::chrono::nanoseconds(s64(err * 0.1));
                period = std::clamp(period + err * 0.005, kPeriod * 0.985, kPeriod * 1.015);
            }
        } else {
            period += (kPeriod - period) * 0.01;  // relax back to the nominal rate
        }
        // HOTD3_FAST_UNTIL=S (testing): run the game's frame clock HOTD3_FAST_FACTOR times
        // faster (default 4) for its first S seconds of run time -- to reach a late scene in a
        // scripted run quickly, then play it at normal speed.
        static const double fast_until = std::getenv("HOTD3_FAST_UNTIL") ? std::atof(std::getenv("HOTD3_FAST_UNTIL")) : 0;
        static const double fast_factor = std::getenv("HOTD3_FAST_FACTOR") ? std::max(1.0, std::atof(std::getenv("HOTD3_FAST_FACTOR"))) : 4.0;
        const bool fast = fast_until > 0 && log::uptime() < fast_until && !g_fast_stop.load(std::memory_order_relaxed);
        // The fast-forward cheat: HOTD3_CHEAT_FAST_FORWARD times as fast while its key is held.
        static const double hold_factor = std::getenv("HOTD3_CHEAT_FAST_FORWARD") ? std::atof(std::getenv("HOTD3_CHEAT_FAST_FORWARD")) : 0;
        const bool hold = hold_factor > 1 && g_fast_hold.load(std::memory_order_relaxed);
        next += std::chrono::nanoseconds(s64(hold ? period / std::min(hold_factor, 16.0) : fast ? period / fast_factor : period));
        const auto now = Clock::now();
        if (now > next + std::chrono::milliseconds(50)) next = now;  // fell far behind: resync
        if (const s64 nudge = g_phase_nudge_ns.exchange(0, std::memory_order_relaxed)) next += std::chrono::nanoseconds(nudge);
        platform::sleep_until(next);
        vblank_tick();
    }
}

// One vblank: from the vblank thread, or a virtual-clock event in deterministic mode.
void vblank_tick() {
    {
        std::lock_guard lk(g.m);
        ++g.frames;
        g_display_start = g.pcrtc_start;
        g_tick_ns.store(to_ns(Clock::now()), std::memory_order_relaxed);
        g_display_seq.fetch_add(1, std::memory_order_release);
        {
            // HOTD3_TRACE_HITCH: the picture changed this vblank if the game switched
            // display buffers or a frame was written into one (copy-swap scenes).
            static u32 last_start = 0;
            static u64 last_writes = 0;
            const u64 w = pgraph::glb::ram_writes();
            if (g.pcrtc_start != last_start || w != last_writes) note_frame();
            last_start = g.pcrtc_start;
            last_writes = w;
        }
        {
            static u64 last_flips = 0;
            const u64 f = g.flips.load();
            if (f == last_flips) ++(g_pusher_busy ? g_vb_missed_busy : g_vb_missed_idle);
            last_flips = f;
        }
        static const bool by_flip = std::getenv("HOTD3_SCRIPT_BY_FLIP") != nullptr;
        if (!by_flip) io::script_tick(g.frames);
        hotd3::per_vblank();
        profiler::vblank(long(g.frames));
        maybe_screenshot();
        static const bool fps = std::getenv("HOTD3_FPS") != nullptr;
        if (fps && g.frames % 300 == 0) {
            static u64 last = 0;
            const u64 f = g.flips.load();
            std::fprintf(stderr, "[nv2a] %.1f fps, gpu thread busy %.0f%%, missed vblanks: gpu busy %llu / idle %llu (%s per 5 s) put=%08x get=%08x pmc=%08x/%08x pgraph=%08x/%08x pcrtc=%x/%x\n",
                         double(f - last) / 5.0, double(g_gpu_busy_ns.exchange(0)) / 5e7, (unsigned long long)g_vb_missed_busy,
                         (unsigned long long)g_vb_missed_idle, pgraph::profile_report().c_str(), g.dma_put.load(), g.dma_get.load(),
                         g.pmc_intr, g.pmc_intr_en, g.pgraph_intr, g.pgraph_intr_en, g.pcrtc_intr, g.pcrtc_intr_en);
            last = f;
            g_vb_missed_busy = g_vb_missed_idle = 0;
        }
        g.pcrtc_intr |= 1;
        update_irq();
        wake_presenter();
        if (trace() && g.frames % 3000 == 0) {
            std::fprintf(stderr, "[nv2a] frame %llu: put=%08x get=%08x methods:", (unsigned long long)g.frames, g.dma_put.load(), g.dma_get.load());
            std::lock_guard clk(g.counts_m);
            for (const auto& [k, v] : g.method_counts)
                std::fprintf(stderr, " %02x:%04x=%llu", k.first, k.second, (unsigned long long)v);
            std::fprintf(stderr, "\n");
        }
    }
}

// ------------------------------------------------------------------ registers
u32 scanline() {
    const auto us = gpu_clock_ns() / 1000;
    return u32((us % 16667) * 525 / 16667);  // 525 lines per frame, vblank after line 480
}

// The game waits for the GPU by re-reading DMA_GET in a tight loop (BlockOnFence). Each read
// holds the game lock and takes g.m, so on a slow CPU (or one shared with overlays such as
// Steam's) the spin starves the GPU thread and frames miss vblank: half speed. When a read
// finds DMA_GET where this thread last saw it, sleep (game lock released) until the GPU moves
// it, or a short while, before answering. Deterministic mode keeps the plain read.
void wait_get_progress(u32 r) {
    static const bool off = std::getenv("HOTD3_NO_GET_WAIT") != nullptr;
    if (off || det::g_on || g_fast_hold.load(std::memory_order_relaxed) || (r != PFIFO + 0x1244 && r != USER + 0x44)) return;  // (fast forward: spin, for speed)
    thread_local u32 t_last = ~0u;
    const u32 seen = g.dma_get.load();
    if (seen == t_last && seen != g.dma_put.load()) {
        sched::Unlocked unlocked;
        g_get_waiters.fetch_add(1);
        {
            std::unique_lock lk(g_get_m);
            g_get_cv.wait_for(lk, std::chrono::microseconds(250), [&] { return g.dma_get.load() != seen || g.dma_get.load() == g.dma_put.load(); });
        }
        g_get_waiters.fetch_sub(1);
    }
    t_last = g.dma_get.load();
}

u32 reg_read(void*, u32 addr, unsigned size) {
    wait_get_progress((addr - kBase) & ~3u);
    std::lock_guard lk(g.m);
    const u32 off = addr - kBase;
    const u32 r = off & ~3u;
    u32 v = 0;
    switch (r) {
        case PMC + 0x000: v = 0x02A000A2; break;  // BOOT_0: NV2A A2
        case PMC + 0x100: v = g.pmc_intr; break;
        case PMC + 0x140: v = g.pmc_intr_en; break;
        case PFIFO + 0x400: v = 0x10; break;   // RUNOUT_STATUS: empty
        case PFIFO + 0x1214: v = 0x10; break;  // CACHE1_STATUS: empty
        case PFIFO + 0x1240: v = g.dma_put; break;
        case PFIFO + 0x1244: v = g.dma_get; break;
        case PFIFO + 0x124C: v = g.subroutine.load(); break;  // CACHE1_DMA_SUBROUTINE
        case PTIMER + 0x400: case PTIMER + 0x410: {
            const u64 ns = u64(gpu_clock_ns());
            v = r == PTIMER + 0x400 ? u32(ns) & ~0x1Fu : u32(ns >> 32) & 0x1FFFFFFF;
            break;
        }
        case PFB + 0x200: v = 3; break;               // CFG0
        case PFB + 0x20C: v = mem::kRamSize; break;  // CSTATUS: memory size
        case PGRAPH + 0x100: v = g.pgraph_intr; break;
        case PGRAPH + 0x140: v = g.pgraph_intr_en; break;
        case PGRAPH + 0x700: v = 0; break;  // STATUS: idle
        case PGRAPH + 0x710:  // SURFACE: flip queue
            v = (g.regs[r] & 0x888FFFFFu) | (g.flip_write & 7) << 20 | (g.flip_read & 7) << 24 | (g.flip_modulo & 7) << 28;
            break;
        case PCRTC + 0x100: v = g.pcrtc_intr; break;
        case PCRTC + 0x140: v = g.pcrtc_intr_en; break;
        case PCRTC + 0x800: v = g.pcrtc_start; break;
        case PCRTC + 0x808: {  // RASTER: line + vblank flag
            const u32 line = scanline();
            v = line | (line >= 480 ? 0x10000 : 0);
            break;
        }
        case USER + 0x40: v = g.dma_put; break;
        case USER + 0x44: v = g.dma_get; break;
        case USER + 0x48: v = g.ref.load(); break;
        default:
            if (r == PRMCIO + 0x3D8) {  // VGA input status 1 (0x3DA): bit 3 vblank, bit 0 display disabled
                const u32 line = scanline();
                v = (line >= 480 ? 0x08080808u : 0) | 0x01010101u;
            } else {
                v = g.regs[r];
            }
    }
    if (trace()) std::fprintf(stderr, "[nv2a] r %06x -> %08x\n", off, v);
    if (size < 4) v = (v >> (8 * (off & 3))) & ((1u << (8 * size)) - 1);
    return v;
}

bool g_det_put = false;  // (under g.m) the guest moved PUT: drain once the register write is done
void reg_write_locked(void*, u32 addr, u32 v, unsigned size);
void reg_write(void* p, u32 addr, u32 v, unsigned size) {
    reg_write_locked(p, addr, v, size);
    if (det::g_on) {
        bool put;
        {
            std::lock_guard lk(g.m);
            put = g_det_put;
            g_det_put = false;
        }
        if (put) det_drain();
    }
}
void reg_write_locked(void*, u32 addr, u32 v, unsigned size) {
    std::lock_guard lk(g.m);
    const u32 off = addr - kBase;
    const u32 r = off & ~3u;
    if (size < 4) {  // merge partial writes into the register file
        const u32 shift = 8 * (off & 3), mask = ((1u << (8 * size)) - 1) << shift;
        v = (g.regs[r] & ~mask) | ((v << shift) & mask);
    }
    if (trace()) std::fprintf(stderr, "[nv2a] w %06x = %08x\n", off, v);
    g.regs[r] = v;
    switch (r) {
        case PMC + 0x100: g.pmc_intr &= ~v; update_irq(); break;
        case PMC + 0x140: g.pmc_intr_en = v; update_irq(); break;
        case PMC + 0x200:  // ENABLE: resetting PFIFO/PGRAPH clears the get pointer
            if (v & 0x1100) g.dma_get = 0;
            break;
        case PFIFO + 0x1240: g.dma_put = v; g.cv.notify_all(); if (det::g_on) g_det_put = true; break;
        case PFIFO + 0x1244: g.dma_get = v; break;
        case PGRAPH + 0x100: g.pgraph_intr &= ~v; update_irq(); g.cv.notify_all(); break;
        case PGRAPH + 0x140: g.pgraph_intr_en = v; update_irq(); break;
        case PGRAPH + 0x720: g.fifo_access = v & 1; g.cv.notify_all(); break;
        case PGRAPH + 0x710:  // SURFACE
            g.flip_write = (v >> 20) & 7;
            g.flip_read = (v >> 24) & 7;
            g.flip_modulo = (v >> 28) & 7;
            g.cv.notify_all();
            break;
        case PGRAPH + 0x71C:  // INCREMENT: bit 1 advances READ_3D (D3D's vblank handler, after a flip)
            if ((v & 2) && g.flip_modulo) g.flip_read = (g.flip_read + 1) % g.flip_modulo;
            g.cv.notify_all();
            break;
        case PCRTC + 0x100: g.pcrtc_intr &= ~v; update_irq(); break;
        case PCRTC + 0x140: g.pcrtc_intr_en = v; update_irq(); break;
        case PCRTC + 0x800:
            if (v != g.pcrtc_start) {
                g_flip_ring_ns[g_flip_n % g_flip_ring.size()] = to_ns(Clock::now());
                g_flip_ring[g_flip_n++ % g_flip_ring.size()] = v;
                // (how long after its tick each flip comes: the presenter's minute line)
                const double late = double(to_ns(Clock::now()) - g_tick_ns.load(std::memory_order_relaxed)) / 1e6;
                if (late >= 0 && late < 40) {
                    g_flip_late_min = std::min(g_flip_late_min, late);
                    g_flip_late_max = std::max(g_flip_late_max, late);
                    ++g_flip_late_hist[std::min(7, int(late / 2))];
                    // Where in the tick the presenter takes its picture (see present()): just after the flips when
                    // they come early in the tick, 1 ms after the tick (the flip of the tick before) when they come late.
                    static double hi = 1.0, late_part = 0.0;
                    static bool early = true;
                    late_part += ((late > 6.0 ? 1.0 : 0.0) - late_part) * 0.02;
                    if (early ? late_part > 0.3 : late_part < 0.1) early = !early;
                    if (late <= 6.0) hi += (late - hi) * (late > hi ? 0.25 : 0.002);
                    g_due_ms.store(early ? std::clamp(hi + 1.0, 1.5, 7.0) : 1.0, std::memory_order_relaxed);
                }
            }
            g.pcrtc_start = v; pgraph::glb::note_scanout(v); wake_presenter(); break;
        case PFB + 0x410: g.regs[r] = v & ~0x10000u; break;  // WBC: write-back cache flush completes at once
        case USER + 0x40: g.dma_put = v; g.cv.notify_all(); break;
        case USER + 0x44: g.dma_get = v; break;
        default: break;
    }
}

// ------------------------------------------------------------------ display
// The window draws with its own GL context, which shares textures with the GPU
// thread's: rendered frames go from GPU memory to the window without a round trip
// through guest RAM (CPU-drawn frames are uploaded from RAM).
SDL_GLContext g_glctx = nullptr;
bool g_vulkan = false;  // the window presents through Vulkan (vk_present.cpp)
GLuint g_ram_tex = 0, g_cur_tex = 0, g_read_fbo = 0;
int g_cur_w = 0, g_cur_h = 0;
GLuint g_src_tex = 0;  // picture shown by the next present
int g_src_w = 640, g_src_h = 480;
bool g_src_from_ram = true;
// The current picture as RGBA bytes, g_src_w x g_src_h (screenshots).
void read_picture(std::vector<u8>& rgba) {
#ifdef HOTD3_HAVE_VULKAN
    if (g_vulkan) {
        int w = 0, h = 0;
        if (!vkp::read_picture(rgba, w, h)) rgba.assign(size_t(g_src_w) * size_t(g_src_h) * 4, 0);
        for (size_t i = 0; i + 3 < rgba.size(); i += 4) std::swap(rgba[i], rgba[i + 2]);  // BGRA -> RGBA
        return;
    }
#endif
    rgba.resize(size_t(g_src_w) * size_t(g_src_h) * 4);
    glGetTextureImage(g_src_tex, 0, GL_RGBA, GL_UNSIGNED_BYTE, GLsizei(rgba.size()), rgba.data());
}

}  // namespace

void init_hardware() {
    if (!mem::map_ram_alias(kBase + PRAMIN, kRaminRamOffset, kRaminSize))
        std::fprintf(stderr, "[nv2a] failed to map PRAMIN\n");
    // Everything except PRAMIN goes through the trap handler.
    mmio::register_range(kBase, PRAMIN, "nv2a", reg_read, reg_write);
    mmio::register_range(kBase + USER, 0x01000000 - USER, "nv2a-user", reg_read, reg_write);
    pgraph::init(pgraph::Host{g.kelvin.data(), [](u32 inst) { return dma_base(inst); },
                              [](u32 inst) { return inst ? ramin32(inst + 4) + 1 : 0u; }});
    std::thread(gpu_thread).detach();
    if (det::g_on) { det_vblank(1); det::set_post_hook(det_drain_hook); }
    else std::thread(vblank_thread).detach();
}

void set_scanout(u32 addr) {
    {
        std::lock_guard lk(g.m);
        g.pcrtc_start = addr;
        pgraph::glb::note_scanout(addr);
    }
    wake_presenter();
}

unsigned long long wake_count() {
    std::lock_guard lk(g_wake_m);
    return g_wake_n;
}
// (The count is taken before the present: read here, a tick that came during the present was missed and the wait
// ran to its timeout -- which on Windows was 8-15 ms, not 1: "pass began 13-16 ms after its tick" dozens of times
// a minute in Harry's logs, the tick's picture late or skipped.)
void wait_for_picture(int max_ms, unsigned long long since) {
    // A second present is due soon (variable refresh): a short, exact sleep instead -- the condition variable's
    // 1 ms can last 8-15 ms on Windows, past its moment. (No tick or flip is expected before it.)
    if (const s64 due = g_repeat_due_ns.load(std::memory_order_relaxed)) {
        const s64 left = due - to_ns(Clock::now());
        if (left > 0 && left < 12'000'000) {
            platform::sleep_for(std::chrono::nanoseconds(std::min<s64>(left > 1'200'000 ? left - 1'000'000 : left, 1'000'000)));
            return;
        }
    }
    std::unique_lock lk(g_wake_m);
    g_wake_cv.wait_for(lk, std::chrono::milliseconds(max_ms), [&] { return g_wake_n != since; });
}

namespace {
// Display refresh state, updated about once a second from the window's display.
SDL_Window* g_window = nullptr;
bool g_vsync = true;
// HOTD3_CROSSHAIR=on|off and HOTD3_CROSSHAIR_SIZE (1 = 100%) at start; set_crosshair while playing.
std::atomic<int> g_crosshair_on{-1};  // -1: from the environment
std::atomic<float> g_crosshair_size{-1.0f};
double g_refresh = 0;  // Hz
int g_vs_k = 0;        // refreshes per guest vblank if lockable, else 0
bool g_present_blocks = false;  // presents wait for vsync
// Windows presentation (choose_pacing): 0 a vsync'd present every refresh, locked on the presents' own
// timing; 1 OpenGL in a window: presents don't wait; 2 fullscreen: each new picture once, vsync'd.
// 1 and 2 lock the game's timer on the desktop compositor's refresh times. -1: to be chosen again.
int g_pacing = -1;
bool g_dwm_mode = false;        // presents don't wait (mode 1)
bool g_fresh_only = false;      // only new pictures are presented (modes 1, 2)
bool g_dwm_lock = false;        // the lock follows the compositor's timing (modes 1, 2)
bool g_dwm_failed = false;      // no compositor timing: mode 0 for good
bool g_vrr_seen = false;        // the monitor's refreshes come unevenly: variable refresh (report_dwm_timing)

void update_display_mode() {
    const SDL_DisplayMode* m = g_window ? SDL_GetCurrentDisplayMode(SDL_GetDisplayForWindow(g_window)) : nullptr;
    const double r = m ? double(m->refresh_rate) : 0;
    if (r == g_refresh) return;
    g_refresh = r;
    const long k = std::lround(r / 60.0);
    // A multiple of 60 Hz (+-1 Hz): one guest vblank every k refreshes (the game runs at
    // the display's rate, e.g. 59.94). Any faster display: guest vblanks fall on
    // refreshes picked by an accumulator, averaging exactly 60 Hz (e.g. 144 Hz: 2,3,2,3,2...),
    // so the cadence is fixed instead of depending on how two free clocks line up.
    static const bool no_lock = std::getenv("HOTD3_VSYNC_LOCK") && !std::strcmp(std::getenv("HOTD3_VSYNC_LOCK"), "0");
    g_vs_k = g_vsync && !no_lock && k >= 1 && k <= 4 && std::fabs(r / double(k) - 60.0) < 1.0 ? int(k) : 0;
    g_vs_per_vblank = std::max(1, g_vs_k);
    // Presents wait for vsync only where that is needed: to measure the refresh for
    // the lock, or on platforms whose windows could tear. A Wayland compositor never
    // shows a torn window, so there a non-blocking present simply hands it the newest
    // picture, and a busy compositor can't hold the present loop up.
    const bool wayland = !std::strcmp(SDL_GetCurrentVideoDriver(), "wayland");
    const bool block = g_vsync && (g_vs_k || !wayland);
    g_present_blocks = block;
#ifdef HOTD3_HAVE_VULKAN
    if (g_vulkan) vkp::set_vsync(block, !g_vsync);
    else
#endif
        SDL_GL_SetSwapInterval(block ? 1 : 0);
    g_pacing = -1;
    std::fprintf(stderr, "[present] display %dx%d @ %.2f Hz: %s, %s presents\n", m ? m->w : 0, m ? m->h : 0, r,
                 g_vs_k ? "game timer phase-locked to vsync when presents keep pace" : "game on its own 60 Hz timer",
                 block ? "vsync-paced" : "non-blocking");
    if (!g_vs_k) g_vs_locked = false;
}

// Called after each present while lockable: measure the real refresh interval and
// lock the guest vblank to it only while presents keep pace with the display.
void on_refresh(Clock::time_point now) {
    static Clock::time_point last{};
    static double ema = 0;
    static int good = 0, bad = 0;
    static u64 count = 0;
    const double expected = 1000.0 / g_refresh;
    const double dt = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
    if (dt > 100.0) { ema = expected; good = bad = 0; return; }
    ema = ema * 0.95 + dt * 0.05;
    // Presents must keep the display's own rate closely (0.5%): on Windows, OpenGL presents in a window
    // came back every 17.0-17.3 ms on a 16.68 ms display (missing compositor frames); the lock then
    // followed that slipping clock and the game's speed wobbled ("super jumpy"). Off the mark, the
    // game keeps its steady 60 Hz timer instead.
    const bool ok = std::fabs(ema - expected) < 0.005 * expected;
    good = ok ? good + 1 : 0;
    bad = ok ? 0 : bad + 1;
    if (!g_vs_locked && good > 30) {  // ~0.5 s of presents on time (after a fullscreen switch: re-lock soon)
        g_vs_locked = true;
        std::fprintf(stderr, "[present] phase-locked to vsync (%.3f ms refresh)\n", ema);
    } else if (g_vs_locked && bad > 60) {
        g_vs_locked = false;
        std::fprintf(stderr, "[present] vsync lock released (%.3f ms refresh)\n", ema);
    }
    // Only refreshes that came on time are reported (a late one has no useful phase).
    if (g_vs_locked && ++count % u64(g_vs_k) == 0 && dt < 1.5 * expected) {
        g_vs_report_ns.store(to_ns(now), std::memory_order_relaxed);
        g_vs_reports.fetch_add(1, std::memory_order_release);
    }
}

}  // namespace

bool wants_vulkan_window() {
#ifdef HOTD3_HAVE_VULKAN
    const char* r = std::getenv("HOTD3_RENDERER");
    return r && !std::strcmp(r, "vulkan");
#else
    return false;
#endif
}

bool init(SDL_Window* window) {
    g_window = window;
#ifdef HOTD3_HAVE_VULKAN
    if (wants_vulkan_window()) {
        const char* vs = std::getenv("HOTD3_VSYNC");
        g_vsync = !(vs && !std::strcmp(vs, "0"));
        if (!vkp::init(window)) {
            std::fprintf(stderr, "[present] Vulkan presentation unavailable\n");
            return false;
        }
        g_vulkan = true;
        update_display_mode();
        return true;
    }
#endif
    g_glctx = SDL_GL_CreateContext(window);
    if (!g_glctx) return false;
    SDL_GL_MakeCurrent(window, g_glctx);
    const char* vs = std::getenv("HOTD3_VSYNC");
    g_vsync = !(vs && !std::strcmp(vs, "0"));
    glCreateTextures(GL_TEXTURE_2D, 1, &g_ram_tex);
    glTextureStorage2D(g_ram_tex, 1, GL_RGBA8, 640, 480);
    glCreateFramebuffers(1, &g_read_fbo);
    g_src_tex = g_ram_tex;
    std::fprintf(stderr, "[present] OpenGL %s on %s, vsync %s\n", reinterpret_cast<const char*>(glGetString(GL_RENDERER)),
                 SDL_GetCurrentVideoDriver(), g_vsync ? "on" : "off");
    {
        // Compatibility mode (platform.h): here it only turns the monitor's vblank watch off. (No device type in
        // OpenGL: AMD's integrated ones are named "AMD Radeon(TM) 890M Graphics", the cards "Radeon RX ...".)
        const char* rn = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
        const char* vn = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
        const char* dv = reinterpret_cast<const char*>(glGetString(GL_VERSION));
        const std::string r = rn ? rn : "", v = vn ? vn : "";
        const bool amd = v.find("ATI") != std::string::npos || v.find("AMD") != std::string::npos;
        const bool integrated = r.find("Radeon") != std::string::npos && r.find("Graphics") != std::string::npos &&
                                r.find(" RX") == std::string::npos && r.find(" Pro") == std::string::npos;
        platform::gpu_compat(r.c_str(), dv, amd, integrated);
    }
    // Let the GPU thread share this context's objects (it creates its context later).
#ifdef _WIN32
    // WGL: the GPU thread's context is made here, sharing with this one, on a small hidden window
    // of its own (a WGL context needs a window to be current on); the GPU thread takes it over.
    {
        SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, 1);
        SDL_Window* hidden = SDL_CreateWindow("hotd3 renderer", 16, 16, SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
        SDL_GLContext gpu = hidden ? SDL_GL_CreateContext(hidden) : nullptr;
        SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, 0);
        if (gpu) SDL_GL_MakeCurrent(hidden, nullptr);
        SDL_GL_MakeCurrent(window, g_glctx);
        if (gpu) pgraph::glb::set_share(hidden, nullptr, gpu);
        else std::fprintf(stderr, "[gl] renderer context: %s\n", SDL_GetError());
    }
#else
    if (std::getenv("HOTD3_NO_SHARE") == nullptr)
        pgraph::glb::set_share(SDL_EGL_GetCurrentDisplay(), SDL_EGL_GetCurrentConfig(), g_glctx);
#endif
    update_display_mode();
    return true;
}

namespace {
// The picture's rectangle in the window (its own aspect ratio, letterboxed).
void picture_rect(float w, float h, float& x, float& y, float& pw, float& ph) {
    const float aspect = float(g_src_w) / float(std::max(1, g_src_h));
    const float sc = std::min(w / aspect, h);
    pw = aspect * sc;
    ph = sc;
    x = (w - pw) / 2;
    y = (h - ph) / 2;
}
}  // namespace

void to_screen_coords(SDL_Event& e) {
    if (!g_window) return;
    int w = 0, h = 0;
    SDL_GetWindowSize(g_window, &w, &h);
    float x0, y0, pw, ph;
    picture_rect(float(w), float(h), x0, y0, pw, ph);
    // The game's 640x480 screen is the middle 4:3 part of a widescreen picture.
    const float gw = std::min(pw, ph * 4.0f / 3.0f), gx = x0 + (pw - gw) / 2;
    auto map = [&](float& x, float& y) {
        x = (x - gx) * 640.0f / gw;
        y = (y - y0) * 480.0f / ph;
    };
    if (e.type == SDL_EVENT_MOUSE_MOTION) map(e.motion.x, e.motion.y);
    else if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN || e.type == SDL_EVENT_MOUSE_BUTTON_UP) map(e.button.x, e.button.y);
}

void window_to_game(float nx, float ny, float& gx, float& gy) {
    int w = 640, h = 480;
    if (g_window) SDL_GetWindowSize(g_window, &w, &h);
    float x0, y0, pw, ph;
    picture_rect(float(w), float(h), x0, y0, pw, ph);
    const float gw = std::min(pw, ph * 4.0f / 3.0f), gx0 = x0 + (pw - gw) / 2;
    gx = (nx * float(w) - gx0) * 640.0f / gw;
    gy = (ny * float(h) - y0) * 480.0f / ph;
}

Clock::time_point g_surface_reset_at{};  // Vulkan: recreate the surface then (after a fullscreen switch)
// Windows (elsewhere with HOTD3_VK_RESET_SURFACE=1, for testing).
bool surface_resets() {
#ifdef _WIN32
    return true;
#else
    static const bool on = std::getenv("HOTD3_VK_RESET_SURFACE") != nullptr;
    return on;
#endif
}

bool g_borderless_fs = false;  // the borderless "fullscreen" window is up (Windows)

void toggle_fullscreen() {
    if (!g_window) return;
    // Vulkan, real fullscreen: start afresh once the window has its new size (see vkp::reset_surface).
    auto reset_surface_soon = [] {
#ifdef HOTD3_HAVE_VULKAN
        if (g_vulkan && surface_resets()) g_surface_reset_at = Clock::now() + std::chrono::milliseconds(150);
#endif
    };
#ifdef _WIN32
    // Windows: "fullscreen" is a borderless window over the whole screen, one pixel taller than it
    // (the extra row is off the bottom edge). In real fullscreen, NVIDIA's OpenGL frames looked jumpy
    // whatever the pacing, and Vulkan became jumpy after an F11 switch until a restart (even with a
    // fresh surface: the window itself kept the state) -- while both renderers were smooth in a
    // window, shown by the desktop compositor, which never tears. Not exactly screen-sized, it stays
    // a window to the drivers and to Windows, and F11 just resizes it (issue #12).
    // HOTD3_FULLSCREEN_MODE=exclusive (or HOTD3_GL_FULLSCREEN=exclusive): real fullscreen. (Only where the
    // desktop's refresh suits 60 fps; else real fullscreen at a mode that does, as below.)
    static bool borderless = false;
    static SDL_Rect saved{};
    if (borderless) {
        borderless = false;
        g_borderless_fs = false;
        SDL_SetWindowBordered(g_window, true);
        SDL_SetWindowPosition(g_window, saved.x, saved.y);
        SDL_SetWindowSize(g_window, saved.w, saved.h);
        return;
    }
#endif
    if (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN) {
        SDL_SetWindowFullscreen(g_window, false);
        reset_surface_soon();
        return;
    }
    // Borderless at the desktop mode if its refresh suits the game (a multiple of
    // 60 Hz); otherwise try an exclusive mode at the same resolution that does,
    // preferring the highest such rate. (Wayland compositors don't let programs
    // change the refresh rate; there, adaptive sync is what smooths 60 fps.)
    const SDL_DisplayID d = SDL_GetDisplayForWindow(g_window);
    const SDL_DisplayMode* desk = SDL_GetDesktopDisplayMode(d);
    auto lockable = [](float r) {
        const long k = std::lround(r / 60.0);
        return k >= 1 && k <= 4 && std::fabs(double(r) / double(k) - 60.0) < 1.0;
    };
#ifdef _WIN32
    static const bool exclusive = [] {
        const char* a = std::getenv("HOTD3_FULLSCREEN_MODE");
        const char* b = std::getenv("HOTD3_GL_FULLSCREEN");
        return (a && !std::strcmp(a, "exclusive")) || (b && !std::strcmp(b, "exclusive"));
    }();
    SDL_Rect b{};
    // (Fullscreen (Desktop) is always the borderless window, whatever the monitor's refresh -- as the setting says.
    // It used to be only at a multiple of 60 Hz, and at any other rate the display was switched to a mode that was
    // one: real fullscreen, which SDL minimises whenever another window takes the focus for a moment. Issue #33, a
    // 160 Hz monitor switched to 120 Hz: "Game window refuses to stay on focus when HDR is disabled ... Occurs on
    // both fullscreen modes. Window mode is spared." At other rates the game keeps its own 60 Hz timer, as in a
    // window. Fullscreen (Exclusive) still picks a multiple of 60 Hz.)
    if (!exclusive && desk && SDL_GetDisplayBounds(d, &b)) {
        SDL_GetWindowPosition(g_window, &saved.x, &saved.y);
        SDL_GetWindowSize(g_window, &saved.w, &saved.h);
        borderless = true;
        g_borderless_fs = true;
        SDL_SetWindowBordered(g_window, false);
        SDL_SetWindowPosition(g_window, b.x, b.y);
        SDL_SetWindowSize(g_window, b.w, b.h + 1);
        std::fprintf(stderr, "[present] fullscreen: borderless window %dx%d (%s; shown by the desktop compositor)\n", b.w, b.h,
                     g_vulkan ? "Vulkan" : "OpenGL");
        return;
    }
#endif
    const SDL_DisplayMode* best = nullptr;
    int n = 0;
    SDL_DisplayMode** modes = nullptr;
    if (desk && !lockable(desk->refresh_rate)) {
        modes = SDL_GetFullscreenDisplayModes(d, &n);
        for (int i = 0; i < n; ++i)
            if (modes[i]->w == desk->w && modes[i]->h == desk->h && lockable(modes[i]->refresh_rate) &&
                (!best || modes[i]->refresh_rate > best->refresh_rate))
                best = modes[i];
    }
#ifdef _WIN32
    // Asked for real fullscreen: a real display mode (the desktop's size and refresh), never SDL's
    // "fullscreen desktop" (a null mode), which is a borderless window again.
    if (exclusive && !best && desk) {
        if (!modes) modes = SDL_GetFullscreenDisplayModes(d, &n);
        for (int i = 0; i < n; ++i)
            if (modes[i]->w == desk->w && modes[i]->h == desk->h &&
                (!best || std::fabs(modes[i]->refresh_rate - desk->refresh_rate) < std::fabs(best->refresh_rate - desk->refresh_rate)))
                best = modes[i];
    }
#endif
    SDL_SetWindowFullscreenMode(g_window, best);
    SDL_SetWindowFullscreen(g_window, true);
    reset_surface_soon();
    if (best) std::fprintf(stderr, "[present] fullscreen mode %dx%d @ %.2f Hz\n", best->w, best->h, double(best->refresh_rate));
    SDL_free(modes);
}

bool fullscreen_on() { return g_window && (g_borderless_fs || (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN)); }
void set_vsync(bool on) {
    g_vsync = on;
    g_refresh = -1;  // re-decide everything that depends on it (update_display_mode)
    update_display_mode();
}
void set_fast_forward(bool on) {
    static const bool cheat = std::getenv("HOTD3_CHEAT_FAST_FORWARD") && std::atof(std::getenv("HOTD3_CHEAT_FAST_FORWARD")) > 1;
    if (!cheat || g_fast_hold.exchange(on) == on) return;
    static int logged = 0;
    if (logged < 20 && ++logged) std::fprintf(stderr, "[main] %.1f s: fast-forward %s\n", log::uptime(), on ? "on" : "off");
}
void set_crosshair(bool on, float size) {
    g_crosshair_on = on;
    g_crosshair_size = std::clamp(size > 0 ? size : 1.0f, 0.25f, 4.0f);
}

namespace {
// Pick the picture for scan-out address `start`: the GPU's published frame if there
// is one and the CPU hasn't overwritten that memory since; else guest RAM.
u64 g_pics_gpu = 0, g_pics_ram = 0, g_pics_cpu_wrote = 0, g_pics_none = 0;
s64 g_taken_at_ns = 0;  // when the picture just taken was published (0: none, or from guest RAM)
void select_picture(u32 start) {
    pgraph::glb::DisplayFrame f;
    g_taken_at_ns = 0;
#ifdef HOTD3_HAVE_VULKAN
    if (g_vulkan) {
        if (pgraph::glb::display_frame(start, f)) {
            const bool cpu_wrote = f.ram_sparse && pgraph::glb::sparse_ram_hash(start, f.bytes) != f.ram_sparse;
            if (!cpu_wrote) {
                pgraph::glb::display_done(f.slot, vkp::take_texture(f.tex, f.w, f.h, f.fence));
                g_taken_at_ns = f.at_ns;
                g_src_w = f.w;
                g_src_h = f.h;
                g_src_from_ram = false;
                ++g_pics_gpu;
                return;
            }
            pgraph::glb::display_done(f.slot, 0);
            ++g_pics_cpu_wrote;
        } else {
            ++g_pics_none;
        }
        if (start && start + 640 * 480 * 4 <= mem::kRamSize) {
            std::lock_guard lk(pgraph::glb::ram_write_mutex());
            vkp::take_ram(host_ptr(start), 640, 480);
        }
        ++g_pics_ram;
        g_src_w = 640;
        g_src_h = 480;
        g_src_from_ram = true;
        return;
    }
#endif
    if (pgraph::glb::display_frame(start, f)) {
        if (f.fence) {  // the GL device's syncs are GLsync objects
            GLsync fence = reinterpret_cast<GLsync>(uintptr_t(f.fence));
            glWaitSync(fence, 0, GL_TIMEOUT_IGNORED);
            glDeleteSync(fence);
        }
        const bool cpu_wrote = f.ram_sparse && pgraph::glb::sparse_ram_hash(start, f.bytes) != f.ram_sparse;
        if (!cpu_wrote) {
            g_taken_at_ns = f.at_ns;
            if (g_cur_w != f.w || g_cur_h != f.h) {
                if (g_cur_tex) glDeleteTextures(1, &g_cur_tex);
                glCreateTextures(GL_TEXTURE_2D, 1, &g_cur_tex);
                glTextureStorage2D(g_cur_tex, 1, GL_RGBA8, f.w, f.h);
                g_cur_w = f.w;
                g_cur_h = f.h;
            }
            glCopyImageSubData(f.tex.id, GL_TEXTURE_2D, 0, 0, 0, 0, g_cur_tex, GL_TEXTURE_2D, 0, 0, 0, 0, f.w, f.h, 1);
            GLsync done = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            glFlush();
            pgraph::glb::display_done(f.slot, dev::Sync(reinterpret_cast<uintptr_t>(done)));
            g_src_tex = g_cur_tex;
            g_src_w = f.w;
            g_src_h = f.h;
            g_src_from_ram = false;
            ++g_pics_gpu;
            return;
        }
        pgraph::glb::display_done(f.slot, 0);
        ++g_pics_cpu_wrote;
    } else {
        ++g_pics_none;
    }
    if (start && start + 640 * 480 * 4 <= mem::kRamSize) {
        std::lock_guard lk(pgraph::glb::ram_write_mutex());
        glTextureSubImage2D(g_ram_tex, 0, 0, 0, 640, 480, GL_BGRA, GL_UNSIGNED_BYTE, host_ptr(start));
    }
    ++g_pics_ram;
    g_src_tex = g_ram_tex;
    g_src_w = 640;
    g_src_h = 480;
    g_src_from_ram = true;
}

// Pause menu: the picture dimmed behind it (Harry: as the Wii port's pause menu). On the first present with the game
// paused, the shown picture is read back once, darkened, and shown instead (OpenGL: its own texture; Vulkan: as a
// CPU picture); the undimmed one is put back when the game goes on. The dimmed copy is the menu's see-through backdrop.
constexpr float kPauseDim = 0.6f;
std::mutex g_dim_m;
std::vector<u8> g_dim_orig, g_dim_px;  // BGRA, g_dim_w x g_dim_h
int g_dim_w = 0, g_dim_h = 0;
bool g_dim_on = false;
uint64_t g_dim_version = 0;
GLuint g_dim_tex = 0, g_dim_prev_tex = 0;
void show_dimmed() {
#ifdef HOTD3_HAVE_VULKAN
    if (g_vulkan) {
        vkp::take_ram(g_dim_px.data(), g_dim_w, g_dim_h);
        g_src_w = g_dim_w;
        g_src_h = g_dim_h;
        return;
    }
#endif
    if (g_src_tex != g_dim_tex) g_dim_prev_tex = g_src_tex;
    g_src_tex = g_dim_tex;
    g_src_w = g_dim_w;
    g_src_h = g_dim_h;
}
// Before a present's new picture: the game went on, so the undimmed picture back.
void pause_dim_end() {
    if (!g_dim_on || pause::active()) return;
    std::lock_guard lk(g_dim_m);
    g_dim_on = false;
#ifdef HOTD3_HAVE_VULKAN
    if (g_vulkan) {
        vkp::take_ram(g_dim_orig.data(), g_dim_w, g_dim_h);
        return;
    }
#endif
    if (g_dim_prev_tex) g_src_tex = g_dim_prev_tex;
}
// After it: paused, the dimmed copy shown (taken on the first such present).
void pause_dim_apply(bool fresh) {
    if (!pause::active()) return;
    if (g_dim_on) {
        if (fresh) show_dimmed();  // (a picture came in while paused: the dimmed one stays)
        return;
    }
    std::vector<u8> px;
    int w = 0, h = 0;
#ifdef HOTD3_HAVE_VULKAN
    if (g_vulkan) {
        if (!vkp::read_picture(px, w, h)) return;
    } else
#endif
    {
        if (!g_src_tex || g_src_w <= 0 || g_src_h <= 0) return;
        w = g_src_w;
        h = g_src_h;
        px.resize(size_t(w) * size_t(h) * 4);
        glGetTextureImage(g_src_tex, 0, GL_BGRA, GL_UNSIGNED_BYTE, GLsizei(px.size()), px.data());
    }
    std::lock_guard lk(g_dim_m);
    // (Dimmed in one pass by a table, the original kept as read -- at 5120x2880 a float per byte and a copy of the whole
    // picture added to the pause's delay.)
    static const auto lut = [] {
        std::array<u8, 256> t{};
        for (int v = 0; v < 256; ++v) t[size_t(v)] = u8(float(v) * kPauseDim + 0.5f);
        return t;
    }();
    g_dim_px.resize(px.size());
    {
        const u8* in = px.data();
        u8* o = g_dim_px.data();
        const size_t n = px.size();
        for (size_t i = 0; i < n; i += 4) o[i] = lut[in[i]], o[i + 1] = lut[in[i + 1]], o[i + 2] = lut[in[i + 2]], o[i + 3] = 255;
    }
    g_dim_orig = std::move(px);
    g_dim_w = w;
    g_dim_h = h;
#ifdef HOTD3_HAVE_VULKAN
    if (!g_vulkan)
#endif
    {
        if (g_dim_tex) glDeleteTextures(1, &g_dim_tex);
        glCreateTextures(GL_TEXTURE_2D, 1, &g_dim_tex);
        glTextureStorage2D(g_dim_tex, 1, GL_RGBA8, w, h);
        glTextureSubImage2D(g_dim_tex, 0, 0, 0, w, h, GL_BGRA, GL_UNSIGNED_BYTE, g_dim_px.data());
    }
    g_dim_on = true;
    ++g_dim_version;
    show_dimmed();
}

// Crosshairs over the picture (HOTD3_CROSSHAIR=on|off), for players in a game only: rectangles in window pixels,
// top-left origin, drawn after the picture (outline first).
using dev::OverlayRect;
using dev::OverlayImage;
std::vector<OverlayRect> crosshair_rects(int wh, float x, float y, float pw, float ph, std::vector<OverlayImage>& images) {
    std::vector<OverlayRect> out;
    if (g_crosshair_on < 0) {
        const char* m = std::getenv("HOTD3_CROSSHAIR");
        g_crosshair_on = !(m && !std::strcmp(m, "off"));
        const char* e = std::getenv("HOTD3_CROSSHAIR_SIZE");
        const float v = e ? float(std::atof(e)) : 1.0f;
        g_crosshair_size = std::clamp(v > 0 ? v : 1.0f, 0.25f, 4.0f);
    }
    if (!g_crosshair_on || pause::active()) return out;  // (none over the pause menu)
    const float gw = std::min(pw, ph * 4.0f / 3.0f), gx0 = x + (pw - gw) / 2;
    const float size = g_crosshair_size.load();
    // 100%: 5% of the window height across (the screen's height when fullscreen).
    const float s = float(wh) * size;
    const int arm = std::max(3, int(s * 0.0183f + 0.5f)), th = std::max(2, int(s * 0.0045f + 0.5f)),
              gap = std::max(2, int(s * 0.0067f + 0.5f));
    // A variable-refresh second present (g_repeat_present) shows the crosshairs where the new picture put them: read
    // afresh, they moved on the second present too, by however much input had come in the few ms between -- uneven
    // steps against the picture's even 60, "the crosshair wasn't moving as smoothly" (Harry, build 64).
    static float held_x[2], held_y[2];
    static bool held_on[2];
    for (int p = 0; p < 2; ++p) {
        float ax, ay;
        if (g_repeat_present) {
            if (!held_on[p]) continue;
            ax = held_x[p];
            ay = held_y[p];
        } else {
            held_on[p] = io::input::crosshair(p, ax, ay) && crosshair_wanted(p);
            held_x[p] = ax;
            held_y[p] = ay;
            if (!held_on[p]) continue;
        }
        const int cx = int(gx0 + ax * gw / 640.0f), cy = int(y + ay * ph / 480.0f);
        // A custom image (HOTD3_CROSSHAIR_IMAGE_P1/_P2), centred on the aim, fitted into the built-in
        // crosshair's size (5% of the window height at 100%).
        // The game's gun marks at the game's size (scaled with the picture, then by the size setting).
        int fit = std::max(8, int(s * 0.05f + 0.5f));
        if (const int from_h = crosshair::source_height(p); from_h > 0)
            fit = std::max(8, int(float(crosshair::source_size(p)) * ph / float(from_h) * size + 0.5f));
        // Image crosshairs are drawn blended into the picture itself (pgraph::glb::publish), where
        // their soft edges can be transparent; the window overlay only copies pixels.
        if (crosshair::source_size(p) > 0) continue;
        if (const auto* img = crosshair::get(p, fit)) {
            images.push_back({cx - img->w / 2, cy - img->h / 2, img->w, img->h, img->px.data(), p, img->version});
            continue;
        }
        const uint8_t r = p == 0 ? 255 : 40, g = p == 0 ? 40 : 140, b = p == 0 ? 40 : 255;  // P1 red, P2 blue
        const int arms[4][4] = {{cx - gap - arm, cy - th / 2, arm, th}, {cx + gap, cy - th / 2, arm, th},
                                {cx - th / 2, cy - gap - arm, th, arm}, {cx - th / 2, cy + gap, th, arm}};
        for (const auto& a : arms) out.push_back({a[0] - 1, a[1] - 1, a[2] + 2, a[3] + 2, 0, 0, 0});  // outline
        for (const auto& a : arms) out.push_back({a[0], a[1], a[2], a[3], r, g, b});
        const int d = std::max(2, th);
        out.push_back({cx - d / 2, cy - d / 2, d, d, r, g, b});  // centre dot
    }
    return out;
}

// Everything drawn over the picture in a w x h window: crosshairs, then the Sinden lightgun
// border (HOTD3_SINDEN_BORDER=percent, 0 off): a white frame at the window's edges, that
// percent of the window height thick. The gun's camera finds the screen by it; the gun then
// moves the system mouse over the whole screen, which maps to the game like any mouse.
std::vector<OverlayRect> overlay_rects(int w, int h, float x, float y, float pw, float ph, std::vector<OverlayImage>& images) {
    std::vector<OverlayRect> out = crosshair_rects(h, x, y, pw, ph, images);
    if (!pause::active()) name_tags::add(x, y, pw, ph, images);  // netplay: names under the lives
    if (const OverlayImage* dbg = pause_menu::debug_image()) images.push_back(*dbg);  // debug mode: FPS, gun readout
    if (const OverlayImage* menu = pause_menu::image()) images.push_back(*menu);  // the pause menu, over everything
    static const float pct = [] {
        const char* e = std::getenv("HOTD3_SINDEN_BORDER");
        const float v = e ? float(std::atof(e)) : 0.0f;
        return v > 0 ? std::clamp(v, 0.5f, 10.0f) : 0.0f;
    }();
    if (pct > 0) {
        const int t = std::max(2, int(float(h) * pct / 100.0f + 0.5f));
        out.push_back({0, 0, w, t, 255, 255, 255});
        out.push_back({0, h - t, w, t, 255, 255, 255});
        out.push_back({0, t, t, h - 2 * t, 255, 255, 255});
        out.push_back({w - t, t, t, h - 2 * t, 255, 255, 255});
    }
    return out;
}

// Netplay host: the picture for the other player (Vulkan: copied inside the present, read back once
// done; OpenGL: blitted down and read here), with where the crosshairs are.
void stream_picture(bool fresh, int sw, int sh) {
    static std::vector<u8> px;
    int w = 0, h = 0;
    bool got = false;
#ifdef HOTD3_HAVE_VULKAN
    if (g_vulkan) got = vkp::stream_take(px, w, h);
    else
#endif
    if (fresh && sw > 0 && sh > 0 && g_src_tex) {
        static GLuint src_fb = 0, dst_fb = 0, dst_tex = 0;
        static int dw = 0, dh = 0;
        if (!src_fb) { glCreateFramebuffers(1, &src_fb); glCreateFramebuffers(1, &dst_fb); }
        if (dw != sw || dh != sh) {
            if (dst_tex) glDeleteTextures(1, &dst_tex);
            glCreateTextures(GL_TEXTURE_2D, 1, &dst_tex);
            glTextureStorage2D(dst_tex, 1, GL_RGBA8, sw, sh);
            glNamedFramebufferTexture(dst_fb, GL_COLOR_ATTACHMENT0, dst_tex, 0);
            dw = sw;
            dh = sh;
        }
        glNamedFramebufferTexture(src_fb, GL_COLOR_ATTACHMENT0, g_src_tex, 0);
        glBlitNamedFramebuffer(src_fb, dst_fb, 0, 0, g_src_w, g_src_h, 0, 0, sw, sh, GL_COLOR_BUFFER_BIT, GL_LINEAR);
        px.resize(size_t(sw) * size_t(sh) * 4);
        // (The picture texture's rows are top-down already, as read_picture gets them.)
        glGetTextureImage(dst_tex, 0, GL_BGRA, GL_UNSIGNED_BYTE, GLsizei(px.size()), px.data());
        w = sw;
        h = sh;
        got = true;
    }
    if (!got) return;
    netplay::FrameMeta m;
    m.aim_ext = io::aim_extent();
    for (int p = 0; p < 2; ++p) {
        float ax = 320, ay = 240;
        m.cross_on[p] = g_crosshair_on && !pause::active() && io::input::crosshair(p, ax, ay) && crosshair_wanted(p);
        m.cx[p] = ax;
        m.cy[p] = ay;
    }
    netplay::host_frame(px.data(), w, h, m);
}

void draw_picture() {
    if (g_vulkan) return;  // vkp::present draws and presents in one go
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(g_window, &w, &h);
    pgraph::glb::g_window_px.store(uint32_t(w) << 16 | uint32_t(h & 0xFFFF), std::memory_order_relaxed);
    float x, y, pw, ph;
    picture_rect(float(w), float(h), x, y, pw, ph);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, w, h);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glNamedFramebufferTexture(g_read_fbo, GL_COLOR_ATTACHMENT0, g_src_tex, 0);
    // Texture row 0 is the top line; the window's row 0 is the bottom.
    static const bool point = std::getenv("HOTD3_SCALE_FILTER") && !std::strcmp(std::getenv("HOTD3_SCALE_FILTER"), "point");  // Scale Filtering
    glBlitNamedFramebuffer(g_read_fbo, 0, 0, 0, g_src_w, g_src_h, GLint(x), GLint(y + ph), GLint(x + pw), GLint(y),
                           GL_COLOR_BUFFER_BIT, point ? GL_NEAREST : GL_LINEAR);
    // Crosshairs, Sinden border: solid rectangles (scissored clears; GL's window rows run bottom-up).
    std::vector<OverlayImage> images;
    const std::vector<OverlayRect> rects = overlay_rects(w, h, x, y, pw, ph, images);
    glEnable(GL_SCISSOR_TEST);
    for (const OverlayRect& r : rects) {
        glScissor(r.x, h - r.y - r.h, r.w, r.h);
        glClearColor(r.r / 255.0f, r.g / 255.0f, r.b / 255.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glDisable(GL_SCISSOR_TEST);
    // Custom crosshair images: uploaded once per change, then each run of drawn pixels in a row
    // copied 1:1 into the window (no blending: see crosshair_image.h).
    static GLuint tex[8] = {};
    static int tex_w[8] = {}, tex_h[8] = {};
    static uint64_t tex_version[8] = {};
    for (const OverlayImage& im : images) {
        const int sl = im.slot % 8;  // crosshairs 0/1, the pause menu 2, netplay names 3/4, debug overlay 5
        if (!tex[sl] || tex_w[sl] != im.w || tex_h[sl] != im.h) {
            if (tex[sl]) glDeleteTextures(1, &tex[sl]);
            glCreateTextures(GL_TEXTURE_2D, 1, &tex[sl]);
            glTextureStorage2D(tex[sl], 1, GL_RGBA8, im.w, im.h);
            tex_w[sl] = im.w;
            tex_h[sl] = im.h;
            tex_version[sl] = 0;
        }
        if (tex_version[sl] != im.version) {
            glTextureSubImage2D(tex[sl], 0, 0, 0, im.w, im.h, GL_BGRA, GL_UNSIGNED_BYTE, im.px);  // 0xAARRGGBB in memory = B,G,R,A
            tex_version[sl] = im.version;
        }
        glNamedFramebufferTexture(g_read_fbo, GL_COLOR_ATTACHMENT0, tex[sl], 0);
        for (int row = 0; row < im.h; ++row) {
            const int wy = im.y + row;
            if (wy < 0 || wy >= h) continue;
            const uint32_t* line = im.px + size_t(row) * size_t(im.w);
            for (int x0 = 0; x0 < im.w;) {
                if (!(line[x0] >> 24)) { ++x0; continue; }
                int x1 = x0;
                while (x1 < im.w && (line[x1] >> 24)) ++x1;
                glBlitNamedFramebuffer(g_read_fbo, 0, x0, row, x1, row + 1, im.x + x0, h - wy - 1, im.x + x1, h - wy,
                                       GL_COLOR_BUFFER_BIT, GL_NEAREST);
                x0 = x1;
            }
        }
    }
}
}  // namespace

// Show the latched scan-out buffer (assumed 640x480 X8R8G8B8). Without the vsync
// lock, presents happen once per guest vblank (so adaptive-sync displays follow
// the game's 60 Hz); on a lockable display, every refresh is presented (the
// refreshes themselves drive the guest vblank). Returns false if nothing was shown.
std::string g_capture_shot;  // GL: where the next present saves the window (F9 capture)
void request_window_shot(const std::string& path) {
#ifdef HOTD3_HAVE_VULKAN
    if (g_vulkan) return vkp::request_shot(path);
#endif
    g_capture_shot = path;
}

// How presents are paced on Windows (see g_pacing). In a window the desktop compositor (DWM) shows the
// picture; there OpenGL's vsync'd swap came back irregularly (23-33 ms at every skipped picture) and the
// game's timer, locked on it, drifted: doubled frames ("jumpy", issue #12). So OpenGL in a window
// presents without waiting and the game's timer follows the compositor's own refresh times. In
// fullscreen (both renderers) Windows may show the picture without the compositor, and with G-Sync
// (variable refresh, on for fullscreen by default) every present makes the screen refresh: presenting
// the same picture again on every refresh (to keep in step with a fixed refresh) knocked the real
// frames' timing about -- jumpy with Vulkan and OpenGL alike. So fullscreen presents each new picture
// exactly once, vsync'd (no tearing): with a fixed refresh the compositor-locked timer puts each one on
// its own refresh; with G-Sync they arrive at a steady 60 per second and are shown as they come.
// HOTD3_GL_PACING=swap / HOTD3_FULLSCREEN_PACING=repeat: the old way (mode 0).
void choose_pacing() {
#ifdef _WIN32
    static const char* const gl_pacing = std::getenv("HOTD3_GL_PACING");
    static const char* const fs_pacing = std::getenv("HOTD3_FULLSCREEN_PACING");
    static const bool gl_swap = gl_pacing && !std::strcmp(gl_pacing, "swap");
    static const bool fs_repeat = fs_pacing && !std::strcmp(fs_pacing, "repeat");
    // Vulkan in a window (and the borderless "fullscreen") paces like OpenGL there: its vsync'd presents
    // came back unevenly after a resize (F11) and its timer, locked on them, drifted (16.72-16.96 ms on
    // a 16.68 ms display, ~33 pictures a minute skipped) until a restart. HOTD3_VK_PACING=fifo: the old way.
    static const bool vk_fifo = std::getenv("HOTD3_VK_PACING") && !std::strcmp(std::getenv("HOTD3_VK_PACING"), "fifo");
    const bool fullscreen = SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN;
    int mode = 0;
    if (g_present_blocks && !g_dwm_failed) {
        if (fullscreen) mode = fs_repeat || (!g_vulkan && gl_swap) ? 0 : 2;
        else if (g_vulkan ? !vk_fifo : !gl_swap) mode = 1;
    }
    if (mode == g_pacing) return;
    g_pacing = mode;
    g_dwm_mode = mode == 1;
    g_fresh_only = g_dwm_lock = mode != 0;
    g_vs_locked = false;  // lock again from the new timing source
    if (!g_vulkan) SDL_GL_SetSwapInterval(mode == 1 ? 0 : (g_present_blocks ? 1 : 0));
#ifdef HOTD3_HAVE_VULKAN
    else vkp::set_vsync(mode != 1 && g_present_blocks, !g_vsync);  // mode 1: mailbox (the compositor takes the newest)
#endif
    if (g_present_blocks)
        std::fprintf(stderr, "[present] pacing: %s (%s, %s)\n",
                     mode == 1   ? "each new picture once, not waiting; timer on the desktop compositor's refreshes"
                     : mode == 2 ? "each new picture once, vsync'd; timer on the desktop compositor's refreshes"
                                 : "vsync'd present every refresh",
                     g_vulkan ? "Vulkan" : "OpenGL", fullscreen ? "fullscreen" : "window");
#endif
}

#ifdef _WIN32
// Free timer on a display refreshing faster than the game (no lock: V-Sync off, or a variable refresh display that
// mostly keeps its full rate): each new picture should go up clear of a refresh. One that goes up right at a refresh
// is taken by this refresh or the next as a fraction of a millisecond decides, so pictures stay up 3, 4 or 5
// refreshes at random until the timer has drifted on -- the stutter that came and went on Harry's 240 Hz display, and
// that pausing cured (a pause restarts the timer at a new place between the refreshes). When eight pictures in a row
// go up within 15% of a refresh, the timer is moved half a refresh, once. HOTD3_PHASE_GUARD=0: off.
void phase_guard(Clock::time_point presented) {
    static const bool off = std::getenv("HOTD3_PHASE_GUARD") && !std::strcmp(std::getenv("HOTD3_PHASE_GUARD"), "0");
    if (off || g_refresh < 70.0 || g_vs_locked.load(std::memory_order_relaxed)) return;
    void* hwnd = SDL_GetPointerProperty(SDL_GetWindowProperties(g_window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
    long long vb = 0, per = 0;
    unsigned long long cnt = 0;
    if (!platform::monitor_timing(hwnd, vb, per, cnt)) return;
    static int run = 0;
    static Clock::time_point last_nudge{};
    const double p = 1e9 / g_refresh;
    const double since = double(to_ns(presented) - vb);
    if (since < 0 || since > 2.5 * p) {  // (no refresh lately: the display is following the presents themselves)
        ++g_phase_none;
        run = 0;
        return;
    }
    const double ph = std::fmod(since, p);
    ++g_phase_hist[std::min(3, int(ph / p * 4.0))];
    run = ph < 0.15 * p || ph > 0.85 * p ? run + 1 : 0;
    if (run >= 8 && presented - last_nudge > std::chrono::seconds(1)) {
        run = 0;
        last_nudge = presented;
        g_phase_nudge_ns.store(s64(p / 2), std::memory_order_relaxed);
        if (g_phase_nudges++ < 30)
            std::fprintf(stderr, "[present] %.1f s: new pictures were going up right at the display's refreshes (%.2f ms after one): timer moved %.2f ms\n",
                         log::uptime(), ph / 1e6, p / 2e6);
    }
}

// Report the compositor's latest refresh to the vblank timer's lock (modes 1 and 2).
void report_dwm_timing() {
    long long vb = 0, per = 0;
    unsigned long long cnt = 0;
    static unsigned long long last_cnt = 0;
    // The monitor the window is on, from the display driver, if it can say; else the compositor's own timing (one
    // for the whole desktop: with monitors at different rates, maybe another monitor's).
    void* hwnd = SDL_GetPointerProperty(SDL_GetWindowProperties(g_window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
    static bool said_source = false;
    if (platform::monitor_timing(hwnd, vb, per, cnt)) {
        if (!said_source) std::fprintf(stderr, "[present] timing from this monitor's own vblanks (%.3f ms)\n", double(per) / 1e6);
        said_source = true;
    } else if (!platform::monitor_timing_failed()) {
        return;  // (watching the monitor: a few refreshes until its timing is known)
    } else if (!platform::dwm_timing(vb, per, cnt)) {
        g_dwm_failed = true;  // no compositor timing: mode 0 from the next present
        g_pacing = -1;
        g_dwm_mode = g_fresh_only = g_dwm_lock = false;
        g_vs_locked = false;
        std::fprintf(stderr, "[present] no desktop compositor timing: vsync'd presents every refresh\n");
        return;
    }
    if (!g_vs_k || cnt == last_cnt) return;
    last_cnt = cnt;
    // A variable refresh (G-Sync / FreeSync) is no clock: its refreshes follow this program's own presents, and the
    // timer locked on them wandered -- 61-62 pictures a second with V-Sync on in Harry's Afterburner, the lock taken
    // and let go all through his build 46 log. Seen by the monitor's vblanks coming unevenly; then the timer runs
    // free at 60 Hz and each picture is presented twice (see vrr_double in present()).
    if (said_source) {
        double mean_ns = 0;
        const double irr = platform::monitor_irregular(mean_ns);
        const double mean_ms = mean_ns / 1e6, mode_ms = 1000.0 / g_refresh;
        if (!g_vrr_seen && (irr > 0.20 || mean_ms > 1.25 * mode_ms)) {
            g_vrr_seen = true;
            std::fprintf(stderr, "[present] variable refresh display (%.0f%% of its refreshes off the beat, %.2f ms apart on average for a %.2f ms mode): "
                                 "timer on its own 60 Hz\n", irr * 100.0, mean_ms, mode_ms);
        }
        // (Kept for the rest of the run: the pause menu presents on every refresh, the refreshes came evenly while
        // it was up, and the lock was taken at each pause and dropped again seconds after -- Harry's build 77 log.)
        if (g_vrr_seen) {
            g_vs_locked = false;
            return;
        }
    }
    // Lock only to a compositor running at the display's rate (0.5%), and report every k-th refresh
    // (one per guest vblank: 120 Hz -> every 2nd).
    const double per_ms = double(per) / 1e6, expected = 1000.0 / g_refresh;
    // (Locked within 1%, let go past 1.5%: with one limit of 0.5%, a "120 Hz" mode measured at 8.35-8.41 ms --
    // 119.0-119.8 Hz, issue #14 -- crossed it back and forth, and the timer ran free at 60.00 Hz against a display
    // showing 59.6-59.9 pictures a second: a picture on screen for one refresh instead of two every few seconds.)
    const double off = std::fabs(per_ms - expected) / expected;
    const bool ok = off < (g_vs_locked ? 0.015 : 0.010);
    if (ok && !g_vs_locked) {
        g_vs_locked = true;
        std::fprintf(stderr, "[present] phase-locked to the desktop compositor (%.3f ms refresh)\n", per_ms);
    } else if (!ok && g_vs_locked) {
        g_vs_locked = false;
        std::fprintf(stderr, "[present] compositor lock released (%.3f ms refresh)\n", per_ms);
    }
    if (ok && cnt % u64(g_vs_k) == 0) {
        g_vs_report_ns.store(vb, std::memory_order_relaxed);
        g_vs_reports.fetch_add(1, std::memory_order_release);
    }
}
#endif

bool present() {
    if (!g_glctx && !g_vulkan) return false;
#ifdef HOTD3_HAVE_VULKAN
    if (g_vulkan && g_surface_reset_at.time_since_epoch().count() && Clock::now() >= g_surface_reset_at) {
        g_surface_reset_at = {};
        vkp::reset_surface();
    }
#endif
    static u64 shown_seq = 0;
    static Clock::time_point last_present{}, last_mode_check{};
    auto now = Clock::now();
    if (now - last_mode_check > std::chrono::seconds(1)) {
        last_mode_check = now;
        update_display_mode();
    }
    const u64 seq = g_display_seq.load(std::memory_order_acquire);
    // The buffer on screen is the one the game's vblank handler programmed last (NV_PCRTC_START), read
    // now: the vblank thread's copy is taken before that handler runs, one flip behind. Showing the
    // buffer it named let the GPU, which may draw into it as soon as the handler flips away, put the
    // next frame up early and the one before it after (the route map's P stepping back). A flip seen
    // between vblanks is shown at once.
    static u32 shown_start = ~0u;
    u32 start_now;
    {
        std::lock_guard lk(g.m);
        start_now = g.pcrtc_start & (mem::kRamSize - 1);
    }
    // A new picture goes up on the game's own 60 Hz tick only (the buffer named last, read now). Showing a flip
    // seen between ticks at once made the frame pacing uneven on fast displays: 64-70 presents a second for the
    // game's 60 pictures, an unsteady frame time in MSI Afterburner -- Harry: "the frametime isnt locked".
    // The game's vblank handler programs the next buffer just after the tick, so presenting on the tick alone
    // raced it: sometimes the new buffer, sometimes the old one, a doubled frame then a skipped one -- worse
    // stutter on Harry's G-Sync display, where each present is a refresh. So once per tick: present when the
    // handler flips, or (a scene drawn into one buffer, no flip) 4 ms after the tick.
    // Presenting the moment the handler flipped made each picture's time on screen follow when the game's
    // thread got round to it: on a G-Sync / FreeSync display, where every present is a refresh, the rate
    // wobbled 58-62 (Harry's monitor's own counter). So where each new picture is presented once (modes 1
    // and 2, or no vsync lock), it goes up a fixed time after its tick: long enough for the handler's flip
    // almost always to be in (learned from how late the flips come, 0.5-8 ms), the same every frame, so the
    // presents keep the timer's steady 16.67 ms. A flip later than that still goes up as soon as it comes.
    static u64 seq_seen = 0;
    static Clock::time_point tick_at{};
    static double flip_late_ms = 2.0;  // how late after its tick the flip comes (a high estimate)
    static bool flip_noted = true;
    static bool fast_ticks = false;  // ticks closer than a normal frame (fast-forward): no waiting for the due time
    if (seq != seq_seen) {
        seq_seen = seq;
        const s64 t = g_tick_ns.load(std::memory_order_relaxed);
        const auto prev_tick = tick_at;
        tick_at = t ? Clock::time_point(std::chrono::duration_cast<Clock::duration>(std::chrono::nanoseconds(t))) : now;
        // (Three short tick intervals in a row, not one: a tick that came a few ms late, the next one on time, is
        // one short interval -- taken for fast-forward, that tick's picture went by unshown, a stutter now and
        // then with V-Sync on a 60 Hz display, in Harry's test15 log.)
        static int short_run = 0;
        const bool short_gap = prev_tick.time_since_epoch().count() && tick_at - prev_tick < std::chrono::milliseconds(12);
        short_run = short_gap ? short_run + 1 : 0;
        fast_ticks = g_fast_hold.load(std::memory_order_relaxed) || short_run >= 3;
        static const bool tgap = std::getenv("HOTD3_TRACE_PRESENT") != nullptr;
        if (tgap && short_gap)
            std::fprintf(stderr, "[pace] vblank %llu: only %.2f ms after the tick before\n", (unsigned long long)seq,
                         std::chrono::duration<double, std::milli>(tick_at - prev_tick).count());
        flip_noted = false;
    }
    const bool flipped = start_now != shown_start;
    if (flipped && !flip_noted) {  // (each frame's flip once: rises fast, falls slowly -- near the latest lately; one late outlier moves it a quarter)
        flip_noted = true;
        const double late = std::chrono::duration<double, std::milli>(now - tick_at).count();
        if (late >= 0 && late < 16.0) flip_late_ms += (late - flip_late_ms) * (late > flip_late_ms ? 0.25 : 0.005);
    }
    choose_pacing();
    // (Not while fast-forwarding: the next tick came before the due time every frame, so the sleep below gave up
    // on each picture and the display stood still while Tab was held.)
    const bool steady = (!g_vs_k || g_fresh_only) && !pause::active() && !pause::held() && !fast_ticks;
    // Steady presents (each new picture once): a jitter buffer. The game's vblank handler flips 9-12 ms after the
    // tick on Harry's PC, and now and then so late that the next flip comes in the same tick: presenting the buffer
    // on screen at a set time after the tick lost one of the two (27-29 skipped a minute, pictures 8-50 ms apart),
    // whatever the time. So each flip is queued as it comes, and every tick shows the oldest one not yet shown,
    // 1 ms after the tick: about one frame later than the flip, the same every frame. (Each flipped picture is the
    // renderer's own copy, kept in one of its four slots, so a frame of waiting doesn't let the game draw over it.)
    // A tick with nothing queued (a scene drawn into one buffer without flips) shows the buffer on screen 4 ms
    // after the tick. A backlog of two that lasts half a second drops one, to keep the delay at one frame.
    static u64 flips_taken = 0;
    static int backlog_ticks = 0;
    auto queued = [&](u32& pic) -> u64 {
        std::lock_guard lk(g.m);
        if (g_flip_n - flips_taken > 3) flips_taken = g_flip_n - 2;
        const u64 n = g_flip_n - flips_taken;
        if (n) pic = g_flip_ring[flips_taken % g_flip_ring.size()] & (mem::kRamSize - 1);
        return n;
    };
    u32 pic = start_now;
    bool fresh;
    static Clock::time_point last_fresh_present{};
    if (steady) {
        u32 q = 0;
        u64 pending = queued(q);
        // The time after the tick follows when the flips come (g_due_ms). It was 1 ms always, right for a handler
        // that flips 9-12 ms after the tick; on a fast PC the flips come 0-2 ms after it, some before that 1 ms and
        // some after, and each one after it went up 3 ms late and the next 3 ms early: "worst 19.8 ms" all through
        // Harry's video, "new pictures every 13.46-19.93 ms" in issue 14's log.
        const s64 due_us = s64(g_due_ms.load(std::memory_order_relaxed) * 1000.0);
        auto due = tick_at + std::chrono::microseconds(due_us);
        // (And never sooner than 12 ms after the last new picture: a tick seen late put two presents 1 ms apart
        // now and then -- "new pictures every 1.2-33 ms" in Harry's test9 log.)
        if (last_fresh_present.time_since_epoch().count()) due = std::max(due, last_fresh_present + std::chrono::milliseconds(12));
        fresh = seq != shown_seq;
        static const bool tpace = std::getenv("HOTD3_TRACE_PRESENT") != nullptr;
        auto ms_after_tick = [&](Clock::time_point t) { return std::chrono::duration<double, std::milli>(t - tick_at).count(); };
        auto lost_tick = [&](const char* where) {  // HOTD3_TRACE_PRESENT: why a tick went by without its present
            if (tpace)
                std::fprintf(stderr, "[pace] vblank %llu: next tick came while waiting %s (pass began %.2f ms after the tick, due %.2f, woke %.2f, queued %llu)\n",
                             (unsigned long long)seq, where, ms_after_tick(now), ms_after_tick(due), ms_after_tick(Clock::now()),
                             (unsigned long long)pending);
            return false;
        };
        if (fresh && now - tick_at > std::chrono::milliseconds(12) && tpace)
            std::fprintf(stderr, "[pace] vblank %llu: pass began %.2f ms after its tick\n", (unsigned long long)seq, ms_after_tick(now));
        if (fresh && now < due) {
            platform::sleep_until(due);
            if (g_display_seq.load(std::memory_order_acquire) != seq) return lost_tick("for the due time");  // (a tick came meanwhile: next pass)
            pending = queued(q);
            if (!pending) {
                ++g_tick_waited;
                due = tick_at + std::chrono::microseconds(due_us + 3000);
                platform::sleep_until(due);
                if (g_display_seq.load(std::memory_order_acquire) != seq) return lost_tick("for a flip");
                pending = queued(q);
            }
            now = Clock::now();
        }
        if (fresh) last_fresh_present = now;
        // A queued flip whose buffer the game has drawn into again since the flip after it: the renderer keeps only
        // the latest frame per buffer, so showing it put up that newer frame, and the next tick the older one queued
        // after it -- pictures going back and forth ("like it's showing frames from before", Harry, on a fast PC whose
        // game draws the next frame within a millisecond or two of each flip). Such a flip is dropped: one picture
        // skipped instead. It happened while a backlog of two lasted (after a slow present), until a pause emptied it.
        while (fresh && pending >= 2) {
            s64 next_flip_ns;
            {
                std::lock_guard lk(g.m);
                next_flip_ns = g_flip_ring_ns[(flips_taken + 1) % g_flip_ring.size()];
            }
            if (pgraph::glb::published_at_ns(q) <= next_flip_ns) break;
            std::lock_guard lk(g.m);
            ++flips_taken;
            ++g_stale_drops;
            pending = g_flip_n - flips_taken;
            q = g_flip_ring[flips_taken % g_flip_ring.size()] & (mem::kRamSize - 1);
        }
        if (fresh) {
            if (pending) {
                pic = q;
                backlog_ticks = pending >= 2 ? backlog_ticks + 1 : 0;
                std::lock_guard lk(g.m);
                ++flips_taken;
                if (backlog_ticks >= 30 && g_flip_n - flips_taken >= 2) ++flips_taken, backlog_ticks = 0;  // (drop one)
            } else {
                std::lock_guard lk(g.m);
                pic = g.pcrtc_start & (mem::kRamSize - 1);
            }
        }
    } else {
        const auto due = tick_at + std::chrono::microseconds(s64(std::clamp(flip_late_ms + 0.5, 0.5, 15.0) * 1000.0));
        fresh = seq != shown_seq && (flipped || now >= due);
        {
            std::lock_guard lk(g.m);
            flips_taken = g_flip_n;  // (the queue starts empty when steady presents come back)
        }
    }
    // Variable refresh (G-Sync / FreeSync): each picture is shown a second time half a frame later, so the display
    // runs at a steady 120 Hz. At 60 a second it sat on the bottom of the display's range, and the driver kept
    // switching its frame doubling on and off -- the monitor's own counter jumping between 60 and 120, a stutter each
    // time (Harry's 240 Hz G-Sync display; the game's own frame times were a steady 16.7 ms meanwhile). Where presents
    // wait for vsync on a fixed refresh (mode 0) every refresh is presented anyway. Off unless HOTD3_VRR_DOUBLE=1 (the
    // Display setting): that it was what cured his stutter is not proven -- a later run at a plain 60 was smooth too.
    static const bool vrr_double = std::getenv("HOTD3_VRR_DOUBLE") && !std::strcmp(std::getenv("HOTD3_VRR_DOUBLE"), "1");
    static bool repeated = true;
    if (fresh && !repeated && vrr_double && steady && g_refresh >= 119.0 && (!g_present_blocks || g_pacing == 2 || g_vrr_seen)) ++g_vrr_missed;  // (no pass came before the next picture)
    if (fresh) repeated = false;
    if (fresh) g_repeat_due_ns.store(0, std::memory_order_relaxed);
    bool repeat = false;
    if (vrr_double && steady && !fresh && !repeated && g_refresh >= 119.0 && (!g_present_blocks || g_pacing == 2 || g_vrr_seen) &&
        last_fresh_present.time_since_epoch().count()) {
        const auto half = last_fresh_present + std::chrono::microseconds(8333);
        // (Slept for here, not left to the window loop's next pass: its 1 ms wait between passes can last 8-15 ms on
        // Windows, so a pass often came after the moment had gone -- 82-120 presents a second in build 49.)
        // Only the last millisecond is slept for here. Sleeping for all of it (build 50 on) kept the window loop,
        // which reads the mouse and the guns, in this call for 7 ms of every frame: the aim reached the game in
        // uneven lumps -- "the crosshair wasn't moving as smoothly" (Harry). The loop keeps turning until then, its
        // waits kept to a millisecond by second_present_pending().
        if (now < half) g_repeat_due_ns.store(to_ns(half), std::memory_order_relaxed);
        if (now < half && half - now <= std::chrono::microseconds(1200)) {
            platform::sleep_until(half);
            now = Clock::now();
        }
        if (now >= half) {
            g_repeat_due_ns.store(0, std::memory_order_relaxed);
            repeated = true;  // (once per picture, also when this pass came too late for it)
            repeat = now - last_fresh_present < std::chrono::milliseconds(14) && g_display_seq.load(std::memory_order_acquire) == seq;
            ++(repeat ? g_vrr_repeats : g_vrr_missed);
            if (repeat) g_vrr_late_max = std::max(g_vrr_late_max, std::chrono::duration<double, std::milli>(now - half).count());
        }
    }
    if ((!g_vs_k || g_fresh_only) && !fresh && !repeat && !pause::active() && !pause::held() && now - last_present < std::chrono::milliseconds(100)) return false;
    g_repeat_present = repeat;
    last_present = now;
    // Is an older picture ever shown after a newer one, or the same one twice? ("like it's showing frames from
    // earlier", Harry, while the game's own frame times stay even.) Each new picture's publish time against the
    // one shown before it: counted each minute, and the first 40 written with their time.
    if (fresh && steady) {
        static s64 shown_at_ns = 0;
        static u32 shown_pic = 0;
        static int said = 0;
        const s64 at = pgraph::glb::published_at_ns(pic);
        if (at && shown_at_ns) {
            if (at < shown_at_ns) {
                ++g_back_steps;
                if (said < 40 && ++said)
                    std::fprintf(stderr, "[present] an older picture went up after a newer one: %.1f ms older (buffer %08x after %08x, flip %llu)\n",
                                 double(shown_at_ns - at) / 1e6, pic, shown_pic, (unsigned long long)g_flip_n);
            } else if (at == shown_at_ns) {
                ++g_same_again;
            }
        }
        if (at) shown_at_ns = at, shown_pic = pic;
    }
    static u64 uploads = 0, skipped = 0;
    static const bool tp = std::getenv("HOTD3_TRACE_PRESENT") != nullptr;
    static double last_upload_ms = 0, last_present_ms = 0;
    static Clock::time_point last_done{};
    if (fresh && shown_seq && seq - shown_seq > 1) {
        skipped += seq - shown_seq - 1;
        if (tp)
            std::fprintf(stderr, "[present] skipped %llu picture(s) at vblank %llu: %.1f ms since the last present returned "
                                 "(it took: upload %.1f ms, present %.1f ms)\n",
                         (unsigned long long)(seq - shown_seq - 1), (unsigned long long)seq,
                         std::chrono::duration<double, std::milli>(now - last_done).count(), last_upload_ms, last_present_ms);
    }
    const auto t_up = Clock::now();
    // A line a minute for bug reports: pictures skipped (never shown) mean uneven frame pacing;
    // missed refreshes (a present that came back more than 1.5 refreshes after the one before) and the
    // longest present work (picture upload + draw, before the swap) show where the time went.
    static u64 m_missed = 0;
    static double m_worst_work = 0, m_worst_gap = 0;
    // Steadiness of new pictures' presents (what a variable-refresh display shows as its rate).
    static double m_int_min = 1e9, m_int_max = 0;
    static u64 m_int_off = 0;  // new pictures more than 2 ms off the 16.67 ms step (how often, not only the extremes)
    {
        static Clock::time_point last_fresh{};
        if (fresh && last_fresh.time_since_epoch().count()) {
            const double d = std::chrono::duration<double, std::milli>(now - last_fresh).count();
            if (d < 50.0) { m_int_min = std::min(m_int_min, d); m_int_max = std::max(m_int_max, d); }
            if (std::fabs(d - 1000.0 / 60.0) > 2.0) ++m_int_off;
        }
        if (fresh) last_fresh = now;
    }
    {
        static u64 m_presents = 0, m_new = 0, m_skipped = 0;
        static auto m_t0 = now;
        ++m_presents;
        if (fresh) {
            ++m_new;
            if (shown_seq && seq - shown_seq > 1) m_skipped += seq - shown_seq - 1;
        }
        if (now - m_t0 > std::chrono::seconds(60)) {
            std::fprintf(stderr, "[present] last minute: %llu presents, %llu new pictures, %llu skipped; %.2f Hz display, %s%s; "
                                 "missed refreshes %llu, longest present work %.1f ms, longest gap between presents %.1f ms; "
                                 "new pictures every %.2f-%.2f ms, %llu more than 2 ms off 16.67 (flip %.1f ms after the tick)\n",
                         (unsigned long long)m_presents, (unsigned long long)m_new, (unsigned long long)m_skipped, g_refresh,
                         g_vs_locked ? "phase-locked" : "free timer", g_present_blocks ? ", vsync" : "",
                         (unsigned long long)m_missed, m_worst_work, m_worst_gap, m_int_min < 1e9 ? m_int_min : 0.0, m_int_max,
                         (unsigned long long)m_int_off, flip_late_ms);
            {
                std::lock_guard lk(g.m);
                std::fprintf(stderr, "[present] flips came %.2f-%.2f ms after the tick (per 2 ms: %llu %llu %llu %llu %llu %llu %llu %llu); %llu ticks had none queued %.1f ms after the tick; %llu queued pictures dropped as already redrawn; second presents %llu made (up to %.1f ms late), %llu missed; "
                                     "new pictures by quarter of a refresh: %llu %llu %llu %llu (%llu with no refresh lately), timer moved %llu times\n",
                             g_flip_late_min < 1e9 ? g_flip_late_min : 0.0, g_flip_late_max,
                             (unsigned long long)g_flip_late_hist[0], (unsigned long long)g_flip_late_hist[1], (unsigned long long)g_flip_late_hist[2],
                             (unsigned long long)g_flip_late_hist[3], (unsigned long long)g_flip_late_hist[4], (unsigned long long)g_flip_late_hist[5],
                             (unsigned long long)g_flip_late_hist[6], (unsigned long long)g_flip_late_hist[7], (unsigned long long)g_tick_waited,
                             g_due_ms.load(std::memory_order_relaxed), (unsigned long long)g_stale_drops,
                             (unsigned long long)g_vrr_repeats, g_vrr_late_max, (unsigned long long)g_vrr_missed,
                             (unsigned long long)g_phase_hist[0], (unsigned long long)g_phase_hist[1], (unsigned long long)g_phase_hist[2],
                             (unsigned long long)g_phase_hist[3], (unsigned long long)g_phase_none, (unsigned long long)g_phase_nudges);
                std::fprintf(stderr, "[present] picture order: %llu older pictures shown after a newer one, %llu shown twice as new, %llu queued ones dropped as older than the one shown\n",
                             (unsigned long long)g_back_steps, (unsigned long long)g_same_again, (unsigned long long)g_late_drops);
                g_back_steps = g_same_again = g_late_drops = 0;
                for (auto& h : g_phase_hist) h = 0;
                g_phase_none = 0;
                g_flip_late_min = 1e9; g_flip_late_max = 0; g_tick_waited = 0; g_stale_drops = 0;
                g_vrr_repeats = g_vrr_missed = 0; g_vrr_late_max = 0;
                for (auto& h : g_flip_late_hist) h = 0;
            }
            m_int_off = 0;
            m_int_min = 1e9;
            m_int_max = 0;
            m_presents = m_new = m_skipped = m_missed = 0;
            m_worst_work = m_worst_gap = 0;
            m_t0 = now;
        }
    }
    pause_dim_end();
    if (fresh) {
        shown_seq = seq;
        shown_start = pic;
        select_picture(pic);
        // The picture taken is the latest one published for that buffer, and on a fast PC the game can have drawn
        // into the buffer again between the stale check above and here (it finishes the next frame a millisecond
        // or two after each flip, right when this runs). Then what just went up is two frames newer than the flip
        // meant, and the flip queued after it holds an older picture: shown next, it is a step back in time, and
        // that repeats every frame while the timing holds -- "showing frames from before", cured by a pause (which
        // empties the queue). Any queued flip that came before this picture was published is older than it: dropped.
        if (steady && g_taken_at_ns) {
            std::lock_guard lk(g.m);
            while (g_flip_n > flips_taken && g_flip_ring_ns[flips_taken % g_flip_ring.size()] < g_taken_at_ns) {
                ++flips_taken;
                ++g_late_drops;
            }
        }
        ++uploads;
    }
    pause_dim_apply(fresh);
    const auto t_pr = Clock::now();
    // Netplay host: each new picture also goes to the other player (scaled down on the GPU).
    const bool streaming = netplay::streaming();
    int stream_w = 0, stream_h = 0;
    if (streaming && fresh) netplay::stream_size(g_src_w, g_src_h, stream_w, stream_h);
#ifdef HOTD3_HAVE_VULKAN
    if (streaming && g_vulkan) vkp::stream_request(stream_w, stream_h);  // (0: this present doesn't copy)
#endif
    draw_picture();
    if (streaming) stream_picture(fresh, stream_w, stream_h);
    // HOTD3_WINDOW_SHOT=from:to:step: save the picture (render resolution) every `step`
    // vblanks to work/wshots/VVVVV_fFFFFF.ppm (vblank, guest flip) -- for surveying a run.
    if (static const char* ws = std::getenv("HOTD3_WINDOW_SHOT"); ws && std::strchr(ws, ':') && fresh) {
        static long from = std::atol(ws), to = std::atol(std::strchr(ws, ':') + 1),
                    step = std::strchr(std::strchr(ws, ':') + 1, ':') ? std::atol(std::strchr(std::strchr(ws, ':') + 1, ':') + 1) : 60;
        static long next = from;
        // HOTD3_SHOT_BY_FLIP=1: from/to/step count guest flips instead of vblanks (the same
        // game frames whatever the host speed; tests/render/compare.py).
        static const bool by_flip = std::getenv("HOTD3_SHOT_BY_FLIP") != nullptr;
        const long at = by_flip ? long(g.flips.load()) : long(seq);
        if (at >= next && at <= to) {
            next = at + std::max(1L, step);
            std::filesystem::create_directories("work/wshots");
            std::vector<u8> src;
            read_picture(src);
            char name[64];
            std::snprintf(name, sizeof name, "work/wshots/%05ld_f%05llu.ppm", long(seq), (unsigned long long)g.flips.load());
            if (std::FILE* f = std::fopen(name, "wb")) {
                std::fprintf(f, "P6\n%d %d\n255\n", g_src_w, g_src_h);
                for (size_t i = 0; i < size_t(g_src_w) * size_t(g_src_h); ++i) std::fwrite(&src[i * 4], 1, 3, f);
                std::fclose(f);
            }
        }
    }
    // --extract-gunmarks (HOTD3_EXTRACT_GUNMARKS): the game's own gun marks (its Test Menu's GUN MARK
    // CHECK: player 1 left, player 2 right, on black) are cut out of the picture and saved as the
    // crosshair images (work/hdd/gunmark_p1.tga, _p2.tga), then the program ends.
    if (static const bool ex = std::getenv("HOTD3_EXTRACT_GUNMARKS") != nullptr; ex && fresh && g.flips.load() >= 760) {
        std::vector<u8> src;
        read_picture(src);
        const int W = g_src_w, H = g_src_h;
        int saved = 0;
        for (int p = 0; p < 2; ++p) {
            // The mark's pixels in its half (between the title and the bottom line): its centre is their
            // centroid (a ring with three evenly spaced prongs and a dot).
            const int x0 = p == 0 ? 0 : W / 2, x1 = p == 0 ? W / 2 : W, y0 = H * 15 / 100, y1 = H * 85 / 100;
            double sx = 0, sy = 0, sw = 0;
            auto lum = [&](int x, int y) { const u8* q = &src[(size_t(y) * W + x) * 4]; return std::max({q[0], q[1], q[2]}); };
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x)
                    if (const int l = lum(x, y); l > 24) { sx += x * double(l); sy += y * double(l); sw += l; }
            if (sw <= 0) continue;
            const int cx = int(sx / sw + 0.5), cy = int(sy / sw + 0.5);
            int r = 0;
            for (int y = y0; y < y1; ++y)
                for (int x = x0; x < x1; ++x)
                    if (lum(x, y) > 24) r = std::max(r, int(std::ceil(std::hypot(x - cx, y - cy))));
            r += 2;
            if (r < 6 || r > W / 4) continue;
            const int n = 2 * r + 1;
            const std::string id = "hotd3 gunmark h=" + std::to_string(H);  // (the image ID: the size it was cut at)
            std::vector<u8> tga(18 + id.size() + size_t(n) * n * 4, 0);
            tga[0] = u8(id.size());
            std::memcpy(&tga[18], id.data(), id.size());
            tga[2] = 2;  // uncompressed true colour
            tga[12] = u8(n); tga[13] = u8(n >> 8); tga[14] = u8(n); tga[15] = u8(n >> 8);
            tga[16] = 32; tga[17] = 0x28;  // 8 alpha bits, top-left origin
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    const int px = cx - r + x, py = cy - r + y;
                    u8* o = &tga[18 + id.size() + (size_t(y) * n + x) * 4];
                    if (px < 0 || py < 0 || px >= W || py >= H) continue;
                    const u8* q = &src[(size_t(py) * W + px) * 4];
                    // Drawn over black: the brightest channel is the coverage, the colour is unscaled by it.
                    const int a = std::max({q[0], q[1], q[2]});
                    if (a < 8) continue;
                    o[0] = u8(std::min(255, q[2] * 255 / a)); o[1] = u8(std::min(255, q[1] * 255 / a));
                    o[2] = u8(std::min(255, q[0] * 255 / a)); o[3] = u8(a);
                }
            std::error_code ec;
            std::filesystem::create_directories("work/hdd", ec);
            const std::string name = std::string("work/hdd/gunmark_p") + char('1' + p) + ".tga";
            if (std::FILE* f = std::fopen((name + ".tmp").c_str(), "wb")) {
                const bool ok = std::fwrite(tga.data(), 1, tga.size(), f) == tga.size();
                std::fclose(f);
                if (ok) std::filesystem::rename(name + ".tmp", name, ec);
                saved += ok && !ec;
            }
        }
        std::fprintf(stderr, "[crosshair] gun marks from the Test Menu: %d of 2 saved\n", saved);
        log::end(saved == 2 ? "gun marks saved" : "gun marks not found");
        std::_Exit(saved == 2 ? 0 : 3);
    }
    // A capture (F9): the window as shown, on GL here (Vulkan: in its presenter).
    if (!g_capture_shot.empty() && !g_vulkan) {
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(g_window, &w, &h);
        std::vector<u8> px(size_t(w) * size_t(h) * 3);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
        if (std::FILE* f = std::fopen(g_capture_shot.c_str(), "wb")) {
            std::fprintf(f, "P6\n%d %d\n255\n", w, h);
            for (int y = h - 1; y >= 0; --y) std::fwrite(&px[size_t(y) * size_t(w) * 3], 1, size_t(w) * 3, f);
            std::fclose(f);
        }
        g_capture_shot.clear();
    }
    // HOTD3_WINDOW_SHOT=N: save what the window shows at guest vblank N (work/window_shot.ppm,
    // window resolution) -- checks the display path, unlike HOTD3_SHOT_EVERY (guest RAM).
    if (static const long shot_at = std::getenv("HOTD3_WINDOW_SHOT") && !std::strchr(std::getenv("HOTD3_WINDOW_SHOT"), ':')
                                        ? std::atol(std::getenv("HOTD3_WINDOW_SHOT")) : -1;
        shot_at >= 0 && fresh && seq >= u64(shot_at)) {
        static bool done = false;
        if (!done && !g_vulkan) {
            done = true;
            int w = 0, h = 0;
            SDL_GetWindowSizeInPixels(g_window, &w, &h);
            std::vector<u8> px(size_t(w) * size_t(h) * 3);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
            if (std::FILE* f = std::fopen("work/window_shot.ppm", "wb")) {
                std::fprintf(f, "P6\n%d %d\n255\n", w, h);
                for (int y = h - 1; y >= 0; --y) std::fwrite(&px[size_t(y) * size_t(w) * 3], 1, size_t(w) * 3, f);
                std::fclose(f);
            }
            // ...and the picture itself at render resolution (work/window_src.ppm).
            std::vector<u8> src;
            read_picture(src);
            if (std::FILE* f = std::fopen("work/window_src.ppm", "wb")) {
                std::fprintf(f, "P6\n%d %d\n255\n", g_src_w, g_src_h);
                for (size_t i = 0; i < size_t(g_src_w) * size_t(g_src_h); ++i) std::fwrite(&src[i * 4], 1, 3, f);
                std::fclose(f);
            }
            std::fprintf(stderr, "[present] (guest flip %llu at this vblank)\n", (unsigned long long)g.flips.load());
            std::fprintf(stderr, "[present] wrote work/window_shot.ppm (%dx%d, source %dx%d %s)\n", w, h, g_src_w, g_src_h,
                         g_src_from_ram ? "from guest RAM" : "from GPU");
        }
    }
    const auto t_swap = Clock::now();
    m_worst_work = std::max(m_worst_work, std::chrono::duration<double, std::milli>(t_swap - now).count());
#ifdef HOTD3_HAVE_VULKAN
    if (g_vulkan) {
        int w = 0, h = 0;
        SDL_GetWindowSizeInPixels(g_window, &w, &h);
        pgraph::glb::g_window_px.store(uint32_t(w) << 16 | uint32_t(h & 0xFFFF), std::memory_order_relaxed);
        float x, y, pw, ph;
        picture_rect(float(w), float(h), x, y, pw, ph);
        std::vector<OverlayImage> images;
        const std::vector<OverlayRect> rects = overlay_rects(w, h, x, y, pw, ph, images);
        vkp::present(x, y, pw, ph, rects, images);
    } else
#endif
    {
        SDL_GL_SwapWindow(g_window);
        // Hard sync (OpenGL, VSync): wait here until the swap is done. Otherwise the driver queues
        // frames ahead -- NVIDIA on Windows up to 3, plus the copy on Optimus laptops -- which adds
        // input lag and makes the time a present returns say little about the real refresh (which
        // the vsync lock steers by). On by default on Windows; HOTD3_GL_HARD_SYNC=0/1 overrides.
        static const bool hard_sync = [] {
            if (const char* e = std::getenv("HOTD3_GL_HARD_SYNC")) return std::strcmp(e, "0") != 0;
#ifdef _WIN32
            return true;
#else
            return false;
#endif
        }();
        if (hard_sync && g_present_blocks && !g_dwm_mode) glFinish();
    }
    {
        const auto done_at = Clock::now();
        if (last_done.time_since_epoch().count()) {
            const double gap = std::chrono::duration<double, std::milli>(done_at - last_done).count();
            if (gap < 1000) {
                m_worst_gap = std::max(m_worst_gap, gap);
                // (only where presents follow every refresh: 60/120/180/240 Hz; elsewhere they follow the pictures)
                if (g_vs_k && !g_fresh_only && g_present_blocks && g_refresh > 0 && gap > 1.5 * 1000.0 / g_refresh) ++m_missed;
            }
        }
        last_done = done_at;
    }
    last_upload_ms = std::chrono::duration<double, std::milli>(t_pr - t_up).count();
    last_present_ms = std::chrono::duration<double, std::milli>(last_done - t_pr).count();
#ifdef _WIN32
    if (g_dwm_lock) report_dwm_timing();
    if (fresh && (!g_vs_k || g_fresh_only) && !pause::active() && !pause::held()) phase_guard(t_pr);
#endif
    if (g_vs_k && !g_dwm_lock) on_refresh(last_done);
    if (tp) {
        static u64 n = 0, base_frames = 0;
        static auto t0 = now;
        ++n;
        if (now - t0 > std::chrono::seconds(5)) {
            const u64 fr = g.frames;
            std::fprintf(stderr, "[present] 5 s: %llu presents, %llu new pictures, %llu skipped, %llu guest vblanks, %s; "
                                 "pictures from GPU %llu, from RAM %llu (no GPU frame %llu, CPU-drawn %llu)\n",
                         (unsigned long long)n, (unsigned long long)uploads, (unsigned long long)skipped,
                         (unsigned long long)(fr - base_frames), g_vs_locked ? "phase-locked" : "free timer",
                         (unsigned long long)g_pics_gpu, (unsigned long long)g_pics_ram, (unsigned long long)g_pics_none,
                         (unsigned long long)g_pics_cpu_wrote);
            g_pics_gpu = g_pics_ram = g_pics_none = g_pics_cpu_wrote = 0;
            n = uploads = skipped = 0;
            base_frames = fr;
            t0 = now;
        }
    }
    return true;
}

void shutdown() {
#ifdef HOTD3_HAVE_VULKAN
    vkp::shutdown();
#endif
    if (g_glctx) SDL_GL_DestroyContext(g_glctx);
    g_glctx = nullptr;
}

// Crosshair Mounting "In-Game Aim" (HOTD3_CROSSHAIR_MOUNT=game): during play, the crosshair sits where the
// game itself aims -- the gun's reading put through the game's gun adjustment, as its shots land -- rather
// than at the mouse. It moves once per game frame (60 a second), so it is less smooth than the mouse.
// The game keeps each player's aim in the player's record (kLives + 0x40; found by aiming two places in a
// game and comparing RAM): x right and y up from the screen centre, in 640x480 pixels. In the widescreen
// side areas the game aims there too (hooks.cpp wide_aim, test 66 on). While the game has no aim on the screen (its
// gun block's "on screen" flag, 0x2CB5F0 + 0x34 per gun, is clear: aimed past the picture's edge, or the reload's
// moment off screen) its aim reads 0,0, the screen centre: the mouse goes on with the last difference between the
// two. (Harry: with In-Game Aim the crosshair "likes to act up when you aim outside": it jumped to the centre, and
// past x 400 -- most of a 16:9 side area -- it went back to the mouse.)
void game_aim(int p, float& ax, float& ay) {
    static const bool on = [] { const char* e = std::getenv("HOTD3_CROSSHAIR_MOUNT"); return e && !std::strcmp(e, "game"); }();
    if (!on || !hotd3::person_playing(p) || !pgraph::glb::shells_shown(p)) return;
    constexpr u32 kAim = 0x00276754, kStride = 0x22C, kOnScreen = 0x002CB5F0, kGunStride = 0x34;
    float g[2];
    std::memcpy(g, host_ptr(kAim + u32(p & 1) * kStride), sizeof g);
    const bool on_screen = *static_cast<const u8*>(host_ptr(kOnScreen + u32(p & 1) * kGunStride)) != 0;
    const float ext = io::aim_extent();
    static float off[2][2] = {{0, 0}, {0, 0}};
    const bool valid = on_screen && std::isfinite(g[0]) && std::isfinite(g[1]) && std::fabs(g[0]) <= 330.0f + ext &&
                       std::fabs(g[1]) <= 250.0f;
    if (valid && ax >= -ext && ax <= 640.0f + ext) {
        const float gx = 320.0f + g[0], gy = 240.0f - g[1];
        off[p & 1][0] = gx - ax, off[p & 1][1] = gy - ay;
        ax = gx, ay = gy;
    } else {
        ax += off[p & 1][0], ay += off[p & 1][1];
    }
}

// For the picture's own crosshair drawing: whether player p's crosshair shows now, where (in the
// game's 640x480) and the size setting.
bool crosshair_in_picture(int p, float& ax, float& ay, float& size) {
    if (g_crosshair_on < 0) {
        const char* m = std::getenv("HOTD3_CROSSHAIR");
        g_crosshair_on = !(m && !std::strcmp(m, "off"));
        const char* e = std::getenv("HOTD3_CROSSHAIR_SIZE");
        const float v = e ? float(std::atof(e)) : 1.0f;
        g_crosshair_size = std::clamp(v > 0 ? v : 1.0f, 0.25f, 4.0f);
    }
    if (!g_crosshair_on || pause::active()) return false;
    if (!io::input::crosshair(p, ax, ay) || !crosshair_wanted(p)) return false;
    game_aim(p, ax, ay);
    size = g_crosshair_size.load();
    return true;
}
bool crosshair_wanted(int p) {
    static const bool menus = !(std::getenv("HOTD3_CROSSHAIR_MENUS") && !std::strcmp(std::getenv("HOTD3_CROSSHAIR_MENUS"), "off"));
    // Not in the attract demo or on the title screen: a person playing (shells shown, or a menu in
    // the game), or a menu right after the player's start button (mode / difficulty before lives).
    const Uint64 st = io::input::last_start_ns(p);
    // (Not a press made before the last rankings screen ended, outside a game's own menus: the press that confirmed
    // a name, on the name entry, still counted for the logos after the rankings -- they have no shells, so they count
    // as a menu, and the crosshair came back there. Harry: "after the rankings screen, my crosshair showed again".
    // A start press on the attract rankings goes on into the game's menus, so it still counts.)
    static std::atomic<Uint64> rank_seen{0};
    if (pgraph::glb::ranking_screen()) rank_seen.store(SDL_GetTicksNS(), std::memory_order_relaxed);
    const bool started = st && SDL_GetTicksNS() - st < 60'000'000'000ull && (st > rank_seen.load(std::memory_order_relaxed) || hotd3::game_states());
    // (Not in the first 3 s after the start press: the title screen counts as a screen with no shells, so the
    // crosshair showed for a moment between the press and the instructions. Harry.) Only a press that starts
    // (or continues) a game, made while the player has no lives: a press that skips a scene mid-game held the
    // crosshair back on the menu after it for 3 s too ("appears later than expected ... after skipping a
    // cutscene" -- Harry).
    static Uint64 seen_st[2] = {}, join_st[2] = {};
    if (st != seen_st[p & 1]) {
        seen_st[p & 1] = st;
        if (!hotd3::player_in_game(p)) join_st[p & 1] = st;
    }
    const Uint64 js = join_st[p & 1];
    const bool just_started = js && SDL_GetTicksNS() - js < 3'000'000'000ull;
    // The NAME ENTRY after a game: the letters are shot at, so whoever just played has a crosshair. (The rankings'
    // banner ends the game for person_playing, and the start press is long past by then: there was none -- Harry:
    // "it should be showing here".)
    if (hotd3::name_entry_screen() && pgraph::glb::ranking_screen()) return menus && hotd3::played_lately(p);
    // (Not on the PLAYER RANKING before it -- ranks, score and title, nothing to shoot at: it counted as a menu
    // in the game, the lives still set after the ending. Harry: "the cursor shouldnt be showing here".)
    const bool choice = menus && pgraph::glb::choice_screen() && !just_started && !hotd3::player_ranking_screen();
    if (pgraph::glb::instructions_shown(io::input::last_start_ns(p))) return false;
    // RESCUE! and the DANGER box after it: the player who is being rescued (the game hid their shells at HOLD
    // YOUR FIRE!) gets no crosshair until play resumes; the other player, shells still up, keeps theirs, shown
    // as the X mark (hooks.cpp) -- Harry: "it should show the X crosshair mark if you arent the one needing
    // rescuing". (The popup can count as a cutscene: not hidden for that while their shells are up.)
    // (Nor in the half second before the word, once their figure is on the screen.)
    {
        // (And on through the RESCUE! word and the DANGER box for that player: the game can leave their shells up
        // for a moment after the word comes, and the crosshair came back with them -- Harry: "sometimes the crosshair
        // for the player needing rescuing appears"; in his log the second player's shells were still up then.)
        static bool latched[2] = {false, false};
        const bool shown = pgraph::glb::rescue_shown();
        const bool c = pgraph::glb::rescue_coming(p) && !shown;
        if (c) latched[p & 1] = true;
        else if (!shown) latched[p & 1] = false;
        const bool hide = c || (shown && latched[p & 1]);
        static bool was[2] = {false, false};  // (development)
        if (hide != was[p & 1] && std::getenv("HOTD3_TRACE_AI_AIM")) std::fprintf(stderr, "[xhair] p%d rescue hide %d (shells %d, word %d)\n", p + 1, int(hide), int(pgraph::glb::shells_shown(p)), int(shown));
        was[p & 1] = hide;
        if (hide) return false;
    }
    const bool rescue_x = pgraph::glb::rescue_shown() && pgraph::glb::shells_shown(p);
    if (pgraph::glb::cutscene_hides_crosshair(p) && !rescue_x) return false;
    // (Out of lives since that start press -- the CONTINUE? countdown and the game over screen: no crosshair,
    // nothing is shot at there. Harry.)
    const bool ended = st && hotd3::went_out_ns(p) > st;
    // (Not on the title screen after a start press that began nothing -- one that skipped the intro, before a coin:
    // the title has no shells, so it counted as a menu -- Harry: "P1 cursor came on when I inserted a coin".)
    return hotd3::person_playing(p) ? pgraph::glb::shells_shown(p) || choice : choice && started && !ended && hotd3::past_title();
}

// Stutter log: since the last call, the GPU thread's time processing the game's commands (including
// FLIP_STALL waits) and its time waiting at FLIP_STALL for the vblank handler.
void take_gpu_frame_stats(u64& busy_ns, u64& flip_stall_ns) {
    busy_ns = g_gpu_busy_ns_frame.exchange(0);
    flip_stall_ns = g_flip_stall_ns_frame.exchange(0);
}

unsigned long long flip_count() { return (unsigned long long)g.flips.load(); }
void stop_vblanks_at_flip(unsigned long long n) {
    if (!n && !g_step_stop_at.load()) return;
    {
        std::lock_guard lk(g_step_m);
        g_step_stop_at = n;
        g_step_stopped = false;  // (vblanks again until picture n is out)
    }
    g_step_cv.notify_all();
}
std::string state_line() {
    char b[240];
    std::lock_guard lk(g.m);
    std::snprintf(b, sizeof b, "push buffer get %08x put %08x, flips read %u write %u of %u, graphics interrupts %08x, fifo access %u",
                  unsigned(g.dma_get.load()), unsigned(g.dma_put.load()), unsigned(g.flip_read), unsigned(g.flip_write), unsigned(g.flip_modulo),
                  unsigned(g.pgraph_intr), unsigned(g.fifo_access));
    return b;
}

bool pause_backdrop(int ww, int wh, int x0, int y0, int w, int h, uint32_t* out, uint64_t& version) {
    std::lock_guard lk(g_dim_m);
    if (!g_dim_on || g_dim_w <= 0 || g_dim_h <= 0) return false;
    version = g_dim_version;
    // (The same as last time -- the menu asks each frame: the last one again, not sampled anew; that took ~30 ms a
    // frame from a 5120x2880 picture, Harry's log.)
    static std::vector<uint32_t> last;
    static int64_t last_key[7] = {-1, 0, 0, 0, 0, 0, 0};
    const int64_t key[7] = {int64_t(g_dim_version), ww, wh, x0, y0, w, h};
    if (std::equal(std::begin(key), std::end(key), std::begin(last_key)) && last.size() == size_t(w) * size_t(h)) {
        std::memcpy(out, last.data(), last.size() * sizeof(uint32_t));
        return true;
    }
    // Where the presenter puts the picture (picture_rect, as whole pixels like its blit).
    const float aspect = float(g_dim_w) / float(g_dim_h);
    const float sc = std::min(float(ww) / aspect, float(wh));
    const float fx = (float(ww) - aspect * sc) / 2, fy = (float(wh) - sc) / 2;
    const int px0 = int(fx), py0 = int(fy), px1 = int(fx + aspect * sc), py1 = int(fy + sc);
    const float sx = float(g_dim_w) / float(std::max(1, px1 - px0)), sy = float(g_dim_h) / float(std::max(1, py1 - py0));
    static const bool point = std::getenv("HOTD3_SCALE_FILTER") && !std::strcmp(std::getenv("HOTD3_SCALE_FILTER"), "point");
    const u8* src = g_dim_px.data();
    auto at = [&](int x, int y) { return src + (size_t(std::clamp(y, 0, g_dim_h - 1)) * size_t(g_dim_w) + size_t(std::clamp(x, 0, g_dim_w - 1))) * 4; };
    for (int j = 0; j < h; ++j) {
        const int wy = y0 + j;
        for (int i = 0; i < w; ++i) {
            const int wx = x0 + i;
            uint32_t& o = out[size_t(j) * size_t(w) + size_t(i)];
            if (wx < px0 || wx >= px1 || wy < py0 || wy >= py1) { o = 0xFF000000u; continue; }
            const float u = (float(wx - px0) + 0.5f) * sx - 0.5f, v = (float(wy - py0) + 0.5f) * sy - 0.5f;
            if (point) {
                const u8* p = at(int(u + 0.5f), int(v + 0.5f));
                o = 0xFF000000u | uint32_t(p[2]) << 16 | uint32_t(p[1]) << 8 | p[0];
                continue;
            }
            const int ix = int(std::floor(u)), iy = int(std::floor(v));
            const float ax = u - float(ix), ay = v - float(iy);
            const u8 *a = at(ix, iy), *b = at(ix + 1, iy), *c = at(ix, iy + 1), *d = at(ix + 1, iy + 1);
            uint32_t r = 0xFF000000u;
            for (int k = 0; k < 3; ++k) {
                const float top = float(a[k]) + (float(b[k]) - float(a[k])) * ax, bot = float(c[k]) + (float(d[k]) - float(c[k])) * ax;
                r |= uint32_t(top + (bot - top) * ay + 0.5f) << (8 * k);
            }
            o = r;
        }
    }
    last.assign(out, out + size_t(w) * size_t(h));
    std::copy(std::begin(key), std::end(key), std::begin(last_key));
    return true;
}

}  // namespace hotd3::gpu
