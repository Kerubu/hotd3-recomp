#include "det.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <thread>
#include <unordered_map>

#include "hotd3/memory.h"
#include "hotd3/recomp.h"
#include "platform.h"
#include "scheduler.h"

namespace hotd3::det {

bool g_on = false;
uint64_t g_ticks = 0;
uint64_t g_next = UINT64_MAX;

namespace {
// Virtual time = ticks * ns-per-tick + idle jumps. HOTD3_DET_NS_PER_TICK overrides.
int64_t g_ns_per_tick = 20;
int64_t g_jump_ns = 0;
constexpr uint64_t kCheckTicks = 512;  // how often a running thread looks at the clock

using Key = std::pair<int64_t, uint64_t>;  // (time, id): same-time events in scheduling order
std::map<Key, std::function<void()>> g_events;
std::unordered_map<uint64_t, int64_t> g_event_time;
uint64_t g_next_id = 1;

bool (*g_deliver)() = nullptr;
bool (*g_gate)() = nullptr;
void (*g_post)() = nullptr;
thread_local bool t_in_service = false;

const auto g_wall0 = std::chrono::steady_clock::now();
std::atomic<int64_t> g_wall_skip{0};  // wall time not counted (netplay waits and pauses: no catching up afterwards)
int64_t wall_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - g_wall0).count() - g_wall_skip.load(std::memory_order_relaxed); }

// Keep virtual time from running ahead of the wall clock (by more than a little).
// A game that fell behind (a slow PC or GPU, a long load) carries on from there at normal speed:
// catching up by running fast made the attract race (netplay).
std::atomic<int64_t> g_pace_sleep_ns{0}, g_behind_ns{0}, g_post_ns{0};  // (timing report)
void pace(int64_t target) {
    if (const int64_t behind = wall_ns() - target; behind > 100'000'000) {
        g_wall_skip.fetch_add(behind - 100'000'000, std::memory_order_relaxed);
        g_behind_ns.fetch_add(behind - 100'000'000, std::memory_order_relaxed);
    }
    for (;;) {
        const int64_t ahead = target - wall_ns();
        if (ahead <= 2'000'000) return;
        const auto t0 = std::chrono::steady_clock::now();
        platform::sleep_for(std::chrono::nanoseconds(std::min<int64_t>(ahead - 1'000'000, 5'000'000)));
        g_pace_sleep_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                                  std::memory_order_relaxed);
    }
}
void wait_gate() {
    if (!g_gate) return;
    while (!g_gate()) platform::sleep_for(std::chrono::milliseconds(1));
}
}  // namespace

void init() {
    const char* e = std::getenv("HOTD3_DETERMINISTIC");
    g_on = e && std::atoi(e) != 0;
    if (const char* n = std::getenv("HOTD3_DET_NS_PER_TICK")) g_ns_per_tick = std::max(1, std::atoi(n));
    if (g_on) {
        g_next = kCheckTicks;
        std::fprintf(stderr, "[det] deterministic mode on (%lld ns per back-edge)\n", (long long)g_ns_per_tick);
    }
}

int64_t now_ns() { return int64_t(g_ticks) * g_ns_per_tick + g_jump_ns; }

uint64_t schedule(int64_t at, std::function<void()> fn) {
    const uint64_t id = g_next_id++;
    g_events.emplace(Key{at, id}, std::move(fn));
    g_event_time[id] = at;
    return id;
}

void cancel(uint64_t id) {
    auto it = g_event_time.find(id);
    if (it == g_event_time.end()) return;
    g_events.erase(Key{it->second, id});
    g_event_time.erase(it);
}

int64_t next_event() { return g_events.empty() ? INT64_MAX : g_events.begin()->first.first; }
bool in_service() { return t_in_service; }
void set_deliver_hook(bool (*hook)()) { g_deliver = hook; }
void set_gate(bool (*ready)()) { g_gate = ready; }
void set_post_hook(void (*hook)()) { g_post = hook; }

void service(bool deliver) {
    if (t_in_service) return;
    t_in_service = true;
    const int64_t now = now_ns();
    // HOTD3_DET_TRACE=1: once a second, where the virtual clock is.
    if (static const bool tr = std::getenv("HOTD3_DET_TRACE") != nullptr; tr) {
        static int64_t last = 0;
        if (wall_ns() - last > 1'000'000'000) {
            last = wall_ns();
            std::fprintf(stderr, "[det] wall %.1f s: virtual %.3f s, ticks %llu, jumps %.3f s, %zu events, next at %.3f s\n", double(last) / 1e9,
                         double(now) / 1e9, (unsigned long long)g_ticks, double(g_jump_ns) / 1e9, g_events.size(),
                         g_events.empty() ? -1.0 : double(g_events.begin()->first.first) / 1e9);
        }
    }
    pace(now);
    while (!g_events.empty() && g_events.begin()->first.first <= now) {
        auto it = g_events.begin();
        auto fn = std::move(it->second);
        g_event_time.erase(it->first.second);
        g_events.erase(it);
        fn();
    }
    if (deliver && g_deliver)
        while (g_deliver()) {}
    if (g_post) {
        const auto t0 = std::chrono::steady_clock::now();
        g_post();
        g_post_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(), std::memory_order_relaxed);
    }
    t_in_service = false;
}

void idle_step() {
    const int64_t at = next_event();
    if (at == INT64_MAX) {  // nothing will ever happen: a deadlock (or every thread exited)
        platform::sleep_for(std::chrono::milliseconds(10));
        return;
    }
    if (at > now_ns()) g_jump_ns += at - now_ns();
    service(true);
}

void take_timing(int64_t& pace_sleep_ns, int64_t& behind_ns) {
    pace_sleep_ns = g_pace_sleep_ns.exchange(0);
    behind_ns = g_behind_ns.exchange(0);
}

int64_t take_post_ns() { return g_post_ns.exchange(0); }
void skip_wall(int64_t ns) { if (ns > 0) g_wall_skip.fetch_add(ns, std::memory_order_relaxed); }

void stall(int64_t ns) {
    g_jump_ns += std::max<int64_t>(0, ns);
    service(false);
}

void tick(Cpu& c) {
    g_next = g_ticks + kCheckTicks;
    if (t_in_service) return;
    wait_gate();
    // Interrupts and DPCs only at IRQL < DISPATCH_LEVEL (fs:[0x24]); device events always
    // (the USB driver spins at raised IRQL waiting for the next USB frame).
    const bool raised = c.fs_base && rd<uint8_t>(c.fs_base + 0x24) >= 2;
    service(!raised);
    if (!raised) sched::det_tick();
}

namespace {
std::atomic<uint8_t> g_gpu_pages[mem::kRamSize >> 12];
}
void mark_gpu(uint32_t addr, uint32_t bytes) {
    if (!bytes) return;
    addr &= mem::kRamSize - 1;
    const uint32_t last = std::min<uint64_t>(uint64_t(addr) + bytes - 1, mem::kRamSize - 1) >> 12;
    for (uint32_t p = addr >> 12; p <= last; ++p) g_gpu_pages[p].store(1, std::memory_order_relaxed);
}
bool gpu_page(uint32_t page) { return page < (mem::kRamSize >> 12) && g_gpu_pages[page].load(std::memory_order_relaxed); }

}  // namespace hotd3::det
