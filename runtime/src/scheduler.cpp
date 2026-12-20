#include "scheduler.h"

#ifdef _WIN32
#include <immintrin.h>
#endif
#include "platform.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "hotd3/recomp.h"
#include "hotd3/memory.h"
#include "det.h"

namespace hotd3 {

std::atomic<bool> g_yield_request{false};
// g_yield_request also asks the running guest thread for a sample of where it is (stutter report);
// g_real_yield says a yield is really wanted.
std::atomic<bool> g_real_yield{false};
std::atomic<bool> g_sample_request{false};
static void request_yield() {
    g_real_yield.store(true, std::memory_order_relaxed);
    g_yield_request.store(true, std::memory_order_relaxed);
}

namespace sched {
std::atomic<bool> g_pause_request{false};
namespace {

// Host threads that aren't guest threads (the kernel worker delivering ISRs and
// DPCs) run above every guest thread, like DISPATCH_LEVEL work on the real kernel.
constexpr int kHostPriority = 64;

// A queued thread's priority is read live from its source, so raising the
// priority of a thread that is already waiting for the lock (CRI boosts its idle
// thread that way) takes effect immediately.
//
// Handing the lock over wakes only the thread that gets it, through its own wake-up
// object. Thread wake-ups are slow on Windows (MinGW's condition variables, the OS
// scheduler), and the game hands the lock over hundreds of times a second: waking every
// waiter on each handoff (and the slower wake-up there) cost Windows about one frame in
// six (laggy input, late coins). There a waiter also spins briefly before sleeping.
#ifdef _WIN32
thread_local void* t_wake = platform::make_event();  // auto-reset; lives with the thread
#else
thread_local std::condition_variable t_wake;
#endif
struct Waiter {
    const std::atomic<int>* source;
    int fixed;  // priority for threads without a source
    int64_t seq;  // order within a priority: lower first (front placements are negative)
    std::atomic<bool> granted{false};
    int64_t granted_at = 0;  // steady-clock ns (handoff timing for the log)
#ifdef _WIN32
    void* wake = t_wake;
#else
    std::condition_variable* wake = &t_wake;
#endif
    int priority() const { return source ? source->load(std::memory_order_relaxed) : fixed; }
};

std::mutex g_m;
bool g_owned = false;
int g_owner_priority = 0;
int64_t g_seq = 0, g_front_seq = 0;
std::vector<Waiter*> g_waiters;
std::atomic<int> g_best_waiting{INT_MIN};  // highest priority among waiters (INT_MIN: none)
// (threads resumed but perhaps not queued yet: see note_resumed)
const std::atomic<int>* g_resumed[4];
std::atomic<int> g_nresumed{0};  // (written under g_m)
void drop_resumed(const std::atomic<int>* source) {  // (g_m held)
    const int n = g_nresumed.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i)
        if (g_resumed[i] == source) { g_resumed[i] = g_resumed[n - 1]; g_nresumed.store(n - 1, std::memory_order_relaxed); return; }
}
// Handoff timing for the log: from being granted the lock to running.
std::atomic<unsigned long long> g_handoffs{0}, g_handoff_ns_sum{0}, g_handoff_ns_max{0};
std::atomic<int64_t> g_owner_since{0};      // steady-clock ns when the current owner got the lock
void (*g_hook)() = nullptr;
bool g_fifo = false;  // HOTD3_SCHED_FIFO=1: ignore priorities (the old behaviour; debugging aid)

thread_local const std::atomic<int>* t_priority = nullptr;

}  // namespace
std::atomic<uint64_t> g_yields{0}, g_refused_irql{0}, g_refused_prio{0};
std::atomic<uint64_t> g_io_ns{0};
namespace {
// HOTD3_TRACE_SCHED=1: once a second, how long each thread held the guest lock.
bool g_trace = false;
struct HoldStat { int priority; uint64_t ns; };
std::map<const void*, HoldStat> g_hold;  // key: priority source (nullptr: host threads)
thread_local std::chrono::steady_clock::time_point t_acquired;
std::atomic<uint64_t> g_max_hold_ns{0};
std::atomic<int> g_max_hold_prio{0};
void trace_report() {
    static auto last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - last < std::chrono::seconds(1)) return;
    last = now;
    char hdr[160];
    std::snprintf(hdr, sizeof hdr, "[sched] yields %llu, refused: irql %llu prio %llu; best waiting %d; lock held (ms):",
                  (unsigned long long)g_yields.exchange(0), (unsigned long long)g_refused_irql.exchange(0),
                  (unsigned long long)g_refused_prio.exchange(0), g_best_waiting.load());
    std::string r = hdr;
    for (auto& [k, v] : g_hold) {
        char b[64];
        std::snprintf(b, sizeof b, " %p/p%d=%.0f", k, v.priority, double(v.ns) / 1e6);
        r += b;
        v.ns = 0;
    }
    std::fprintf(stderr, "%s\n", r.c_str());
}

int my_priority() { return g_fifo ? 0 : t_priority ? t_priority->load(std::memory_order_relaxed) : kHostPriority; }

void update_best() {
    int best = INT_MIN;
    for (const Waiter* w : g_waiters) best = std::max(best, g_fifo ? 0 : w->priority());
    g_best_waiting.store(best, std::memory_order_relaxed);
}

}  // namespace

void set_priority_source(const std::atomic<int>* p) { t_priority = p; }

void priority_changed() {
    std::lock_guard lk(g_m);
    update_best();
    if (g_owned && g_best_waiting.load(std::memory_order_relaxed) > g_owner_priority)
        request_yield();
}

static void note_owner();
static void acquire_raw(bool front = false) {
    const int prio = my_priority();
    std::unique_lock lk(g_m);
    if (g_nresumed.load(std::memory_order_relaxed) > 0 && t_priority) drop_resumed(t_priority);  // (a resumed thread, here for the lock: see note_resumed)
    if (!g_owned && g_waiters.empty()) {
        g_owned = true;
        g_owner_priority = prio;
        t_acquired = std::chrono::steady_clock::now();
        g_owner_since.store(t_acquired.time_since_epoch().count(), std::memory_order_relaxed);
        note_owner();
        return;
    }
    // NT ready-queue placement: a thread preempted by a higher-priority one goes
    // back to the front of its priority's queue; one whose time slice ran out (or
    // that just became ready) goes to the back.
    Waiter w{g_fifo ? nullptr : t_priority, prio, front ? --g_front_seq : g_seq++};
    g_waiters.push_back(&w);
    update_best();
    // A higher-priority thread became ready: ask the running one to yield at its next
    // back-edge instead of waiting for the time slice to end.
    if (g_owned && prio > g_owner_priority) request_yield();
#ifdef _WIN32
    lk.unlock();
    // A handoff that comes within a few microseconds needs no OS wake-up at all.
    for (int i = 0; i < 2000 && !w.granted.load(std::memory_order_acquire); ++i) _mm_pause();
    while (!w.granted.load(std::memory_order_acquire)) platform::wait_event(w.wake, ~0u);
#else
    w.wake->wait(lk, [&] { return w.granted.load(std::memory_order_relaxed); });
    lk.unlock();
#endif
    {
        const int64_t now = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto ns = uint64_t(std::max<int64_t>(0, now - w.granted_at));
        ++g_handoffs;
        g_handoff_ns_sum += ns;
        if (ns > g_handoff_ns_max.load(std::memory_order_relaxed)) g_handoff_ns_max.store(ns, std::memory_order_relaxed);
    }
    t_acquired = std::chrono::steady_clock::now();
    note_owner();
}

static bool det_acquire();
static void det_run_hook();
void gil_acquire() {
    if (det::g_on && det_acquire()) return;
    acquire_raw();
    if (g_hook) g_hook();
}

// Hand the lock to a higher-priority waiter and get it back ahead of our equals.
void yield_preempted() {
    if (det::g_on) { det_check_preempt(); return; }
    gil_release();
    acquire_raw(true);
    if (g_hook) g_hook();
}

void set_acquire_hook(void (*hook)()) { g_hook = hook; }

// Hand the lock to the highest-priority waiter (FIFO among equals), or free it.
// The longest guest wait or sleep since the last take_max_wait (stutter diagnostics).
namespace {
struct ThreadStats {
    uint32_t tag = 0;
    std::atomic<uint64_t> run_ns{0}, wait_ns{0}, sleep_ns{0};
    std::atomic<uint32_t> waits{0}, sleeps{0}, timeouts{0};
    std::mutex m;  // the longest single wait/sleep since the last report, and where
    uint64_t top_ns = 0; uint32_t top_obj = 0, top_caller = 0, top_caller2 = 0; int top_kind = 0;
    struct Site { uint32_t obj, c1, c2, c3; int kind; uint64_t ns; uint32_t n; };
    std::vector<Site> sites;  // where the time went since the last report
    struct Sample { uint32_t a[3]; int64_t host; uint32_t n; };
    std::vector<Sample> samples;  // where it was running (under m)
    uint32_t nsamples = 0;
};
std::mutex g_tstats_m;
std::vector<ThreadStats*> g_tstats;  // (never freed: a few dozen threads at most)
std::atomic<int64_t> g_tstats_since{0};  // steady_clock ns of the last report
thread_local ThreadStats* t_stats = nullptr;
std::atomic<bool> g_owner_tagged{false};  // the thread holding the lock is a guest thread
int64_t steady_ns() { return std::chrono::steady_clock::now().time_since_epoch().count(); }
}  // namespace
namespace { std::mutex g_wait_m; WaitInfo g_max_wait; }
void note_wait(uint64_t ns, int kind, int64_t timeout_ms, bool timed_out, uint32_t obj, uint32_t caller, uint32_t caller2, uint32_t caller3) {
    if (t_stats) {  // (only the part since the last report)
        const int64_t now = steady_ns(), since = g_tstats_since.load(std::memory_order_relaxed);
        const uint64_t part = uint64_t(std::max<int64_t>(0, now - std::max<int64_t>(now - int64_t(ns), since)));
        if (kind < 0) { t_stats->sleep_ns += part; ++t_stats->sleeps; }
        else { t_stats->wait_ns += part; ++t_stats->waits; if (timed_out) ++t_stats->timeouts; }
        std::lock_guard l(t_stats->m);
        {
            bool found = false;
            for (auto& st : t_stats->sites)
                if (st.c1 == caller && st.c2 == caller2 && st.c3 == caller3 && st.obj == obj) { st.ns += part; ++st.n; found = true; break; }
            if (!found && t_stats->sites.size() < 64) t_stats->sites.push_back({obj, caller, caller2, caller3, kind, part, 1});
        }
        if (part > t_stats->top_ns) {
            t_stats->top_ns = part; t_stats->top_obj = obj; t_stats->top_caller = caller; t_stats->top_caller2 = caller2; t_stats->top_kind = kind;
        }
    }
    std::lock_guard lk(g_wait_m);
    if (ns > g_max_wait.ns) g_max_wait = WaitInfo{ns, kind, timeout_ms, timed_out, my_priority()};
}
WaitInfo take_max_wait() {
    std::lock_guard lk(g_wait_m);
    const WaitInfo w = g_max_wait;
    g_max_wait = WaitInfo{};
    return w;
}

static void note_owner() {
    g_owner_tagged.store(t_stats != nullptr, std::memory_order_relaxed);
    g_sample_request.store(false, std::memory_order_relaxed);  // (a sample asked of the last owner: not this one's)
}

// A return address: the instruction before it is a call (E8 rel32, or FF /2 with a ModRM of 2-7 bytes).
static bool looks_like_return(uint32_t a) {
    if (a < 0x00011008u || a >= 0x0016D000u) return false;
    if (rd<uint8_t>(a - 5) == 0xE8) return true;
    for (uint32_t k = 2; k <= 7; ++k)
        if (rd<uint8_t>(a - k) == 0xFF && ((rd<uint8_t>(a - k + 1) >> 3) & 7) == 2) return true;
    return false;
}
// Every millisecond or so, the running guest thread notes where it is at its next loop back-edge
// (on its own thread: nothing reads another thread's state). HOTD3_SAMPLE=0: off.
void start_sampler() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (std::getenv("HOTD3_SAMPLE") && !std::strcmp(std::getenv("HOTD3_SAMPLE"), "0")) return;
        if (det::g_on) return;
        std::thread([] {
            for (;;) {
                platform::sleep_for(std::chrono::milliseconds(1));  // (sleep_for below 1 ms spins on MinGW)
                if (!g_owner_tagged.load(std::memory_order_relaxed)) continue;
                g_sample_request.store(true, std::memory_order_relaxed);
                g_yield_request.store(true, std::memory_order_relaxed);
            }
        }).detach();
    });
}
void take_sample(uint32_t esp, int64_t host) {
    ThreadStats* t = t_stats;
    if (!t || esp < 0x1000u || esp > mem::kRamSize - 1024u) return;
    uint32_t a[3] = {0, 0, 0};
    int n = 0;
    for (uint32_t i = 0; i < 96 && n < 3; ++i) {
        const uint32_t v = rd<uint32_t>(esp + 4 * i);
        if (looks_like_return(v)) a[n++] = v;
    }
    std::lock_guard l(t->m);
    ++t->nsamples;
    for (auto& sm : t->samples)
        if (sm.host == host && sm.a[0] == a[0] && sm.a[1] == a[1] && sm.a[2] == a[2]) { ++sm.n; return; }
    if (t->samples.size() < 256) t->samples.push_back({{a[0], a[1], a[2]}, host, 1});
}

std::atomic<uint64_t> g_total_hold_ns{0}, g_total_hold_all_ns{0};  // (since the last take_total_hold; never reset)
void set_thread_tag(uint32_t tag) {
    std::lock_guard lk(g_tstats_m);
    if (!t_stats) { t_stats = new ThreadStats; g_tstats.push_back(t_stats); }
    start_sampler();
    t_stats->tag = tag;
}
std::string take_thread_report() {
    std::lock_guard lk(g_tstats_m);
    g_tstats_since.store(steady_ns());
    std::string r;
    for (ThreadStats* t : g_tstats) {
        const uint64_t run = t->run_ns.exchange(0), wait = t->wait_ns.exchange(0), sl = t->sleep_ns.exchange(0);
        const uint32_t nw = t->waits.exchange(0), ns = t->sleeps.exchange(0), nt = t->timeouts.exchange(0);
        if (run < 2'000'000 && wait < 20'000'000 && sl < 20'000'000) { std::lock_guard l(t->m); t->top_ns = 0; t->sites.clear(); t->samples.clear(); t->nsamples = 0; continue; }
        uint64_t tn; uint32_t to, tc, tc2; int tk;
        std::string where;
        {
            std::lock_guard l(t->m);
            tn = t->top_ns; to = t->top_obj; tc = t->top_caller; tc2 = t->top_caller2; tk = t->top_kind; t->top_ns = 0;
            std::sort(t->sites.begin(), t->sites.end(), [](const auto& a, const auto& b) { return a.ns > b.ns; });
            for (size_t i = 0; i < t->sites.size() && i < 3; ++i) {
                const auto& st = t->sites[i];
                char w[160];
                std::snprintf(w, sizeof w, "; %.0f ms in %u %s %08x at %08x<%08x<%08x", double(st.ns) / 1e6, st.n, st.kind < 0 ? "sleeps" : "waits on", st.obj,
                              st.c1, st.c2, st.c3);
                where += w;
            }
            t->sites.clear();
            if (run >= 5'000'000 && t->nsamples) {
                std::sort(t->samples.begin(), t->samples.end(), [](const auto& a, const auto& b) { return a.n > b.n; });
                char w[64];
                std::snprintf(w, sizeof w, "; running (%u samples):", t->nsamples);
                where += w;
                for (size_t i = 0; i < t->samples.size() && i < 6; ++i) {
                    const auto& sm = t->samples[i];
                    char x[128];
                    std::snprintf(x, sizeof x, " %u%% in %08x<%08x<%08x (loop y%+llx)", sm.n * 100 / t->nsamples, sm.a[0], sm.a[1], sm.a[2], (long long)sm.host);
                    where += x;
                }
            }
            t->samples.clear();
            t->nsamples = 0;
        }
        char b[1024];
        std::snprintf(b, sizeof b, " | %08x ran %.0f, waited %.0f (%u, %u timed out), slept %.0f (%u); longest %.0f %s %08x type %d from %08x < %08x", t->tag, double(run) / 1e6,
                      double(wait) / 1e6, nw, nt, double(sl) / 1e6, ns, double(tn) / 1e6, tk < 0 ? "sleep" : "on", to, tk, tc, tc2);
        r += b;
        r += where;
    }
    return r;
}
uint64_t take_total_hold() { return g_total_hold_ns.exchange(0); }
uint64_t total_hold_all() { return g_total_hold_all_ns.load(); }
int guest_priority() { return my_priority(); }

void take_max_hold(uint64_t& ns, int& priority) {
    ns = g_max_hold_ns.exchange(0);
    priority = g_max_hold_prio.load();
}

static void wait_for_resumed();
void gil_release() {
    if (det::g_on) return;  // deterministic mode: the lock changes hands only through det_* (below)
    wait_for_resumed();  // (threads this owner resumed are in the queue before the lock moves on)
#ifdef _WIN32
    void* wake_after = nullptr;
#endif
    {
        const uint64_t held = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t_acquired).count());
        g_total_hold_ns.fetch_add(held, std::memory_order_relaxed);
        g_total_hold_all_ns.fetch_add(held, std::memory_order_relaxed);
        if (t_stats) t_stats->run_ns.fetch_add(held, std::memory_order_relaxed);
        if (held > g_max_hold_ns.load(std::memory_order_relaxed)) {
            g_max_hold_ns.store(held, std::memory_order_relaxed);
            g_max_hold_prio.store(my_priority(), std::memory_order_relaxed);
        }
        std::lock_guard lk(g_m);
        if (g_trace) {
            HoldStat& h = g_hold[t_priority];
            h.priority = my_priority();
            h.ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_acquired).count());
            trace_report();
        }
        if (g_waiters.empty()) {
            g_owned = false;
        } else {
            size_t best = 0;
            for (size_t i = 1; i < g_waiters.size(); ++i) {
                const Waiter* a = g_waiters[i];
                const Waiter* b = g_waiters[best];
                const int pa = g_fifo ? 0 : a->priority(), pb = g_fifo ? 0 : b->priority();
                if (pa > pb || (pa == pb && a->seq < b->seq)) best = i;
            }
            Waiter* w = g_waiters[best];
            g_waiters.erase(g_waiters.begin() + std::ptrdiff_t(best));
            update_best();
            const int64_t now = std::chrono::steady_clock::now().time_since_epoch().count();
            g_owner_since.store(now, std::memory_order_relaxed);
            g_owned = true;
            g_owner_priority = g_fifo ? 0 : w->priority();
            w->granted_at = now;
#ifdef _WIN32
            void* const wake = w->wake;  // (w may be gone once granted: copy first)
            w->granted.store(true, std::memory_order_release);
            wake_after = wake;
#else
            w->granted.store(true, std::memory_order_relaxed);
            w->wake->notify_one();  // under the lock: the waiter can't return (and go) before
#endif
        }
    }
#ifdef _WIN32
    if (wake_after) platform::set_event(wake_after);
#endif
}

void take_handoff_stats(double& avg_us, double& max_us, unsigned long long& count) {
    count = g_handoffs.exchange(0);
    const unsigned long long sum = g_handoff_ns_sum.exchange(0);
    avg_us = count ? double(sum) / double(count) / 1e3 : 0;
    max_us = double(g_handoff_ns_max.exchange(0)) / 1e3;
}

void start_preemption() {
    static std::once_flag once;
    std::call_once(once, [] {
        if (det::g_on) return;  // no wall-clock time slices (det_tick counts back-edges instead)
        g_fifo = std::getenv("HOTD3_SCHED_FIFO") != nullptr;
        g_trace = std::getenv("HOTD3_TRACE_SCHED") != nullptr;
        // Time slice for round-robin among equal-priority threads: about the Xbox
        // kernel's quantum (~20 ms). Higher-priority threads don't wait for it (they
        // preempt at the next back-edge). Much shorter slices let freshly created
        // threads run before their creator can suspend them, which the real kernel
        // wouldn't, and which deadlocked CRI's thread setup. HOTD3_SLICE_US overrides.
        static const int slice_us = std::getenv("HOTD3_SLICE_US") ? std::atoi(std::getenv("HOTD3_SLICE_US")) : 20000;
        // The slice is the owner's own: counted from when it got the lock (like NT's
        // per-thread quantum), so a thread that just got the CPU isn't cut off at once.
        std::thread([] {
            const int64_t slice_ns = int64_t(slice_us) * 1000;
            for (;;) {
                std::this_thread::sleep_for(std::chrono::microseconds(std::max(slice_us / 4, 250)));
                if (g_best_waiting.load(std::memory_order_relaxed) == INT_MIN) continue;
                const int64_t now = std::chrono::steady_clock::now().time_since_epoch().count();
                if (now - g_owner_since.load(std::memory_order_relaxed) >= slice_ns)
                    request_yield();
            }
        }).detach();
    });
}

// A thread of priority `prio` was just made ready (resumed / woken). On the real
// single-core kernel it preempts the caller immediately if it outranks it; here it
// is a host thread that must first queue for the lock, so wait briefly for that
// and then hand over.
void preempt_for(int prio) {
    if (det::g_on) { det_check_preempt(); return; }
    if (g_fifo || prio <= my_priority()) return;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
    while (g_best_waiting.load(std::memory_order_relaxed) < prio) {
        if (std::chrono::steady_clock::now() > deadline) return;
        std::this_thread::yield();
    }
    yield_preempted();
}

// Threads the lock's owner resumed (NtResumeThread) whose host threads may not have queued for the lock yet.
// A resumed thread is ready at once on the Xbox, whatever its priority; here it first has to wake up. Until
// then the lock could go to a thread below it, and CRI's lock depends on that never happening: it resumes a
// spinning priority-10 thread so that nothing below 10 runs while the lock's holder is blocked. When the
// holder blocked before the spinner had queued, the game's main thread (8) got in, took the lock nested (no
// raise) and was then starved by the spinner for good, the lock never released: a freeze on a still picture
// (Harry, Chapter 1's lift). So before the lock moves on, its owner waits a moment for such a thread to
// queue -- unless a thread of its priority or above is queued already (that one goes first either way; the
// resumed one stays noted for the next hand-over). Most of CRI's locks are released again without the
// holder blocking: no wait at all then (forget_resumed). (All under g_m.)
void note_resumed(const std::atomic<int>* source) {
    if (det::g_on || g_fifo || !source) return;
    std::lock_guard lk(g_m);
    int n = g_nresumed.load(std::memory_order_relaxed);
    for (int i = 0; i < n; ++i)
        if (g_resumed[i] == source) return;
    if (n == 4) g_resumed[0] = g_resumed[--n];  // (never seen: a handful of threads are ever suspended)
    g_resumed[n++] = source;
    g_nresumed.store(n, std::memory_order_relaxed);
}
void forget_resumed(const std::atomic<int>* source) {
    std::lock_guard lk(g_m);
    drop_resumed(source);
}
static void wait_for_resumed() {
    if (g_nresumed.load(std::memory_order_relaxed) == 0) return;  // (only this thread, the lock's owner, adds to it)
    static const bool trace = std::getenv("HOTD3_TRACE_RESUME") != nullptr;
    static std::atomic<unsigned> calls{0}, late{0};
    static std::atomic<uint64_t> ns{0};
    const auto t0 = std::chrono::steady_clock::now();
    const auto deadline = t0 + std::chrono::milliseconds(5);
    for (int i = 0;; ++i) {
        bool wait = false;
        const bool out = i > 0 && std::chrono::steady_clock::now() > deadline;
        {
            std::lock_guard lk(g_m);
            int n = g_nresumed.load(std::memory_order_relaxed);
            for (int k = 0; k < n; ++k) {
                const int prio = g_resumed[k]->load(std::memory_order_relaxed);
                if (g_best_waiting.load(std::memory_order_relaxed) >= prio) continue;  // (stays noted)
                if (out) { g_resumed[k--] = g_resumed[--n]; continue; }  // (gave up on it)
                wait = true;
            }
            g_nresumed.store(n, std::memory_order_relaxed);
        }
        if (!wait) {
            if (trace && i > 0) {
                if (out) ++late;
                ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
                if (++calls % 500 == 0)
                    std::fprintf(stderr, "[resume] %u waits for a resumed thread to queue, %.1f ms for the last 500, %u gave up after 5 ms\n",
                                 calls.load(), double(ns.exchange(0)) / 1e6, late.load());
            }
            return;
        }
        if (i > 200) std::this_thread::yield();
    }
}

// A strictly higher-priority thread is waiting (preemption, not time-slice end).
bool preempted() { return g_best_waiting.load(std::memory_order_relaxed) > my_priority(); }

bool should_yield() {
    // Time slices only rotate among threads of equal priority; a lower-priority
    // thread never runs while a higher one is ready.
    return g_best_waiting.load(std::memory_order_relaxed) >= my_priority();
}

void yield_to_equals() {
    if (det::g_on) { det_yield(); return; }
    if (preempted()) {
        yield_preempted();
    } else if (should_yield()) {
        gil_release();
        gil_acquire();
    }
}


// ================================================================ deterministic mode
// The lock is handed over only by its owner, at points fixed by guest progress: blocking (det_block),
// yielding, a time slice counted in back-edges, or a thread it made ready outranking it. The ready
// queue order comes from the owner's own actions, so both PCs pick the same thread every time.
namespace {
struct DetT {
    const std::atomic<int>* prio = nullptr;
    int64_t seq = 0;
    bool granted = false;
    bool started = false;  // (has taken the lock once: its first take runs the acquire hook however it got it)
    std::condition_variable cv;
    int priority() const { return prio ? prio->load(std::memory_order_relaxed) : kHostPriority; }
};
std::mutex g_dm;
std::vector<DetT*> g_dready;
DetT* g_drun = nullptr;
int64_t g_dseq = 0, g_dfront = 0;
uint64_t g_dslice_start = 0;
bool g_dpreempt = false;
thread_local DetT* t_det = nullptr;
// About the Xbox kernel's ~20 ms quantum at the default 20 ns per back-edge.
const uint64_t kDetSlice = std::getenv("HOTD3_DET_SLICE") ? std::strtoull(std::getenv("HOTD3_DET_SLICE"), nullptr, 10) : 1'000'000;

size_t det_best() {  // (g_dm held, queue not empty)
    size_t best = 0;
    for (size_t i = 1; i < g_dready.size(); ++i) {
        const int pa = g_dready[i]->priority(), pb = g_dready[best]->priority();
        if (pa > pb || (pa == pb && g_dready[i]->seq < g_dready[best]->seq)) best = i;
    }
    return best;
}
int det_best_priority() {  // (g_dm held)
    int b = INT_MIN;
    for (const DetT* t : g_dready) b = std::max(b, t->priority());
    return b;
}

// The owner gives up the lock (`requeue`: back = 1, front = -1, not at all = 0) and returns once it has
// it again. With nobody ready, the owner's host thread moves virtual time on itself (idle_step), which
// may make a thread ready, the owner included.
void det_switch(DetT* self, int requeue) {
    std::unique_lock lk(g_dm);
    if (requeue) {
        self->seq = requeue < 0 ? --g_dfront : g_dseq++;
        g_dready.push_back(self);
    }
    g_drun = nullptr;  // (nobody runs guest code meanwhile: a blocked owner can be made ready again)
    for (;;) {
        if (g_dready.empty()) {
            lk.unlock();
            det::idle_step();
            lk.lock();
            continue;
        }
        const size_t i = det_best();
        DetT* next = g_dready[i];
        g_dready.erase(g_dready.begin() + std::ptrdiff_t(i));
        g_dslice_start = det::g_ticks;
        g_drun = next;
        if (next == self) return;
        next->granted = true;
        next->cv.notify_one();
        break;
    }
    if (!self) return;  // (an exiting thread)
    self->granted = false;
    self->cv.wait(lk, [&] { return self->granted; });
}
}  // namespace

void* det_new_thread(const std::atomic<int>* prio) {
    DetT* t = new DetT;  // (lives as long as the thread; a few dozen at most)
    t->prio = prio;
    std::lock_guard lk(g_dm);
    // The boot thread: nobody owns the lock yet. (Only the first: a thread made while every thread waits --
    // by a DPC run from idle_step, with no owner -- is queued like any other, not run at once beside it.)
    static bool booted = false;
    if (!booted) {
        booted = true;
        g_drun = t;
        t->granted = true;
        return t;
    }
    t->seq = g_dseq++;
    g_dready.push_back(t);
    if (g_drun && t->priority() > g_drun->priority()) { g_dpreempt = true; det::g_next = det::g_ticks; }
    return t;
}

void det_attach(void* h) { t_det = static_cast<DetT*>(h); }
void* det_self() { return t_det; }

static bool det_acquire() {
    if (!t_det) {
        std::fprintf(stderr, "[det] a host thread without a guest thread took the guest lock\n");
        std::abort();
    }
    std::unique_lock lk(g_dm);
    const bool first = !t_det->started;
    t_det->started = true;
    if (g_drun == t_det) {  // (already the owner: a release/acquire pair is a no-op here)
        // A new thread can find itself the owner already (granted before its host thread got here): it still
        // runs the hook -- a thread created suspended parks there -- as it does when it waits for the grant.
        if (first) {
            lk.unlock();
            det_run_hook();
        }
        return true;
    }
    t_det->cv.wait(lk, [] { return t_det->granted; });
    lk.unlock();
    det_run_hook();
    return true;
}
static void det_run_hook() { if (g_hook) g_hook(); }

void det_block() {
    det_switch(t_det, 0);
    det_run_hook();
}

void det_ready(void* h) {
    DetT* t = static_cast<DetT*>(h);
    std::lock_guard lk(g_dm);
    if (t == g_drun || std::find(g_dready.begin(), g_dready.end(), t) != g_dready.end()) return;
    t->seq = g_dseq++;
    g_dready.push_back(t);
    if (g_drun && t->priority() > g_drun->priority()) { g_dpreempt = true; det::g_next = det::g_ticks; }
}

void det_exit() { det_switch(nullptr, 0); }

void det_check_preempt() {
    if (det::in_service() || !t_det) return;
    bool go;
    {
        std::lock_guard lk(g_dm);
        go = det_best_priority() > t_det->priority();
        g_dpreempt = false;
    }
    if (go) { det_switch(t_det, -1); det_run_hook(); }
}

void det_yield() {
    if (det::in_service() || !t_det) return;
    bool go;
    {
        std::lock_guard lk(g_dm);
        go = det_best_priority() >= t_det->priority();
    }
    if (go) { det_switch(t_det, 1); det_run_hook(); }
}

void det_tick() {
    if (det::in_service() || !t_det) return;
    int requeue = 0;
    {
        std::lock_guard lk(g_dm);
        const int best = det_best_priority(), mine = t_det->priority();
        if (best > mine) requeue = -1;
        else if (best == mine && det::g_ticks - g_dslice_start >= kDetSlice) requeue = 1;
        g_dpreempt = false;
    }
    if (requeue) { det_switch(t_det, requeue); det_run_hook(); }
}

}  // namespace sched

void yield_point(Cpu& c) {
    // Code at IRQL >= DISPATCH_LEVEL (DPCs, ISRs, KeRaiseIrql sections) is never
    // preempted on the real kernel; that is how drivers protect shared state.
    // The IRQL lives in the KPCR (fs:[0x24]). Keep the request pending for later.
    if (c.fs_base && rd<uint8_t>(c.fs_base + 0x24) >= 2) {
        sched::g_refused_irql.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // (where in the recompiled code: the back-edge that called here, relative to this function)
    if (g_sample_request.exchange(false, std::memory_order_relaxed))
        sched::take_sample(c.esp, reinterpret_cast<intptr_t>(__builtin_return_address(0)) - reinterpret_cast<intptr_t>(&yield_point));
    g_yield_request.store(false, std::memory_order_relaxed);
    if (!g_real_yield.exchange(false, std::memory_order_relaxed)) {
        // (only a sample was asked for; a real request that came in meanwhile stays pending)
        if (g_real_yield.load(std::memory_order_relaxed)) g_yield_request.store(true, std::memory_order_relaxed);
        if (!sched::g_pause_request.load(std::memory_order_relaxed)) return;
    }
    if (sched::g_pause_request.load(std::memory_order_relaxed)) {  // the pause menu: park (acquire hook)
        sched::gil_release();
        sched::gil_acquire();
        return;
    }
    if (!sched::should_yield()) {
        sched::g_refused_prio.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    sched::g_yields.fetch_add(1, std::memory_order_relaxed);
    if (sched::preempted()) {
        sched::yield_preempted();
    } else {
        sched::gil_release();
        sched::gil_acquire();
    }
}

}  // namespace hotd3
