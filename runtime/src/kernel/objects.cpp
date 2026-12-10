#include "platform.h"
#include "objects.h"

#include <thread>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <map>
#include <unordered_map>

#include "mm.h"
#include "ps.h"
#include "scheduler.h"
#include "det.h"

namespace hotd3::kernel {

namespace {
std::mutex g_kmutex;
// Threads blocked in wait_for_objects, each woken through its own wake-up object when any
// object is signalled (they re-check their own objects). Faster than one shared condition
// variable on Windows, where a thread wake-up costs much more (see scheduler.cpp).
#ifdef _WIN32
thread_local void* t_kwake = platform::make_event();
std::vector<void*> g_kwaiting;  // guarded by g_kmutex
#else
thread_local std::condition_variable t_kwake;
std::vector<std::condition_variable*> g_kwaiting;  // guarded by g_kmutex
#endif
std::unordered_map<u32, std::pair<u32, std::shared_ptr<HostObject>>> g_handles;
u32 g_next_handle = 0x100;
}  // namespace

std::mutex& kmutex() { return g_kmutex; }

// Release generations for notification events (guarded by g_kmutex). KeSetEvent and
// KePulseEvent release the threads waiting at that moment, whatever happens to the
// signal state afterwards: waiters note each object's generation when they block,
// and a changed generation satisfies them.
std::unordered_map<u32, u64> g_pulse_gen;
std::unordered_map<u32, int> g_blocked;  // threads currently blocked on each object
static void det_rescan();
void notify_waiters() {
    if (det::g_on) { det_rescan(); return; }
#ifdef _WIN32
    void* wake[64];
    size_t n = 0;
    {
        std::lock_guard lk(g_kmutex);
        for (void* h : g_kwaiting) if (n < 64) wake[n++] = h;
    }
    for (size_t i = 0; i < n; ++i) platform::set_event(wake[i]);  // (the events live as long as their threads)
#else
    std::lock_guard lk(g_kmutex);
    for (std::condition_variable* cv : g_kwaiting) cv->notify_one();  // under the lock: waiters can't go meanwhile
#endif
}

void init_dispatcher_header(u32 obj, u8 type, u8 size_dwords, s32 signal) {
    wr<u8>(obj + kHdrType, type);
    wr<u8>(obj + 1, 0);
    wr<u8>(obj + kHdrSize, size_dwords);
    wr<u8>(obj + 3, 0);
    wr<s32>(obj + kHdrSignal, signal);
    wr<u32>(obj + 8, obj + 8);  // WaitListHead: empty list points at itself
    wr<u32>(obj + 12, obj + 8);
}

u32 alloc_object(u32 body_size, u32 type_object) {
    const u32 hdr = mm::pool_alloc(0x10 + body_size);
    if (!hdr) return 0;
    wr<u32>(hdr + 0x0, 1);  // PointerCount
    wr<u32>(hdr + 0x4, 0);  // HandleCount
    wr<u32>(hdr + 0x8, type_object);
    wr<u32>(hdr + 0xC, 0);
    return hdr + 0x10;
}

u32 object_type_of(u32 body) { return rd<u32>(body - 0x10 + 0x8); }

u32 create_handle(u32 body, std::shared_ptr<HostObject> host) {
    std::lock_guard lk(g_kmutex);
    const u32 h = g_next_handle;
    g_next_handle += 4;
    g_handles[h] = {body, std::move(host)};
    return h;
}

u32 handle_to_object(u32 handle) {
    if (handle == kCurrentThreadHandle) return ps::current_kthread();
    std::lock_guard lk(g_kmutex);
    auto it = g_handles.find(handle);
    return it == g_handles.end() ? 0 : it->second.first;
}

std::shared_ptr<HostObject> handle_host(u32 handle) {
    std::lock_guard lk(g_kmutex);
    auto it = g_handles.find(handle);
    return it == g_handles.end() ? nullptr : it->second.second;
}

bool close_handle(u32 handle) {
    if (handle == kCurrentThreadHandle) return true;
    std::lock_guard lk(g_kmutex);
    return g_handles.erase(handle) != 0;
}

std::optional<s64> read_timeout(u32 p) {
    if (!p) return std::nullopt;
    return rd<s64>(p);
}

// --- dispatcher logic (kmutex held) ---
static bool is_signaled(u32 obj, u32 thread) {
    const u8 type = rd<u8>(obj + kHdrType);
    const s32 sig = rd<s32>(obj + kHdrSignal);
    if (type == kMutantObject) return sig > 0 || rd<u32>(obj + kMutOwner) == thread;
    return sig > 0;
}

static void satisfy(u32 obj, u32 thread) {
    switch (rd<u8>(obj + kHdrType)) {
        case kEventSynchronization: case kTimerSynchronization: wr<s32>(obj + kHdrSignal, 0); break;
        case kSemaphoreObject: wr<s32>(obj + kHdrSignal, rd<s32>(obj + kHdrSignal) - 1); break;
        case kMutantObject:
            wr<s32>(obj + kHdrSignal, rd<s32>(obj + kHdrSignal) - 1);
            wr<u32>(obj + kMutOwner, thread);
            break;
        default: break;
    }
}

// Stutter log: who last signalled each object (guest thread and where from; 0 = the host).
struct LastSignal { u32 thread = 0, caller = 0; };
std::unordered_map<u32, LastSignal> g_last_signal;  // under g_kmutex
static void note_signal(u32 obj) {
    if (g_last_signal.size() > 65536) g_last_signal.clear();
    const u32 t = ps::current_kthread();
    g_last_signal[obj] = LastSignal{t, t ? current_caller() : 0};
}

// ---- deterministic mode: blocked threads are released by whoever signals, in the order they blocked
namespace {
struct DetWaiter {
    std::vector<u32> objs;
    bool wait_all = false;
    std::vector<u64> gen0;
    u32 me = 0;
    std::optional<u32> result;
    void* thread = nullptr;
    uint64_t timer = 0;
};
std::vector<DetWaiter*> g_det_waiters;  // under g_kmutex, in blocking order

std::optional<u32> det_try(DetWaiter& w) {  // (g_kmutex held)
    if (w.wait_all) {
        if (w.objs.empty()) return std::nullopt;
        for (u32 o : w.objs)
            if (!is_signaled(o, w.me)) return std::nullopt;
        for (u32 o : w.objs) satisfy(o, w.me);
        return STATUS_SUCCESS;
    }
    for (size_t i = 0; i < w.objs.size(); ++i)
        if (is_signaled(w.objs[i], w.me)) {
            satisfy(w.objs[i], w.me);
            return u32(i);
        }
    for (size_t i = 0; i < w.objs.size(); ++i)
        if (g_pulse_gen[w.objs[i]] != w.gen0[i]) return u32(i);
    return std::nullopt;
}
void det_release(DetWaiter* w, u32 result) {  // (g_kmutex held)
    if (static const bool tr = std::getenv("HOTD3_DET_TRACE") != nullptr; tr) std::fprintf(stderr, "[det] thread %08x released (%08x) @%llu\n", w->me, result, (unsigned long long)det::g_ticks);
    w->result = result;
    std::erase(g_det_waiters, w);
    for (u32 o : w->objs) if (--g_blocked[o] <= 0) g_blocked.erase(o);
    if (w->timer) det::cancel(w->timer);
    sched::det_ready(w->thread);
}
}  // namespace

static void det_rescan() {
    bool any = false;
    {
        std::lock_guard lk(g_kmutex);
        for (size_t i = 0; i < g_det_waiters.size();) {
            DetWaiter* w = g_det_waiters[i];
            if (auto r = det_try(*w)) { det_release(w, *r); any = true; }
            else ++i;
        }
    }
    if (any) sched::det_check_preempt();
}

static u32 det_wait(const std::vector<u32>& objs, bool wait_all, std::optional<s64> timeout, std::unique_lock<std::mutex>& lk) {
    DetWaiter w;
    w.objs = objs;
    w.wait_all = wait_all;
    w.me = ps::current_kthread();
    w.thread = sched::det_self();
    for (u32 o : objs) { w.gen0.push_back(g_pulse_gen[o]); ++g_blocked[o]; }
    if (timeout) {
        s64 rel = *timeout < 0 ? -*timeout : *timeout - system_time_100ns();
        if (rel < 0) rel = 0;
        DetWaiter* pw = &w;
        w.timer = det::schedule(det::now_ns() + rel * 100, [pw] {
            std::lock_guard l(g_kmutex);
            pw->timer = 0;
            if (!pw->result) det_release(pw, STATUS_TIMEOUT);
        });
    }
    g_det_waiters.push_back(&w);
    if (static const bool tr = std::getenv("HOTD3_DET_TRACE") != nullptr; tr) {
        std::string o;
        for (u32 x : objs) { char b[40]; std::snprintf(b, sizeof b, " %08x(t%u s%d)", x, unsigned(rd<u8>(x)), rd<s32>(x + kHdrSignal)); o += b; }
        std::fprintf(stderr, "[det] thread %08x blocks (from %08x<%08x)%s%s timeout %lld @%llu\n", w.me, current_caller(), current_caller2(), wait_all ? " all" : "", o.c_str(),
                     timeout ? (long long)*timeout : 0LL, (unsigned long long)det::g_ticks);
    }
    lk.unlock();
    sched::det_block();
    lk.lock();
    return *w.result;
}

namespace {
struct WaitNow { u32 me, obj, caller; std::chrono::steady_clock::time_point t0; bool timed; };
std::vector<WaitNow> g_waits_now;  // guarded by g_kmutex
}  // namespace
std::string waits_in_progress() {
    std::lock_guard lk(g_kmutex);
    std::string r;
    const auto now = std::chrono::steady_clock::now();
    for (const WaitNow& w : g_waits_now) {
        char b[160];
        std::snprintf(b, sizeof b, " | thread %08x on %08x (type %u, signal %d) from %08x for %.1f s%s", w.me, w.obj, w.obj ? unsigned(rd<u8>(w.obj)) : 0u,
                      w.obj ? rd<s32>(w.obj + kHdrSignal) : 0, w.caller, std::chrono::duration<double>(now - w.t0).count(), w.timed ? " (timed)" : "");
        r += b;
    }
    return r.empty() ? " none" : r;
}

u32 wait_for_objects(const std::vector<u32>& objs, bool wait_all, std::optional<s64> timeout) {
    using namespace std::chrono;
    if (det::g_on) {
        std::unique_lock lk(g_kmutex);
        DetWaiter probe;
        probe.objs = objs;
        probe.wait_all = wait_all;
        probe.me = ps::current_kthread();
        probe.gen0.resize(objs.size());
        for (size_t i = 0; i < objs.size(); ++i) probe.gen0[i] = g_pulse_gen[objs[i]];
        if (auto r = det_try(probe)) return *r;
        if (timeout && (*timeout < 0 ? -*timeout : *timeout - system_time_100ns()) <= 0) {
            lk.unlock();
            sched::yield_to_equals();
            return STATUS_TIMEOUT;
        }
        const u32 r = det_wait(objs, wait_all, timeout, lk);
        return r;
    }
    const u32 me = ps::current_kthread();
    std::optional<steady_clock::time_point> deadline;
    if (timeout) {
        s64 rel = *timeout < 0 ? -*timeout : *timeout - system_time_100ns();
        if (rel < 0) rel = 0;
        deadline = steady_clock::now() + nanoseconds(rel * 100);
    }

    std::unique_lock lk(g_kmutex);
    auto try_satisfy = [&]() -> std::optional<u32> {
        if (wait_all) {
            for (u32 o : objs)
                if (!is_signaled(o, me)) return std::nullopt;
            for (u32 o : objs) satisfy(o, me);
            return STATUS_SUCCESS;
        }
        for (size_t i = 0; i < objs.size(); ++i)
            if (is_signaled(objs[i], me)) {
                satisfy(objs[i], me);
                return u32(i);  // STATUS_WAIT_0 + i
            }
        return std::nullopt;
    };

    if (auto r = try_satisfy()) return *r;
    if (deadline && *deadline <= steady_clock::now()) {
        lk.unlock();
        sched::yield_to_equals();  // a zero-timeout poll lets equals run, never lower priorities
        return STATUS_TIMEOUT;
    }

    // Blocking: record pulse generations so a pulse during the wait counts.
    std::vector<u64> gen0(objs.size());
    for (size_t i = 0; i < objs.size(); ++i) {
        gen0[i] = g_pulse_gen[objs[i]];
        ++g_blocked[objs[i]];
    }
    auto pulsed = [&]() -> std::optional<u32> {
        if (wait_all) return std::nullopt;
        for (size_t i = 0; i < objs.size(); ++i)
            if (g_pulse_gen[objs[i]] != gen0[i]) return u32(i);
        return std::nullopt;
    };
    struct Unblock {
        const std::vector<u32>& objs;
        ~Unblock() { for (u32 o : objs) if (--g_blocked[o] <= 0) g_blocked.erase(o); }
    };

    const auto wait_t0 = steady_clock::now();
    // (For waits_in_progress: the stuck-start report.)
    g_waits_now.push_back({me, objs.empty() ? 0 : objs[0], current_caller(), wait_t0, deadline.has_value()});
    struct NotWaiting { u32 me; ~NotWaiting() { std::erase_if(g_waits_now, [&](const WaitNow& w) { return w.me == me; }); } };  // (lk held at exit)
    sched::gil_release();
    std::optional<u32> result;
    {
    Unblock unblock{objs};
    NotWaiting not_waiting{me};
#ifdef _WIN32
    g_kwaiting.push_back(t_kwake);
    struct Unregister { ~Unregister() { std::erase(g_kwaiting, t_kwake); } } unregister;  // (lk held at exit)
#else
    g_kwaiting.push_back(&t_kwake);
    struct Unregister { ~Unregister() { std::erase(g_kwaiting, &t_kwake); } } unregister;
#endif
    for (;;) {
        if ((result = try_satisfy()) || (result = pulsed())) break;
        if (deadline && steady_clock::now() >= *deadline) {
            result = STATUS_TIMEOUT;
            break;
        }
#ifdef _WIN32
        unsigned ms = ~0u;
        if (deadline) ms = unsigned(std::max<s64>(0, (duration_cast<microseconds>(*deadline - steady_clock::now()).count() + 999) / 1000));
        lk.unlock();
        platform::wait_event(t_kwake, ms);
        lk.lock();
#else
        if (deadline) t_kwake.wait_until(lk, platform::coarse_sleep() ? *deadline + std::chrono::microseconds(1500) : *deadline);
        else t_kwake.wait(lk);
#endif
    }
    }
    const LastSignal sig = *result < objs.size() ? g_last_signal[objs[*result]] : LastSignal{};
    lk.unlock();
    {
        const u64 waited_ms = u64(duration_cast<milliseconds>(steady_clock::now() - wait_t0).count());
        // Stutter log: a wait long enough to show (not a thread idling for seconds), and what ended it.
        if (waited_ms >= 40 && waited_ms < 3000 && *result != STATUS_TIMEOUT) {
            const u32 o = objs[*result < objs.size() ? *result : 0];
            std::fprintf(stderr, "[wait] thread %08x (priority %d, from %08x) waited %llu ms on %08x (type %u), set by %s %08x (from %08x)\n",
                         me, sched::guest_priority(), current_caller(), (unsigned long long)waited_ms, o, unsigned(rd<u8>(o)),
                         sig.thread ? "thread" : "the host", sig.thread, sig.caller);
        }
    }
    sched::note_wait(u64(duration_cast<nanoseconds>(steady_clock::now() - wait_t0).count()), rd<u8>(objs[0]),
                     timeout ? s64(duration_cast<milliseconds>(*deadline - wait_t0).count()) : -1, *result == STATUS_TIMEOUT,
                     objs[0], current_caller(), current_caller2(), current_caller3());
    sched::gil_acquire();
    return *result;
}

s32 set_event(u32 ev) {
    s32 prev;
    {
        std::lock_guard lk(g_kmutex);
        prev = rd<s32>(ev + kHdrSignal);
        wr<s32>(ev + kHdrSignal, 1);
        note_signal(ev);
        // Setting a notification event releases every thread waiting on it right
        // now, even if one of them (or anyone) resets it before the others run.
        // D3D's BlockUntilVerticalBlank resets the vblank event inline and waits;
        // without this the first waiter to wake re-armed it and the rest (the
        // game's main loop among them) slept through the vblank.
        if (rd<u8>(ev) == kEventNotification && g_blocked.count(ev)) ++g_pulse_gen[ev];
    }
    notify_waiters();
    return prev;
}

s32 reset_event(u32 ev) {
    std::lock_guard lk(g_kmutex);
    const s32 prev = rd<s32>(ev + kHdrSignal);
    wr<s32>(ev + kHdrSignal, 0);
    return prev;
}

void signal_object(u32 obj, s32 state) {
    {
        std::lock_guard lk(g_kmutex);
        wr<s32>(obj + kHdrSignal, state);
        note_signal(obj);
    }
    notify_waiters();
}

// ================================================================ exports
// Events
// KeInitializeEvent(PRKEVENT Event, EVENT_TYPE Type, BOOLEAN State)
KEXPORT(KeInitializeEvent) {
    init_dispatcher_header(a[0], u8(a[1] ? kEventSynchronization : kEventNotification), 4, s32(a[2] & 0xFF));
    return 0;
}
KEXPORT(KeSetEvent) { return u32(set_event(a[0])); }
KEXPORT(KeResetEvent) { return u32(reset_event(a[0])); }
// KePulseEvent: release the current waiters, then leave the event unsignalled.
KEXPORT(KePulseEvent) {
    s32 prev;
    {
        std::lock_guard lk(g_kmutex);
        const u32 ev = a[0];
        prev = rd<s32>(ev + kHdrSignal);
        const bool waiters = g_blocked.count(ev) != 0;
        if (rd<u8>(ev) == kEventSynchronization) {
            // One waiter is released: it consumes the signal when it wakes.
            wr<s32>(ev + kHdrSignal, waiters ? 1 : 0);
        } else {
            if (waiters) ++g_pulse_gen[ev];
            wr<s32>(ev + kHdrSignal, 0);
        }
    }
    notify_waiters();
    return u32(prev);
}

// NtCreateEvent(PHANDLE EventHandle, POBJECT_ATTRIBUTES, EVENT_TYPE EventType, BOOLEAN InitialState)
KEXPORT(NtCreateEvent) {
    const u32 ev = alloc_object(0x10, data_export_addr("ExEventObjectType"));
    init_dispatcher_header(ev, u8(a[2] ? kEventSynchronization : kEventNotification), 4, s32(a[3] & 0xFF));
    wr<u32>(a[0], create_handle(ev));
    return STATUS_SUCCESS;
}
// NtSetEvent(HANDLE, PLONG PreviousState)
KEXPORT(NtSetEvent) {
    const u32 ev = handle_to_object(a[0]);
    if (!ev) return STATUS_INVALID_HANDLE;
    const s32 p = set_event(ev);
    if (a[1]) wr<s32>(a[1], p);
    return STATUS_SUCCESS;
}
KEXPORT(NtClearEvent) {
    const u32 ev = handle_to_object(a[0]);
    if (!ev) return STATUS_INVALID_HANDLE;
    reset_event(ev);
    return STATUS_SUCCESS;
}
KEXPORT(NtPulseEvent) {
    const u32 ev = handle_to_object(a[0]);
    if (!ev) return STATUS_INVALID_HANDLE;
    const s32 p = set_event(ev);
    reset_event(ev);
    if (a[1]) wr<s32>(a[1], p);
    return STATUS_SUCCESS;
}

// Semaphores: KSEMAPHORE = header + Limit
// NtCreateSemaphore(PHANDLE, POBJECT_ATTRIBUTES, LONG InitialCount, LONG MaximumCount)
KEXPORT(NtCreateSemaphore) {
    const u32 s = alloc_object(0x14, data_export_addr("ExSemaphoreObjectType"));
    init_dispatcher_header(s, kSemaphoreObject, 5, s32(a[2]));
    wr<s32>(s + kSemLimit, s32(a[3]));
    wr<u32>(a[0], create_handle(s));
    return STATUS_SUCCESS;
}
// KeInitializeSemaphore(PRKSEMAPHORE, LONG Count, LONG Limit) (HOTD3 uses the Ke- forms)
KEXPORT(KeInitializeSemaphore) {
    init_dispatcher_header(a[0], kSemaphoreObject, 5, s32(a[1]));
    wr<s32>(a[0] + kSemLimit, s32(a[2]));
    return 0;
}
// KeReleaseSemaphore(PRKSEMAPHORE, KPRIORITY Increment, LONG Adjustment, BOOLEAN Wait): the previous count
KEXPORT(KeReleaseSemaphore) {
    const u32 s = a[0];
    s32 prev;
    {
        std::lock_guard lk(kmutex());
        prev = rd<s32>(s + kHdrSignal);
        const s32 next = prev + s32(a[2]);
        if (next > rd<s32>(s + kSemLimit) || next < prev) {
            std::fprintf(stderr, "[kernel] KeReleaseSemaphore %08x: limit exceeded (%d + %d)\n", s, prev, s32(a[2]));
            return u32(prev);  // (the real kernel raises STATUS_SEMAPHORE_LIMIT_EXCEEDED)
        }
        wr<s32>(s + kHdrSignal, next);
    }
    notify_waiters();
    return u32(prev);
}
// NtReleaseSemaphore(HANDLE, LONG ReleaseCount, PLONG PreviousCount)
KEXPORT(NtReleaseSemaphore) {
    const u32 s = handle_to_object(a[0]);
    if (!s) return STATUS_INVALID_HANDLE;
    s32 prev;
    {
        std::lock_guard lk(kmutex());
        prev = rd<s32>(s + kHdrSignal);
        if (prev + s32(a[1]) > rd<s32>(s + kSemLimit)) return STATUS_SEMAPHORE_LIMIT_EXCEEDED;
        wr<s32>(s + kHdrSignal, prev + s32(a[1]));
    }
    notify_waiters();
    if (a[2]) wr<s32>(a[2], prev);
    return STATUS_SUCCESS;
}

// Mutants: KMUTANT = header + MutantListEntry + OwnerThread + Abandoned
// NtCreateMutant(PHANDLE, POBJECT_ATTRIBUTES, BOOLEAN InitialOwner)
KEXPORT(NtCreateMutant) {
    const u32 m = alloc_object(0x20, data_export_addr("ExMutantObjectType"));
    const bool own = a[2] & 0xFF;
    init_dispatcher_header(m, kMutantObject, 8, own ? 0 : 1);
    wr<u32>(m + kMutOwner, own ? ps::current_kthread() : 0);
    wr<u32>(a[0], create_handle(m));
    return STATUS_SUCCESS;
}
// NtReleaseMutant(HANDLE, PLONG PreviousCount)
KEXPORT(NtReleaseMutant) {
    const u32 m = handle_to_object(a[0]);
    if (!m) return STATUS_INVALID_HANDLE;
    s32 prev;
    {
        std::lock_guard lk(kmutex());
        if (rd<u32>(m + kMutOwner) != ps::current_kthread()) return STATUS_MUTANT_NOT_OWNED;
        prev = rd<s32>(m + kHdrSignal);
        wr<s32>(m + kHdrSignal, prev + 1);
        if (prev + 1 > 0) wr<u32>(m + kMutOwner, 0);
    }
    notify_waiters();
    if (a[1]) wr<s32>(a[1], prev);
    return STATUS_SUCCESS;
}

// Waits
// KeWaitForSingleObject(PVOID Object, KWAIT_REASON, KPROCESSOR_MODE, BOOLEAN Alertable, PLARGE_INTEGER Timeout)
// The game freezes for 100-200 ms at a time at the game over screen: the home versions don't. The
// waits named in loader_poll below don't wait for a screen refresh: the first two return at once, the
// third lets any other ready game thread run first. HOTD3_FAST_POLL=0: off.
// (Returns 0: not one of them, 1: return at once, 2: yield first.)
static int loader_poll(Cpu& c) {
    static const bool on = !(std::getenv("HOTD3_FAST_POLL") && !std::strcmp(std::getenv("HOTD3_FAST_POLL"), "0"));
    if (!on || rd<u32>(c.esp) != 0x00135C33u) return 0;
    const u32 site = rd<u32>(c.esp + 24);  // (0x135C10 has no frame: the next return address is its caller's)
    // The game's streaming worker (thread proc 0x7AF10) waits three refreshes after every pass over its
    // job queue, and the main thread sits in a Sleep(1) loop at 0x7B000 until that queue drains: about
    // 150 ms per frame at the game over screen. Those three waits return to 0x7AF4A/0x7AF4F/0x7AF54.
    if (site == 0x0007AF4Au || site == 0x0007AF4Fu) return 1;
    // CRI's ADX vblank thread (0xBE7F0) runs the sound library's file server (ADXF, 0xC29F0, inside
    // 0xBDE20) once per refresh, so every step of a file read the game waits for took a whole refresh.
    // While a read is under way, the file server alone also runs every 1 ms from this thread's
    // refresh wait. Everything else that thread does each refresh (the movie player's clock, the
    // refresh count) keeps to the real refreshes: Builds 41-46 hurried the whole thread, and movies
    // ran too fast. Off since Build 50 (music broke after playing a while): HOTD3_FAST_ADX=1 turns it on.
    static const bool fast_adx = std::getenv("HOTD3_FAST_ADX") && !std::strcmp(std::getenv("HOTD3_FAST_ADX"), "1");
    if (fast_adx && site == 0x000BE805u) return 3;
    return site == 0x0007AF54u ? 2 : 0;
}
KEXPORT(KeWaitForSingleObject) {
    if (const int p = loader_poll(c)) {
        if (p == 2) {
            sched::gil_release();
            std::this_thread::yield();
            sched::gil_acquire();
        } else if (p == 3) {
            // (the real refresh wait, in 1 ms slices; between them, while a read is under way, one
            // pass of the file server on this thread, as 0xBDE20 does: guarded by its busy flag)
            auto loading = [] { return std::chrono::steady_clock::now().time_since_epoch().count() < g_loading_until_ns.load(std::memory_order_relaxed); };
            for (;;) {
                const u32 st = wait_for_objects({a[0]}, false, s64(-10000));
                if (st != STATUS_TIMEOUT) return st;
                if (loading() && rd<u32>(0x0030F6D0u) == 0) {
                    static const GuestFunc adxf_server = lookup_function(0x000C29F0u);
                    if (!adxf_server) continue;
                    const Cpu saved = c;
                    wr<u32>(0x0030F6D0u, 1);
                    push32(c, 0x00135C33u);  // (any return address: the callee's ret just pops it)
                    adxf_server(c);
                    wr<u32>(0x0030F6D0u, 0);
                    c = saved;
                }
            }
        }
        return STATUS_SUCCESS;
    }
    return wait_for_objects({a[0]}, false, read_timeout(a[4]));
}
// KeWaitForMultipleObjects(ULONG Count, PVOID Object[], WAIT_TYPE, KWAIT_REASON, KPROCESSOR_MODE, BOOLEAN Alertable,
//                          PLARGE_INTEGER Timeout, PKWAIT_BLOCK)
KEXPORT(KeWaitForMultipleObjects) {
    std::vector<u32> objs;
    for (u32 i = 0; i < a[0]; ++i) objs.push_back(rd<u32>(a[1] + 4 * i));
    return wait_for_objects(objs, a[2] == 0, read_timeout(a[6]));
}
// NtWaitForSingleObject(HANDLE, BOOLEAN Alertable, PLARGE_INTEGER Timeout)
KEXPORT(NtWaitForSingleObject) {
    const u32 o = handle_to_object(a[0]);
    if (!o) return STATUS_INVALID_HANDLE;
    return wait_for_objects({o}, false, read_timeout(a[2]));
}
// NtWaitForSingleObjectEx(HANDLE, KPROCESSOR_MODE, BOOLEAN Alertable, PLARGE_INTEGER Timeout)
KEXPORT(NtWaitForSingleObjectEx) {
    const u32 o = handle_to_object(a[0]);
    if (!o) return STATUS_INVALID_HANDLE;
    return wait_for_objects({o}, false, read_timeout(a[3]));
}
// NtWaitForMultipleObjectsEx(ULONG Count, HANDLE Handles[], WAIT_TYPE, KPROCESSOR_MODE, BOOLEAN Alertable, PLARGE_INTEGER)
KEXPORT(NtWaitForMultipleObjectsEx) {
    std::vector<u32> objs;
    for (u32 i = 0; i < a[0]; ++i) {
        const u32 o = handle_to_object(rd<u32>(a[1] + 4 * i));
        if (!o) return STATUS_INVALID_HANDLE;
        objs.push_back(o);
    }
    return wait_for_objects(objs, a[2] == 0, read_timeout(a[5]));
}
// NtSignalAndWaitForSingleObjectEx(HANDLE SignalHandle, HANDLE WaitHandle, KPROCESSOR_MODE, BOOLEAN, PLARGE_INTEGER)
KEXPORT(NtSignalAndWaitForSingleObjectEx) {
    const u32 s = handle_to_object(a[0]), w = handle_to_object(a[1]);
    if (!s || !w) return STATUS_INVALID_HANDLE;
    const u8 t = rd<u8>(s + kHdrType);
    if (t == kEventNotification || t == kEventSynchronization) set_event(s);
    else if (t == kSemaphoreObject) signal_object(s, rd<s32>(s + kHdrSignal) + 1);
    else if (t == kMutantObject) signal_object(s, rd<s32>(s + kHdrSignal) + 1);
    return wait_for_objects({w}, false, read_timeout(a[4]));
}

// Handles / object manager
KEXPORT(NtClose) { return close_handle(a[0]) ? STATUS_SUCCESS : STATUS_INVALID_HANDLE; }

// NtDuplicateObject(HANDLE Source, PHANDLE Target, ULONG Options)
KEXPORT(NtDuplicateObject) {
    const u32 o = handle_to_object(a[0]);
    if (!o) return STATUS_INVALID_HANDLE;
    wr<u32>(a[1], create_handle(o, handle_host(a[0])));
    if (a[2] & 1) close_handle(a[0]);  // DUPLICATE_CLOSE_SOURCE
    return STATUS_SUCCESS;
}

// ObReferenceObjectByHandle(HANDLE, POBJECT_TYPE ObjectType, PVOID* ReturnedObject)
KEXPORT(ObReferenceObjectByHandle) {
    const u32 o = handle_to_object(a[0]);
    if (!o) return STATUS_INVALID_HANDLE;
    if (a[1] && a[0] != kCurrentThreadHandle && object_type_of(o) != a[1]) return STATUS_OBJECT_TYPE_MISMATCH;
    wr<u32>(o - 0x10, rd<u32>(o - 0x10) + 1);
    wr<u32>(a[2], o);
    return STATUS_SUCCESS;
}
// ObfDereferenceObject(PVOID Object)  [fastcall]
KEXPORT(ObfDereferenceObject) {
    if (a[0]) wr<u32>(a[0] - 0x10, rd<u32>(a[0] - 0x10) - 1);
    return 0;
}

}  // namespace hotd3::kernel
