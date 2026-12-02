// Deterministic mode (synced netplay): two PCs given the same inputs run the game identically.
//
// Everything the guest can observe advances on a virtual clock instead of the wall clock:
// - Virtual time moves with guest progress (each loop back-edge, HOTD3_BACKEDGE, counts a fixed
//   number of nanoseconds) and jumps forward to the next event when every guest thread is blocked.
// - Device activity (vblank, timers, the APU and USB frames, wait timeouts) runs as events at fixed
//   virtual times, from whichever guest thread holds the guest lock at a safe point; interrupts and
//   DPCs are delivered inline there, as a real CPU takes an interrupt.
// - The scheduler hands the guest lock over only at those points, in an order fixed by who made
//   whom ready (sched::det_*), never by host thread wake-up races.
// Virtual time never runs ahead of the wall clock (it waits), so the game keeps its normal speed.
// HOTD3_DETERMINISTIC=1 turns it on (netplay turns it on for both players).
#pragma once
#include <cstdint>
#include <functional>

namespace hotd3 { struct Cpu; }

namespace hotd3::det {

extern bool g_on;          // set once, before the first guest thread starts
extern uint64_t g_ticks;   // back-edges run (only the guest-lock owner counts)
extern uint64_t g_next;    // tick() runs when g_ticks reaches this

void init();               // reads HOTD3_DETERMINISTIC
void tick(Cpu& c);         // from HOTD3_BACKEDGE once g_ticks >= g_next
int64_t now_ns();          // virtual nanoseconds since boot

// Run fn at virtual time `at` (ns since boot). Events at the same time run in the order scheduled.
uint64_t schedule(int64_t at, std::function<void()> fn);
void cancel(uint64_t id);
// The next event's time (INT64_MAX: none).
int64_t next_event();
// Run every event that is due, then (when `deliver`) the interrupts and DPCs they queued.
void service(bool deliver);
// Nobody is ready: move virtual time to the next event (pacing against the wall clock) and run it.
void idle_step();
// KeStallExecutionProcessor: spend this much virtual time.
void stall(int64_t ns);
// Wall time that virtual time shouldn't catch up on afterwards (netplay: waiting for the other PC, a pause).
void skip_wall(int64_t ns);
// Timing report: wall time slept keeping pace, and wall time the game fell behind by (and let go), since the last call.
void take_timing(int64_t& pace_sleep_ns, int64_t& behind_ns);
int64_t take_post_ns();  // timing report: wall time in GPU drains after each clock check
// Delivers queued interrupts and DPCs inline (set by the kernel). Returns true if it ran any.
void set_deliver_hook(bool (*hook)());
// Runs after every service (the GPU catches up there).
void set_post_hook(void (*hook)());
// While set, events are being run (no nested service, no thread switches).
bool in_service();
// Freeze the virtual clock (netplay: waiting for the other player's input). While frozen,
// tick() and idle_step() wait instead of advancing.
void set_gate(bool (*ready)());

// Guest memory the GPU writes (render targets, written back from the renderer: their content depends on the
// renderer and resolution, never read by the game's logic): left out of the desync fingerprint and RAM hashes.
void mark_gpu(uint32_t addr, uint32_t bytes);
bool gpu_page(uint32_t page);  // (4 KiB pages)

}  // namespace hotd3::det
