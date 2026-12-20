// Interface between generated code and the runtime.
//
// Conventions
// -----------
// * Every recompiled guest function is `void fn_XXXXXXXX(hotd3::Cpu&)`.
// * The guest stack lives in guest memory and keeps its real layout:
//   a guest `call` pushes the guest return address, then calls the host
//   function; a guest `ret n` pops it (and n bytes). Code that reads its
//   arguments at [esp+4] therefore works unchanged.
// * Guest pointers are 32-bit offsets into one 4 GiB host reservation
//   (hotd3::g_mem), so a guest address converts to host with g_mem + addr.
// * Indirect calls/jumps go through hotd3::call_indirect(), which looks the
//   target up in the generated function table. Kernel imports resolve to
//   sentinel addresses (kKernelThunkBase + ordinal) and route to HLE.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace hotd3 {

struct Cpu {
    union {
        uint32_t r[8];
        struct { uint32_t eax, ecx, edx, ebx, esp, ebp, esi, edi; };
    };
    // Arithmetic flags kept unpacked; pack/unpack only for pushf/popf/lahf.
    bool cf = false, pf = false, af = false, zf = false, sf = false, of = false, df = false;

    // x87 (MSVC code for the Pentium III still leans heavily on it).
    double st[8] = {};
    unsigned fpu_top = 0;
    uint16_t fpu_cw = 0x027F, fpu_sw = 0, fpu_tw = 0xFFFF;

    // SSE (Pentium III: SSE1 only).
    alignas(16) uint8_t xmm[8][16] = {};
    uint32_t mxcsr = 0x1F80;

    uint64_t mm[8] = {};  // MMX (not aliased onto st[] — code mixing the two is not supported)

    uint32_t fs_base = 0;  // guest KPCR / TIB (fs:[0] SEH chain, fs:[0x28] TLS)
    uint32_t last_eip = 0;  // diagnostic only
};

using GuestFunc = void (*)(Cpu&);

struct FuncEntry {
    uint32_t addr;
    GuestFunc fn;
};

// --- guest memory ---------------------------------------------------------
extern uint8_t* g_mem;

inline uint8_t* host_ptr(uint32_t a) { return g_mem + a; }

template <typename T>
inline T rd(uint32_t a) {
    T v;
    std::memcpy(&v, g_mem + a, sizeof(T));
    return v;
}
template <typename T>
inline void wr(uint32_t a, T v) {
    std::memcpy(g_mem + a, &v, sizeof(T));
}

inline void push32(Cpu& c, uint32_t v) { c.esp -= 4; wr<uint32_t>(c.esp, v); }
inline uint32_t pop32(Cpu& c) { uint32_t v = rd<uint32_t>(c.esp); c.esp += 4; return v; }

// --- control flow ---------------------------------------------------------
constexpr uint32_t kKernelThunkBase = 0xFFFF0000;  // + ordinal

// Call the guest function at `target` as if by `call target` from `ret_addr`.
void call_indirect(Cpu& c, uint32_t target, uint32_t ret_addr);
// A guest longjmp in flight (recompiler --setjmp / --longjmp-jump): thrown by the longjmp's
// final jump with the guest state already restored, caught by the setjmp call whose return
// address is `target`.
struct GuestLongjmp { uint32_t target; };
// Called at the start of functions listed in config/hotd3_hooks.txt (runtime/src/hooks.cpp).
void guest_hook(Cpu& c, uint32_t entry);
// Functions listed as "replace 0x..." in config/hotd3_hooks.txt: true when the runtime did the
// whole function natively (including its ret), false to run the game's code.
bool guest_replace(Cpu& c, uint32_t entry);
// Once per guest vblank (video timing thread): cabinet settings applied to game state.
void per_vblank();
void request_scene_skip();  // testing: end the current section (see hooks.cpp)
// Player p (0, 1) is in a game (playing or at the continue countdown).
bool player_in_game(int p);
// Debug mode's Stage Selection (HOTD3_DEBUG_STAGE): START pressed for the chosen players until they are in the
// game; true once the chosen chapter is over (back to the launcher).
bool debug_start_pressed(int p);
bool debug_stage_return_due();
// Set credits: the game is over and back at the logos, so the program quits (hooks.cpp).
bool set_credits_quit_due();
// A person is playing (not the attract demo): lives came up right after their start button.
bool person_playing(int p);
GuestFunc lookup_function(uint32_t addr);

[[noreturn]] void unimplemented(Cpu& c, uint32_t func_addr, const char* file, int line);

// Cooperative preemption: checked by generated code on loop back-edges.
extern std::atomic<bool> g_yield_request;
void yield_point(Cpu& c);

}  // namespace hotd3

#define HOTD3_UNIMPLEMENTED(c, addr) ::hotd3::unimplemented((c), (addr), __FILE__, __LINE__)
// Deterministic mode (runtime/src/det.h): every back-edge counts; det::tick runs every few hundred
// (g_next stays at UINT64_MAX when the mode is off, so the compare never fires).
namespace hotd3::det {
extern uint64_t g_ticks, g_next;
void tick(Cpu& c);
}
#define HOTD3_BACKEDGE(c)                                                                  \
    do {                                                                                 \
        if (__builtin_expect(::hotd3::g_yield_request.load(std::memory_order_relaxed), 0)) \
            ::hotd3::yield_point(c);                                                       \
        if (__builtin_expect(++::hotd3::det::g_ticks >= ::hotd3::det::g_next, 0))          \
            ::hotd3::det::tick(c);                                                         \
    } while (0)

// Provided by the generated code (or runtime/src/generated_stub.cpp).
extern const hotd3::FuncEntry hotd3_func_table[];
extern const size_t hotd3_func_table_size;
extern const uint32_t hotd3_entry_point;
