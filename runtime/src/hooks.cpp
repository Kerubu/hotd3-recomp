// Game-specific hooks for The House of the Dead III.
//
// Two ways game code reaches here:
// - guest_hook(c, entry): the recompiler emits a call on entry to every guest function
//   listed in config/hotd3_hooks.txt (regenerate with --hooks-file after editing).
// - per_vblank(): once per guest vblank, from the NV2A (gpu/nv2a.cpp).
//
// Everything that reads or writes fixed guest addresses depends on the exact executable
// these were found in (game.h: kXbeSha1). Nothing game-specific is known yet for HOTD3,
// so only the generic developer tools are here. Virtua Cop 3's versions of the features
// below (cheats, recoil/lamp outputs, free play, widescreen aim and culling) are kept in
// docs/vc3-hooks-reference.cpp as a guide to what to look for: the same engine family,
// different addresses.
//
// TODO(hotd3), roughly in order:
//   - player_in_game(): the per-player state (playing / continue / game over / attract);
//     the crosshair and outputs use it.
//   - free play (HOTD3_FREEPLAY): the credit library's coin settings block.
//   - outputs (io/outputs.h): ammo, life, recoil pulse per shot, damage.
//   - widescreen: the camera's culling aspect, and the gun aim calibration (wide aim).
//   - cheats: infinite ammo / lives.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "log.h"
#include "hotd3/helpers.h"
#include "hotd3/recomp.h"
#include "hotd3/memory.h"
#include "io/outputs.h"

namespace hotd3 {

std::atomic<unsigned long> g_vblanks{0};  // per_vblank calls (for logs)

// Section skipping (testing): not available for this game yet.
void request_scene_skip() {}

// Until the player state is found: everyone counts as playing (the crosshair always shows).
bool player_in_game(int) { return true; }

namespace {
std::vector<uint32_t> hex_list(const char* env) {
    std::vector<uint32_t> v;
    if (const char* e = std::getenv(env))
        for (const char* p = e; *p;) {
            char* end;
            v.push_back(uint32_t(std::strtoul(p, &end, 16)));
            p = *end ? end + 1 : end;
        }
    return v;
}
}  // namespace

void per_vblank() {
    const unsigned long vb = g_vblanks.fetch_add(1, std::memory_order_relaxed) + 1;
    // HOTD3_RAM_POKE=ADDR=VAL@VBLANK,... (hex address, decimal value): write a guest byte at that
    // vblank, or every vblank from it with @VBLANK+ (dev: finding variables).
    struct Poke { uint32_t addr; uint8_t val; unsigned long from; bool keep; };
    static const std::vector<Poke> pokes = [] {
        std::vector<Poke> v;
        if (const char* e = std::getenv("HOTD3_RAM_POKE"))
            for (const char* p = e; *p;) {
                char* end;
                Poke k{uint32_t(std::strtoul(p, &end, 16)), 0, 0, false};
                if (*end == '=') k.val = uint8_t(std::strtoul(end + 1, &end, 10));
                if (*end == '@') k.from = std::strtoul(end + 1, &end, 10);
                if (*end == '+') k.keep = true, ++end;
                v.push_back(k);
                p = *end ? end + 1 : end;
            }
        return v;
    }();
    for (const Poke& k : pokes)
        if (vb == k.from || (k.keep && vb > k.from)) wr<uint8_t>(k.addr, k.val);
    // HOTD3_RAM_WATCH=ADDR,ADDR,... (hex): log changes of those guest bytes per vblank (dev).
    static const std::vector<uint32_t> watch = hex_list("HOTD3_RAM_WATCH");
    static std::vector<int> last(watch.size(), -1);
    for (size_t i = 0; i < watch.size(); ++i)
        if (const int b = rd<uint8_t>(watch[i]); b != last[i]) {
            std::fprintf(stderr, "[watch] vblank %lu %#x: %d -> %d\n", vb, watch[i], last[i], b);
            last[i] = b;
        }
    // HOTD3_RAM_DUMP=N,N,...: save guest RAM (first HOTD3_RAM_DUMP_MB MiB, default 16) at those
    // vblanks to work/ramdump/N.bin (dev: diff two dumps to find a variable).
    static const char* dump = std::getenv("HOTD3_RAM_DUMP");
    if (dump)
        for (const char* p = dump; *p;) {
            char* end;
            const unsigned long n = std::strtoul(p, &end, 10);
            if (n == vb) {
                std::filesystem::create_directories("work/ramdump");
                if (std::FILE* f = std::fopen(("work/ramdump/" + std::to_string(n) + ".bin").c_str(), "wb")) {
                    const char* mb = std::getenv("HOTD3_RAM_DUMP_MB");
                    std::fwrite(host_ptr(0), 1, size_t(mb ? std::atoi(mb) : 16) << 20, f);
                    std::fclose(f);
                }
            }
            p = *end ? end + 1 : end;
        }
}

void guest_hook(Cpu& c, uint32_t entry) {
    (void)c;
    switch (entry) {
        // case 0x000xxxxx: ... break;   (addresses from config/hotd3_hooks.txt)
        default: break;
    }
}

}  // namespace hotd3
