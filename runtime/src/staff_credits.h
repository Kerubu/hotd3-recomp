#pragma once
// The staff roll at the end of the game: in widescreen the game keeps its entries until they're past the wide
// picture's edges (not the 4:3 ones), and the recompilation team's entry comes after the copyright line, as an
// entry of the roll's own: its pictures (made once from the player's own SPR.AFS, out of the game's letters,
// work/patch/SPR-credits4.AFS, with SPRTBL-credits4.AFS: the sprite table that says where each picture is) and its place in the roll's list. Display setting "Recompilation credits"
// (HOTD3_RECOMP_CREDITS: on unless 0).
#include <filesystem>

namespace hotd3 {
struct Cpu;
}

namespace hotd3::staff_credits {
// What to open for a game file: SPR.AFS with our pictures in its staff zips (made the first time), else `host`.
std::filesystem::path patched_spr(const std::filesystem::path& host);
// At fn 0x69080 (the roll, drawn each frame).
void roll_hook(Cpu& c);
// Each vblank: the game's own values back when the ending's over.
void per_vblank();
}  // namespace hotd3::staff_credits
