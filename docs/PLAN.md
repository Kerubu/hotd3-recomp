# HOTD3 recomp plan

## How vcop3-recomp works (and what carries over)

| Part | What it does | HOTD3 |
|---|---|---|
| `recompiler/` (Zydis-based lifter + emitter) | Lifts every x86 function of the XBE into C++ (`generated/`), one C++ function per guest function, with a dispatch table for indirect calls. | Reused as is. Missed entry points go in `config/hotd3_entries.txt`. |
| `runtime/src/kernel/` | High-level Xbox kernel (threads, events, memory, file I/O on `work/fs`). | Reused. HOTD3 may call kernel exports VC3 never did: those log as unimplemented and get added. |
| `runtime/src/gpu/` | NV2A pushbuffer + PGRAPH, rendered with OpenGL 4.5 or Vulkan. | Reused. Expect HOTD3-specific render-state gaps (fog, effects, register combiner use). |
| `runtime/src/audio/` | APU / DSP (voice processor, effects images). | Reused. |
| `runtime/src/io/` | JVS I/O (gun position, trigger, start, coin), base board, media board, USB/OHCI. | Reused. JVS button wiring to verify in HOTD3's INPUT TEST. |
| `runtime/src/install.cpp` | PIC + CHD -> DES decrypt -> FATX unpack -> SHA-1 check. | Retargeted to `hotd3.zip` / `gdx-0001.chd`, plus net boot `.bin` support. Done. |
| `runtime/src/hooks.cpp` | Game patches by address: cheats, outputs, widescreen, bug fixes. | Starts empty (only generic RAM dump / poke / watch dev tools); VC3's kept as `docs/vc3-hooks-reference.cpp`. |

User-provided-assets model: nothing of the game is in the repository or the program. At first run
the program looks next to itself (and in `roms/`) for the dump, verifies it, and unpacks the game
to `work/`. The recompiled code is checked against the executable's SHA-1 so a different revision
can't run with the wrong code.

## Milestones

1. **Scaffold** (done): fork, HOTD3 identity in `runtime/src/game.h`, installer for both dump
   formats, VC3-specific hooks and cheats removed, builds clean on Linux.
2. **Extract the executable** from your dump: run `hotd3 --install` on it. Record the executable's
   name and SHA-1 in `game.h` (`kXbeName`, `kXbeSha1`).
3. **First recompile**: `hotd3recomp` on the XBE; fix lifter gaps (unsupported instructions, jump
   tables) until `generated/` compiles.
4. **Boot to attract mode**: run, add entries for `[dispatch] call to unknown guest address`
   reports, implement missing kernel exports, media board / base board replies HOTD3 expects.
5. **Graphics and sound correct**: compare with a hardware recording; fix NV2A / APU gaps.
6. **Playable**: guns (mouse / lightgun / gamepad), coin, start, test menu, settings saved.
7. **Polish**: find HOTD3's player state, free play, recoil / lamp outputs, widescreen
   (culling aspect, gun aim), cheats; Windows `.exe` build.

## What runs where

- Your dumps stay on your PC and are never uploaded anywhere or committed.
- Steps 2, 4 and onward need the game files, so they run on your PC: either a Claude Code session
  on your PC (Remote Control, with your build tools), or you run the commands and send the log.
- Only the game's executable (a few MB) is needed for the recompile itself (step 3).

## Open questions

- Which file is your net boot `.bin`: a decrypted image (starts with `FATX`) or encrypted? The
  installer checks and says so.
- Does your MAME set match the MAME hashes above (the installer checks)? A different GD-ROM
  revision would need its own hashes.
- Repository: create an empty GitHub repo for this (private is fine) so the work can be pushed.

## Requests noted for later

- Chapter 0 skip cheat (issue #13).
- Animated glow crosshairs like the PS3 version's, as a crosshair option (RRT94 on Discord, 2026-12-09).
- Boss scoring report from a top player (2026-12-09): body shots on bosses give the +10 of a weak point hit. Not
  confirmed as a bug yet; waiting on a video with Show Score on. (The other half, The Sun's middle weak point not
  scoring, is the game's own rule: a skull scores once until its animation has finished.)
- Sky wedge on the title flyover in 16:9 (issue #2, Harry's F9 captures 20261209-2243xx): found. The blue wedge is
  the plain blue top of the sunset sheet (texture 65ee154827241727, a blended 256x256 sheet with the sunset, bright
  clouds and mountains at the left horizon). The cloud cap (texture 292d24f362dae21b, drawn after it) is meant to
  cover that blue top, but the cap's mesh ends in a jagged edge at the far left, and in a view wider than 4:3 the
  sheet's corner pokes past it, about 40 pixels into the 4:3 part too. In 4:3 (and with HOTD3_WIDE_CULL=0) the game
  doesn't draw the sheet at that moment at all. HOTD3_HIDE_TEX=65ee154827241727 removes the wedge but also the
  sunset, so it isn't a fix. Ideas: make the sheet's blue top see-through in widescreen (a per-texture change), or
  cut the sheet where the cap ends. Reproduce: attract loop, HOTD3_CAPTURE_AFTER=131 (or HOTD3_WINDOW_SHOT=7400:7450:10
  with HOTD3_SHOT_BY_FLIP=1); the capture's per-draw pictures 0077 (sheet) and 0081 (cap) show it.
- The AI player.
