# The House of the Dead III Recompiled
### The Definitive Version of HOTD3 for Sega Chihiro

A static recompilation of **The House of the Dead III** (Sega / Wow Entertainment, Sega Chihiro
arcade, 2002, GDX-0001) to native x86-64 code for Windows and Linux, with a small runtime that
stands in for the Chihiro hardware: the Xbox kernel, the NV2A GPU (OpenGL 4.5 or Vulkan 1.3), the
APU, the JVS I/O board and the media board.

## Features

On top of the original arcade game, this port adds:

* **Widescreen support**: the game fills 16:9 and ultrawide screens, with the HUD (lives, ammo, scores, prompts) moved out to the screen edges. The original 4:3 picture is still one setting away.
* **Online netplay**: two players over the internet, with peer-to-peer lockstep play, a lobby with ready-up and auto start, and automatic input delay tuned to the connection.
* **Upscaling**: render at up to 8x the arcade's 640x480 (as high as 5120x3840), or match your display, with SMAA anti-aliasing and up to 16x anisotropic filtering.
* **Vulkan and OpenGL renderers**, with a shader cache to avoid stutters.
* **Smooth 60 FPS frame pacing**, including on G-Sync / FreeSync displays, and a Compatibility mode for AMD integrated graphics.
* **Lightgun support**: two guns at once through Raw Input (tested with AimTrak), plus mouse and gamepad. Gun recoil, rumble and lamp outputs for MAMEHooker and QMamehook, and an optional Sinden border.
* **Crosshairs**: built-in gun marks or your own image per player, with adjustable size and an optional reload mark.
* **Cutscene options**: widescreen or bordered cutscenes, zoom-to-fill movies, and optional subtitles.
* **Built-in launcher**: install from your own dump, change settings (works with a controller), host or join netplay, and check for updates.
* **Arcade settings without the Test Menu**: free play, credits, shared or per-player coin chutes, difficulty, lives, blood colour and game assignments.
* **Time Attack and HOTD2 Elevator modes**: the home versions' Time Attack, found unused in the arcade game's own files, with rankings of its own.
* **AI Partner**: play with the computer on the other side, with its own lines and subtitles.
* **Six languages** for the launcher, pause menu and subtitles: English, Deutsch, Français, Español, Italiano and 日本語.
* **Cheats**: infinite ammo and lives, off-screen reload, instant reload, rapid fire, an on-screen score and fast-forward. Scores made with cheats go to rankings of their own.
* **Audio**: separate volume controls for music and sound effects, your own music for any track, and game sounds from a DualSense or DualShock 4 speaker.
* **Home version extras**: the on-screen gun with its reload pump, motion aiming with a gamepad's gyroscope, and a glowing crosshair.

## Your game files

**No game data is included, and none may be committed** (`.gitignore` blocks the usual dump file
types). The program needs your own dump, in either format, placed **next to the program** (or in a
`roms` folder beside it, also as `roms/hotd3/`):

| Format | Files | Checked |
|---|---|---|
| MAME set | `hotd3.zip` (containing `317-0348-com.data`, the security PIC) | SHA-1 `40dbbc092bc9f99b8d2ae67fbefacd62184f90ec` |
|  | `gdx-0001.chd` (the GD-ROM) | CHD data SHA-1 `e41a2b236ec26db2d8b07643b8222e64440d1f31` |
| Net boot | any `.bin` holding the decrypted game image (a FATX file system) | the executable inside it |

With the MAME set the installer reads the encrypted game file off the disc and decrypts it with the
key from the PIC; a net boot image is already decrypted and is unpacked as it is. Either way the
game's files are unpacked to `work/fs` in the install folder, and the executable is checked against
the one the code was recompiled from.

## Playing

1. Put the `.exe` (Windows), or the files from the Linux `.tar.gz`, in a folder with your dump files (on Linux, start `HouseOfTheDead3-recomp.sh`).
2. Start it. The launcher finds the files on **Game files** (or pick them with Browse) and offers
   **INSTALL**; then **PLAY**.

Default controls: player 1 uses the mouse (left button fires, right button reloads, `1` starts, `5`
inserts a coin). Player 2 uses a gamepad (right trigger fires, left trigger reloads, Start starts,
Back inserts a coin). F2 / F1: test / service. F11 or Alt+Enter toggles fullscreen. Esc or the Guide
button pauses. All controls can be changed in the launcher. Command-line options: [docs/OPTIONS.md](docs/OPTIONS.md).

## Building from source

Requirements: CMake 3.24+, Ninja, a C++20 compiler, SDL3, libepoxy. For Vulkan (optional): Vulkan
headers and loader, and shaderc. Zydis, Dear ImGui, miniz, libchdr and SMAA are fetched by CMake.

The recompiled game code is generated from your own executable, so the build has three steps:

```sh
# 1. Build the recompiler and a first runtime (no game code yet), and install your game files
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
build/runtime/hotd3 --install /path/to/hotd3.zip /path/to/gdx-0001.chd   # or: --install game.bin

# 2. Recompile the game executable to C++ (its name is in work/xbe.txt)
build/recompiler/hotd3recomp work/fs/$(cat work/xbe.txt) generated \
    --entries-file config/hotd3_entries.txt --hooks-file config/hotd3_hooks.txt

# 3. Build the runtime with the game code, and play
cmake -S . -B build
cmake --build build
build/runtime/hotd3
```

`tools/windows/build.sh` cross-compiles the Windows `.exe` with MinGW-w64 and `tools/appimage/build.sh`
builds the Linux AppImage (both need Docker and step 2 done). The `generated/` folder is derived
from the game and is never committed.

## Credits

As this was pretty much vibecoded from other projects, I do not feel it is appropriate I take any credit in this. All credits go to previous projects and the AI.

* **Special thanks to [vcop3-recomp](https://github.com/KG2G/vcop3-recomp)**: the basis and inspiration for the HOTD3 recomp
* **Claude (Anthropic)**: the HOTD3 port of the recompiler and runtime and most of the new code
* **Testers**: DingoSanchez, Garaster and sluphes
* **Sega / Wow Entertainment**: the original game. Please support official releases.
* **Libraries**: SDL3, libepoxy, shaderc, Zydis, Dear ImGui, miniz, libchdr, volk, stb_image and SMAA
* **Fonts**: Inter and Cinzel (SIL Open Font License)

## License

[PolyForm Noncommercial 1.0.0](LICENSE), the same licence as vcop3-recomp: non-commercial use only. Keep the
licence and its `Required Notice` lines when passing it on. The House of the Dead III belongs to
Sega; this project contains no Sega code or data and only works with a dump you supply.

Third-party code fetched at build time: Zydis, Dear ImGui, miniz, libchdr, volk, stb_image, SMAA
(all permissive licences).
