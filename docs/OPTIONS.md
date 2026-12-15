# Command-line options and environment variables

> Inherited from vcop3-recomp. Game outputs (recoil, ammo, life, lamps) are not wired up for
> HOTD3 yet (runtime/src/hooks.cpp): the tables below describe the interface they will use.

## Command line

```
hotd3 [options]
```

| Option | Effect |
|---|---|
| `--install <hotd3.zip> <gdx-0001.chd>` | Install the game from your own MAME set and exit (no window). The first file can also be the loose `317-0348-com.data`. Both are checked by SHA-1. |
| `--install <netboot.bin>` | Install from a decrypted net boot image instead. |
| `--launcher` | Always open the launcher, even if it was set to be skipped. |
| `--no-launcher` | Start the game straight away (the launcher still opens if the game isn't installed). |
| `--no-settings` | Ignore `settings.ini` and use the defaults (environment variables still apply). |
| `--headless` | Run without a window, audio or input (testing). |

In the game: **F11** or **Alt+Enter** toggles fullscreen.

## Settings as environment variables

Every launcher setting can also be given as an environment variable. One that is set wins over
`settings.ini`, and the launcher shows it locked. Example:

```sh
HOTD3_RENDERER=vulkan HOTD3_RES_SCALE=3 HOTD3_WIDESCREEN=16:9 ./hotd3
```

| Variable | Setting | Values |
|---|---|---|
| `HOTD3_RENDERER` | Renderer | `opengl`, `vulkan` |
| `HOTD3_RES_SCALE` | 3D resolution | `auto` (match display), `1`, `2`, `3`, `4`, `6`, `8` (times 640x480) |
| `HOTD3_WIDESCREEN` | Aspect ratio | `auto` (match display), `0` (4:3), `16:9`, `16:10`, `21:9` |
| `HOTD3_WIDE_HUD` | HUD in widescreen | `1` at the screen edges, `0` in place |
| `HOTD3_WIDE_AIM` | Aim in widescreen | `1` the whole picture, side areas included (default), `0` the 4:3 area only |
| `HOTD3_ANISOTROPIC` | Anisotropic filtering | `1` (off), `2`, `4`, `8`, `16` |
| `HOTD3_SMAA` | Anti-aliasing (SMAA) | `off`, `low`, `medium`, `high`, `ultra` |
| `HOTD3_SHADER_CACHE` | Shader cache | `1` on (default): shaders are kept in `work/shadercache` (about 50 MB) and built at startup; `0` off: nothing is kept or precompiled, every shader builds when first needed -- **the game stutters** whenever something new appears, every run. Off also sets `MESA_SHADER_CACHE_DISABLE=true` and `__GL_SHADER_DISK_CACHE=0` (unless already set) so Mesa and NVIDIA drivers keep no cache either; the AMD Windows driver's cache can only be limited or cleared in AMD Software |
| `HOTD3_FULLSCREEN` | Display mode | `1` fullscreen (default), `0` windowed |
| `HOTD3_WINDOW_SIZE` | Window size (windowed) | e.g. `1280x720` (default), `640x480`, `1920x1080` -- scaled down if larger than the screen; `auto`: the aspect ratio, most of the screen |
| `HOTD3_CROSSHAIR_IMAGE_P1`, `HOTD3_CROSSHAIR_IMAGE_P2` | Crosshair image P1 / P2 | path of an image file (PNG, BMP, TGA, JPG, GIF); empty: the built-in crosshair. Larger than the crosshair size, it is scaled down to fit; transparent parts stay see-through |
| `HOTD3_CROSSHAIR` | Crosshair | `on`, `off` |
| `HOTD3_CROSSHAIR_SIZE` | Crosshair size | `0.5` - `3` (1 = 5% of the screen height) |
| `HOTD3_SINDEN_BORDER` | Sinden lightgun border | `0` off, or its thickness in percent of the screen height (`1` - `7`) |
| `HOTD3_VSYNC` | Vertical sync | `1`, `0` |
| `HOTD3_VRR_DOUBLE` | G-Sync / FreeSync frame doubling | `1`, `0` |
| `HOTD3_AUDIO` | Sound | `1`, `0` |
| `HOTD3_VOLUME` | Volume | `1` (100%) down to `0.1` (10%) in the launcher; any factor works (e.g. `0.25`) |
| `HOTD3_OUTPUTS` | Recoil / lamp outputs (Controls tab) | `1` on (default), `0` off -- see below |
| `HOTD3_CHECK_UPDATES` | Check for updates | `1`, `0` |
| `HOTD3_CHEAT_FAST_FORWARD` | Fast-forward | `0` off, `2`, `4`, `8` (times as fast while its key is held: set next to it in the launcher, `fast_forward` in `settings.ini`, default `key:Tab`) |

Controls are set in the launcher's Controls tab (stored in `settings.ini`).

### Recoil / lamp outputs (MAMEHooker, QMamehook, ...)

With `HOTD3_OUTPUTS=1` the game sends its outputs the way MAME does, under the game name `hotd3`,
so recoil guns, rumble and lamp tools can react:

- Windows: MAME's window-message protocol (the hidden `MAMEOutput` window) -- MAMEHooker and
  similar tools pick it up on their own.
- All systems: MAME's network outputs on TCP port 8000, on this PC only (127.0.0.1 / ::1) --
  for QMamehook and other tools that read MAME's `output network`. Each line ends in `\r`:
  `mame_start = hotd3`, then `name = value`, `pause = 1` / `pause = 0`, and `mame_stop = 1` at exit.

| Output | Value |
|---|---|
| `P1_CtmRecoil`, `P2_CtmRecoil` | `1` for about 50 ms at each shot fired, then `0` (Controls: Recoil output length, `HOTD3_OUTPUTS_RECOIL_MS`) |
| `P1_Ammo`, `P2_Ammo` | rounds in the magazine |
| `P1_Clip`, `P2_Clip` | `1` rounds left, `0` empty |
| `P1_Life`, `P2_Life` | lives left (`0` when not playing) |
| `P1_Damaged`, `P2_Damaged` | `1` for about 250 ms when hit (Controls: Damage output length, `HOTD3_OUTPUTS_DAMAGE_MS`) |
| `P1_LmpStart`, `P2_LmpStart` | the start button lamps (blinking when the player can start) |
| `Lamp2`, `Lamp3`, `Lamp5`, `Lamp6` | the cabinet's other lamp outputs (lit normally, flashing when a player is hit) |
| `pause` | `1` while the pause menu is open |

## Other variables

| Variable | Effect |
|---|---|
| `HOTD3_VK_DEVICE` | Vulkan: index of the graphics card to use (`0`, `1`, ...), when there are several. |
| `HOTD3_VK_VALIDATION` | Vulkan: `1` enables the validation layer (needs it installed; for reporting renderer bugs). |
| `HOTD3_TRACE_HITCH` | `1` writes every slow frame, with its cause, to `hotd3.log` (for reporting stutter). |

## Files

- `settings.ini`: Windows: beside the program (portable; older builds' `%APPDATA%` folder is moved there on first run). Linux: `~/.local/share/hotd3-recomp/hotd3-recomp/`.
- `hotd3.log` (and `hotd3.prev.log` from the run before): the log, in the data folder (the launcher's
  **Open log folder** button opens it). Attach it to bug reports: it lists the version, OS, CPU,
  graphics card and driver, display mode, settings, what the game was doing, slow frames and
  crashes. It holds no personal information: no user or computer names, no folder paths (the
  home folder shows as `~`, picked files by name only) and no clock times (lines give seconds
  since start).
- The installed game: `work/` in the data folder, or in the folder chosen in the launcher.
