// NV2A (GeForce3-derived) GPU.
//
// D3D8 is linked statically into the game and drives the hardware directly:
// it builds push buffers in RAM, kicks them through the channel DMA_PUT
// register and reads back progress through semaphores. This module emulates
// the hardware side (LLE, like xemu/MAME):
//   - register blocks at 0xFD000000 (via the MMIO trap layer)
//   - PRAMIN (0xFD700000) as a direct alias of the top 1 MiB of RAM
//   - vblank interrupts from PCRTC (IRQ 3)
//   - the DMA pusher/puller on a GPU thread, decoding methods for bound objects
// Rendering of PGRAPH methods is built on top of pgraph state captured here.
#pragma once
#include <string>
#include <SDL3/SDL.h>

#include <cstdint>

namespace hotd3::gpu {

void init_hardware();  // registers MMIO, maps PRAMIN, starts vblank + GPU threads
void set_scanout(uint32_t addr);  // PCRTC_START, as programmed by AvSetDisplayMode

// The window should be created for Vulkan (HOTD3_RENDERER=vulkan and built with it).
bool wants_vulkan_window();
bool init(SDL_Window* window);
// Show the newest frame in the window if there is one; returns false if nothing changed.
bool present();
// Wait until the game ticks or flips (a new picture may be ready), at most max_ms.
// The presenter's wake-ups so far (a tick or a flip): read before a present, then wait_for_picture(ms, n)
// returns at once if one came meanwhile.
unsigned long long wake_count();
void wait_for_picture(int max_ms, unsigned long long since);
// Save the window as the next present shows it (PPM; the F9 capture).
void request_window_shot(const std::string& path);
// Map window coordinates in a mouse event to the 640x480 picture (letterboxed).
void to_screen_coords(SDL_Event& e);
// A point given as a fraction of the window (0..1 each way: where a lightgun points) ->
// the game's 640x480 screen coordinates (outside 0..640 in widescreen side areas).
void window_to_game(float nx, float ny, float& gx, float& gy);
// Toggle fullscreen; prefers a display mode whose refresh is a multiple of 60 Hz.
void toggle_fullscreen();
// Settings changed while playing (the pause menu): fullscreen (including the borderless kind),
// VSync, the crosshairs.
bool fullscreen_on();
// The pause menu's backdrop: the paused picture, dimmed (as the console ports' pause menus do), as the window
// shows it -- black outside the picture -- for window pixels x0..x0+w, y0..y0+h of a ww x wh window, 0xFFRRGGBB.
// false until the presenter has taken the dimmed copy (a frame or so after pausing). version: changes with it.
bool pause_backdrop(int ww, int wh, int x0, int y0, int w, int h, uint32_t* out, uint64_t& version);
void set_vsync(bool on);
// While held (the fast-forward key): the game runs HOTD3_CHEAT_FAST_FORWARD (2, 4, 8) times as fast; 0: off.
void set_fast_forward(bool on);
void set_crosshair(bool on, float size);
// Whether player p's crosshair shows now, its aim in the game's 640x480 and the size setting.
bool crosshair_in_picture(int p, float& ax, float& ay, float& size);
// Whether player p's crosshair belongs on screen now (in play or a menu; not the attract demo, cutscenes,
// instructions), whatever the crosshair setting.
bool crosshair_wanted(int p);

// How many pictures the game has finished, and the GPU side's state in a line (the stuck report).
unsigned long long flip_count();
// Debug frame step (F4): once picture n is out, vblanks stop and the GPU waits until the next call (0: no stop,
// everything goes on).
void stop_vblanks_at_flip(unsigned long long n);
std::string state_line();

void shutdown();

}  // namespace hotd3::gpu
