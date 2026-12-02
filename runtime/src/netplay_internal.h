// Netplay internals shared between the connection (netplay.cpp) and the viewer (netplay_viewer.cpp).
#pragma once
#include <SDL3/SDL.h>

#include <cstdint>
#include <string>
#include <vector>

namespace hotd3::netplay::detail {

// Guest: the newest whole picture since the last call (meta + size + JPEG), and its counters.
bool take_picture(std::vector<uint8_t>& blob, uint64_t* frames = nullptr, uint64_t* dropped = nullptr);
// Guest: pictures put together and lost so far.
void picture_counts(uint64_t& frames, uint64_t& dropped);
// Guest: the sound goes into this stream (nullptr: none).
void set_audio_out(SDL_AudioStream* s);
// Guest: this side's controls, sent to the host (counts: presses so far, per action).
void send_input(float x, float y, unsigned held, const uint16_t counts[6]);
// The other side's name, and the round trip (ms; -1 unknown).
std::string peer_name();
int ping_ms();

}  // namespace hotd3::netplay::detail
