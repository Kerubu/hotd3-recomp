#pragma once
// The recompilation team's entry at the end of the staff roll, after the copyright line: "[Recompilation Team]"
// with the names in columns over the roll's two lines, as the game's own credits. The game's credits are
// ready-made pictures, so this one is drawn over the picture, scrolling with them (Display setting
// "Recompilation credits", HOTD3_RECOMP_CREDITS: on unless 0).
#include <vector>
#include "gpu/device.h"

namespace hotd3::gpu::credits_roll {
// Adds the entry's image for a picture at (x, y), pw x ph window pixels (4:3 game part centred in it).
void add(float x, float y, float pw, float ph, std::vector<dev::OverlayImage>& images);
}  // namespace hotd3::gpu::credits_roll
