#pragma once
// Netplay: each player's name under their lives, while that player's lives and shells are up (not over
// HOLD YOUR FIRE, nor on a side that shows PRESS START BUTTON).
#include <vector>
#include "gpu/device.h"

namespace hotd3::gpu::name_tags {
// Adds the name images for a picture at (x, y), pw x ph window pixels (4:3 game part centred in it).
void add(float x, float y, float pw, float ph, std::vector<dev::OverlayImage>& images);
}  // namespace hotd3::gpu::name_tags
