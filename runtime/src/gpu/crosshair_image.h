// Custom crosshair images (HOTD3_CROSSHAIR_IMAGE_P1 / _P2: an image file per player; PNG, BMP, TGA,
// JPG, GIF). An image larger than the crosshair's size is scaled down to fit it (keeping its shape);
// a smaller one is drawn pixel for pixel. Prepared for drawing without blending (the Vulkan window
// path only copies pixels): fully transparent parts are left out; partly transparent ones are
// blended over black (a dark edge, like the built-in crosshair's outline).
#pragma once
#include <cstdint>
#include <vector>

namespace hotd3::gpu::crosshair {

struct Image {
    int w = 0, h = 0;
    std::vector<uint32_t> px;  // 0xAARRGGBB, alpha 0 or 255
    uint64_t version = 0;      // changes whenever px does
};

// Player p's image fitted into `size` x `size` pixels, or nullptr (none set, or it couldn't be read).
const Image* get(int player, int size);
// For the game's gun marks (taken from its Test Menu): the picture height they were cut from, so they
// can be drawn at the game's own size (0: another image, drawn at the crosshair size).
int source_height(int player);
// Player p's image's larger side in its own pixels (0: none).
int source_size(int player);
// Player p's image as loaded (straight-alpha RGBA bytes, w x h), for drawing blended into the picture;
// nullptr if none. `version` changes when the image does.
const std::vector<uint8_t>* source_rgba(int player, int& w, int& h, uint64_t& version);
// Reload mark (setting crosshair_reload): while a player's shotgun is empty their gun mark is drawn
// with an X across the ring in place of the centre dot, as the home versions show it. Set each vblank.
void set_reload(int player, bool empty);
// Player p's crosshair's colour (the DualSense light bar, input.cpp): its image's, the built-in one's without.
void colour(int player, uint8_t rgb[3]);
// Whether player p's reload mark (the X) is up now.
bool reload_shown(int player);
// Whether player p's image is drawn with nearest filtering (the reload mark's picture).
bool sharp(int player);
// How far player p's image is drawn from the aim point, in its own pixels (the reload picture: onto
// the gun mark's ring).
void offset(int player, float& ox, float& oy);
// Whether the game's gun marks can be read from its sprite archive (work/fs/FS/SPR.AFS).
bool game_marks();
// Whether `path` is an image this can read, and its size (the launcher shows it).
bool probe(const char* path, int& w, int& h);

}  // namespace hotd3::gpu::crosshair
