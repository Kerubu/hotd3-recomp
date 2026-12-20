// Pictures from the player's own game files (work/fs/FS/SPR.AFS: an AFS archive of zips of DDS
// pictures), read at run time, never bundled: the launcher's artwork, the crosshairs (gun marks).
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace hotd3::game_art {

struct Rgba {
    int w = 0, h = 0;
    std::vector<uint8_t> px;  // R, G, B, A
};

// A DDS file's DXT1 or DXT3 picture as RGBA (other formats: empty).
Rgba decode_dds(const std::vector<uint8_t>& f);
// Upside down (the game's pictures are stored that way).
void flip_v(Rgba& im);
// One entry of an AFS archive, by the end of its stored name.
bool afs_entry(const std::vector<uint8_t>& afs, const char* name_end, std::vector<uint8_t>& out);
// The DDS pictures of a zip held in memory, by file name.
std::map<std::string, Rgba> zip_pictures(const std::vector<uint8_t>& zip);
// The files of a zip held in memory as they are, by file name.
std::map<std::string, std::vector<uint8_t>> zip_files(const std::vector<uint8_t>& zip);
// A gun mark from the common sprites zip's pictures: "scr_sight_<name>" (e.g. "c1", "c2", "cbatu"), four
// tiles each stored upside down, put together as 48x48. Empty if a tile is missing.
Rgba sight(const std::map<std::string, Rgba>& pics, const std::string& name);

}  // namespace hotd3::game_art
