#pragma once
// The AI partner's subtitles: a line in the game's own subtitle lettering and dark box (the letters' pictures from
// the player's SPR.AFS), where the game puts its own subtitles, for the voice lines the recomp plays for the AI's
// character (the game has no subtitles of its own for those). They follow the Subtitles setting.
#include <cstdint>
#include <string>
#include <vector>

namespace hotd3::gpu::ai_subtitles {
// Shows `text` for `seconds` (any thread). A '\n' starts a new line; long lines are wrapped. Empty clears it.
// `voice`: its voice line, for its translation when the game is in another language (tools/i18n/ai_lines.txt).
void show(const std::string& text, double seconds, int voice = -1);
// What to draw over this picture (the GPU thread, once a picture): RGBA (straight alpha), w x h game pixels, its
// top left at (x, y) of the 640x480 game picture; `version` changes with it. False when there's nothing.
// A cutscene began: the AI partner's line stops, its subtitle with it (Harry: "can you stop the custom dialogue and
// subtitles when a cutscene starts playing?").
void cut();
// Reads the game's lettering now, on a thread of its own (it's in the 24 MB SPR.AFS: read on the GPU thread as the
// first line showed, that was a hitch).
void preload();
bool picture(const std::vector<uint8_t>*& rgba, int& w, int& h, float& x, float& y, uint64_t& version);
}  // namespace hotd3::gpu::ai_subtitles
