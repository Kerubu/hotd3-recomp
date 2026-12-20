#pragma once
// The launcher's and pause menu's typefaces (Inter, embedded).
#include <imgui.h>

namespace hotd3::ui {
struct Fonts {
    ImFont* body = nullptr;   // Inter Medium
    ImFont* bold = nullptr;   // Inter SemiBold: headings, buttons
    ImFont* title = nullptr;  // Inter Display Black, large: the game's name
};
namespace theme {
// Palette: near-black with a warm tint, bone-coloured text, blood red for what matters.
extern const ImVec4 kBlood;
extern const ImVec4 kBloodHover;
extern const ImVec4 kBloodDim;
extern const ImVec4 kText;
extern const ImVec4 kMuted;
extern const ImVec4 kPanel;
extern const ImVec4 kSelect;
extern const ImVec4 kHover;
extern const ImVec4 kZebra;
extern const ImVec4 kLine;
}  // namespace theme
// The look shared by the launcher and the pause menu (colours, rounding, spacing; times scale).
void apply_style(float scale);

// Adds the fonts to the current ImGui context's atlas; the first becomes the default.
Fonts load_fonts(float px);

// Inter SemiBold's font file (the AI partner's subtitles, gpu/ai_subtitles.cpp).
const unsigned char* semibold_ttf();
}  // namespace hotd3::ui
