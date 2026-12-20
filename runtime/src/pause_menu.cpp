#include "ui/i18n.h"
#include "pause_menu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "audio/apu.h"
#include "audio/pad_speaker.h"
#include "gpu/gl_backend.h"
#include "gpu/nv2a.h"
#include "imgui.h"
#include "ui/fonts.h"
#include "imgui_impl_sdlrenderer3.h"
#include "io/input.h"
#include "io/jvs.h"
#include "io/outputs.h"
#include "netplay.h"
#include "pause.h"
#include "settings.h"

namespace hotd3::ai { std::vector<std::string> debug_lines(); }
namespace hotd3::ui {
extern const unsigned char kNameFont[];  // Cinzel Bold (ui/name_font.cpp): the netplay names' font
extern const std::size_t kNameFontSize;
}  // namespace hotd3::ui
namespace hotd3::pause_menu {

namespace {

ImGuiContext* g_ctx = nullptr;
SDL_Surface* g_surf = nullptr;
SDL_Renderer* g_ren = nullptr;
int g_w = 0, g_h = 0, g_x = 0, g_y = 0;  // the panel: size and place in the window (pixels)
float g_scale = 0;
enum class Page { kMain, kOptions } g_page = Page::kMain;
bool g_focus_first = false, g_exit = false, g_to_launcher = false, g_saving = true;
std::vector<uint32_t> g_px;
uint64_t g_version = 0;
gpu::dev::OverlayImage g_img{};
bool g_has_img = false;
Uint64 g_last_ns = 0;
float g_content_h[2] = {0, 0};  // each page's height as last laid out (the panel fits it)
ImFont* g_title_font = nullptr;  // PAUSED / OPTIONS: Cinzel Bold, as the netplay names
std::vector<uint32_t> g_backdrop;  // the dimmed game picture behind the panel (see-through: gpu::pause_backdrop)

// The live settings (key, as in settings.cpp).
const char* const kOptionKeys[] = {"volume", "music_volume", "sfx_volume", "ds_speaker_volume", "fullscreen", "vsync", "crosshair", "crosshair_size", "show_cursor", "wide_aim", "wide_hud"};

void destroy() {
    if (g_ctx) {
        ImGuiContext* prev = ImGui::GetCurrentContext();
        ImGui::SetCurrentContext(g_ctx);
        ImGui_ImplSDLRenderer3_Shutdown();
        ImGui::DestroyContext(g_ctx);
        ImGui::SetCurrentContext(prev == g_ctx ? nullptr : prev);
        g_ctx = nullptr;
    }
    if (g_ren) SDL_DestroyRenderer(g_ren);
    if (g_surf) SDL_DestroySurface(g_surf);
    g_ren = nullptr;
    g_surf = nullptr;
}

// The game's own green (its HUD's player badges and menus), for the pause menu.
const ImVec4 kGreen(0.75f, 0.97f, 0.63f, 1.0f);
const ImVec4 kGreenMid(0.38f, 0.62f, 0.30f, 1.0f);
const ImVec4 kGreenDim(0.22f, 0.40f, 0.17f, 1.0f);

void style(float scale) {  // the launcher's layout, in the game's green
    ui::apply_style(scale);
    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowBorderSize = 2 * scale;
    ImVec4* c = s.Colors;
    c[ImGuiCol_Border] = kGreenMid;
    c[ImGuiCol_WindowBg] = ImVec4(0.035f, 0.05f, 0.035f, 0.72f);  // see-through, as the launcher's panels (Harry)
    c[ImGuiCol_PopupBg] = ImVec4(0.06f, 0.09f, 0.06f, 0.98f);
    c[ImGuiCol_FrameBg] = ImVec4(0.10f, 0.14f, 0.10f, 1.0f);
    c[ImGuiCol_FrameBgHovered] = ImVec4(0.14f, 0.21f, 0.13f, 1.0f);
    c[ImGuiCol_FrameBgActive] = ImVec4(0.17f, 0.26f, 0.15f, 1.0f);
    c[ImGuiCol_Header] = ImVec4(kGreenDim.x, kGreenDim.y, kGreenDim.z, 0.75f);
    c[ImGuiCol_HeaderHovered] = ImVec4(kGreenMid.x, kGreenMid.y, kGreenMid.z, 0.85f);
    c[ImGuiCol_HeaderActive] = kGreenMid;
    c[ImGuiCol_Button] = ImVec4(0.11f, 0.16f, 0.10f, 1.0f);
    c[ImGuiCol_ButtonHovered] = ImVec4(0.18f, 0.28f, 0.16f, 1.0f);
    c[ImGuiCol_ButtonActive] = kGreenDim;
    c[ImGuiCol_CheckMark] = kGreen;
    c[ImGuiCol_SliderGrab] = kGreenMid;
    c[ImGuiCol_SliderGrabActive] = kGreen;
    c[ImGuiCol_Separator] = kGreenDim;
    c[ImGuiCol_NavCursor] = kGreen;
}

void ensure(int w, int h, float scale) {
    if (g_ctx && w == g_w && h == g_h && scale == g_scale) return;
    if (std::getenv("HOTD3_TRACE_MENU")) std::fprintf(stderr, "[menu] new context %dx%d (was %dx%d)\n", w, h, g_w, g_h);
    destroy();
    g_surf = SDL_CreateSurface(w, h, SDL_PIXELFORMAT_ARGB8888);
    g_ren = g_surf ? SDL_CreateSoftwareRenderer(g_surf) : nullptr;
    if (!g_ren) return;
    g_ctx = ImGui::CreateContext();
    ImGui::SetCurrentContext(g_ctx);
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    ui::load_fonts(17.0f * scale);
    {
        ImFontConfig cfg;
        cfg.FontDataOwnedByAtlas = false;  // (static data)
        g_title_font = io.Fonts->AddFontFromMemoryTTF(const_cast<unsigned char*>(ui::kNameFont), int(ui::kNameFontSize),
                                                     34.0f * scale, &cfg);
    }
    style(scale);
    ImGui_ImplSDLRenderer3_Init(g_ren);
    g_w = w;
    g_h = h;
    g_scale = scale;
    g_focus_first = true;
}

void open() {
    pause::set(true);
    g_page = Page::kMain;
    g_focus_first = true;
    SDL_ShowCursor();
}
void close() {
    pause::set(false);
    io::input::release_held();
    g_has_img = false;
    const char* tm = std::getenv("HOTD3_TEST_MODE");
    const bool test_cursor = tm && std::atoi(tm) && settings::get("test_menu_cursor") == "on";
    if (settings::get("show_cursor") != "on" && !test_cursor) SDL_HideCursor();
}
// Back: from Options to the menu, from the menu to the game.
void back() {
    if (g_page == Page::kOptions) {
        g_page = Page::kMain;
        g_focus_first = true;
    } else {
        close();
    }
}

void apply(const char* key, const std::string& v) {
    if (!std::strcmp(key, "volume")) audio::apu::set_volume(float(std::atof(v.c_str())));
    else if (!std::strcmp(key, "music_volume")) audio::apu::set_music_volume(float(std::atof(v.c_str())));
    else if (!std::strcmp(key, "sfx_volume")) audio::apu::set_sfx_volume(float(std::atof(v.c_str())));
    else if (!std::strcmp(key, "ds_speaker_volume")) audio::pad_speaker::set_volume(float(std::atof(v.c_str())));
    else if (!std::strcmp(key, "fullscreen")) {
        if ((v == "1") != gpu::fullscreen_on()) gpu::toggle_fullscreen();
    } else if (!std::strcmp(key, "vsync")) gpu::set_vsync(v != "0");
    else if (!std::strcmp(key, "crosshair") || !std::strcmp(key, "crosshair_size"))
        gpu::set_crosshair(settings::get("crosshair") != "off", float(std::atof(settings::get("crosshair_size").c_str())));
    else if (!std::strcmp(key, "show_cursor")) { /* applied when the menu closes */ }
    else if (!std::strcmp(key, "wide_aim")) io::set_wide_aim(v != "0");
    else if (!std::strcmp(key, "wide_hud")) gpu::pgraph::glb::set_wide_hud(v != "0");
}

const settings::Option* find_option(const char* key) {
    for (const auto& o : settings::options())
        if (!std::strcmp(o.key, key)) return &o;
    return nullptr;
}

ImGuiKey nav_key(SDL_Keycode k) {
    switch (k) {
        case SDLK_UP: return ImGuiKey_UpArrow;
        case SDLK_DOWN: return ImGuiKey_DownArrow;
        case SDLK_LEFT: return ImGuiKey_LeftArrow;
        case SDLK_RIGHT: return ImGuiKey_RightArrow;
        case SDLK_RETURN: return ImGuiKey_Enter;
        case SDLK_KP_ENTER: return ImGuiKey_KeypadEnter;
        case SDLK_SPACE: return ImGuiKey_Space;
        case SDLK_TAB: return ImGuiKey_Tab;
        default: return ImGuiKey_None;
    }
}
ImGuiKey pad_key(Uint8 b) {
    switch (b) {
        case SDL_GAMEPAD_BUTTON_DPAD_UP: return ImGuiKey_GamepadDpadUp;
        case SDL_GAMEPAD_BUTTON_DPAD_DOWN: return ImGuiKey_GamepadDpadDown;
        case SDL_GAMEPAD_BUTTON_DPAD_LEFT: return ImGuiKey_GamepadDpadLeft;
        case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: return ImGuiKey_GamepadDpadRight;
        case SDL_GAMEPAD_BUTTON_SOUTH: return ImGuiKey_GamepadFaceDown;   // A: select
        case SDL_GAMEPAD_BUTTON_EAST: return ImGuiKey_GamepadFaceRight;   // B: back
        default: return ImGuiKey_None;
    }
}

}  // namespace

void set_saving(bool on) { g_saving = on; }
void test_open(bool want, bool options) {
    if (want && !pause::active()) open();
    if (want && options) g_page = Page::kOptions;
    if (!want && pause::active()) close();
}
bool exit_requested() { return g_exit; }
bool launcher_requested() { return g_to_launcher; }
// The other player paused the netplay game: a panel says so (no menu; they resume it).
static int remote_paused_by() { return pause::active() || !netplay::sync_active() ? -1 : netplay::sync_paused_by(); }
static bool shown() { return pause::active() || remote_paused_by() >= 0; }
const gpu::dev::OverlayImage* image() { return shown() && g_has_img ? &g_img : nullptr; }

bool handle_event(SDL_Window* win, const SDL_Event& e) {
    const bool toggle = io::input::is_pause_event(e);
    if (!pause::active()) {
        // Setting "pause_key_action": the pause key opens this menu, or quits the game at once.
        static const bool quits = settings::get("pause_key_action") == "quit";
        if (toggle && quits) g_exit = true;
        else if (toggle) open();
        return toggle;
    }
    // While paused: quitting, window events and the fullscreen keys still work as usual.
    if (e.type == SDL_EVENT_QUIT || (e.type >= SDL_EVENT_WINDOW_FIRST && e.type <= SDL_EVENT_WINDOW_LAST)) return false;
    if (e.type == SDL_EVENT_KEY_DOWN && (e.key.key == SDLK_F11 || (e.key.key == SDLK_RETURN && (e.key.mod & SDL_KMOD_ALT))))
        return false;
    if (toggle) {
        back();
        return true;
    }
    if (!g_ctx) return true;
    ImGuiContext* prev = ImGui::GetCurrentContext();
    ImGui::SetCurrentContext(g_ctx);
    ImGuiIO& io = ImGui::GetIO();
    const float d = SDL_GetWindowPixelDensity(win);
    switch (e.type) {
        case SDL_EVENT_MOUSE_MOTION:
            io.AddMousePosEvent(e.motion.x * d - float(g_x), e.motion.y * d - float(g_y));
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP:
            io.AddMousePosEvent(e.button.x * d - float(g_x), e.button.y * d - float(g_y));
            if (e.button.button == SDL_BUTTON_LEFT) io.AddMouseButtonEvent(0, e.type == SDL_EVENT_MOUSE_BUTTON_DOWN);
            if (e.button.button == SDL_BUTTON_RIGHT && e.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
                !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId))
                back();  // right click (reload): back, like the gamepad's B
            break;
        case SDL_EVENT_MOUSE_WHEEL: io.AddMouseWheelEvent(e.wheel.x, e.wheel.y); break;
        case SDL_EVENT_KEY_DOWN:
        case SDL_EVENT_KEY_UP:
            if (const ImGuiKey k = nav_key(e.key.key); k != ImGuiKey_None) io.AddKeyEvent(k, e.type == SDL_EVENT_KEY_DOWN);
            break;
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
        case SDL_EVENT_GAMEPAD_BUTTON_UP: {
            const bool down = e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN;
            if (down && e.gbutton.button == SDL_GAMEPAD_BUTTON_EAST && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId)) {
                back();
                break;
            }
            if (const ImGuiKey k = pad_key(e.gbutton.button); k != ImGuiKey_None) io.AddKeyEvent(k, down);
            break;
        }
        case SDL_EVENT_GAMEPAD_AXIS_MOTION: {
            // (A 15% dead zone: a stick resting slightly off centre drifted the menu's highlight.)
            const float raw = float(e.gaxis.value) / 32767.0f, dz = 0.15f;
            const float v = std::fabs(raw) < dz ? 0.0f : std::copysign((std::fabs(raw) - dz) / (1.0f - dz), raw);
            if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTY) {
                io.AddKeyAnalogEvent(ImGuiKey_GamepadLStickUp, v < -0.5f, v < 0 ? -v : 0);
                io.AddKeyAnalogEvent(ImGuiKey_GamepadLStickDown, v > 0.5f, v > 0 ? v : 0);
            } else if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTX) {
                io.AddKeyAnalogEvent(ImGuiKey_GamepadLStickLeft, v < -0.5f, v < 0 ? -v : 0);
                io.AddKeyAnalogEvent(ImGuiKey_GamepadLStickRight, v > 0.5f, v > 0 ? v : 0);
            }
            break;
        }
        default: break;
    }
    ImGui::SetCurrentContext(prev);
    return true;
}

void frame(SDL_Window* win) {
    const int remote = remote_paused_by();
    if (!pause::active() && remote < 0) {
        g_has_img = false;
        return;
    }
    int ww = 0, wh = 0;
    SDL_GetWindowSizeInPixels(win, &ww, &wh);
    if (ww <= 0 || wh <= 0) return;
    const float scale = std::clamp(float(wh) / 720.0f, 0.8f, 3.0f);
    const int page = g_page == Page::kMain ? 0 : 1;
    const float want_h = g_content_h[page] > 0 ? g_content_h[page] : (page ? 560.0f : 330.0f) * scale;
    const int pw = std::min(ww - 8, int(560 * scale)), ph = std::min(wh - 8, int(want_h + 0.5f));
    ensure(pw, ph, scale);
    if (!g_ctx) return;
    g_x = (ww - pw) / 2;
    g_y = (wh - ph) / 2;
    ImGuiContext* prev = ImGui::GetCurrentContext();
    ImGui::SetCurrentContext(g_ctx);
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(float(pw), float(ph));
    const Uint64 now = SDL_GetTicksNS();
    io.DeltaTime = g_last_ns ? std::clamp(float(now - g_last_ns) / 1e9f, 0.001f, 0.1f) : 1.0f / 60.0f;
    g_last_ns = now;
    i18n::set_language(settings::get("launcher_language"));
    ImGui_ImplSDLRenderer3_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(io.DisplaySize);
    ImGui::Begin("pause", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
    {  // the title, centred, in the netplay names' font (Harry)
        const char* title = remote >= 0 || g_page == Page::kMain ? TR("PAUSED") : TR("OPTIONS");
        if (g_title_font) ImGui::PushFont(g_title_font);
        else ImGui::SetWindowFontScale(1.6f);
        const float tw = ImGui::CalcTextSize(title).x;
        ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), (ImGui::GetWindowWidth() - tw) / 2));
        ImGui::TextColored(kGreen, "%s", title);
        if (g_title_font) ImGui::PopFont();
        else ImGui::SetWindowFontScale(1.0f);
    }
    // Netplay: the connection as it is now (Harry: "show the ping ms in the pause menu ... and the frame delay").
    if (netplay::sync_active()) {
        const netplay::Status ns = netplay::status();
        // (In Harry's form: "65ms, 2f delay".)
        const std::string ping = ns.ping_ms >= 0 ? std::to_string(ns.ping_ms) + "ms" : "--ms";
        const std::string line = "Netplay: " + ping + ", " +
                                 (netplay::sync_host_authority() ? std::string(TR("Host Input Authority"))
                                                                 : std::to_string(netplay::sync_input_delay()) + "f delay");
        const char* buf = line.c_str();
        ImGui::TextUnformatted(buf);
    }
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
    const float bw = ImGui::GetContentRegionAvail().x;
    if (remote >= 0) {
        ImGui::TextWrapped(TR("Player %d paused the game. It goes on when they resume."), remote + 1);
    } else if (g_page == Page::kMain) {
        if (g_focus_first) ImGui::SetKeyboardFocusHere(), ImGui::SetNavCursorVisible(true), g_focus_first = false;
        if (ImGui::Button(TR("Resume"), ImVec2(bw, 0))) close();
        if (ImGui::Button(TR("Options"), ImVec2(bw, 0))) {
            g_page = Page::kOptions;
            g_focus_first = true;
        }
        // (Not in netplay: each side's controls are its own.)
        if (!netplay::sync_active()) {
            static Uint64 swapped_ms = 0;
            const bool just = swapped_ms && SDL_GetTicks() - swapped_ms < 1500;
            if (ImGui::Button(just ? TR("Player controls swapped") : TR("Swap Player Controls"), ImVec2(bw, 0))) {
                io::input::swap_players();
                if (g_saving) settings::save();
                swapped_ms = SDL_GetTicks();
            }
        }
        ImGui::Spacing();
        if (ImGui::Button(TR("Exit to launcher"), ImVec2(bw, 0))) g_to_launcher = true;
        if (ImGui::Button(TR("Exit to desktop"), ImVec2(bw, 0))) g_exit = true;
    } else {
        const float label_w = bw * 0.48f;
        bool first = g_focus_first;
        g_focus_first = false;
        for (const char* key : kOptionKeys) {
            const settings::Option* o = find_option(key);
            if (!o) continue;
            // (The controller speaker's volume: only with the DualSense speaker on -- Harry.)
            if (!std::strcmp(key, "ds_speaker_volume") && !audio::pad_speaker::enabled()) continue;
            std::string cur = settings::get(key);
            if (!std::strcmp(key, "fullscreen")) cur = gpu::fullscreen_on() ? "1" : "0";  // (F11 may have switched)
            const char* cur_label = cur.c_str();
            for (const auto& c : o->choices)
                if (cur == c.value) cur_label = TR(c.label);
            const bool locked = settings::overridden(key);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(TR(o->label));
            ImGui::SameLine(label_w);
            ImGui::SetNextItemWidth(-1);
            ImGui::BeginDisabled(locked);
            if (first) ImGui::SetKeyboardFocusHere(), ImGui::SetNavCursorVisible(true), first = false;  // (keys work at once)
            if (ImGui::BeginCombo((std::string("##") + key).c_str(), cur_label)) {
                for (const auto& c : o->choices) {
                    const bool sel = cur == c.value;
                    if (ImGui::Selectable(TR(c.label), sel) && !sel) {
                        settings::set(key, c.value);
                        if (g_saving) settings::save();
                        apply(key, c.value);
                    }
                    if (sel) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            ImGui::EndDisabled();
        }
        ImGui::Spacing();
        if (ImGui::Button(TR("Back"), ImVec2(bw, 0))) back();
    }
    // The page's height, for the panel's size from the next frame on. A frame drawn at another size isn't
    // shown (the panel jumped when a page opened: first a default size, then the fitted one).
    g_content_h[page] = ImGui::GetCursorPosY() - ImGui::GetStyle().ItemSpacing.y + ImGui::GetStyle().WindowPadding.y;
    const bool fitted = std::abs(int(g_content_h[page] + 0.5f) - ph) <= 1 || ph >= wh - 8;
    ImGui::End();
    if (std::getenv("HOTD3_TRACE_MENU")) {
        static bool last_popup = false;
        const bool popup = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);
        if (popup != last_popup || ImGui::IsKeyPressed(ImGuiKey_Space) || ImGui::IsKeyPressed(ImGuiKey_DownArrow))
            std::fprintf(stderr, "[menu] frame %d: popup %d space %d down %d\n", ImGui::GetFrameCount(), popup,
                         ImGui::IsKeyPressed(ImGuiKey_Space), ImGui::IsKeyPressed(ImGuiKey_DownArrow));
        last_popup = popup;
    }
    ImGui::Render();
    // The same picture as last frame (nothing hovered, opened or changed): nothing to draw again. Drawing it in
    // software at 4K (scale 3, ~1700x1000) took ~38 ms a frame -- the pause menu ran at 25 fps (Harry's log).
    uint64_t sum = 1469598103934665603ull ^ uint64_t(pw) ^ (uint64_t(ph) << 20);
    {
        auto mix = [&](const void* p, size_t n) {
            const auto* b = static_cast<const unsigned char*>(p);
            for (size_t i = 0; i < n; ++i) sum = (sum ^ b[i]) * 1099511628211ull;
        };
        const ImDrawData* dd = ImGui::GetDrawData();
        for (const ImDrawList* l : dd->CmdLists) {
            mix(l->VtxBuffer.Data, size_t(l->VtxBuffer.Size) * sizeof(ImDrawVert));
            mix(l->IdxBuffer.Data, size_t(l->IdxBuffer.Size) * sizeof(ImDrawIdx));
            for (const ImDrawCmd& c : l->CmdBuffer) mix(&c.ClipRect, sizeof c.ClipRect);
        }
    }
    // The backdrop: the dimmed picture under the panel (none yet: the presenter takes it a frame after pausing).
    g_backdrop.resize(size_t(pw) * size_t(ph));
    uint64_t backdrop_version = 0;
    const bool backdrop = gpu::pause_backdrop(ww, wh, g_x, g_y, pw, ph, g_backdrop.data(), backdrop_version);
    sum = (sum ^ backdrop_version ^ (backdrop ? 0x5bd1e995u : 0u)) * 1099511628211ull;
    // (Until it comes, nothing: the panel would show solid for a frame. Not for long, though: a present that never
    // took it -- a minimised window -- still gets the menu, solid.)
    static int waited = 0;
    if (!backdrop && g_has_img == false && ++waited < 30) {
        ImGui::SetCurrentContext(prev);
        return;
    }
    if (backdrop) waited = 0;
    static uint64_t last_sum = 0;
    if (sum == last_sum && g_has_img && g_img.w == pw && g_img.h == ph && fitted && shown()) {
        ImGui::SetCurrentContext(prev);
        return;
    }
    last_sum = sum;
    SDL_SetRenderDrawColor(g_ren, 0, 0, 0, 0);
    SDL_RenderClear(g_ren);
    ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), g_ren);
    SDL_FlushRenderer(g_ren);
    ImGui::SetCurrentContext(prev);
    // To the overlay picture: 0xAARRGGBB, alpha either drawn or not (no blending there).
    if (!shown()) return;  // (Resume was chosen this frame)
    if (!fitted) {
        g_has_img = g_has_img && g_img.h == ph;  // nothing new to show yet (the next frame is fitted)
        return;
    }
    g_px.resize(size_t(pw) * size_t(ph));
    if (SDL_LockSurface(g_surf)) {
        for (int y = 0; y < ph; ++y) {
            const auto* row = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(g_surf->pixels) + size_t(y) * size_t(g_surf->pitch));
            for (int x = 0; x < pw; ++x) {
                const uint32_t c = row[x];
                uint32_t& o = g_px[size_t(y) * size_t(pw) + size_t(x)];
                if (!backdrop) {
                    o = (c >> 24) >= 128 ? (c | 0xFF000000u) : 0u;
                    continue;
                }
                // Over the backdrop: the software renderer's colours are already weighted by their alpha.
                const uint32_t a = c >> 24, bg = g_backdrop[size_t(y) * size_t(pw) + size_t(x)];
                uint32_t r = 0xFF000000u;
                for (int k = 0; k < 24; k += 8) {
                    const uint32_t v = ((c >> k) & 0xFFu) + (((bg >> k) & 0xFFu) * (255u - a) + 127u) / 255u;
                    r |= std::min(v, 255u) << k;
                }
                o = r;
            }
        }
        SDL_UnlockSurface(g_surf);
    }
    g_img = gpu::dev::OverlayImage{g_x, g_y, pw, ph, g_px.data(), 2, ++g_version};
    g_has_img = true;
}

// ---- Debug overlay: plain text (SDL's built-in 8x8 font, doubled) on a black box, top left.
namespace {
SDL_Surface* g_dbg_surf = nullptr;
SDL_Renderer* g_dbg_ren = nullptr;
std::vector<uint32_t> g_dbg_px;
gpu::dev::OverlayImage g_dbg_img{};
bool g_dbg_has = false;
uint64_t g_dbg_version = 0;
}  // namespace

void debug_frame(SDL_Window* win, bool presented) {
    static const bool fps_on = std::getenv("HOTD3_DEBUG_FPS") && !std::strcmp(std::getenv("HOTD3_DEBUG_FPS"), "1");
    static const bool guns_on = std::getenv("HOTD3_DEBUG_GUNS") && !std::strcmp(std::getenv("HOTD3_DEBUG_GUNS"), "1");
    static const bool outs_on = std::getenv("HOTD3_DEBUG_OUTPUTS") && !std::strcmp(std::getenv("HOTD3_DEBUG_OUTPUTS"), "1");
    static const bool ai_on = std::getenv("HOTD3_DEBUG_AI") && !std::strcmp(std::getenv("HOTD3_DEBUG_AI"), "1");
    // (The developer keys F6, F7 and F8, while one is off: under the rest up there -- Harry: "add them as text at the top
    // left like the FPS counter ... put them below anything else displayed up there".)
    namespace glb = gpu::pgraph::glb;
    const bool no_depth = glb::debug_no_depth(), no_alpha = glb::debug_no_alpha(), no_cull = glb::no_cull();
    if (!fps_on && !guns_on && !outs_on && !ai_on && !no_depth && !no_alpha && !no_cull) {
        g_dbg_has = false;  // (the last key turned back on: its line goes)
        return;
    }
    // Frames per second and the longest frame, over about the last half second: the intervals between the presents
    // in it, first to last. (It used to count presents in a window that closed at the first check past 500 ms: 30
    // or 31 presents in 500-517 ms, so a perfectly steady 60 read anywhere from 58 to 62 -- Harry's "still goes
    // under 60fps and above sometimes".)
    static Uint64 first_present = 0, last_present = 0;
    static int intervals = 0;
    static double fps = 0, worst_ms = 0, cur_worst = 0;
    const Uint64 now = SDL_GetTicksNS();
    if (presented) {
        if (last_present) {
            cur_worst = std::max(cur_worst, double(now - last_present) / 1e6);
            ++intervals;
        }
        if (!first_present) first_present = now;
        last_present = now;
        if (now - first_present >= 500000000ull && intervals > 0) {
            fps = intervals * 1e9 / double(now - first_present);
            worst_ms = cur_worst;
            cur_worst = 0;
            intervals = 0;
            first_present = now;
        }
    } else if (last_present && now - last_present > 1000000000ull) {
        fps = 0;  // (nothing presented for a second)
        first_present = 0;
        intervals = 0;
    }
    std::vector<std::string> lines;
    char buf[160];
    if (fps_on) {
        std::snprintf(buf, sizeof buf, "FPS %.1f  frame %.1f ms  worst %.1f ms", fps, fps > 0 ? 1000.0 / fps : 0.0, worst_ms);
        lines.push_back(buf);
    }
    if (guns_on) {
        const io::CabinetState st = io::state();
        for (int p = 0; p < 2; ++p) {
            float x = 0, y = 0;
            io::aim_point(p, x, y);
            const io::GunState& g = st.gun[p];
            std::snprintf(buf, sizeof buf, "P%d  screen %4.0f,%4.0f  raw %04X,%04X  %s %s %s %s%s", p + 1, x, y, unsigned(g.x), unsigned(g.y),
                          g.trigger ? "TRIG" : "----", g.change ? "RELOAD" : "------", g.pedal ? "PEDAL" : "-----",
                          g.start ? "START" : "-----", g.offscreen ? " OFFSCREEN" : "");
            lines.push_back(buf);
        }
    }
    if (outs_on) {  // the outputs as the recoil / lamp tools get them; * = changed in the last half second
        namespace o = io::outputs;
        const Uint64 ms = SDL_GetTicks();
        auto item = [&](o::Id id, const char* label, bool count) {
            const uint64_t c = o::changed_ms(id);
            std::string s = std::string(label) + " " + std::to_string(o::value(id)) + (c && ms - c < 500 ? "*" : " ");
            if (count) s += "(" + std::to_string(o::rises(id)) + ")";
            return s + "  ";
        };
        for (int p = 0; p < 2; ++p) {
            const auto at = [&](o::Id p1) { return o::Id(int(p1) + p); };
            lines.push_back("OUT P" + std::to_string(p + 1) + "  " + item(at(o::P1_CtmRecoil), "Recoil", true) +
                            item(at(o::P1_Damaged), "Damaged", true) + item(at(o::P1_Ammo), "Ammo", false) +
                            item(at(o::P1_Clip), "Clip", false) + item(at(o::P1_Life), "Life", false) +
                            item(at(o::P1_LmpStart), "StartLamp", false));
        }
        lines.push_back("OUT     " + item(o::Lamp2, "Lamp2", false) + item(o::Lamp3, "Lamp3", false) + item(o::Lamp5, "Lamp5", false) +
                        item(o::Lamp6, "Lamp6", false) + "pause " + std::to_string(int(o::paused())));
    }
    if (ai_on)
        for (std::string& l : ai::debug_lines()) lines.push_back(std::move(l));
    if (no_depth) lines.push_back("Depth test OFF (F6)");
    if (no_alpha) lines.push_back("Alpha test OFF (F7)");
    if (no_cull) lines.push_back("Face culling OFF (F8)");
    int ww = 0, wh = 0;
    SDL_GetWindowSizeInPixels(win, &ww, &wh);
    // Drawn again only when its text changes, and at most 20 times a second: it was drawn in software and sent to the
    // GPU anew at every pass of the window loop -- with all three readouts on, 240+ frames a second went down to 160
    // (Harry: "I went from 240+fps in the public release to 160fps").
    static std::vector<std::string> last_lines;
    static int last_ww = 0, last_wh = 0;
    static Uint64 last_draw = 0;
    if (g_dbg_has && ww == last_ww && wh == last_wh && (lines == last_lines || now - last_draw < 50'000'000ull)) return;
    last_lines = lines;
    last_ww = ww, last_wh = wh;
    last_draw = now;
    const int k = wh >= 1000 ? 3 : 2;  // text scale
    size_t cols = 0;
    for (const auto& l : lines) cols = std::max(cols, l.size());
    const int w = std::min(ww, int(cols) * 8 * k + 8 * k), h = std::min(wh, int(lines.size()) * 10 * k + 4 * k);
    if (w <= 0 || h <= 0) return;
    if (!g_dbg_surf || g_dbg_surf->w != w || g_dbg_surf->h != h) {
        if (g_dbg_ren) SDL_DestroyRenderer(g_dbg_ren);
        if (g_dbg_surf) SDL_DestroySurface(g_dbg_surf);
        g_dbg_surf = SDL_CreateSurface(w, h, SDL_PIXELFORMAT_ARGB8888);
        g_dbg_ren = g_dbg_surf ? SDL_CreateSoftwareRenderer(g_dbg_surf) : nullptr;
        if (!g_dbg_ren) return;
    }
    SDL_SetRenderScale(g_dbg_ren, 1, 1);
    SDL_SetRenderDrawColor(g_dbg_ren, 0, 0, 0, 255);
    SDL_RenderClear(g_dbg_ren);
    SDL_SetRenderScale(g_dbg_ren, float(k), float(k));
    SDL_SetRenderDrawColor(g_dbg_ren, 255, 255, 80, 255);
    for (size_t i = 0; i < lines.size(); ++i) SDL_RenderDebugText(g_dbg_ren, 4, 2 + float(i) * 10, lines[i].c_str());
    SDL_FlushRenderer(g_dbg_ren);
    g_dbg_px.resize(size_t(w) * size_t(h));
    if (SDL_LockSurface(g_dbg_surf)) {
        for (int y = 0; y < h; ++y) {
            const auto* row = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(g_dbg_surf->pixels) + size_t(y) * size_t(g_dbg_surf->pitch));
            for (int x = 0; x < w; ++x) g_dbg_px[size_t(y) * size_t(w) + size_t(x)] = row[x] | 0xFF000000u;
        }
        SDL_UnlockSurface(g_dbg_surf);
    }
    g_dbg_img = gpu::dev::OverlayImage{0, 0, w, h, g_dbg_px.data(), 5, ++g_dbg_version};
    g_dbg_has = true;
}
const gpu::dev::OverlayImage* debug_image() { return g_dbg_has ? &g_dbg_img : nullptr; }

}  // namespace hotd3::pause_menu
