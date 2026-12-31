#include <cfloat>
#include "gpu/crosshair_image.h"
#include "platform.h"
#include "launcher.h"
#include "ui/game_art.h"
#include "game.h"
#include "log.h"
#include "privacy.h"

#include <cstring>
#include <SDL3/SDL.h>
#include <imgui.h>
#include <imgui_internal.h>  // (ClearActiveID: a text box closed from the controller)
#include <imgui_impl_sdl3.h>
#include <imgui_impl_sdlrenderer3.h>
#include <miniz.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <vector>
#include <cmath>
#include <cstdarg>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "install.h"
#include "netplay.h"
#include "updater.h"
#include "io/input.h"
#include "io/baseboard.h"
#include "settings.h"
#include "audio/custom_music.h"
#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include "ui/i18n.h"
#include "ui/fonts.h"

namespace hotd3::launcher {
namespace {

// Vulkan is offered only when the build includes it.
bool vulkan_built() {
#ifdef HOTD3_HAVE_VULKAN
    return true;
#else
    return false;
#endif
}

// Tooltips wrap at a readable width (ImGui's own run on in one line across the screen).
void tooltip(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    // (More see-through than the other pop-ups, so the page behind a description still shows: Harry.)
    ImVec4 bg = ImGui::GetStyleColorVec4(ImGuiCol_PopupBg);
    bg.w = 0.80f;
    ImGui::PushStyleColor(ImGuiCol_PopupBg, bg);
    ImGui::BeginTooltip();
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 30.0f);
    ImGui::TextUnformatted(buf);
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
    ImGui::PopStyleColor();
}

using namespace ui::theme;
using game_art::Rgba;
using game_art::decode_dds;
using game_art::flip_v;
using game_art::afs_entry;
using game_art::zip_pictures;
using game_art::sight;
ui::Fonts g_fonts;
void style(float scale) { ui::apply_style(scale); }

// ---------------------------------------------------------------- artwork from the player's game files
// The launcher's backgrounds and title come from the installed game itself (work/fs/FS/SPR.AFS), read at
// run time and never bundled: the attract demo's loading pictures (the house; the two heroes before the
// boss), 640x480 each in eight DXT1 tiles, and the title logo ("THE HOUSE OF THE DEAD" and the red "III",
// two DXT3 pictures, stored upside down). Harry: "I want that to be the background, but a little darker
// to make it look like an actual UI", and the logo as the launcher's title.
struct Art {
    SDL_Texture* gunmark[4][3] = {};  // styles a-d: P1, P2, the reload mark (P1's)
    SDL_Texture* house = nullptr;
    SDL_Texture* heroes = nullptr;
    SDL_Texture* house_blur = nullptr;   // (the two, blurred: the change between them -- background_frame)
    SDL_Texture* heroes_blur = nullptr;
    SDL_Texture* logo = nullptr;
    int logo_w = 0, logo_h = 0;
    float logo_body = 1.0f;  // share of the logo's height above the blood dripping from the III
    bool tried = false;
};
Art g_art;
bool g_compact_rows = false;  // this page leaves out the descriptions under its settings (to fit)

void paste(Rgba& dst, const Rgba& src, int x0, int y0, bool over = false) {
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            const int dx = x0 + x, dy = y0 + y;
            if (dx < 0 || dy < 0 || dx >= dst.w || dy >= dst.h) continue;
            const uint8_t* s = &src.px[(size_t(y) * src.w + x) * 4];
            uint8_t* d = &dst.px[(size_t(dy) * dst.w + dx) * 4];
            if (!over) { std::memcpy(d, s, 4); continue; }
            const int a = s[3];
            for (int k = 0; k < 3; ++k) d[k] = uint8_t((s[k] * a + d[k] * (255 - a)) / 255);
            d[3] = uint8_t(a + d[3] * (255 - a) / 255);
        }
}

// The smallest rectangle holding every pixel that isn't fully transparent.
Rgba crop_alpha(const Rgba& im) {
    int x0 = im.w, y0 = im.h, x1 = -1, y1 = -1;
    for (int y = 0; y < im.h; ++y)
        for (int x = 0; x < im.w; ++x)
            if (im.px[(size_t(y) * im.w + x) * 4 + 3]) x0 = std::min(x0, x), y0 = std::min(y0, y), x1 = std::max(x1, x), y1 = std::max(y1, y);
    Rgba out;
    if (x1 < 0) return out;
    out.w = x1 - x0 + 1;
    out.h = y1 - y0 + 1;
    out.px.resize(size_t(out.w) * out.h * 4);
    for (int y = 0; y < out.h; ++y)
        std::memcpy(&out.px[size_t(y) * out.w * 4], &im.px[(size_t(y + y0) * im.w + x0) * 4], size_t(out.w) * 4);
    return out;
}

SDL_Texture* to_texture(SDL_Renderer* ren, const Rgba& im) {
    if (im.w <= 0) return nullptr;
    SDL_Texture* t = SDL_CreateTexture(ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STATIC, im.w, im.h);
    if (!t) return nullptr;
    SDL_UpdateTexture(t, nullptr, im.px.data(), im.w * 4);
    SDL_SetTextureBlendMode(t, SDL_BLENDMODE_BLEND);
    SDL_SetTextureScaleMode(t, SDL_SCALEMODE_LINEAR);
    return t;
}

// A soft copy of a picture: three box blurs of the given radius across, then down (near enough a Gaussian).
Rgba blurred(const Rgba& src, int r) {
    Rgba a = src, b = src;
    const int w = src.w, h = src.h;
    for (int pass = 0; pass < 3; ++pass) {
        for (int y = 0; y < h; ++y)  // across: a -> b
            for (int c = 0; c < 4; ++c) {
                int sum = 0;
                for (int x = -r; x <= r; ++x) sum += a.px[(size_t(y) * w + std::clamp(x, 0, w - 1)) * 4 + c];
                for (int x = 0; x < w; ++x) {
                    b.px[(size_t(y) * w + x) * 4 + c] = uint8_t(sum / (2 * r + 1));
                    sum += a.px[(size_t(y) * w + std::min(x + r + 1, w - 1)) * 4 + c] - a.px[(size_t(y) * w + std::max(x - r, 0)) * 4 + c];
                }
            }
        for (int x = 0; x < w; ++x)  // down: b -> a
            for (int c = 0; c < 4; ++c) {
                int sum = 0;
                for (int y = -r; y <= r; ++y) sum += b.px[(size_t(std::clamp(y, 0, h - 1)) * w + x) * 4 + c];
                for (int y = 0; y < h; ++y) {
                    a.px[(size_t(y) * w + x) * 4 + c] = uint8_t(sum / (2 * r + 1));
                    sum += b.px[(size_t(std::min(y + r + 1, h - 1)) * w + x) * 4 + c] - b.px[(size_t(std::max(y - r, 0)) * w + x) * 4 + c];
                }
            }
    }
    return a;
}

// Load the artwork once the game is installed (until then the launcher keeps its plain look).
void load_art(SDL_Renderer* ren) {
    if (g_art.tried) return;
    std::error_code ec;
    const char* path = "work/fs/FS/SPR.AFS";
    if (!std::filesystem::exists(path, ec)) return;  // (not installed yet: tried again later)
    g_art.tried = true;
    std::vector<uint8_t> afs;
    {
        std::ifstream f(path, std::ios::binary);
        afs.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    std::vector<uint8_t> zip;
    // The gun marks (Display: Gun mark previews), from the common sprites zip.
    if (afs_entry(afs, "_au_common.zip", zip) || afs_entry(afs, "_aj_common.zip", zip)) {
        const auto pics = zip_pictures(zip);
        for (int st = 0; st < 4; ++st) {
            const std::string n(1, char('a' + st));
            Rgba x = sight(pics, n + "1batu");
            if (!x.w) {  // (one white reload mark for both players: shown in player 1's colour)
                x = sight(pics, n + "batu");
                const Rgba m = sight(pics, n + "1");
                double c[3] = {0, 0, 0}, k = 0;
                for (size_t i = 0; i + 3 < m.px.size(); i += 4)
                    if (m.px[i + 3] >= 128) { for (int j = 0; j < 3; ++j) c[j] += m.px[i + size_t(j)]; k += 1; }
                if (k > 0)
                    for (size_t i = 0; i + 3 < x.px.size(); i += 4)
                        for (int j = 0; j < 3; ++j) x.px[i + size_t(j)] = uint8_t(x.px[i + size_t(j)] * (c[j] / k) / 255.0);
            }
            g_art.gunmark[st][0] = to_texture(ren, sight(pics, n + "1"));
            g_art.gunmark[st][1] = to_texture(ren, sight(pics, n + "2"));
            g_art.gunmark[st][2] = to_texture(ren, x);
            for (SDL_Texture* t : g_art.gunmark[st])
                if (t) SDL_SetTextureScaleMode(t, SDL_SCALEMODE_NEAREST);  // (pixel art, shown enlarged)
        }
    }
    // The attract demo's loading pictures: rows of 256, 128, 64 and 32 lines, each 512 + 128 wide.
    if (afs_entry(afs, "_au_demoload.zip", zip) || afs_entry(afs, "_aj_demoload.zip", zip)) {
        const auto pics = zip_pictures(zip);
        for (int which = 0; which < 2; ++which) {
            Rgba full;
            full.w = 640;
            full.h = 480;
            full.px.assign(640 * 480 * 4, 0);
            int y = 0, found = 0;
            for (int row = 0; row < 4; ++row) {
                int rh = 0;
                for (int col = 0; col < 2; ++col) {
                    char suffix[32];
                    std::snprintf(suffix, sizeof suffix, "_road_bg_%02d_%04d.dds", which, row * 2 + col);
                    for (const auto& [n, im] : pics)
                        if (n.size() > std::strlen(suffix) && !n.compare(n.size() - std::strlen(suffix), std::string::npos, suffix) && im.w) {
                            Rgba tile = im;
                            flip_v(tile);  // (each tile is stored upside down, like the logo)
                            paste(full, tile, col ? 512 : 0, y);
                            rh = im.h;
                            ++found;
                        }
                }
                y += rh;
            }
            if (found == 8) {
                (which ? g_art.heroes : g_art.house) = to_texture(ren, full);
                (which ? g_art.heroes_blur : g_art.house_blur) = to_texture(ren, blurred(full, 10));
            }
        }
    }
    // The title logo: the words with the red "III" behind them.
    if (afs_entry(afs, "_au_title.zip", zip) || afs_entry(afs, "_aj_title.zip", zip)) {
        const auto pics = zip_pictures(zip);
        Rgba words, three;
        for (const auto& [n, im] : pics) {
            if (n.find("title_g00a_0000") != std::string::npos) words = im;
            if (n.find("title_g01a_0000") != std::string::npos) three = im;
        }
        if (words.w && three.w) {
            flip_v(words);
            flip_v(three);
            words = crop_alpha(words);
            three = crop_alpha(three);
            if (words.w && three.w) {
                Rgba logo;
                logo.w = std::max(words.w, three.w);
                logo.h = std::max(three.h, words.h + 49);
                logo.px.assign(size_t(logo.w) * logo.h * 4, 0);
                // (The III behind the words: Harry, "the III is in front of the text".)
                paste(logo, three, (logo.w - three.w) / 2 - 1, 0, true);
                paste(logo, words, (logo.w - words.w) / 2, 49 * three.h / 203, true);
                // Where the III's strokes end and only the drip goes on (rows narrower than a stroke).
                int body = three.h;
                for (int y = three.h - 1; y > 0; --y) {
                    int n = 0;
                    for (int x = 0; x < three.w; ++x) n += three.px[(size_t(y) * three.w + x) * 4 + 3] > 40;
                    if (n > 16) { body = y + 1; break; }
                }
                // An outline round it all (Harry: "can you add a white outline to the logo?").
                constexpr int kR = 3;
                Rgba out;
                out.w = logo.w + 2 * kR;
                out.h = logo.h + 2 * kR;
                out.px.assign(size_t(out.w) * out.h * 4, 0);
                for (int y = 0; y < out.h; ++y)
                    for (int x = 0; x < out.w; ++x) {
                        int a = 0;
                        for (int dy = -kR; dy <= kR && a < 255; ++dy)
                            for (int dx = -kR; dx <= kR; ++dx) {
                                if (dx * dx + dy * dy > kR * kR + 1) continue;
                                const int sx = x - kR + dx, sy = y - kR + dy;
                                if (sx < 0 || sy < 0 || sx >= logo.w || sy >= logo.h) continue;
                                a = std::max<int>(a, logo.px[(size_t(sy) * logo.w + sx) * 4 + 3]);
                            }
                        uint8_t* o = &out.px[(size_t(y) * out.w + x) * 4];
                        o[0] = 196, o[1] = 199, o[2] = 190;  // (light grey, with the UI's warm tint: Harry: "a little lighter like light grey-ish")
                        o[3] = uint8_t(a);
                    }
                paste(out, logo, kR, kR, true);
                logo = std::move(out);
                g_art.logo_body = float(body + kR) / float(logo.h);
                g_art.logo = to_texture(ren, logo);
                g_art.logo_w = logo.w;
                g_art.logo_h = logo.h;
            }
        }
    }
    std::fprintf(stderr, "[launcher] artwork from the game files: %s%s%s\n", g_art.house ? "house " : "", g_art.heroes ? "heroes " : "",
                 g_art.logo ? "logo" : "");
}

// A picture filling the window (cut to its shape), darkened to sit behind the menus.
void background_layer(ImDrawList* dl, SDL_Texture* t, float alpha) {
    if (!t || alpha <= 0.0f) return;
    const ImVec2 ds = ImGui::GetIO().DisplaySize;
    float tw = 640, th = 480;
    SDL_GetTextureSize(t, &tw, &th);
    const float k = std::max(ds.x / tw, ds.y / th);
    const float w = tw * k, h = th * k, x = (ds.x - w) / 2, y = (ds.y - h) / 2;
    dl->AddImage(ImTextureID(intptr_t(t)), ImVec2(x, y), ImVec2(x + w, y + h), ImVec2(0, 0), ImVec2(1, 1),
                 IM_COL32(118, 118, 118, int(std::clamp(alpha, 0.0f, 1.0f) * 255.0f + 0.5f)));
}
void draw_background(SDL_Texture* t, SDL_Texture* t_blur = nullptr, SDL_Texture* from = nullptr, SDL_Texture* from_blur = nullptr,
                     float p = 1.0f) {
    if (!t) return;
    const ImVec2 ds = ImGui::GetIO().DisplaySize;
    ImDrawList* dl = ImGui::GetBackgroundDrawList();
    dl->AddRectFilled(ImVec2(0, 0), ds, IM_COL32(0, 0, 0, 255));
    if (p >= 1.0f || !from) {
        background_layer(dl, t, 1.0f);
    } else {
        // The change between the two (Harry: "a blur and fade effect"): the old picture blurs as it fades, the new
        // one comes in blurred and sharpens -- blurred both ways at the middle.
        background_layer(dl, from_blur ? from_blur : from, 1.0f - p);
        background_layer(dl, from, 1.0f - std::min(1.0f, p * 2.0f));
        background_layer(dl, t_blur ? t_blur : t, p);
        background_layer(dl, t, std::max(0.0f, p * 2.0f - 1.0f));
    }
    // (and a little more at the top and bottom, where the title and the buttons sit)
    dl->AddRectFilledMultiColor(ImVec2(0, 0), ImVec2(ds.x, ds.y * 0.25f), IM_COL32(0, 0, 0, 140), IM_COL32(0, 0, 0, 140), IM_COL32(0, 0, 0, 0),
                                IM_COL32(0, 0, 0, 0));
    dl->AddRectFilledMultiColor(ImVec2(0, ds.y * 0.8f), ds, IM_COL32(0, 0, 0, 0), IM_COL32(0, 0, 0, 0), IM_COL32(0, 0, 0, 150),
                                IM_COL32(0, 0, 0, 150));
}

// ---------------------------------------------------------------- controls page
// "Set" / "+": the next key, mouse button or gamepad button pressed becomes the binding.
constexpr Uint64 kCaptureMs = 5000;  // a binding capture waits this long for an input, then gives up
struct Capture {
    int player = -1, action = -1;
    bool append = false;
    Uint64 since = 0;  // ignore the click that started it
} g_cap;
// The capture button's text while it waits: what to press, and the seconds left.
std::string capture_prompt(const char* what) {
    const Uint64 waited = SDL_GetTicks() - g_cap.since;
    const int left = int((kCaptureMs - std::min(waited, kCaptureMs) + 999) / 1000);
    return std::string(what) + " (" + std::to_string(left) + " s)";
}
std::vector<SDL_Gamepad*> g_pads;
bool g_start_calibration = false;  // (Controls: Calibrate Player 1/2 was confirmed: the game starts on Gun Adjustment)
// "Detect": the next trigger pull or button press, on any gun, mouse or gamepad, picks that player's device.
struct Detect {
    int player = -1;
    Uint64 since = 0;  // ignore the click that started it; give up after 15 s
    bool pad_only = false;  // the Gamepad row's Detect: a gamepad button picks the gamepad, the aim device stays
} g_detect;
std::vector<SDL_Joystick*> g_joys;  // joysticks that aren't gamepads (their button events, for binding)

std::string pretty(const std::string& tok) {
    const size_t c = tok.find(':');
    if (c == std::string::npos) return tok;
    const std::string k = tok.substr(0, c), n = tok.substr(c + 1);
    if (k == "key") return n;
    if (k == "sc") {  // the key's label on this layout (AZERTY shows "A" for the key a QWERTY "Q" sits on)
        SDL_Scancode sc = n.size() > 1 && n[0] == '#' ? SDL_Scancode(std::atoi(n.c_str() + 1)) : SDL_GetScancodeFromName(n.c_str());
        const char* label = SDL_GetKeyName(SDL_GetKeyFromScancode(sc, SDL_KMOD_NONE, false));
        return label && *label ? std::string(label) : n;
    }
    if (k == "mouse") return std::string(TR("Mouse")) + " " + n;
    if (k == "pad") return std::string(TR("Pad")) + " " + n;
    if (k == "joy") return std::string(TR("Gun button")) + " " + n;
    return tok;
}
std::string pretty_list(const std::string& s) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (!out.empty()) out += ", ";
        out += pretty(s.substr(i, j - i));
        i = j + 1;
    }
    return out.empty() ? TR("(none)") : out;
}
std::string key_of(int p, const char* what) { return "p" + std::to_string(p + 1) + "_" + what; }
// A player's buttons on the Controls page: the game's six (io::input::kActions), then 6, Recenter -- the crosshair
// back to the middle, for Aim with "Gamepad (motion)" (Harry), a control of this program's own.
const char* action_key(int a) { return a == 6 ? "recenter" : io::input::kActions[a]; }
const char* action_label(int a) { return a == 6 ? TR("Recenter crosshair") : TR(io::input::kActionLabels[a]); }

// An input event while capturing -> the binding text (empty: not a bindable input).
std::string captured(const SDL_Event& e) {
    switch (e.type) {
        case SDL_EVENT_KEY_DOWN: {
            // Saved by the key's place, so it works whatever the layout (AZERTY: issue #4). A name with a
            // comma or colon would break the binding list, so those keys are saved by number.
            const char* n = SDL_GetScancodeName(e.key.scancode);
            if (e.key.scancode == SDL_SCANCODE_UNKNOWN) return "";
            if (!n || !*n || std::strpbrk(n, ",:")) return "sc:#" + std::to_string(int(e.key.scancode));
            return std::string("sc:") + n;
        }
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            switch (e.button.button) {
                case SDL_BUTTON_LEFT: return "mouse:left";
                case SDL_BUTTON_RIGHT: return "mouse:right";
                case SDL_BUTTON_MIDDLE: return "mouse:middle";
                case SDL_BUTTON_X1: return "mouse:x1";
                case SDL_BUTTON_X2: return "mouse:x2";
                default: return "";
            }
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
            return std::string("pad:") + SDL_GetGamepadStringForButton(SDL_GamepadButton(e.gbutton.button));
        case SDL_EVENT_JOYSTICK_BUTTON_DOWN:  // a lightgun's side buttons (AimTrak: a joystick that isn't a gamepad)
            return SDL_IsGamepad(e.jbutton.which) ? "" : "joy:" + std::to_string(int(e.jbutton.button) + 1);
        case SDL_EVENT_GAMEPAD_AXIS_MOTION:
            if (e.gaxis.value > 20000 && e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER) return "pad:lefttrigger";
            if (e.gaxis.value > 20000 && e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) return "pad:righttrigger";
            return "";
        default: return "";
    }
}

// Capture targets with player 2: the cabinet buttons (Controls page) and 3, the fast-forward key (Cheats).
const char* cabinet_key(int c) { return c == 0 ? "test" : c == 1 ? "service" : c == 2 ? "pause" : c == 4 ? "service2" : "fast_forward"; }

// One player's controls (aim device, gamepad, button bindings), saved as that player's settings.
// (Also the Netplay lobby's "Your controls": Player 1's, whichever side this PC plays.)
// Swap the two players' controls (issue #9): one player can play solo as Player 2 (G, rescuing Lisa), as on the
// cabinet with gun 2, without binding everything again.
void swap_player_controls();
// (lobby: the Netplay lobby's "Your controls", where Swap Player Controls takes Reset to defaults' place -- Harry.)
// The aim devices to offer, looked for again every 3 s (devices come and go), and whether the raw ones can be read.
// On Linux each look opens every /dev/input/event* node three times, and closing one waits on the kernel: with
// many nodes that is a long stop, so after the first look the rest run on a thread of their own and the page
// goes on with the last list (issue #44, Batocera: the Controls page "starting to lag very heavily").
struct DeviceScan {
    std::vector<io::input::Device> devices;
    bool raw_ok = true;
};
const DeviceScan& device_scan() {
    static DeviceScan cur;
    static Uint64 scanned = 0;
    const auto look = [] {
        DeviceScan s;
        s.devices = io::input::aim_devices();
        io::input::raw_device_names(&s.raw_ok);
        return s;
    };
    const Uint64 now = SDL_GetTicks();
#ifdef __linux__
    static std::future<DeviceScan> pending;
    if (!scanned) {
        cur = look();
        scanned = SDL_GetTicks();
    } else if (pending.valid()) {
        if (pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready) cur = pending.get(), scanned = SDL_GetTicks();
    } else if (now - scanned > 3000) {
        pending = std::async(std::launch::async, look);
    }
#else
    if (!scanned || now - scanned > 3000) {
        cur = look();
        scanned = SDL_GetTicks();
    }
#endif
    return cur;
}

void player_controls(int p, const char* title, float label_w, bool lobby = false) {
    const std::vector<io::input::Device>& devices = device_scan().devices;
    {
        ImGui::Spacing();
        ImGui::SeparatorText(title);
        ImGui::PushID(p);
        // Aim device
        const std::string aim = settings::get(key_of(p, "aim").c_str());
        std::string aim_label = aim;
        for (const auto& d : devices)
            if (d.id == aim) aim_label = TR(d.label.c_str());
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(TR("Aim with"));
        ImGui::SameLine(label_w);
        const float dw = ImGui::CalcTextSize(TR("Detect")).x + ImGui::GetStyle().FramePadding.x * 2;
        const bool detecting = g_detect.player == p && !g_detect.pad_only;
        if (detecting) {
            // A trigger pull (or any button) on a gun or mouse read on its own picks it; a gamepad button picks
            // that gamepad (handled with the events).
            if (SDL_GetTicks() - g_detect.since > 250)
                for (const auto& d : devices)
                    if (d.id.rfind("raw:", 0) == 0 && io::input::take_raw_press(d.id) >= 0) {
                        settings::set(key_of(p, "aim").c_str(), d.id);
                        g_detect.player = -1;
                        break;
                    }
            if (SDL_GetTicks() - g_detect.since > 15000) g_detect.player = -1;
            ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
            ImGui::Button(TR("Pull the trigger or press a button on this player's gun or controller... (Esc cancels)"),
                          ImVec2(ImGui::GetContentRegionAvail().x, 0));
            ImGui::PopStyleVar();
        } else {
            ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - dw - ImGui::GetStyle().ItemSpacing.x);
            if (ImGui::BeginCombo("##aim", aim_label.c_str())) {
                for (const auto& d : devices)
                    if (ImGui::Selectable(TR(d.label.c_str()), d.id == aim)) settings::set(key_of(p, "aim").c_str(), d.id);
                ImGui::EndCombo();
            }
            ImGui::SameLine();
            if (ImGui::Button(TR("Detect"), ImVec2(dw, 0))) {
                g_detect = {p, SDL_GetTicks(), false};
                g_cap.player = -1;
                for (const auto& d : devices)  // (forget presses from before)
                    if (d.id.rfind("raw:", 0) == 0) io::input::take_raw_press(d.id);
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                tooltip(TR("Pick this player's gun or controller by pressing a button on it, instead of finding it in the list."));
        }
        // Gamepad slot
        const std::string pad = settings::get(key_of(p, "pad").c_str());
        auto pad_label = [](int slot) {
            std::string l = std::string(TR("Gamepad")) + " " + std::to_string(slot);
            if (slot >= 1 && slot <= int(g_pads.size())) l += std::string(" - ") + SDL_GetGamepadName(g_pads[size_t(slot - 1)]);
            else l += std::string(" ") + TR("(not connected)");
            return l;
        };
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(TR("Gamepad"));
        ImGui::SameLine(label_w);
        if (g_detect.player == p && g_detect.pad_only) {
            if (SDL_GetTicks() - g_detect.since > 15000) g_detect.player = -1;
            ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
            ImGui::Button(TR("Press a button on this player's controller... (Esc cancels)"), ImVec2(ImGui::GetContentRegionAvail().x, 0));
            ImGui::PopStyleVar();
        } else {
            ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - dw - ImGui::GetStyle().ItemSpacing.x);
            if (ImGui::BeginCombo("##pad", pad_label(std::atoi(pad.c_str())).c_str())) {
                for (int s = 1; s <= 4; ++s)
                    if (ImGui::Selectable(pad_label(s).c_str(), std::atoi(pad.c_str()) == s))
                        settings::set(key_of(p, "pad").c_str(), std::to_string(s));
                ImGui::EndCombo();
            }
            ImGui::SameLine();
            ImGui::PushID("padDetect");
            if (ImGui::Button(TR("Detect"), ImVec2(dw, 0))) {
                g_detect = {p, SDL_GetTicks(), true};
                g_cap.player = -1;
            }
            ImGui::PopID();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                tooltip(TR("Pick this player's controller by pressing a button on it, instead of finding it in the list."));
        }
        // A gun that is also a joystick (AimTrak): its buttons go with its mouse, found by its USB ids.
        if (const std::string joy = io::input::paired_joystick(aim); !joy.empty()) {
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(TR("Gun buttons"));
            ImGui::SameLine(label_w);
            ImGui::TextDisabled(TR("%s (with this gun: bind its buttons below)"), joy.c_str());
        }
        // Buttons
        for (int a = 0; a < 7; ++a) {
            if (a == 2 || a == 3) continue;  // pedal, change weapon: Virtua Cop 3 only (HOTD3's gun has neither)
            if (a == 6 && aim != "pad_motion") continue;  // Recenter: only with motion aiming
            ImGui::PushID(a);
            const std::string k = key_of(p, action_key(a));
            const bool cap = g_cap.player == p && g_cap.action == a;
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(action_label(a));
            ImGui::SameLine(label_w);
            const float bw = ImGui::CalcTextSize(TR("Clear")).x + ImGui::GetStyle().FramePadding.x * 2;
            const float tw = ImGui::GetContentRegionAvail().x - 3 * (bw + ImGui::GetStyle().ItemSpacing.x);
            ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
            ImGui::Button(cap ? capture_prompt(TR("Press a key, mouse or gamepad button...")).c_str() : pretty_list(settings::get(k.c_str())).c_str(),
                          ImVec2(tw, 0));
            ImGui::PopStyleVar();
            if (!cap && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) tooltip("%s", pretty_list(settings::get(k.c_str())).c_str());
            ImGui::SameLine();
            if (ImGui::Button(TR("Set"), ImVec2(bw, 0))) { g_cap = {p, a, false, SDL_GetTicks()}; io::input::take_raw_press(aim); }
            ImGui::SameLine();
            if (ImGui::Button("+", ImVec2(bw, 0))) { g_cap = {p, a, true, SDL_GetTicks()}; io::input::take_raw_press(aim); }
            ImGui::SameLine();
            if (ImGui::Button(TR("Clear"), ImVec2(bw, 0))) settings::set(k.c_str(), "");
            ImGui::PopID();
        }
        if (lobby) {
            if (ImGui::Button(TR("Swap Player Controls"))) swap_player_controls();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                tooltip(TR("Swap all controls between Player 1 and Player 2.\nUse this if you want to easily swap between players."));
        } else if (ImGui::Button(TR("Reset to defaults"))) {
            for (int a = 0; a < 6; ++a) settings::set(key_of(p, io::input::kActions[a]).c_str(), io::input::default_binding(p, io::input::kActions[a]));
            settings::set(key_of(p, "recenter").c_str(), "pad:rightstick");
            settings::set(key_of(p, "aim").c_str(), p == 0 ? "mouse" : "pad_left");
            settings::set(key_of(p, "pad").c_str(), p == 0 ? "1" : "2");
        }
        ImGui::PopID();
    }
}

// Custom Board ID text: the two lines under the SEGA and WOW logos, in place of the board's own (empty: as the arcade).
void board_id_rows(float label_w) {
    static const char* const keys[2] = {"board_id_line1", "board_id_line2"};
    static const char* const hints[2] = {TRN("MAIN  BD ID (the board's own)"), TRN("MEDIA BD ID (the board's own)")};
    for (int i = 0; i < 2; ++i) {
        ImGui::PushID(keys[i]);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(i == 0 ? TR("Custom Board ID text") : "");
        if (i == 0 && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
            tooltip(TR("Your own text for the two Board ID lines. Leave a line empty to keep the board's own."));
        ImGui::SameLine(label_w);
        char buf[41] = {};
        const std::string v = settings::get(keys[i]);
        std::snprintf(buf, sizeof buf, "%s", v.c_str());
        ImGui::SetNextItemWidth(-1);
        if (ImGui::InputTextWithHint("##text", TR(hints[i]), buf, sizeof buf)) settings::set(keys[i], buf);
        ImGui::PopID();
    }
}

void swap_player_controls() {
    for (const char* k : {"aim", "pad", "trigger", "reload", "pedal", "change", "start", "coin"}) {
        const std::string k1 = key_of(0, k), k2 = key_of(1, k);
        const std::string v1 = settings::get(k1.c_str()), v2 = settings::get(k2.c_str());
        settings::set(k1.c_str(), v2);
        settings::set(k2.c_str(), v1);
    }
    g_cap.player = -1;
    g_detect.player = -1;
}

void controls_page(float label_w) {
    // Controller API (Windows), gamepad aim speed, ...
    for (const auto& o : settings::options()) {
        if (std::strcmp(o.section, "Controls") || o.choices.empty()) continue;
        ImGui::PushID(o.key);
        const std::string cur = settings::get(o.key);
        const char* lab = cur.c_str();
        for (const auto& c : o.choices)
            if (cur == c.value) lab = TR(c.label);
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(TR(o.label));
        ImGui::SameLine(label_w);
        ImGui::SetNextItemWidth(-1);
        if (ImGui::BeginCombo("##opt", lab)) {
            for (const auto& c : o.choices)
                if (ImGui::Selectable(TR(c.label), cur == c.value)) settings::set(o.key, c.value);
            ImGui::EndCombo();
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) tooltip("%s", TR(o.help));
        ImGui::PopID();
    }
    // Swap the two players' controls (issue #9): one player can play solo as Player 2 (G, rescuing Lisa), as on
    // the cabinet with gun 2, without binding everything again.
    ImGui::Spacing();
    if (ImGui::Button(TR("Swap Player Controls"))) swap_player_controls();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
        tooltip(TR("Swap all controls between Player 1 and Player 2.\nUse this if you want to easily swap between players."));
    for (int p = 0; p < 2; ++p) player_controls(p, p == 0 ? TR("Player 1") : TR("Player 2"), label_w);
    // Gun calibration back to the default (the one set at the first start, for both guns), after asking.
    ImGui::Spacing();
    ImGui::SeparatorText(TR("Aim calibration"));
    // Per player: Calibrate (the game opens on that gun's GUN ADJUSTMENT in the Test Menu, hooks.cpp gun_adjust_boot,
    // and comes back here when it's done) and Reset to Default, each after asking. A gamepad can't be calibrated:
    // its player is told so instead (and its gun adjustment is kept at the default, io/baseboard.cpp).
    static int calib_msg = 0;     // 1 reset, 2 failed
    static int calib_player = 0;  // 1 or 2
    for (int p = 1; p <= 2; ++p) {  // (the Calibrate buttons, then the Reset ones below them: Harry)
        if (p == 2) ImGui::SameLine();
        if (ImGui::Button(p == 1 ? TR("Calibrate Player 1") : TR("Calibrate Player 2"))) {
            calib_player = p;
            const bool pad = settings::get(key_of(p - 1, "aim").c_str()).rfind("pad", 0) == 0;
            ImGui::OpenPopup(pad ? TR("Can't calibrate a gamepad") : TR("Calibrate aim?"));
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
            tooltip(TR("Opens the game on its Gun Adjustment screen for this player. Shoot the marks it shows, and the launcher comes back when you're done."));
    }
    for (int p = 1; p <= 2; ++p) {
        if (p == 2) ImGui::SameLine();
        if (ImGui::Button(p == 1 ? TR("Reset Player 1 to Default") : TR("Reset Player 2 to Default"))) {
            calib_player = p;
            calib_msg = 0;
            ImGui::OpenPopup(TR("Reset aim calibration?"));
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
            tooltip(TR("Puts this player's aim calibration (the game's Gun Adjustment) back to this port's default."));
    }
    if (calib_msg) {
        ImGui::SameLine();
        if (calib_msg == 1) ImGui::TextUnformatted(calib_player == 2 ? TR("Player 2's calibration reset to default.") : TR("Player 1's calibration reset to default."));
        else ImGui::TextDisabled(TR("Couldn't save the calibration (is the game folder writable?)."));
    }
    if (ImGui::BeginPopupModal(TR("Reset aim calibration?"), nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
        ImGui::TextUnformatted(calib_player == 2 ? TR("Would you like to reset the aim calibration for Player 2 to default?")
                                                 : TR("Would you like to reset the aim calibration for Player 1 to default?"));
        ImGui::Spacing();
        if (ImGui::Button(TR("Yes"), ImVec2(120, 0))) {
            calib_msg = io::baseboard::reset_gun_adjustment(calib_player - 1) ? 1 : 2;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button(TR("No"), ImVec2(120, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (ImGui::BeginPopupModal(TR("Calibrate aim?"), nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
        ImGui::TextUnformatted(calib_player == 2 ? TR("Calibrate the aim for Player 2?") : TR("Calibrate the aim for Player 1?"));
        ImGui::TextUnformatted(TR("This will open the game on its calibration screen."));
        ImGui::Spacing();
        if (ImGui::Button(TR("Yes"), ImVec2(120, 0))) {
            platform::set_env("HOTD3_TEST_MODE", "1");
            platform::set_env("HOTD3_GUN_ADJUST", calib_player == 2 ? "2" : "1");
            g_start_calibration = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button(TR("No"), ImVec2(120, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    if (ImGui::BeginPopupModal(TR("Can't calibrate a gamepad"), nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
        ImGui::TextUnformatted(calib_player == 2 ? TR("Player 2 has their aiming device set to a gamepad.")
                                                 : TR("Player 1 has their aiming device set to a gamepad."));
        ImGui::TextUnformatted(TR("You cannot calibrate a gamepad controller."));
        ImGui::Spacing();
        if (ImGui::Button(TR("OK"), ImVec2(120, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    // Cabinet buttons
    ImGui::Spacing();
    ImGui::SeparatorText(TR("Cabinet"));
    for (const int c : {0, 1, 2}) {  // (player 2's SERVICE, 4, is gone: Harry, "its non functional")
        const char* k = cabinet_key(c);
        ImGui::PushID(k);
        const bool cap = g_cap.player == 2 && g_cap.action == c;
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(c == 0 ? TR("Test (operator menu)") : c == 1 ? TR("Service") : TR("Pause menu"));
        if (c == 4 && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
            tooltip(TR("Player 2's SERVICE button: a credit on player 2's side with Individual coin chutes."));
        ImGui::SameLine(label_w);
        const float bw = ImGui::CalcTextSize(TR("Clear")).x + ImGui::GetStyle().FramePadding.x * 2;
        const float tw = ImGui::GetContentRegionAvail().x - 3 * (bw + ImGui::GetStyle().ItemSpacing.x);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
        ImGui::Button(cap ? capture_prompt(TR("Press a key, mouse or gamepad button...")).c_str() : pretty_list(settings::get(k)).c_str(), ImVec2(tw, 0));
        ImGui::PopStyleVar();
        ImGui::SameLine();
        if (ImGui::Button(TR("Set"), ImVec2(bw, 0))) g_cap = {2, c, false, SDL_GetTicks()};
        ImGui::SameLine();
        if (ImGui::Button("+", ImVec2(bw, 0))) g_cap = {2, c, true, SDL_GetTicks()};
        ImGui::SameLine();
        if (c != 2) {
            if (ImGui::Button(TR("Clear"), ImVec2(bw, 0))) settings::set(k, "");
        } else if (ImGui::Button(TR("Default"), ImVec2(bw, 0))) {  // (back to Esc and the guide button)
            for (const auto& o : settings::options())
                if (!std::strcmp(o.key, "pause")) settings::set(k, o.def);
        }
        ImGui::PopID();
    }
    ImGui::Spacing();
    ImGui::TextWrapped(TR("Mouse buttons are the buttons of the player's aim device (the system mouse, or the chosen "
                       "mouse / lightgun). Pad buttons are the player's gamepad. F2 / F1: test / service. Pause menu: "
                       "Esc or the gamepad's guide button by default (any gamepad)."));
#ifdef _WIN32
    ImGui::TextWrapped(TR("Separate mice, lightguns and Wiimotes: Windows moves its cursor with every mouse, so give each "
                       "player their own device instead of pairing one with \"System mouse\". Wiimote support on Windows "
                       "is experimental: pair them with Windows over Bluetooth first."));
#endif
    const bool raw_ok = device_scan().raw_ok;
    if (!raw_ok)
        ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f),
                           TR("Individual mice and lightguns can't be read: add yourself to the 'input' group\n"
                           "(sudo usermod -aG input $USER), then log out and back in."));
}

// ---------------------------------------------------------------- game files page
std::mutex g_pick_m;
std::string g_picked[6];  // set by the file dialog callbacks (any thread): zip, chd, install folder, crosshair P1/P2, net boot .bin

void SDLCALL on_pick(void* which, const char* const* list, int);

// Display: the game's four gun marks as pictures under the Gun mark setting (player 1, player 2, the
// reload mark), each a button that picks it. Harry: "the option to change crosshair ... including an
// image preview". Nothing shown until the game is installed (the pictures come from its files).
void gunmark_previews(float label_w) {
    if (!g_art.gunmark[2][0]) return;
    const std::string cur = settings::get("gunmark_style");
    const bool locked = settings::overridden("gunmark_style");
    const bool custom = !settings::get("crosshair_image_p1").empty() && !settings::get("crosshair_image_p2").empty();
    static const char* kNames[4] = {TRN("Wheel"), TRN("Star"), TRN("Ring"), TRN("Brackets")};
    const ImGuiStyle& st = ImGui::GetStyle();
    const float avail = ImGui::GetContentRegionAvail().x - label_w;
    const float cell = std::max(60.0f, (avail - 3 * st.ItemSpacing.x) / 4);
    const float img = std::min(48.0f, (cell - 2 * st.FramePadding.x - 2 * 2.0f) / 3);  // three pictures a button
    ImGui::BeginDisabled(locked || custom);
    for (int s = 0; s < 4; ++s) {
        ImGui::PushID(s);
        if (s) ImGui::SameLine();
        else ImGui::SetCursorPosX(label_w);
        const bool sel = cur == std::string(1, char('a' + s));
        ImGui::BeginGroup();
        const ImVec2 p0 = ImGui::GetCursorScreenPos();
        const ImVec2 size(cell, img + 2 * st.FramePadding.y + ImGui::GetTextLineHeightWithSpacing());
        if (ImGui::Selectable("##gm", sel, 0, size)) settings::set("gunmark_style", std::string(1, char('a' + s)));
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort))
            tooltip(custom ? TR("A custom crosshair image is set for both players: it's used in place of the gun marks.")
                           : TR("%s: player 1, player 2, and the reload mark."), TR(kNames[s]));
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float x0 = p0.x + (cell - 3 * img - 2 * 2.0f) / 2;
        for (int k = 0; k < 3; ++k)
            if (SDL_Texture* t = g_art.gunmark[s][k])
                dl->AddImage(ImTextureID(intptr_t(t)), ImVec2(x0 + k * (img + 2.0f), p0.y + st.FramePadding.y),
                             ImVec2(x0 + k * (img + 2.0f) + img, p0.y + st.FramePadding.y + img));
        const ImVec2 ts = ImGui::CalcTextSize(kNames[s]);
        dl->AddText(ImVec2(p0.x + (cell - ts.x) / 2, p0.y + st.FramePadding.y + img + 2.0f),
                    ImGui::GetColorU32(sel ? ImGuiCol_Text : ImGuiCol_TextDisabled), kNames[s]);
        ImGui::EndGroup();
        ImGui::PopID();
    }
    ImGui::EndDisabled();
}

// The crosshair image rows of the Display section (a file per player; empty: the built-in crosshair).
void crosshair_image_rows(SDL_Window* win, float label_w) {
    static const SDL_DialogFileFilter kImages[] = {{"Images", "png;bmp;tga;jpg;jpeg;gif"}, {"All files", "*"}};
    for (int p = 0; p < 2; ++p) {
        const char* key = p == 0 ? "crosshair_image_p1" : "crosshair_image_p2";
        {
            std::lock_guard lk(g_pick_m);
            if (!g_picked[3 + p].empty()) {
                settings::set(key, g_picked[3 + p]);
                g_picked[3 + p].clear();
            }
        }
        const std::string cur = settings::get(key);
        const bool locked = settings::overridden(key);
        ImGui::PushID(p);
        ImGui::AlignTextToFramePadding();
        ImGui::Text(TR("Crosshair image P%d"), p + 1);
        const char* help = TR("An image (PNG, BMP, TGA, JPG or GIF) drawn as this player's crosshair, centred on the aim. "
                           "One larger than the crosshair size is scaled down to fit (Crosshair size sets how big); a "
                           "smaller one is drawn pixel for pixel. Transparent parts stay see-through. Default: the built-in "
                           "crosshair (red for player 1, blue for player 2).");
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) tooltip("%s", help);
        ImGui::SameLine(label_w);
        const float bw = ImGui::CalcTextSize(TR("Browse...")).x + ImGui::GetStyle().FramePadding.x * 2;
        const float cw = ImGui::CalcTextSize(TR("Default")).x + ImGui::GetStyle().FramePadding.x * 2;
        std::string shown = TR("Built-in");
        if (!cur.empty()) {
            shown = std::filesystem::path(cur).filename().string();
            int w = 0, h = 0;
            shown += hotd3::gpu::crosshair::probe(cur.c_str(), w, h) ? " (" + std::to_string(w) + "x" + std::to_string(h) + ")"
                                                         : std::string(" ") + TR("(can't be read: built-in is used)");
        }
        ImGui::BeginDisabled(locked);
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - bw - cw - 2 * ImGui::GetStyle().ItemSpacing.x);
        char buf[512];
        std::snprintf(buf, sizeof buf, "%s", shown.c_str());
        ImGui::InputText("##img", buf, sizeof buf, ImGuiInputTextFlags_ReadOnly);
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) tooltip("%s", cur.empty() ? help : cur.c_str());
        ImGui::SameLine();
        if (ImGui::Button(TR("Browse..."), ImVec2(bw, 0)))
            SDL_ShowOpenFileDialog(on_pick, reinterpret_cast<void*>(intptr_t(3 + p)), win, kImages, 2, nullptr, false);
        ImGui::SameLine();
        ImGui::BeginDisabled(cur.empty());  // (already the built-in crosshair)
        if (ImGui::Button(TR("Default"), ImVec2(cw, 0))) settings::set(key, "");
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        ImGui::PopID();
    }
}
install::Files g_files;
// The bottom row with a controller: the D-pad steps GitHub page <-> Quit <-> PLAY outright (the D-pad's own moves
// stopped at GitHub page -- Harry: "itll go down to the GitHub page button but it wont go to the PLAY or Quit buttons").
int g_foot_focus = 0;  // focus next frame: 1 GitHub page, 2 Quit, 3 PLAY
// From the settings, only PLAY can be reached: GitHub page and Quit take the D-pad only once it is on the bottom row
// (down from the settings went to GitHub page, even for a frame -- Harry).
bool g_foot_row = false, g_gh_focused = false;
bool g_typing = false;  // a text box is being typed in (the controller is the on-screen keyboard's)
bool pad_right() { return ImGui::IsKeyPressed(ImGuiKey_GamepadDpadRight, false) || ImGui::IsKeyPressed(ImGuiKey_GamepadLStickRight, false); }
bool pad_left() { return ImGui::IsKeyPressed(ImGuiKey_GamepadDpadLeft, false) || ImGui::IsKeyPressed(ImGuiKey_GamepadLStickLeft, false); }
bool g_press_main = false;  // (testing: HOTD3_LAUNCHER_AUTOINSTALL presses the main button)
// An install finished in this session: show the Settings tab once and say the game is ready, so
// players can set things up before the first start (the install doesn't start the game).
bool g_just_installed = false, g_show_settings = false;
bool g_files_init = false;
bool g_location_failed = false;  // the chosen install folder couldn't be written

// Make `dir` the data folder ("" = default): settings.ini, the game folder and the log go there.
void apply_location(const std::string& dir) {
    g_location_failed = !settings::relocate(dir);
    install::use_location(install::location());
    if (g_location_failed) return;
    log::move_to(install::location());
    settings::tidy_default_folder();
}

void SDLCALL on_pick(void* which, const char* const* list, int) {
    if (!list || !list[0]) return;
    std::lock_guard lk(g_pick_m);
    g_picked[reinterpret_cast<intptr_t>(which)] = list[0];
}

bool have_files() { return !g_files.netboot.empty() || (!g_files.pic.empty() && !g_files.chd.empty()); }

void game_files_page(SDL_Window* win, float label_w) {
    if (!g_files_init) {
        g_files = install::find();
        g_files_init = true;
    }
    {
        std::lock_guard lk(g_pick_m);
        if (!g_picked[0].empty()) g_files.pic = std::move(g_picked[0]), g_picked[0].clear();
        if (!g_picked[1].empty()) g_files.chd = std::move(g_picked[1]), g_picked[1].clear();
        if (!g_picked[5].empty()) g_files.netboot = std::move(g_picked[5]), g_picked[5].clear();
        if (!g_picked[2].empty()) {
            apply_location(g_picked[2]);  // everything goes there (portable)
            g_picked[2].clear();
        }
    }
    install::Progress& pr = install::progress();
    std::string why;
    const bool ok = pr.state != 1 && install::installed(&why);
    ImGui::Spacing();
    if (ok) ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.4f, 1.0f), TR("Game files installed and verified."));
    else ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), "%s.", why.empty() ? TR("Installing") : why.c_str());
    ImGui::Spacing();
    ImGui::TextWrapped(TR("%s needs your own dump of the game, in either format: the MAME set (%s with the "
                       "security chip data %s, and the GD-ROM image %s, both checked by SHA-1), or the "
                       "decrypted net boot image (.bin). The game is then unpacked (about 1 GB)."),
                       game::kTitle, game::kMameZip, game::kPicName, game::kChdName);
    ImGui::Spacing();
    ImGui::TextWrapped(TR("Place them next to the program or in its roms folder (also as roms/%s/%s), "
                       "or pick them below:"), game::kMameName, game::kChdName);
    ImGui::TextDisabled("%s", install::roms_dir().c_str());
    ImGui::SameLine();
    if (ImGui::SmallButton(TR("Open folder"))) SDL_OpenURL(("file://" + install::roms_dir()).c_str());
    ImGui::SameLine();
    if (ImGui::SmallButton(TR("Look again"))) g_files = install::find();
    ImGui::Spacing();
    static const SDL_DialogFileFilter kZip[] = {{"hotd3 zip or PIC data", "zip;data"}, {"All files", "*"}};
    static const SDL_DialogFileFilter kChd[] = {{"GD-ROM image (CHD)", "chd"}, {"All files", "*"}};
    static const SDL_DialogFileFilter kBin[] = {{"Net boot image", "bin"}, {"All files", "*"}};
    static const int kSlots[] = {0, 1, 5};  // picker slots (g_picked)
    for (int i : kSlots) {
        ImGui::PushID(i);
        std::string& path = i == 0 ? g_files.pic : i == 1 ? g_files.chd : g_files.netboot;
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(i == 0 ? game::kMameZip : i == 1 ? game::kChdName : TR("or net boot .bin"));
        ImGui::SameLine(label_w);
        const float bw = ImGui::CalcTextSize(TR("Browse...")).x + ImGui::GetStyle().FramePadding.x * 2;
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - bw - ImGui::GetStyle().ItemSpacing.x);
        char buf[1024];
        std::snprintf(buf, sizeof buf, "%s", path.c_str());
        if (ImGui::InputText("##path", buf, sizeof buf)) path = buf;
        ImGui::SameLine();
        if (ImGui::Button(TR("Browse..."), ImVec2(bw, 0)))
            SDL_ShowOpenFileDialog(on_pick, reinterpret_cast<void*>(intptr_t(i)), win, i == 0 ? kZip : i == 1 ? kChd : kBin, 2,
                                   install::roms_dir().c_str(), false);
        ImGui::PopID();
    }
    // Install location
    {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(TR("Install to"));
        ImGui::SameLine(label_w);
        const float bw = ImGui::CalcTextSize(TR("Browse...")).x + ImGui::GetStyle().FramePadding.x * 2;
        const float dw = ImGui::CalcTextSize(TR("Default")).x + ImGui::GetStyle().FramePadding.x * 2;
        ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - bw - dw - 2 * ImGui::GetStyle().ItemSpacing.x);
        // A typed folder applies when the field is left (Enter, Tab or a click elsewhere); while it
        // is being edited it isn't refreshed from the setting (it used to snap back unless Enter was
        // pressed).
        static char buf[1024];
        static bool editing = false;
        if (!editing) std::snprintf(buf, sizeof buf, "%s", install::location().c_str());
        ImGui::BeginDisabled(pr.state == 1);
        ImGui::InputText("##loc", buf, sizeof buf);
        ImGui::EndDisabled();
        editing = ImGui::IsItemActive();
        if (ImGui::IsItemDeactivatedAfterEdit() && std::string(buf) != install::location()) {
            apply_location(buf);  // everything goes there (portable)
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
            tooltip(TR("Where everything goes: the game files (about 1 GB, with saves and shader caches),\n"
                              "settings.ini and hotd3.log. A folder of your own keeps it all together (portable);\n"
                              "Default (Windows) is the program's own folder. After changing it, press INSTALL (or move the\n"
                              "work folder over)."));
        ImGui::SameLine();
        if (ImGui::Button(TR("Browse...##loc"), ImVec2(bw, 0)) && pr.state != 1)
            SDL_ShowOpenFolderDialog(on_pick, reinterpret_cast<void*>(intptr_t(2)), win, install::location().c_str(), false);
        ImGui::SameLine();
        if (ImGui::Button(TR("Default"), ImVec2(dw, 0)) && pr.state != 1) {
            apply_location("");
        }
        if (g_location_failed)
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), TR("Can't write to that folder: pick one you can write to."));
    }
    ImGui::Spacing();
    // Installing starts from the INSTALL button below; here only a reinstall.
    const bool busy = pr.state == 1;
    if (ok) {
        ImGui::BeginDisabled(busy || !have_files());
        if (ImGui::Button(TR("Reinstall"), ImVec2(ImGui::CalcTextSize(TR("Reinstall")).x * 2, 0))) {
            settings::save();  // keep the chosen install folder even if the launcher is closed afterwards
            install::start(g_files);
        }
        ImGui::EndDisabled();
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort))
            tooltip(TR("Install the game files again from the files above."));
    } else if (!busy && pr.state != 3) {
        ImGui::TextDisabled(!have_files() ? TR("Pick the MAME set files or a net boot image, then press INSTALL.")
                                                                       : TR("Press INSTALL below."));
    }
    if (pr.state != 0) {
        std::string msg;
        {
            std::lock_guard lk(pr.m);
            msg = pr.message;
        }
        if (ok) ImGui::SameLine();
        ImGui::ProgressBar(pr.fraction, ImVec2(-1, 0), pr.state == 1 ? nullptr : (pr.state == 2 ? TR("Done") : TR("Failed")));
        if (pr.state == 3) ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.4f, 1.0f), "%s", msg.c_str());
        else ImGui::TextDisabled("%s", msg.c_str());
    }
}

// The window and taskbar icon: the red III from the player's own title files (read at run time, never bundled;
// Harry: "use the red III ... as the window and taskbar icon"), untouched but for being stood the right way up
// and set on a square. Without the game files installed: no icon of ours (the system's default).
SDL_Surface* g_icon = nullptr;
bool g_icon_tried = false;
constexpr const char* kIcoName = "HouseOfTheDead3-recomp.ico";
// An .ico of `src` at 256, 48, 32 and 16 pixels: uncompressed 32-bit images (every Windows reads them).
bool write_ico(SDL_Surface* src, const char* path) {
    static const int sizes[] = {256, 48, 32, 16};
    std::vector<std::vector<uint8_t>> imgs;
    for (int sz : sizes) {
        SDL_Surface* sc = SDL_ScaleSurface(src, sz, sz, SDL_SCALEMODE_LINEAR);
        SDL_Surface* c = sc ? SDL_ConvertSurface(sc, SDL_PIXELFORMAT_BGRA32) : nullptr;  // (bytes B,G,R,A)
        if (sc) SDL_DestroySurface(sc);
        if (!c) return false;
        const int mask_row = ((sz + 31) / 32) * 4;
        std::vector<uint8_t> b(40 + size_t(sz) * sz * 4 + size_t(mask_row) * sz, 0);
        auto put32 = [&](size_t o, uint32_t v) { for (int i = 0; i < 4; ++i) b[o + i] = uint8_t(v >> (8 * i)); };
        put32(0, 40); put32(4, uint32_t(sz)); put32(8, uint32_t(sz * 2));  // (height: image + mask)
        b[12] = 1; b[14] = 32;                                              // planes, bits per pixel
        put32(20, uint32_t(sz * sz * 4));
        for (int y = 0; y < sz; ++y)  // bottom-up rows
            std::memcpy(&b[40 + size_t(sz - 1 - y) * sz * 4], static_cast<const uint8_t*>(c->pixels) + size_t(y) * c->pitch, size_t(sz) * 4);
        SDL_DestroySurface(c);
        imgs.push_back(std::move(b));  // (AND mask all 0: the alpha channel decides)
    }
    std::vector<uint8_t> f(6 + 16 * imgs.size());
    f[2] = 1; f[4] = uint8_t(imgs.size());
    uint32_t off = uint32_t(f.size());
    for (size_t i = 0; i < imgs.size(); ++i) {
        uint8_t* e = &f[6 + 16 * i];
        e[0] = e[1] = uint8_t(sizes[i] == 256 ? 0 : sizes[i]);  // (0 means 256)
        e[4] = 1; e[6] = 32;
        const uint32_t n = uint32_t(imgs[i].size());
        for (int k = 0; k < 4; ++k) { e[8 + k] = uint8_t(n >> (8 * k)); e[12 + k] = uint8_t(off >> (8 * k)); }
        off += n;
    }
    std::ofstream o(path, std::ios::binary);
    o.write(reinterpret_cast<const char*>(f.data()), std::streamsize(f.size()));
    for (const auto& im : imgs) o.write(reinterpret_cast<const char*>(im.data()), std::streamsize(im.size()));
    const bool ok = bool(o);
    std::fprintf(stderr, "[launcher] game icon %s %s\n", ok ? "saved as" : "could not be saved as", path);
    return ok;
}
SDL_Surface* game_icon() {
    if (g_icon_tried) return g_icon;
    std::error_code ec;
    const char* path = "work/fs/FS/SPR.AFS";
    if (!std::filesystem::exists(path, ec)) return nullptr;  // (not installed yet: tried again later)
    g_icon_tried = true;
    std::vector<uint8_t> afs;
    {
        std::ifstream f(path, std::ios::binary);
        afs.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
    std::vector<uint8_t> zip;
    if (!afs_entry(afs, "_au_title.zip", zip) && !afs_entry(afs, "_aj_title.zip", zip)) return nullptr;
    Rgba three;
    for (const auto& [n, im] : zip_pictures(zip))
        if (n.find("title_g01a_0000") != std::string::npos) three = im;
    if (!three.w) return nullptr;
    flip_v(three);
    three = crop_alpha(three);
    if (!three.w) return nullptr;
    const int side = std::max(three.w, three.h);
    Rgba sq;
    sq.w = sq.h = side;
    sq.px.assign(size_t(side) * side * 4, 0);
    paste(sq, three, (side - three.w) / 2, (side - three.h) / 2, true);
    SDL_Surface* src = SDL_CreateSurfaceFrom(side, side, SDL_PIXELFORMAT_ABGR8888, sq.px.data(), side * 4);
    if (!src) return nullptr;
    g_icon = SDL_ScaleSurface(src, 256, 256, SDL_SCALEMODE_LINEAR);  // (a copy: sq goes away)
    // The same picture as an icon file in the game folder, for shortcuts, Steam and frontends (Harry: "extract the
    // logo as a .ico"). Made once; a player's own edits to it are kept.
    if (!std::filesystem::exists(kIcoName, ec)) write_ico(src, kIcoName);
    SDL_DestroySurface(src);
    return g_icon;
}

}  // namespace

// ---------------------------------------------------------------- updates
// A newer version on GitHub (updater.h): its changes, then the choice to update. Only the program
// file is replaced; the installed game, settings and saves stay.
bool g_update_dismissed = false, g_update_opened = false;
void update_window() {
    using updater::State;
    const State s = updater::state();
    const bool offer = s == State::kAvailable || s == State::kDownloading || s == State::kInstalled || s == State::kInstallFailed;
    if (offer && !g_update_dismissed && !g_update_opened) {
        ImGui::OpenPopup(TR("Update available"));
        g_update_opened = true;
    }
    const ImVec2 disp = ImGui::GetIO().DisplaySize;
    ImGui::SetNextWindowSize(ImVec2(disp.x * 0.86f, disp.y * 0.8f), ImGuiCond_Always);
    ImGui::SetNextWindowPos(ImVec2(disp.x * 0.5f, disp.y * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    if (!ImGui::BeginPopupModal(TR("Update available"), nullptr, ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove)) return;
    const std::string latest = updater::latest_version();
    ImGui::TextColored(ImVec4(0.4f, 0.9f, 0.4f, 1.0f), TR("Version %s is available (you have %s)."), latest.c_str(),
                       updater::current_version().c_str());
    ImGui::TextDisabled(TR("What's new:"));
    const float buttons = ImGui::GetFrameHeightWithSpacing() * 2 + ImGui::GetTextLineHeightWithSpacing();
    ImGui::BeginChild("changelog", ImVec2(0, -buttons), ImGuiChildFlags_Borders);
    // (The release notes are Markdown: shown without its marks -- "### " before headings, "**" and "`".)
    static std::string shown_src, shown;
    if (const std::string cl = updater::changelog(); cl != shown_src) {
        shown_src = cl;
        shown.clear();
        for (size_t i = 0; i < cl.size(); ++i) {
            const bool line_start = i == 0 || cl[i - 1] == '\n';
            if (line_start && cl[i] == '#') {
                while (i < cl.size() && cl[i] == '#') ++i;
                if (i < cl.size() && cl[i] == ' ') ++i;
            }
            if (i + 1 < cl.size() && cl[i] == '*' && cl[i + 1] == '*') { ++i; continue; }
            if (i < cl.size() && cl[i] != '`') shown += cl[i];
        }
    }
    ImGui::TextWrapped("%s", shown.c_str());
    ImGui::EndChild();
    const float bw = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) / 2;
    auto later = [&] {
        if (ImGui::Button(TR("Not now"), ImVec2(bw, 0))) {
            g_update_dismissed = true;
            ImGui::CloseCurrentPopup();
        }
    };
    auto page = [&] {
        if (ImGui::Button(TR("Open the download page"), ImVec2(bw, 0))) SDL_OpenURL(updater::releases_page().c_str());
    };
    switch (s) {
        case State::kAvailable:
            if (std::getenv("HOTD3_LAUNCHER_AUTOUPDATE") && updater::can_install()) updater::start_install();  // (testing)
            if (updater::can_install()) {
                ImGui::TextUnformatted(TR("Only the program is replaced: the installed game, settings and saves stay."));
                if (ImGui::Button(TR("Update now"), ImVec2(bw, 0))) {
                    settings::save();
                    updater::start_install();
                }
            } else {
                ImGui::TextWrapped(TR("This copy can't update itself (its folder can't be written, or it isn't a release "
                                   "build): download the new version from the release page."));
                page();
            }
            ImGui::SameLine();
            later();
            break;
        case State::kDownloading:
            ImGui::TextUnformatted(TR("Downloading and checking the new version..."));
            ImGui::ProgressBar(updater::progress(), ImVec2(-1, 0));
            break;
        case State::kInstalled:
            ImGui::TextUnformatted(TR("Updated. Restarting..."));
            ImGui::EndPopup();
            updater::restart();  // (returns only if the new program couldn't be started)
            g_update_dismissed = true;
            return;
        case State::kInstallFailed:
            ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), TR("%s Nothing was changed."), updater::error().c_str());
            if (ImGui::Button(TR("Try again"), ImVec2(bw, 0))) updater::start_install();
            ImGui::SameLine();
            page();
            later();
            break;
        default: break;
    }
    ImGui::EndPopup();
}


// ---- Netplay: the page to host or join, and the lobby (its own screen once two players connect).
// Debug page, under its settings: the developer keys, and the log folder.
void debug_page_extras(float label_w) {
    ImGui::Dummy(ImVec2(0, 4));
    ImGui::Separator();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(TR("Log folder"));
    ImGui::SameLine(label_w);
    if (ImGui::Button(TR("Open log folder"), ImVec2(-1.0f, 0))) {
        std::error_code ec;
        std::string dir = std::filesystem::current_path(ec).generic_string();
        if (!dir.empty() && dir[0] != '/') dir = "/" + dir;  // (Windows: file:///C:/...)
        SDL_OpenURL(("file://" + dir).c_str());
    }
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) tooltip(TR("hotd3.log, and F9 captures in work/captures."));
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(kMuted, TR("In the game window: F6 depth test, F7 alpha test, F8 face culling (each on/off, shown in the "
                               "window title), F9 capture (work/captures). These keys only work in debug mode."));
    ImGui::PopTextWrapPos();
}

// Game page: reset either rankings table to the game's first one, after asking (issue #22; no editing: "high scores
// have to be earnt" -- Harry).
void game_page_extras() {
    ImGui::Spacing();
    ImGui::SeparatorText(TR("Rankings"));
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(kMuted, "%s", TR("Arcade and Time Attack each keep their own rankings. A game played with any cheat on "
                                     "(the Heavy Cheats: Infinite ammo, Infinite lives, Rapid Fire, Instant Reload or Stage Selection) goes into separate "
                                     "cheat rankings instead, so the real ones only hold scores earned without them."));
    ImGui::PopTextWrapPos();
    static int which = -1;  // the button the open question is about: 0 Arcade, 1 Time Attack, 2 both cheat tables
    static std::string msg;
    static const char* const kNames[3] = {TRN("Arcade"), TRN("Time Attack"), TRN("cheat")};
    static const char* const kButtons[3] = {TRN("Reset Arcade Rankings"), TRN("Reset Time Attack Rankings"), TRN("Reset Cheat Rankings")};
    for (int t = 0; t < 3; ++t) {
        if (t) ImGui::SameLine();
        if (ImGui::Button(TR(kButtons[t]))) {
            which = t;
            ImGui::OpenPopup(TR("Reset rankings?"));
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
            tooltip(t == 2 ? TR("Clears every score from both cheat rankings (Arcade and Time Attack) and puts back the game's original table.")
                           : TR("Clears every score from the %s rankings and puts back the game's original table."), TR(kNames[t]));
    }
    if (!msg.empty()) ImGui::TextDisabled("%s", msg.c_str());
    if (ImGui::BeginPopupModal(TR("Reset rankings?"), nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove)) {
        ImGui::Text(TR("Clear every score from the %s rankings? This can't be undone."), TR(kNames[std::clamp(which, 0, 2)]));
        ImGui::Spacing();
        if (ImGui::Button(TR("Yes"), ImVec2(120, 0))) {
            std::string why;
            bool ok = true;
            if (which == 2) ok = io::baseboard::reset_rankings(2, why) && io::baseboard::reset_rankings(3, why);
            else ok = io::baseboard::reset_rankings(which, why);
            msg = ok ? std::string(TR(which == 2 ? "Cheat rankings reset." : which == 1 ? "Time Attack rankings reset." : "Arcade rankings reset.")) : why;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if (ImGui::Button(TR("No"), ImVec2(120, 0)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
}

// ---- Custom music (Audio page, at its foot -- Harry; audio/custom_music.cpp makes the game use them).
// A scrolling box, a row per track: its name, the file (typed or pasted in, or picked with Browse), Original
// (back to the game's own), and a play button -- the chosen file, or the game's own track when none is set (Harry).
namespace music_preview {
std::mutex m;
SDL_AudioStream* stream = nullptr;
int playing = -1;                // the track (index in BGM.AFS) being played, or -1
std::atomic<int> gen{0};         // (a newer press: an older decode's sound is dropped)
std::string error;               // the last one that couldn't be played, and why
void stop() {
    std::lock_guard lk(m);
    ++gen;
    if (stream) SDL_DestroyAudioStream(stream), stream = nullptr;
    playing = -1;
}
void play(const hotd3::audio::custom_music::Track& t, const std::string& file) {
    stop();
    static bool audio = false;
    if (!audio) audio = SDL_InitSubSystem(SDL_INIT_AUDIO);
    const int my = ++gen;
    {
        std::lock_guard lk(m);
        playing = t.index, error.clear();
    }
    std::thread([t, file, my] {
        hotd3::audio::Pcm pcm;
        std::string why;
        const bool ok = hotd3::audio::custom_music::track_pcm(t, file, "work/fs/FS/BGM.AFS", pcm, why);
        std::lock_guard lk(m);
        if (gen.load() != my) return;
        if (!ok) {
            error = std::string(t.name) + ": " + why;
            playing = -1;
            return;
        }
        const SDL_AudioSpec spec{SDL_AUDIO_F32, int(pcm.channels), int(pcm.rate)};
        stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, nullptr, nullptr);
        if (!stream) {
            error = std::string(t.name) + ": " + SDL_GetError();
            playing = -1;
            return;
        }
        SDL_PutAudioStreamData(stream, pcm.samples.data(), int(pcm.samples.size() * sizeof(float)));
        SDL_FlushAudioStream(stream);
        SDL_ResumeAudioStreamDevice(stream);
    }).detach();
}
// Done playing (the whole track has gone out)?
void tick() {
    std::lock_guard lk(m);
    if (stream && SDL_GetAudioStreamQueued(stream) == 0) SDL_DestroyAudioStream(stream), stream = nullptr, playing = -1;
}
}  // namespace music_preview

std::string g_music_picked[21];  // (the file dialog's answer per track, from any thread: under g_pick_m)
void SDLCALL on_music_pick(void* which, const char* const* list, int) {
    if (!list || !list[0]) return;
    std::lock_guard lk(g_pick_m);
    g_music_picked[reinterpret_cast<intptr_t>(which)] = list[0];
}

void custom_music_box(SDL_Window* win) {
    namespace cm = hotd3::audio::custom_music;
    static const SDL_DialogFileFilter kAudio[] = {{"Audio", "wav;ogg;mp3;flac"}, {"All files", "*"}};
    music_preview::tick();
    ImGui::Spacing();
    ImGui::SeparatorText(TR("Custom music"));
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(kMuted, "%s", TR("Your own music in place of the game's: a WAV, OGG, MP3 or FLAC file for any track. The music "
                                     "that loops in the game loops your file from its start. Leave a track empty for the game's own."));
    ImGui::PopTextWrapPos();
    const float ui = ImGui::GetFontSize() / 17.0f;
    const ImGuiStyle& st = ImGui::GetStyle();
    const float rows = 8.5f;
    if (ImGui::BeginChild("##music", ImVec2(0, rows * (ImGui::GetFrameHeight() + st.ItemSpacing.y) + 2 * st.WindowPadding.y),
                          ImGuiChildFlags_Borders)) {
        const float name_w = 270 * ui;
        const float bw = ImGui::CalcTextSize(TR("Browse...")).x + st.FramePadding.x * 2;
        const float ow = ImGui::CalcTextSize(TR("Original")).x + st.FramePadding.x * 2;
        const float pw = ImGui::GetFrameHeight() * 1.4f;
        int playing;
        {
            std::lock_guard lk(music_preview::m);
            playing = music_preview::playing;
        }
        for (const cm::Track& t : cm::tracks()) {
            {
                std::lock_guard lk(g_pick_m);
                if (!g_music_picked[t.index].empty()) settings::set(t.key, g_music_picked[t.index]), g_music_picked[t.index].clear();
            }
            const std::string cur = settings::get(t.key);
            ImGui::PushID(t.index);
            // Play / stop.
            const bool me = playing == t.index;
            if (ImGui::Button(me ? "##stop" : "##play", ImVec2(pw, 0))) {
                if (me) music_preview::stop();
                else music_preview::play(t, cur);
            }
            {
                const ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
                const ImVec2 c((a.x + b.x) / 2, (a.y + b.y) / 2);
                const float r = (b.y - a.y) * 0.26f;
                ImDrawList* dl = ImGui::GetWindowDrawList();
                const ImU32 col = ImGui::GetColorU32(ImGuiCol_Text);
                if (me) dl->AddRectFilled(ImVec2(c.x - r, c.y - r), ImVec2(c.x + r, c.y + r), col);
                else dl->AddTriangleFilled(ImVec2(c.x - r * 0.8f, c.y - r), ImVec2(c.x - r * 0.8f, c.y + r), ImVec2(c.x + r, c.y), col);
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                tooltip("%s", me ? TR("Stop") : cur.empty() ? TR("Play the game's own track") : TR("Play your file"));
            ImGui::SameLine();
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(t.name);
            ImGui::SameLine(pw + st.ItemSpacing.x + name_w);
            char buf[1024];
            std::snprintf(buf, sizeof buf, "%s", cur.c_str());
            ImGui::SetNextItemWidth(std::max(80.0f, ImGui::GetContentRegionAvail().x - bw - ow - 2 * st.ItemSpacing.x));
            if (ImGui::InputTextWithHint("##file", TR("The game's own"), buf, sizeof buf)) {
                std::string v = buf;
                if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);  // (a pasted "copy as path")
                settings::set(t.key, v);
            }
            if (!cur.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                std::error_code ec;
                tooltip("%s", std::filesystem::exists(std::filesystem::path(std::u8string(cur.begin(), cur.end())), ec)
                                  ? cur.c_str() : TR("This file can't be found: the game's own track is used."));
            }
            ImGui::SameLine();
            if (ImGui::Button(TR("Browse..."), ImVec2(bw, 0)))
                SDL_ShowOpenFileDialog(on_music_pick, reinterpret_cast<void*>(intptr_t(t.index)), win, kAudio, 2, nullptr, false);
            ImGui::SameLine();
            ImGui::BeginDisabled(cur.empty());
            if (ImGui::Button(TR("Original"), ImVec2(ow, 0))) {
                settings::set(t.key, "");
                if (me) music_preview::stop();
            }
            ImGui::EndDisabled();
            ImGui::PopID();
        }
    }
    ImGui::EndChild();
    {
        std::lock_guard lk(music_preview::m);
        if (!music_preview::error.empty()) ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f), "%s", music_preview::error.c_str());
    }
}

// Cheats page: the cheat rankings, edited by hand (never the real ones: io::baseboard refuses those).
void cheats_page_extras() {
    using io::baseboard::RankRow;
    ImGui::Spacing();
    ImGui::SeparatorText(TR("Edit cheat rankings"));
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(kMuted, "%s", TR("Type in your own scores, for example ones you set on the arcade machine or a home version. "
                                     "They are saved to the cheat rankings only, which a game played with any Heavy Cheat on shows. "
                                     "The real Arcade and Time Attack rankings can't be edited."));
    ImGui::PopTextWrapPos();
    static int table = 2, loaded = -1;
    static RankRow rows[10];
    static std::string msg;
    static bool ok = false;
    static const char* const kTables[2] = {TRN("Arcade with cheats"), TRN("Time Attack with cheats")};
    static const char* const kRanks[7] = {"SS", "S", "A", "B", "C", "D", "E"};
    const float ui = ImGui::GetFontSize() / 17.0f;
    ImGui::SetNextItemWidth(260 * ui);
    if (ImGui::BeginCombo("##ranktable", TR(kTables[table - 2]))) {
        for (int t = 2; t <= 3; ++t)
            if (ImGui::Selectable(TR(kTables[t - 2]), t == table)) table = t;
        ImGui::EndCombo();
    }
    if (loaded != table) {
        std::string why;
        ok = io::baseboard::read_cheat_rankings(table, rows, why);
        msg = ok ? "" : why;
        loaded = table;
    }
    if (ok && ImGui::BeginTable("##ranks", 5, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn("#");
        ImGui::TableSetupColumn(TR("Name"));
        ImGui::TableSetupColumn(TR("Rank"));
        ImGui::TableSetupColumn(TR("Score"));
        ImGui::TableSetupColumn(TR("Clear time (min : sec : 1/100)"));
        ImGui::TableHeadersRow();
        for (int i = 0; i < 10; ++i) {
            RankRow& r = rows[i];
            ImGui::PushID(i);
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            ImGui::Text("%d", i + 1);
            ImGui::TableNextColumn();
            ImGui::SetNextItemWidth(70 * ui);
            ImGui::InputText("##name", r.name, sizeof r.name, ImGuiInputTextFlags_CharsUppercase | ImGuiInputTextFlags_CharsNoBlank);
            ImGui::TableNextColumn();
            ImGui::SetNextItemWidth(70 * ui);
            if (ImGui::BeginCombo("##rank", kRanks[std::clamp(r.rank, 0, 6)])) {
                for (int k = 0; k < 7; ++k)
                    if (ImGui::Selectable(kRanks[k], k == r.rank)) r.rank = k;
                ImGui::EndCombo();
            }
            ImGui::TableNextColumn();
            ImGui::SetNextItemWidth(150 * ui);
            int score = int(std::min<uint32_t>(r.score, 99999999u));
            if (ImGui::InputInt("##score", &score, 0, 0)) r.score = uint32_t(std::clamp(score, 0, 99999999));
            ImGui::TableNextColumn();
            const auto part = [ui](const char* id, int& v, int hi) {
                ImGui::SetNextItemWidth(48 * ui);
                if (ImGui::InputInt(id, &v, 0, 0)) v = std::clamp(v, 0, hi);
            };
            part("##min", r.minutes, 99);
            ImGui::SameLine(); ImGui::TextUnformatted(":"); ImGui::SameLine();
            part("##sec", r.seconds, 59);
            ImGui::SameLine(); ImGui::TextUnformatted(":"); ImGui::SameLine();
            part("##cs", r.hundredths, 99);
            ImGui::PopID();
        }
        ImGui::EndTable();
        if (ImGui::Button(TR("Save cheat rankings"))) {
            std::string why;
            for (RankRow& r : rows)  // (three letters each: blanks and anything else become A)
                for (int k = 0; k < 3; ++k)
                    if (!((r.name[k] >= 'A' && r.name[k] <= 'Z') || (r.name[k] >= 'a' && r.name[k] <= 'z'))) r.name[k] = 'A';
            if (io::baseboard::write_cheat_rankings(table, rows, why)) {
                msg = TR(table == 2 ? "Arcade with cheats rankings saved." : "Time Attack with cheats rankings saved.");
                loaded = -1;  // (read back: sorted, best first)
            } else {
                msg = why;
            }
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) tooltip(TR("Saves these ten rows, sorted by score with the best first."));
        ImGui::SameLine();
        if (ImGui::Button(TR("Undo changes"))) { loaded = -1; msg.clear(); }
    }
    if (!msg.empty()) ImGui::TextDisabled("%s", msg.c_str());
}

void netplay_page(float label_w) {
    namespace np = netplay;
    const np::Status st = np::status();
    static char name[13] = "", address[80] = "";  // (names: 12 characters at most, to fit under the lives)
    static int port = np::kDefaultPort;
    static bool init = false;
    static std::string err;
    if (!init) {
        init = true;
        std::snprintf(name, sizeof name, "%s", settings::get("netplay_name").c_str());
        std::snprintf(address, sizeof address, "%s", settings::get("netplay_address").c_str());
        if (const int p = std::atoi(settings::get("netplay_port").c_str()); p > 0 && p < 65536) port = p;
    }
    // Back from a netplay game (HOTD3_NETPLAY_RESUME, set by the game at the logo screen): host again, or join
    // the host again (retried while the host's PC is still coming back), with the same name, port and address.
    {
        static const std::string resume = [] { const char* e = std::getenv("HOTD3_NETPLAY_RESUME"); return std::string(e ? e : ""); }();
        static int tries = 0;
        static double next_try = 0;
        static bool hosted = false;
        if (!resume.empty() && ImGui::GetTime() >= next_try) {
            platform::unset_env("HOTD3_NETPLAY_RESUME");
            if (resume == "host" && !hosted) {
                hosted = true;
                if (!np::host(name, uint16_t(port), err)) err = std::string(TR("Couldn't host:")) + " " + err;
            } else if (resume == "join" && st.state == np::State::Idle && tries < 8) {
                ++tries;
                next_try = ImGui::GetTime() + 4.0;
                np::join(name, address, err);
            }
        }
    }
    auto save = [&] {
        settings::set("netplay_name", name);
        settings::set("netplay_address", address);
        settings::set("netplay_port", std::to_string(port));
        settings::save();
    };
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(kMuted, TR("Play together over the internet or a home network. One player hosts, the other joins with the "
                               "host's address. Once you're connected, the Netplay lobby opens on both screens."));
    ImGui::PopTextWrapPos();
    ImGui::Dummy(ImVec2(0, 6));
    const bool busy = st.state != np::State::Idle;
    ImGui::BeginDisabled(busy);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(TR("Your name"));
    ImGui::SameLine(label_w);
    ImGui::SetNextItemWidth(-1);
    if (ImGui::InputTextWithHint("##npname", TR("up to 12 characters, shown to the other player"), name, sizeof name)) save();
    ImGui::EndDisabled();

    ImGui::SeparatorText(TR("Host a game"));
    ImGui::BeginDisabled(busy);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(TR("Port (UDP)"));
    ImGui::SameLine(label_w);
    ImGui::SetNextItemWidth(140);
    if (ImGui::InputInt("##npport", &port, 0, 0)) port = std::clamp(port, 1, 65535), save();
    ImGui::SameLine();
    if (ImGui::Button(TR("Host"))) {
        save();
        err.clear();
        if (!np::host(name, uint16_t(port), err)) err = std::string(TR("Couldn't host:")) + " " + err;
    }
    ImGui::EndDisabled();
    {
        static const std::string mine = np::local_addresses();
        ImGui::PushTextWrapPos(0.0f);
        if (!mine.empty())
            ImGui::TextColored(kMuted, TR("This PC on your network: %s (for players on the same network). Over the internet, the "
                                       "other player needs your public IP, and UDP port %d forwarded to this PC on your router."),
                               mine.c_str(), port);
        else
            ImGui::TextColored(kMuted, TR("Over the internet, the other player needs your public IP, and UDP port %d forwarded to "
                                       "this PC on your router."), port);
        ImGui::PopTextWrapPos();
    }

    ImGui::SeparatorText(TR("Join a game"));
    ImGui::BeginDisabled(busy);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(TR("Host's address"));
    ImGui::SameLine(label_w);
    ImGui::SetNextItemWidth(-90);
    const bool enter = ImGui::InputTextWithHint("##npaddr", TR("IP, or IP:port"), address, sizeof address, ImGuiInputTextFlags_EnterReturnsTrue);
    if (ImGui::IsItemDeactivatedAfterEdit()) save();
    ImGui::SameLine();
    if (ImGui::Button(TR("Join"), ImVec2(-1, 0)) || enter) {
        save();
        err.clear();
        if (!np::join(name, address, err)) err = std::string(TR("Couldn't join:")) + " " + err;
    }
    ImGui::EndDisabled();

    // Debug mode: the lobby with a pretend second player (Harry: "add a new button called "Test netplay menu" that
    // will open the netplay menu with a fake 2nd player that does nothing"). (Not translated: debug mode's own.)
    if (game::debug_mode()) {
        ImGui::SeparatorText("Debug");
        ImGui::BeginDisabled(busy);
        static const bool auto_test = std::getenv("HOTD3_LAUNCHER_TEST_LOBBY") != nullptr;  // (testing)
        if (ImGui::Button("Test netplay menu") || (auto_test && ImGui::GetFrameCount() == 10)) {
            save();
            err.clear();
            np::test_lobby(name);
        }
        ImGui::EndDisabled();
    }

    ImGui::Dummy(ImVec2(0, 8));
    ImGui::PushTextWrapPos(0.0f);
    if (!err.empty()) ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.4f, 1.0f), "%s", err.c_str());
    else if (!st.message.empty()) ImGui::TextColored(busy ? kText : kMuted, "%s", st.message.c_str());
    ImGui::PopTextWrapPos();
    if (st.state == np::State::Hosting || st.state == np::State::Joining) {
        const float t = float(ImGui::GetTime());
        ImGui::TextColored(kMuted, "%s", t - std::floor(t) < 0.5f ? "..." : "..  ");
        ImGui::SameLine();
        if (ImGui::Button(st.state == np::State::Hosting ? TR("Stop hosting") : TR("Cancel"))) np::disconnect();
    }
}

void lobby_screen(float ui) {
    // (the host, back from a netplay game: the last game's lobby settings, once the other player is back)
    if (netplay::status().is_host) netplay::apply_resumed_lobby();
    namespace np = netplay;
    const np::Status st = np::status();
    const np::Lobby& l = st.lobby;
    const ImVec4 kGood(0.45f, 0.85f, 0.45f, 1.0f);
    ImGui::PushFont(g_fonts.bold, ImGui::GetStyle().FontSizeBase * 1.3f);
    ImGui::TextUnformatted(TR("Netplay lobby"));
    ImGui::PopFont();
    ImGui::SameLine();
    ImGui::TextColored(kMuted, TR("  %s %s  |  ping %s"), st.is_host ? TR("hosting for") : TR("connected to"), st.peer_name.c_str(),
                       st.ping_ms < 0 ? "..." : (std::to_string(st.ping_ms) + " ms").c_str());
    // (No description under the title: the Game mode takes its place -- Harry: "you can probably replace the netplay
    // description with that".)
    ImGui::Dummy(ImVec2(0, 2 * ui));

    // Game mode, at the top under the lobby's description, outside the scrolling part (Harry: "add a selection for the
    // Game Mode at the top of the netplay menu", "i meant below the netplay description"): the host's.
    {
        const bool host_only = !st.is_host;
        ImGui::SeparatorText(host_only ? TR("Game mode (set by the host)") : TR("Game mode"));
        ImGui::BeginDisabled(host_only || l.starting != 0);
        const char* const kModes[3] = {TR("Arcade"), TR("Time Attack"), TR("HOTD2 Elevator")};
        int m = std::min<int>(l.game_mode, 2);
        ImGui::SetNextItemWidth(220 * ui);
        if (ImGui::Combo("##game_mode", &m, kModes, 3) && m != l.game_mode) {
            np::Lobby w2 = l;
            w2.game_mode = uint8_t(m);
            np::change_settings(w2);
        }
        ImGui::SameLine();
        ImGui::TextColored(kMuted, "%s", m == 2   ? TR("The home version's elevator mini-game from HOTD2.")
                                         : m == 1 ? TR("One clock for both players: it runs down as you play, and hits take time off.")
                                                  : TR("The original game, with lives."));
        ImGui::EndDisabled();
    }
    ImGui::Dummy(ImVec2(0, 4 * ui));

    const float footer = ImGui::GetFrameHeight() * 1.6f + ImGui::GetStyle().ItemSpacing.y * 3;
    ImGui::BeginChild("lobby", ImVec2(0, -footer), ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::BeginDisabled(l.starting != 0);

    // Set credits (Harry: "add the Set credits option in the netplay menu", "with a minimum of 2 credits"): off is
    // netplay's free play; 2-9 credits in one pool for both players, the game over when they're gone.
    {
        const bool host_only = !st.is_host;
        ImGui::SeparatorText(host_only ? TR("Set credits (set by the host)") : TR("Set credits"));
        ImGui::BeginDisabled(host_only);
        static const char* const kSet[9] = {TRN("Off"), TRN("2 credits"), TRN("3 credits"), TRN("4 credits"), TRN("5 credits"),
                                            TRN("6 credits"), TRN("7 credits"), TRN("8 credits"), TRN("9 credits")};
        const char* names[9];
        for (int i = 0; i < 9; ++i) names[i] = TR(kSet[i]);
        int c = l.set_credits >= 2 ? l.set_credits - 1 : 0;
        ImGui::SetNextItemWidth(220 * ui);
        if (ImGui::Combo("##set_credits", &c, names, 9)) {
            np::Lobby w2 = l;
            w2.set_credits = uint8_t(c ? c + 1 : 0);
            if (w2.set_credits != l.set_credits) np::change_settings(w2);
        }
        ImGui::SameLine();
        ImGui::TextColored(kMuted, "%s", c ? TR("Shared by both players, with no coins. The game is over when they run out.")
                                           : TR("Free play."));
        ImGui::EndDisabled();
    }

    // Players: who plays P1 and P2, with their Ready marks.
    ImGui::SeparatorText(TR("Players"));
    {
        const std::string me = st.my_name + " (you)", other = st.peer_name;
        const bool host_p1 = l.host_slot == 0;
        const std::string& p1 = (st.is_host == host_p1) ? me : other;
        const std::string& p2 = (st.is_host == host_p1) ? other : me;
        const bool p1_ready = host_p1 ? l.host_ready : l.guest_ready, p2_ready = host_p1 ? l.guest_ready : l.host_ready;
        const float w = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) / 2;
        auto card = [&](const char* id, const char* slot, const std::string& who, bool ready) {
            ImGui::PushStyleColor(ImGuiCol_ChildBg, g_art.heroes ? ImVec4(kPanel.x, kPanel.y, kPanel.z, 0.78f) : kPanel);
            const float h = ImGui::GetTextLineHeightWithSpacing() * 3 + ImGui::GetStyle().WindowPadding.y * 2 + 2;
            ImGui::BeginChild(id, ImVec2(w, h), ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
            ImGui::PushFont(g_fonts.bold, 0.0f);
            ImGui::TextColored(kBlood, "%s", slot);
            ImGui::PopFont();
            ImGui::TextUnformatted(who.c_str());
            ImGui::TextColored(ready ? kGood : kMuted, "%s", ready ? TR("READY") : TR("Not ready"));
            ImGui::EndChild();
            ImGui::PopStyleColor();
        };
        card("p1", TR("PLAYER 1"), p1, p1_ready);
        ImGui::SameLine();
        card("p2", TR("PLAYER 2"), p2, p2_ready);
        ImGui::BeginDisabled(!st.is_host);  // (the host's to swap)
        if (ImGui::Button(TR("Swap sides"))) {
            np::Lobby w2 = l;
            w2.host_slot ^= 1;
            np::change_settings(w2);
        }
        ImGui::EndDisabled();
        ImGui::SameLine();
        ImGui::TextColored(kMuted, "%s", st.is_host ? TR("Player 1 shoots on the left of the screen's HUD, Player 2 on the right.")
                                                    : TR("The host swaps sides. Player 1 is on the left of the HUD, Player 2 on the right."));
    }

    // This PC's controls: Player 1's saved controls (the single-player ones), on whichever side this PC plays;
    // changes here are saved to them.
    {
        const bool me_p1 = st.is_host == (l.host_slot == 0);
        const std::string title = TR(me_p1 ? "Your controls (Player 1's saved controls, used on the Player 1 side)" : "Your controls (Player 1's saved controls, used on the Player 2 side)");
        player_controls(0, title.c_str(), 170 * ui, true);
        static std::string last_saved;
        std::string now;
        for (const char* k : {"aim", "pad"}) now += settings::get(key_of(0, k).c_str()) + "|";
        for (int a = 0; a < 6; ++a) now += settings::get(key_of(0, io::input::kActions[a]).c_str()) + "|";
        if (now != last_saved) {
            if (!last_saved.empty()) settings::save();
            last_saved = now;
        }
    }

    // Input buffer: how the two players' inputs are timed.
    // The input buffer, delay and cheats are the host's to set (shown to the other player as set).
    const bool host_only = !st.is_host;
    ImGui::SeparatorText(host_only ? TR("Input buffer (set by the host)") : TR("Input buffer"));
    ImGui::BeginDisabled(host_only);
    {
        static const char* const kNames[2] = {TRN("Fair Input Delay"), TRN("Host Input Authority")};
        static const char* const kHelp[2] = {
            TRN("Both players' shots are held back by the same delay, so neither side has an advantage. Best for co-op over "
            "the internet."),
            TRN("The host's shots count straight away; the other player's count when they arrive. Snappiest for the host, "
            "best on a fast connection.")};
        for (int i = 0; i < 2; ++i) {
            if (ImGui::RadioButton(TR(kNames[i]), int(l.buffer) == i) && int(l.buffer) != i) {
                np::Lobby w2 = l;
                w2.buffer = np::Buffer(i);
                np::change_settings(w2);
            }
            ImGui::Indent();
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(kMuted, "%s", TR(kHelp[i]));
            ImGui::PopTextWrapPos();
            ImGui::Unindent();
        }
    }

    ImGui::SeparatorText(host_only ? TR("Input delay (set by the host)") : TR("Input delay"));
    {
        bool aut = l.delay_auto;
        if (ImGui::Checkbox(TR("Automatic (from the ping)"), &aut)) {
            np::Lobby w2 = l;
            w2.delay_auto = aut;
            np::change_settings(w2);
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(aut);
        int f = l.delay_frames;
        ImGui::SetNextItemWidth(220 * ui);
        if (ImGui::SliderInt("##delay", &f, 0, 10, TR("%d frames")) && f != l.delay_frames) {
            np::Lobby w2 = l;
            w2.delay_frames = uint8_t(f);
            np::change_settings(w2);
        }
        ImGui::EndDisabled();
        const int d = np::input_delay_frames(st);
        ImGui::TextColored(kMuted, TR("In use: %d frame%s (%.0f ms)"), d, d == 1 ? "" : "s", d * 16.6667);
    }

    ImGui::SeparatorText(host_only ? TR("Pause (set by the host)") : TR("Pause"));
    ImGui::BeginDisabled(host_only);
    {
        bool sp = l.synced_pause;
        if (ImGui::Checkbox(TR("Synced pause"), &sp)) {
            np::Lobby w2 = l;
            w2.synced_pause = sp;
            np::change_settings(w2);
        }
        ImGui::SameLine();
        ImGui::TextColored(kMuted, "%s", sp ? TR("Either player's pause menu freezes both games until they resume.")
                                            : TR("The pause menu opens over the game, which goes on for both players."));
    }
    ImGui::EndDisabled();

    ImGui::SeparatorText(host_only ? TR("Game assignments (set by the host)") : TR("Game assignments"));
    ImGui::BeginDisabled(host_only);
    {
        // The test menu's GAME ASSIGNMENTS, for this game on both PCs: the host's netplay ones (kept apart
        // from the single-player ones, which are left alone).
        np::Lobby w2 = l;
        bool changed = false;
        const char* const kDiff[5] = {TR("Very easy"), TR("Medium easy"), TR("Normal"), TR("Medium hard"), TR("Very hard")};
        const char* const kViolence[3] = {TR("Gratuitous"), TR("Medium"), TR("Mild")};
        const char* const kBloodNames[8] = {TR("Red"), TR("Green"), "Blue", "Dark", "Light", "Orange", "Purple", "Yellow"};
        // (The label column as wide as the longest label at this text size, so labels never run under the boxes.)
        const float lw = ImGui::CalcTextSize(TR("Game difficulty")).x + ImGui::GetStyle().ItemSpacing.x * 3;
        const float cw = std::max(160.0f * ImGui::GetIO().FontGlobalScale, lw);
        auto combo = [&](const char* label, const char* id, uint8_t& v, const char* const* names, int n) {
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(label);
            ImGui::SameLine(cw);
            ImGui::SetNextItemWidth(cw);
            int i = std::min<int>(v, n - 1);
            if (ImGui::Combo(id, &i, names, n) && i != v) { v = uint8_t(i); changed = true; }
        };
        auto lives = [&](const char* label, const char* id, uint8_t& v, int lo) {
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(label);
            ImGui::SameLine(cw);
            ImGui::SetNextItemWidth(cw);
            int i = v;
            if (ImGui::SliderInt(id, &i, lo, 9) && i != v) { v = uint8_t(i); changed = true; }
        };
        combo(TR("Game difficulty"), "##ga_diff", w2.difficulty, kDiff, 5);
        lives(TR("Initial life"), "##ga_life", w2.initial_life, 1);
        lives(TR("Max life"), "##ga_max", w2.max_life, 1);
        combo(TR("Blood color"), "##ga_blood", w2.blood, kBloodNames, 2);  // (the game has red and green only)
        combo(TR("Violence"), "##ga_violence", w2.violence, kViolence, 3);
        // (No Advertise sound here: Harry asked for it gone; the host's saved value is still sent.)
        if (changed) {
            if (w2.max_life < w2.initial_life) {
                if (w2.initial_life != l.initial_life) w2.max_life = w2.initial_life;
                else w2.initial_life = w2.max_life;
            }
            np::change_settings(w2);
        }
        ImGui::TextColored(kMuted, TR("As in the test menu's Game Assignments. Kept apart from your single-player settings, which\n"
                                    "aren't changed. Language stays each player's own."));
    }
    ImGui::EndDisabled();

    // (Picture quality: only for the old streamed netplay, HOTD3_NETPLAY_STREAM. In lockstep each PC draws the
    // game itself, with its own graphics settings.)
    if (std::getenv("HOTD3_NETPLAY_STREAM")) {
        ImGui::SeparatorText(host_only ? TR("Picture quality (set by the host)") : TR("Picture quality"));
        static const char* const kQ[4] = {"Automatic", "Low", "Medium", "High"};
        static const char* const kQHelp[4] = {
            "Adapts to the connection: lower when pictures get lost or delayed, higher when there's room.",
            "360 lines, 30 pictures a second (about 3 Mbit/s of the host's upload).",
            "Up to 480 lines, 30 pictures a second (about 6 Mbit/s).",
            "480 lines, up to 60 pictures a second (15 Mbit/s or more): for a fast connection or the same network."};
        int q = l.quality;
        ImGui::SetNextItemWidth(220 * ui);
        if (ImGui::Combo("##quality", &q, kQ, 4) && q != l.quality) {
            np::Lobby w2 = l;
            w2.quality = uint8_t(q);
            np::change_settings(w2);
        }
        ImGui::SameLine();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(kMuted, "%s", kQHelp[std::clamp(int(l.quality), 0, 3)]);
        ImGui::PopTextWrapPos();
    }
    ImGui::SeparatorText(host_only ? TR("Cheats (the same for both players, set by the host)") : TR("Cheats (the same for both players)"));
    {
        struct C { uint8_t bit; const char* name; };
        static const C kCheats[] = {{np::kCheatAmmo, TRN("Infinite ammo")}, {np::kCheatLives, TRN("Infinite lives")},
                                    {np::kCheatOffscreenReload, TRN("Off Screen Reload")}, {np::kCheatShowScore, TRN("Show score")},
                                    {np::kCheatTurbo, TRN("Rapid Fire")}, {np::kCheatInstantReload, TRN("Instant Reload")},
                                    {np::kCheatSlowReload, TRN("Slower reloading")}};
        int i = 0;
        for (const C& c : kCheats) {
            bool on = (l.cheats & c.bit) != 0;
            if (i++ % 2) ImGui::SameLine(ImGui::GetContentRegionAvail().x * 0.5f);
            if (ImGui::Checkbox(TR(c.name), &on)) {
                np::Lobby w2 = l;
                w2.cheats = uint8_t(on ? (l.cheats | c.bit) : (l.cheats & ~c.bit));
                np::change_settings(w2);
            }
        }
    }
    ImGui::EndDisabled();  // (host only)
    ImGui::EndDisabled();
    if (l.starting) {
        ImGui::Dummy(ImVec2(0, 8 * ui));
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(kGood, TR("Both players are ready: starting the game..."));
        ImGui::PopTextWrapPos();
    }
    ImGui::EndChild();

    // Footer: Disconnect | Ready | START (host).
    const float bh = ImGui::GetFrameHeight() * 1.5f;
    if (ImGui::Button(TR("Disconnect"), ImVec2(150 * ui, bh))) np::disconnect();
    ImGui::SameLine();
    const bool my_ready = st.is_host ? l.host_ready : l.guest_ready;
    ImGui::BeginDisabled(l.starting != 0);
    if (ImGui::Button(my_ready ? TR("Not ready") : TR("Ready"), ImVec2(150 * ui, bh))) np::set_ready(!my_ready);
    ImGui::EndDisabled();
    ImGui::SameLine();
    const float bw = 200 * ui;
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), ImGui::GetWindowContentRegionMax().x - bw));
    // OpenGL in netplay (Harry): the games go wrong with it (a black screen, lag), so an error box warns before the
    // game starts -- the host, if either player uses it (Continue / Abort: back to not ready), and the
    // joining player as they join with it (Continue / Abort: leaves the lobby).
    const bool me_gl = settings::get("renderer") == "opengl";
    auto opengl_box = [](const std::string& who, const char* choice, const char* yes, const char* no) {
        const std::string text = who + "\n\n" + TR("OpenGL is currently BROKEN on Netplay!") + "\n\n" +
                                 TR("The Recompilation team is currently aware of this and are looking at getting this fixed.") + "\n" + choice;
        const SDL_MessageBoxButtonData buttons[] = {{SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT, 0, no},
                                                    {SDL_MESSAGEBOX_BUTTON_RETURNKEY_DEFAULT, 1, yes}};
        const SDL_MessageBoxData box = {SDL_MESSAGEBOX_ERROR, SDL_GetKeyboardFocus(), "Netplay: OpenGL", text.c_str(), 2, buttons, nullptr};
        int pressed = 0;
        return SDL_ShowMessageBox(&box, &pressed) && pressed == 1;
    };
    {
        static bool was_connected = false;
        const bool connected = st.state == np::State::Connected;
        if (connected && !was_connected && !st.is_host && me_gl &&
            !opengl_box(TR("You are using OpenGL as your Graphics API."),
                        TR("You may continue to join the game, or abort and change Renderer to Vulkan in the Graphics settings."),
                        TR("Continue"), TR("Abort")))
            np::disconnect();
        was_connected = connected;
        // (Joining player) the host stopped the launch over OpenGL: why, in an error box.
        if (const int n = np::take_notice(); n && !st.is_host) {
            const std::string text =
                std::string(TR(n == 3 ? "The host stopped the launch because you are both using OpenGL as your Graphics API."
                               : n & 1 ? "The host stopped the launch because you are using OpenGL as your Graphics API."
                                       : "The host stopped the launch because they are using OpenGL as their Graphics API.")) +
                "\n\n" + TR("OpenGL is currently BROKEN on Netplay!") + "\n\n" +
                TR("The Recompilation team is currently aware of this and are looking at getting this fixed.") + "\n" +
                (n & 1 ? TR("Please change your Renderer settings to Vulkan for now.") : TR("Please wait for the host to change their settings first."));
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Netplay: OpenGL", text.c_str(), SDL_GetKeyboardFocus());
        }
    }
    auto start_checked = [&] {
        const bool peer_gl = st.peer_renderer == "opengl";
        if (me_gl || peer_gl) {
            const std::string who = me_gl && peer_gl ? TR("You and the connecting player are both using OpenGL as your Graphics API.")
                                    : me_gl          ? TR("You are using OpenGL as your Graphics API.")
                                                     : TR("The connecting player is using OpenGL as their Graphics API.");
            if (!opengl_box(who, TR("You may continue to start the game, or stop the launch and alert the other player."), TR("Continue"),
                            TR("Abort"))) {
                np::set_ready(false);
                np::send_opengl_notice(peer_gl, me_gl);
                return;
            }
        }
        np::start();
    };
    if (st.is_host) {
        const bool can = l.host_ready && l.guest_ready && !l.starting;
        // Both ready: the game starts by itself after a short count (either player can still press Not ready).
        // START starts it at once.
        {
            static double both_since = -1;
            if (!can) both_since = -1;
            else if (both_since < 0) both_since = ImGui::GetTime();
            if (can && ImGui::GetTime() - both_since >= 3.0) both_since = -1, start_checked();
        }
        ImGui::BeginDisabled(!can);
        ImGui::PushStyleColor(ImGuiCol_Button, kBlood);
        if (ImGui::Button("START", ImVec2(bw, bh))) start_checked();
        ImGui::PopStyleColor();
        ImGui::EndDisabled();
        if (!can && !l.starting && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
            ImGui::SetTooltip(TR("Both players must be ready: the game then starts by itself in 3 seconds"));
    } else {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(kMuted, "%s", l.starting ? TR("Starting...") : l.host_ready && l.guest_ready ? TR("Starting in a moment...") : TR("Starts when both are ready"));
    }
}

bool run() {
    settings::load();
    const SDL_DisplayID display = SDL_GetPrimaryDisplay();
    const float scale = std::max(1.0f, SDL_GetDisplayContentScale(display));
    // Fit the display: the launcher is laid out for 960x720 (4:3, the shape of its background pictures; times the display scale), more than small
    // screens have -- a 640x480 / 800x480 / 800x600 arcade CRT cut off the bottom (INSTALL, PLAY). There the
    // UI shrinks to fit, but not below the font's own pixel size (80%: smaller blurs it); what still doesn't
    // fit scrolls (the pages scroll, the buttons stay at the bottom) in a window that fills the screen.
    SDL_Rect area{0, 0, 0, 0};
    if (!SDL_GetDisplayUsableBounds(display, &area) || area.w <= 0 || area.h <= 0) {
        if (const SDL_DisplayMode* m = SDL_GetCurrentDisplayMode(display)) area = SDL_Rect{0, 0, m->w, m->h};
    }
    if (const char* d = std::getenv("HOTD3_LAUNCHER_DISPLAY")) {  // (testing) pretend the display is WxH
        int w = 0, h = 0;
        if (std::sscanf(d, "%dx%d", &w, &h) == 2 && w > 0 && h > 0) area = SDL_Rect{0, 0, w, h};
    }
    float ui = scale;
    int win_w = int(960 * scale), win_h = int(720 * scale);
    bool fill = false;
    if (area.w > 0 && area.h > 0) {
        const float room_w = float(area.w) * 0.96f;
        const float room_h = float(area.h) - 40.0f * scale;  // the title bar
        const float fit = std::min({1.0f, room_w / float(win_w), room_h / float(win_h)});
        if (fit < 1.0f) {
            ui = scale * std::max(fit, 0.8f);
            fill = fit < 0.8f;
            win_w = std::max(320, int(std::min(960 * ui, room_w)));
            win_h = std::max(240, int(std::min(720 * ui, room_h)));
        }
        std::fprintf(stderr, "[launcher] display %dx%d usable: window %dx%d, UI %.0f%%%s\n", area.w, area.h, win_w, win_h,
                     ui * 100 / scale, fill ? ", scrolls" : "");
    }
    SDL_Window* win = SDL_CreateWindow(game::window_title(), win_w, win_h,
                                       SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY | SDL_WINDOW_HIDDEN);
    // Hidden until the logo and background are loaded and the first picture is drawn (Harry: "make the menu
    // wait for the logo and background to be loaded first before showing the window").
    bool win_shown = false;
    if (!win) {
        std::fprintf(stderr, "[launcher] window: %s\n", SDL_GetError());
        return true;  // no launcher: start with the saved settings
    }
    set_window_icon(win);
    SDL_Renderer* ren = SDL_CreateRenderer(win, nullptr);
    if (!ren) {
        std::fprintf(stderr, "[launcher] renderer: %s\n", SDL_GetError());
        SDL_DestroyWindow(win);
        return true;
    }
    SDL_SetRenderVSync(ren, 1);
    load_art(ren);  // (before the first frame, so the window opens with them)
    SDL_InitSubSystem(SDL_INIT_GAMEPAD);
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;  // our own settings file, not imgui.ini
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    g_fonts = ui::load_fonts(17.0f * ui);
    style(ui);
    ImGui_ImplSDL3_InitForSDLRenderer(win, ren);
    ImGui_ImplSDLRenderer3_Init(ren);

    if (settings::get("check_updates") != "0") updater::start_check();  // (in the background)
    bool play = false, done = false;
    // A text box being typed in (the last frame's answer). On a Steam Deck, A on a text box opens the on-screen
    // keyboard, and A again -- picking a letter there -- reached the launcher too, as "done": the box closed on the
    // first letter (Harry: "you cant edit the text for the ID text, IP address or Player Name"). While typing, the
    // controller doesn't steer the launcher; Enter, B or START ends the typing.
    bool typing = false, end_typing = false;
    while (!done) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_EVENT_GAMEPAD_ADDED) {
                if (SDL_Gamepad* g = SDL_OpenGamepad(e.gdevice.which)) g_pads.push_back(g);
            } else if (e.type == SDL_EVENT_GAMEPAD_REMOVED) {
                std::erase_if(g_pads, [&](SDL_Gamepad* g) { return SDL_GetGamepadID(g) == e.gdevice.which; });
            } else if (e.type == SDL_EVENT_JOYSTICK_ADDED && !SDL_IsGamepad(e.jdevice.which)) {
                if (SDL_Joystick* j = SDL_OpenJoystick(e.jdevice.which)) g_joys.push_back(j);
            } else if (e.type == SDL_EVENT_JOYSTICK_REMOVED) {
                std::erase_if(g_joys, [&](SDL_Joystick* j) {
                    if (SDL_GetJoystickID(j) != e.jdevice.which) return false;
                    SDL_CloseJoystick(j);
                    return true;
                });
            }
            if (g_detect.player >= 0 && SDL_GetTicks() - g_detect.since > 250) {  // "Detect": a gamepad's button
                if (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_ESCAPE) {
                    g_detect.player = -1;
                    continue;
                }
                if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN) {
                    for (size_t i = 0; i < g_pads.size(); ++i)
                        if (SDL_GetGamepadID(g_pads[i]) == e.gbutton.which) {
                            // (From the aim row, the gamepad aims too -- with the stick the player had, or the left one: Harry,
                            // "please dont use right stick as default for aiming", "it should be left".)
                            if (!g_detect.pad_only) {
                                const std::string a = settings::get(key_of(g_detect.player, "aim").c_str());
                                if (a != "pad" && a != "pad_left" && a != "pad_motion" && a != "pad_abs" && a != "pad_left_abs") settings::set(key_of(g_detect.player, "aim").c_str(), "pad_left");
                            }
                            settings::set(key_of(g_detect.player, "pad").c_str(), std::to_string(i + 1));
                        }
                    g_detect.player = -1;
                    continue;
                }
            }
            if (g_cap.player >= 0 && SDL_GetTicks() - g_cap.since > 250) {  // binding capture
                // (Esc is a key like any other here, so it can be bound: issue #17. Waiting ends by itself after
                // kCaptureMs with nothing pressed.)
                const std::string b = captured(e);
                if (!b.empty()) {
                    const std::string k = g_cap.player == 2 ? std::string(cabinet_key(g_cap.action))
                                                            : key_of(g_cap.player, action_key(g_cap.action));
                    std::string cur = settings::get(k.c_str());
                    settings::set(k.c_str(), g_cap.append && !cur.empty() ? cur + "," + b : b);
                    g_cap.player = -1;
                    continue;
                }
                if (e.type == SDL_EVENT_KEY_DOWN || e.type == SDL_EVENT_MOUSE_BUTTON_DOWN ||
                    e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN || e.type == SDL_EVENT_JOYSTICK_BUTTON_DOWN)
                    continue;  // keep it from the UI while capturing
            }
            // Typing in a text box: B (or START) on the controller ends it (see below).
            if (typing && e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN &&
                (e.gbutton.button == SDL_GAMEPAD_BUTTON_EAST || e.gbutton.button == SDL_GAMEPAD_BUTTON_START))
                end_typing = true;
            ImGui_ImplSDL3_ProcessEvent(&e);
            if (e.type == SDL_EVENT_QUIT || e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) done = true;
        }
        // Binding a player's button while they aim with a separate gun or mouse: its own clicks, read with
        // Raw Input, count wherever it points. (A gun's off-screen reload jumps the cursor to a screen corner
        // and clicks there, outside this window, where the window never sees the click.)
        if (g_cap.player >= 0 && SDL_GetTicks() - g_cap.since > kCaptureMs) g_cap.player = -1;  // nothing pressed: cancelled
        if (g_cap.player == 0 || g_cap.player == 1) {
            const int b = io::input::take_raw_press(settings::get(key_of(g_cap.player, "aim").c_str()));
            if (b >= 0 && b < 5 && SDL_GetTicks() - g_cap.since > 250) {
                static const char* const kNames[5] = {"left", "right", "middle", "x1", "x2"};
                const std::string k = key_of(g_cap.player, action_key(g_cap.action)), tok = std::string("mouse:") + kNames[b];
                const std::string cur = settings::get(k.c_str());
                settings::set(k.c_str(), g_cap.append && !cur.empty() ? cur + "," + tok : tok);
                g_cap.player = -1;
            }
        }
        if (SDL_GetWindowFlags(win) & SDL_WINDOW_MINIMIZED) {
            SDL_Delay(20);
            continue;
        }
        i18n::set_language(settings::get("launcher_language"));
        ImGui_ImplSDLRenderer3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        // HOTD3_LAUNCHER_MOUSE=x,y (testing): the mouse rests there (tooltips for screenshots).
        if (const char* m = std::getenv("HOTD3_LAUNCHER_MOUSE"); m && std::strchr(m, ','))
            io.AddMousePosEvent(float(std::atof(m)), float(std::atof(std::strchr(m, ',') + 1)));
        // Fullscreen UI Scale (Harry; the Launcher page): everything bigger while the launcher fills the screen.
        {
            static const float base_ui = ui;
            float k = settings::get("launcher_fullscreen") == "1"
                          ? std::clamp(float(std::atof(settings::get("launcher_ui_scale").c_str())), 1.0f, 2.0f) : 1.0f;
            // (No bigger than leaves the launcher the room of an 800x600 screen, the least it is laid out for: past
            // that its rows are cut short.)
            if (io.DisplaySize.x > 0 && io.DisplaySize.y > 0)
                k = std::max(1.0f, std::min({k, io.DisplaySize.x / (800.0f * base_ui), io.DisplaySize.y / (600.0f * base_ui)}));
            if (const float want = base_ui * k; std::fabs(want - ui) > 0.001f) {
                ui = want;
                ImGui::GetStyle() = ImGuiStyle();  // (the sizes from scratch: scaling is on top of what is there)
                style(ui);
                ImGui::GetStyle().FontSizeBase = 17.0f * ui;
            }
        }
        if (typing) io.ConfigFlags &= ~ImGuiConfigFlags_NavEnableGamepad;
        else io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
        ImGui::NewFrame();
        if (end_typing) ImGui::ClearActiveID();
        g_typing = typing;  // (this frame: LB / RB and START are the keyboard's, not the launcher's)
        typing = io.WantTextInput && !end_typing;
        end_typing = false;
        // Fullscreen launcher (Harry): the Launcher page's choice, F11 switches it (kept when PLAY saves the settings).
        if (ImGui::IsKeyPressed(ImGuiKey_F11, false))
            settings::set("launcher_fullscreen", settings::get("launcher_fullscreen") == "1" ? "0" : "1");
        {
            const bool want_fs = settings::get("launcher_fullscreen") == "1";
            static bool is_fs = false;
            if (want_fs != is_fs) {
                is_fs = want_fs;
                SDL_SetWindowFullscreen(win, want_fs);  // (borderless, at the desktop's resolution)
            }
        }
        // The artwork, once the game files are there (checked once a second until then).
        if (static Uint64 last_try = 0; !g_art.tried && SDL_GetTicks() - last_try > 1000) {
            last_try = SDL_GetTicks();
            load_art(ren);
        }
        // Background: the house; the two heroes in the Netplay lobby with both players connected.
        const bool lobby_bg = netplay::status().state == netplay::State::Connected;
        SDL_Texture* bg = lobby_bg && g_art.heroes ? g_art.heroes : g_art.house;
        {
            // Between the single-player menus (the house) and the Netplay lobby (the heroes): a blur and fade of 0.6 s.
            static SDL_Texture* shown = nullptr;
            static SDL_Texture* from = nullptr;
            static Uint64 since = 0;
            if (bg != shown) {
                from = shown;
                shown = bg;
                since = SDL_GetTicks();
            }
            const float p = from ? std::min(1.0f, float(SDL_GetTicks() - since) / 600.0f) : 1.0f;
            const float e = p * p * (3.0f - 2.0f * p);  // (eased)
            auto blur_of = [](SDL_Texture* t) { return t == g_art.heroes ? g_art.heroes_blur : t == g_art.house ? g_art.house_blur : nullptr; };
            draw_background(bg, blur_of(bg), from, blur_of(from), e);
            if (p >= 1.0f) from = nullptr;
        }
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(io.DisplaySize);
        if (bg) ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0, 0, 0, 0));
        ImGui::Begin("launcher", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings);
        if (bg) ImGui::PopStyleColor();

        // ---- Header: the game's own logo (from its files), or its name until they're installed; a rule under it.
        {
            ImDrawList* dl = ImGui::GetWindowDrawList();
            if (g_art.logo) {
                // Laid out by the logo without the drip under the III: the rule sits right under the III's strokes and
                // the drip hangs down over it (drawn over the panels too). (Harry: "make it positioned lower, like you
                // ignored the bottom blood drooling part"; "move the line ... more closer to the logo".)
                const float h = 112.0f * ui, w = h * float(g_art.logo_w) / float(g_art.logo_h), top = 6.0f * ui;
                const ImVec2 p = ImGui::GetCursorScreenPos();
                const float rule_y = p.y + top + h * g_art.logo_body + 2 * ui, rw = ImGui::GetContentRegionAvail().x;
                dl->AddRectFilled(ImVec2(p.x, rule_y), ImVec2(p.x + rw, rule_y + 2 * ui), ImGui::GetColorU32(kBloodDim));
                // Part of the window, so the drip is always behind the Contents menu and any popup (Harry: "id like
                // it to always be behind that").
                dl->AddImage(ImTextureID(intptr_t(g_art.logo)), ImVec2(p.x + 6 * ui, p.y + top), ImVec2(p.x + 6 * ui + w, p.y + top + h));
                ImGui::SetCursorScreenPos(ImVec2(p.x, rule_y + 2 * ui));
                ImGui::Dummy(ImVec2(rw, 6 * ui));
            } else {
                ImGui::PushFont(g_fonts.title, ImGui::GetStyle().FontSizeBase * 1.9f);
                ImGui::TextColored(kBloodHover, TR("THE HOUSE OF THE DEAD III"));
                ImGui::PopFont();
                ImGui::PushFont(g_fonts.bold, 0.0f);
                ImGui::TextColored(kMuted, TR("PC RECOMPILATION"));
                ImGui::PopFont();
                const ImVec2 p = ImGui::GetCursorScreenPos();
                const float w = ImGui::GetContentRegionAvail().x;
                dl->AddRectFilled(ImVec2(p.x, p.y + 6 * ui), ImVec2(p.x + w, p.y + 8 * ui), ImGui::GetColorU32(kBloodDim));
                ImGui::Dummy(ImVec2(w, 18 * ui));
            }
        }

        // Debug mode (--debug-mode): said in big red letters at the top right of the header.
        if (game::debug_mode()) {
            ImFont* f = g_fonts.bold;
            const float fs = ImGui::GetStyle().FontSizeBase * 1.7f;
            const char* t = "DEBUG MODE ENABLED";
            const ImVec2 ts = f->CalcTextSizeA(fs, FLT_MAX, 0.0f, t);
            const ImVec2 wp = ImGui::GetWindowPos();
            const float x = wp.x + ImGui::GetWindowWidth() - ImGui::GetStyle().WindowPadding.x - ts.x - 6 * ui, y = wp.y + 22 * ui;
            ImDrawList* fg = ImGui::GetForegroundDrawList();
            fg->AddText(f, fs, ImVec2(x + 2 * ui, y + 2 * ui), IM_COL32(0, 0, 0, 220), t);
            fg->AddText(f, fs, ImVec2(x, y), IM_COL32(235, 30, 30, 255), t);
        }

        // Two players connected: the Netplay lobby takes the whole window (its own menu). When the host
        // starts, both launchers close into the game (the host's) or its picture (the other player's).
        const netplay::Status np_status = netplay::status();
        const bool in_lobby = np_status.state == netplay::State::Connected;
        if (in_lobby && np_status.lobby.starting && !done) {
            static Uint64 seen = 0;
            if (!seen) seen = SDL_GetTicks();
            if (SDL_GetTicks() - seen > 600) {  // (a moment for the guest to hear START too)
                netplay::begin_game();
                play = true;
                done = true;
            }
        }
        if (in_lobby) {
            lobby_screen(ui);
        } else {
        // ---- Pages: one per settings section, then Controls and Game files (a sidebar).
        std::vector<const char*> pages;
        for (const auto& o : settings::options()) {
            if (o.choices.size() < 2 || !std::strcmp(o.section, "Controls")) continue;  // (one choice: nothing to pick)
            if (!std::strcmp(o.section, "Debug") && !game::debug_mode()) continue;  // (only with --debug-mode)
            if (!std::strcmp(o.section, "Updates") && platform::under_launcher()) continue;  // (RecompLauncher updates the program)
            if (std::none_of(pages.begin(), pages.end(), [&](const char* x) { return !std::strcmp(x, o.section); }))
                pages.push_back(o.section);
        }
        // Most used first; the program's own options (updates, launcher) last.
        static const char* const kOrder[] = {"Game", "Coin settings", "Graphics", "Display", "Audio", "Cheats", "Updates", "Launcher", "Debug"};
        auto rank = [](const char* sct) {
            for (int i = 0; i < int(std::size(kOrder)); ++i)
                if (!std::strcmp(kOrder[i], sct)) return i;
            return int(std::size(kOrder));
        };
        std::stable_sort(pages.begin(), pages.end(), [&](const char* x, const char* y) { return rank(x) < rank(y); });
        // No game files yet: only Game files, Launcher and Updates until they're installed (Harry: "when there are no
        // game files present, please only show the Game files and Launcher and Updates contents").
        const bool have_game = install::installed();
        if (!have_game)
            pages.erase(std::remove_if(pages.begin(), pages.end(), [](const char* x) { return std::strcmp(x, "Launcher") && std::strcmp(x, "Updates"); }),
                        pages.end());
        int controls_page_i = -1, files_page_i = -1, netplay_page_i = -1;
        if (have_game) {
            controls_page_i = int(pages.size());
            pages.push_back("Controls");
        }
        files_page_i = int(pages.size());
        const int first_other_i = have_game ? controls_page_i : files_page_i;  // (the gap above the pages that aren't settings sections)
        pages.push_back("Game files");
        if (have_game) {
            netplay_page_i = int(pages.size());
            pages.push_back("Netplay");
        }

        static int page = 0;
        // (The list changes when the game gets installed: stay on Game files.)
        static bool had_game = have_game;
        if (had_game != have_game) had_game = have_game, page = files_page_i;
        if (g_show_settings) page = 0;
        g_show_settings = false;
        static const bool open_controls = std::getenv("HOTD3_LAUNCHER_TAB") && !std::strcmp(std::getenv("HOTD3_LAUNCHER_TAB"), "controls");
        if (open_controls && ImGui::GetFrameCount() < 3) page = controls_page_i;
        {
            static bool first = true;
            const bool missing = first && !install::installed();
            first = false;
            static bool failed_shown = false;  // a failed install shows why on Game files: switch to it once
            const bool failed = install::progress().state == 3;
            if (missing || (failed && !failed_shown)) page = files_page_i;
            failed_shown = failed;
        }
        if (std::getenv("HOTD3_NETPLAY_RESUME") && ImGui::GetFrameCount() < 3) page = netplay_page_i;  // (back from a netplay game)
        if (const char* pg = std::getenv("HOTD3_LAUNCHER_PAGE"); pg && ImGui::GetFrameCount() < 3)  // (testing)
            for (int i = 0; i < int(pages.size()); ++i)
                if (!std::strcmp(pages[size_t(i)], pg)) page = i;
        // Controller: LB / RB step through the pages (Harry: "I am unable to change the contents page using
        // controller ... on something like a steam deck").
        if (!g_typing && ImGui::IsKeyPressed(ImGuiKey_GamepadL1, false)) page = (page + int(pages.size()) - 1) % int(pages.size());
        if (!g_typing && ImGui::IsKeyPressed(ImGuiKey_GamepadR1, false)) page = (page + 1) % int(pages.size());
        page = std::clamp(page, 0, int(pages.size()) - 1);

        const float footer = ImGui::GetFrameHeight() * 1.6f + ImGui::GetTextLineHeightWithSpacing() + ImGui::GetStyle().ItemSpacing.y * 3;
        const float side_w = 190.0f * ui;
        ImGui::PushStyleColor(ImGuiCol_ChildBg, bg ? ImVec4(kPanel.x, kPanel.y, kPanel.z, 0.80f) : kPanel);
        // (Nav-flattened, as the page beside it: the D-pad moves between the CONTENTS list and the settings.)
        ImGui::BeginChild("nav", ImVec2(side_w, -footer), ImGuiChildFlags_NavFlattened, ImGuiWindowFlags_NoScrollbar);
        // (Every page's name fits in the list, Netplay and Game files at the bottom too: rows sized to the room.)
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ImGui::GetStyle().ItemSpacing.x, 0));
        const float nav_row_h = std::clamp((ImGui::GetContentRegionAvail().y - 40 * ui) / float(pages.size()), ImGui::GetFontSize() + 4 * ui,
                                           ImGui::GetFrameHeight() + 4 * ui);
        ImGui::Dummy(ImVec2(0, 6 * ui));
        // (A CONTENTS heading over the list, as the Windows 98 Welcome window has.)
        ImGui::SetCursorPosX(18 * ui);
        ImGui::PushFont(g_fonts.bold, ImGui::GetStyle().FontSizeBase * 0.8f);
        ImGui::TextColored(kBlood, TR("CONTENTS"));
        ImGui::PopFont();
        ImGui::Dummy(ImVec2(0, 2 * ui));
        ImGui::PushFont(g_fonts.bold, 0.0f);
        for (int i = 0; i < int(pages.size()); ++i) {
            if (i == first_other_i) {  // a gap between the settings sections and the other pages
                ImGui::Dummy(ImVec2(0, 4 * ui));
                const ImVec2 p = ImGui::GetCursorScreenPos();
                ImGui::GetWindowDrawList()->AddLine(ImVec2(p.x + 14 * ui, p.y), ImVec2(p.x + side_w - 14 * ui, p.y), ImGui::GetColorU32(kLine));
                ImGui::Dummy(ImVec2(0, 6 * ui));
            }
            const bool sel = page == i;
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float h = nav_row_h;
            ImGui::PushID(i);
            if (ImGui::InvisibleButton("page", ImVec2(side_w, h))) page = i;
            // (Moving onto a page's name with the D-pad or keys opens it, as a mouse click does.)
            if (ImGui::IsItemFocused() && ImGui::GetIO().NavVisible && page != i) page = i;
            const bool hov = ImGui::IsItemHovered();
            ImGui::PopID();
            ImDrawList* dl = ImGui::GetWindowDrawList();
            if (sel || hov) dl->AddRectFilled(p, ImVec2(p.x + side_w, p.y + h), ImGui::GetColorU32(sel ? kSelect : kHover));
            if (sel) dl->AddRectFilled(p, ImVec2(p.x + 4 * ui, p.y + h), ImGui::GetColorU32(kBlood));
            dl->AddText(ImVec2(p.x + 18 * ui, p.y + (h - ImGui::GetFontSize()) / 2), ImGui::GetColorU32(sel ? kText : kMuted), TR(pages[size_t(i)]));
        }
        ImGui::PopFont();
        ImGui::PopStyleVar();
        ImGui::EndChild();
        ImGui::PopStyleColor();
        ImGui::SameLine(0, 0);

        ImGui::PushStyleColor(ImGuiCol_ChildBg, bg ? ImVec4(0.02f, 0.025f, 0.02f, 0.62f) : ImVec4(0, 0, 0, 0));
        ImGui::BeginChild("page", ImVec2(0, -footer), ImGuiChildFlags_AlwaysUseWindowPadding | ImGuiChildFlags_NavFlattened);
        // A page with more settings than room shrinks its text until they all fit (down to 75%), instead of
        // scrolling. (Harry: "make every content setting fit on the page".)
        // (First the one-line descriptions under each setting go -- they stay in its tooltip -- then the text shrinks.)
        static std::map<int, float> fit_k;
        static std::map<int, bool> fit_compact;
        float& page_k = fit_k.try_emplace(page, 1.0f).first->second;
        bool& page_compact = fit_compact.try_emplace(page, false).first->second;
        g_compact_rows = page_compact;
        ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * page_k);
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(ImGui::GetStyle().ItemSpacing.x, ImGui::GetStyle().ItemSpacing.y * page_k));
        ImGui::PushFont(g_fonts.bold, ImGui::GetStyle().FontSizeBase * 1.3f);
        ImGui::TextUnformatted(TR(pages[size_t(page)]));
        ImGui::PopFont();
        ImGui::Dummy(ImVec2(0, 4 * ui));
        const float label_w = ImGui::GetContentRegionAvail().x * 0.42f;
        // HOTD3_LAUNCHER_SCROLL=1 (testing): the end of the page, for screenshots.
        static const bool scroll_end = std::getenv("HOTD3_LAUNCHER_SCROLL") != nullptr;
        if (scroll_end && ImGui::GetFrameCount() > 3) ImGui::SetScrollY(ImGui::GetScrollMaxY());
        if (page == controls_page_i) {
            controls_page(label_w);
        } else if (page == files_page_i) {
            game_files_page(win, label_w);
        } else if (page == netplay_page_i) {
            netplay_page(label_w);
        } else {
        int row_i = 0;
        // Cheats page: "Light Cheats" (they change nothing about the score) and "Heavy Cheats" (a game with any of
        // them on goes into the cheat rankings), and a notice at the top while a heavy one is on (Harry).
        const bool cheats_page = !std::strcmp(pages[size_t(page)], "Cheats");
        if (cheats_page && (settings::get("cheat_ammo") != "0" || settings::get("cheat_turbo") != "0" || settings::get("cheat_instant_reload") != "0" ||
                            settings::get("cheat_lives") != "0" || settings::get("debug_stage_select") == "on")) {
            ImGui::TextColored(ImVec4(1.0f, 0.62f, 0.15f, 1.0f), "%s", TR("Heavy Cheats Enabled - Using Cheated Rankings Table"));
            ImGui::Spacing();
        }
        for (const auto& o : settings::options()) {
            if (o.choices.size() < 2 || std::strcmp(o.section, pages[size_t(page)]) || !settings::shown(o)) continue;
            if (cheats_page && (!std::strcmp(o.key, "ai_partner") || !std::strcmp(o.key, "cheat_fast_forward") ||
                                !std::strcmp(o.key, "cheat_ammo"))) {
                if (row_i) ImGui::Spacing();
                ImGui::SeparatorText(!std::strcmp(o.key, "cheat_ammo") ? TR("Heavy Cheats")
                                     : !std::strcmp(o.key, "ai_partner") ? TR("AI Partner") : TR("Light Cheats"));
                row_i = 0;  // (no hairline under the heading)
            }
            if (row_i++ > 0) {  // a hairline between settings
                const ImVec2 p = ImGui::GetCursorScreenPos();
                ImGui::GetWindowDrawList()->AddLine(ImVec2(p.x, p.y - ImGui::GetStyle().ItemSpacing.y / 2 - 1),
                                                    ImVec2(p.x + ImGui::GetContentRegionAvail().x, p.y - ImGui::GetStyle().ItemSpacing.y / 2 - 1),
                                                    ImGui::GetColorU32(kZebra));
            }
            const ImVec2 row0 = ImGui::GetCursorScreenPos();
            // (The Test Menu cursor is always shown while the Mouse cursor setting shows it: locked on.)
            const bool forced_on = !std::strcmp(o.key, "test_menu_cursor") && settings::get("show_cursor") == "on";
            const bool locked = settings::overridden(o.key) || forced_on;
            std::string cur = forced_on ? std::string("on") : settings::get(o.key);
            // (Stage Selection's "Ending only" is a Debug mode choice: without it, the final chapter stands in.)
            const bool no_ending = !std::strcmp(o.key, "debug_stage") && !game::debug_mode();
            if (no_ending && cur == "6") cur = "5";
            const char* cur_label = cur.c_str();
            for (const auto& c : o.choices)
                if (cur == c.value) cur_label = TR(c.label);
            // Name, and under it what it does (the first sentence; the rest is in the tooltip).
            ImGui::BeginGroup();
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(TR(o.label));
            float row_bottom = ImGui::GetCursorScreenPos().y;
            // (The AI Partner's two rows: their whole description goes under the row, full width.)
            const bool long_help = !std::strcmp(o.key, "ai_partner") || !std::strcmp(o.key, "ai_dialogue");
            if (*o.help && !g_compact_rows && !long_help) {
                std::string first = TR(o.help);
                if (const size_t dot = first.find(". "); dot != std::string::npos) first.resize(dot + 1);
                ImGui::SetCursorScreenPos(ImVec2(row0.x, ImGui::GetCursorScreenPos().y - ImGui::GetStyle().ItemSpacing.y - 2 * ui));
                ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + label_w - 20 * ui);
                ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 0.82f);
                ImGui::TextColored(kMuted, "%s", first.c_str());
                ImGui::PopFont();
                ImGui::PopTextWrapPos();
                row_bottom = ImGui::GetCursorScreenPos().y;
            }
            ImGui::EndGroup();
            ImGui::SetCursorScreenPos(row0);
            ImGui::SameLine(label_w);
            const bool ff_row = !std::strcmp(o.key, "cheat_fast_forward");  // + its key, next to it
            ImGui::SetNextItemWidth(ff_row ? ImGui::GetContentRegionAvail().x * 0.3f : -1.0f);
            ImGui::BeginDisabled(locked);
            if (ImGui::BeginCombo((std::string("##") + o.key).c_str(), cur_label)) {
                for (const auto& c : o.choices) {
                    if (!std::strcmp(o.key, "renderer") && !std::strcmp(c.value, "vulkan") && !vulkan_built()) continue;
                    if (no_ending && !std::strcmp(c.value, "6")) continue;
                    const bool sel = cur == c.value;
                    if (ImGui::Selectable(TR(c.label), sel)) settings::set(o.key, c.value);
                    if (sel) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort)) {
                if (forced_on) tooltip(TR("Shown: \"Mouse cursor\" is on, which shows it everywhere."));
                else if (locked) tooltip(TR("Set by %s=%s in the environment"), o.env, cur.c_str());
                else if (*o.help) tooltip("%s", TR(o.help));
            }
            if (ff_row) {
                const ImGuiStyle& st = ImGui::GetStyle();
                const float dw = ImGui::CalcTextSize(TR("Default")).x + st.FramePadding.x * 2;
                const bool cap = g_cap.player == 2 && g_cap.action == 3;
                const std::string bind = settings::get("fast_forward");
                ImGui::SameLine();
                ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
                const std::string text = cap ? capture_prompt(TR("Press a key or button..."))
                                             : std::string(TR("Hold:")) + " " + (bind.empty() ? std::string(TR("(none)")) : pretty_list(bind));
                if (ImGui::Button((text + "##ffkey").c_str(), ImVec2(ImGui::GetContentRegionAvail().x - dw - st.ItemSpacing.x, 0)))
                    g_cap = {2, 3, false, SDL_GetTicks()};
                ImGui::PopStyleVar();
                if (!cap && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                    tooltip(TR("The key or button to hold for fast-forward. Click, then press it."));
                ImGui::SameLine();
                if (ImGui::Button(TR("Default##ffkey"), ImVec2(dw, 0)))
                    for (const auto& d : settings::options())
                        if (!std::strcmp(d.key, "fast_forward")) settings::set("fast_forward", d.def);
            }
            if (ImGui::GetCursorScreenPos().y < row_bottom) ImGui::SetCursorScreenPos(ImVec2(row0.x, row_bottom));
            if (long_help) {
                ImGui::PushTextWrapPos(0.0f);
                ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 0.82f);
                ImGui::TextColored(kMuted, "%s", TR(o.help));
                ImGui::PopFont();
                ImGui::PopTextWrapPos();
            }
            if (!std::strcmp(o.key, "crosshair_size")) crosshair_image_rows(win, label_w);
            if (!std::strcmp(o.key, "gunmark_style")) gunmark_previews(label_w);
            if (!std::strcmp(o.key, "hide_board_id") && cur == "off") board_id_rows(label_w);
            // (Harry: "put text underneath it saying \"Controllers must be using a wired connection for the speaker to
            // work.\"")
            if (!std::strcmp(o.key, "ds_speaker")) {
                ImGui::SetCursorPosX(label_w);
                ImGui::PushTextWrapPos(0.0f);
                ImGui::PushFont(nullptr, ImGui::GetStyle().FontSizeBase * 0.82f);
                ImGui::TextColored(kMuted, "%s", TR("Controllers must be using a wired connection for the speaker to work."));
                ImGui::PopFont();
                ImGui::PopTextWrapPos();
            }
            if (!std::strcmp(o.key, "shader_cache") && cur == "0") {
                ImGui::SetCursorPosX(label_w);
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.3f, 1.0f),
                                   TR("Warning: with the shader cache off the game will stutter whenever something "
                                   "new appears, every time you play."));
                ImGui::PopTextWrapPos();
            }
        }
        if (!std::strcmp(pages[size_t(page)], "Debug")) debug_page_extras(label_w);
        if (!std::strcmp(pages[size_t(page)], "Game")) game_page_extras();
        if (!std::strcmp(pages[size_t(page)], "Cheats")) cheats_page_extras();
        if (!std::strcmp(pages[size_t(page)], "Audio")) custom_music_box(win);
        else music_preview::stop();  // (off the page: no music)
        }
        {
            const float content = ImGui::GetCursorPosY() + ImGui::GetStyle().WindowPadding.y, room = ImGui::GetWindowHeight();
            if (content > room + 1.0f) {
                if (!page_compact) page_compact = true;
                else page_k = std::max(0.78f, page_k * std::max(0.9f, room / content));
            }
        }
        ImGui::PopStyleVar();
        ImGui::PopFont();
        ImGui::EndChild();
        ImGui::PopStyleColor();

        ImGui::Dummy(ImVec2(0, ImGui::GetStyle().ItemSpacing.y));
        const float bh = ImGui::GetFrameHeight() * 1.6f;
        const float bw = 230.0f * ui, qw = 120.0f * ui;
        const float row_y = ImGui::GetCursorPosY();
        // Left of the buttons: the log link and where the settings are kept.
        ImGui::SetCursorPosY(row_y + (bh - ImGui::GetTextLineHeightWithSpacing() * 2) / 2 + 6.0f * ui);  // (a little lower -- Harry)
        ImGui::BeginGroup();
        if (g_just_installed && install::installed())
            ImGui::TextColored(ImVec4(0.45f, 0.85f, 0.45f, 1.0f), TR("Installed. Check the settings, then press PLAY."));
        if (*game::kUpdateRepo) {  // the project's page (once it has a repository: game.h)
            if (g_foot_focus == 1) ImGui::SetKeyboardFocusHere(), g_foot_focus = 0;
            ImGui::PushItemFlag(ImGuiItemFlags_NoNav, !g_foot_row);
            const bool gh = ImGui::SmallButton(TR("GitHub page"));
            ImGui::PopItemFlag();
            if (gh) SDL_OpenURL((std::string("https://github.com/") + game::kUpdateRepo).c_str());
            if (ImGui::IsItemHovered()) tooltip(TR("The project's page: releases, news and problem reports."));
            g_gh_focused = ImGui::IsItemFocused();
            if (ImGui::IsItemFocused() && pad_right()) g_foot_focus = 2;
            ImGui::SameLine();
        }
        if (g_update_dismissed && updater::state() == updater::State::kAvailable) {  // "Not now": offer again here
            const std::string l = std::string(TR("Update to")) + " " + updater::latest_version();
            if (ImGui::SmallButton(l.c_str())) g_update_dismissed = g_update_opened = false;
            ImGui::SameLine();
        }
        const float saved_x = ImGui::GetCursorPosX();
        ImGui::TextColored(kMuted, TR("Settings are saved when you press PLAY"));
        if (ImGui::IsItemHovered()) tooltip("%s", privacy::scrub(settings::file_path()).c_str());  // (in screenshots too)
        if (SDL_HasGamepad()) {  // (with a controller: how to get around; on its own line -- it ran under the Quit button)
            ImGui::SetCursorPosX(saved_x);  // (lined up with the text above -- Harry)
            ImGui::TextColored(kMuted, TR("D-pad: move   A: select   START: Play"));
        }
        ImGui::EndGroup();
        ImGui::SetCursorPos(ImVec2(ImGui::GetWindowContentRegionMax().x - bw - qw - ImGui::GetStyle().ItemSpacing.x, row_y));
        if (g_foot_focus == 2) ImGui::SetKeyboardFocusHere(), g_foot_focus = 0;
        ImGui::PushItemFlag(ImGuiItemFlags_NoNav, !g_foot_row);
        if (ImGui::Button(TR("Quit"), ImVec2(qw, bh))) done = true;
        ImGui::PopItemFlag();
        const bool quit_focused = ImGui::IsItemFocused();
        if (ImGui::IsItemFocused() && pad_right()) g_foot_focus = 3;
        if (ImGui::IsItemFocused() && pad_left() && *game::kUpdateRepo) g_foot_focus = 1;
        ImGui::SameLine();
        ImGui::PushFont(g_fonts.bold, ImGui::GetStyle().FontSizeBase * 1.15f);
        ImGui::PushStyleColor(ImGuiCol_Button, kBlood);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, kBloodHover);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, kBloodDim);
        // Controller: START goes to PLAY (Quit is one step left of it, the settings back up); START again plays.
        // (Harry: "You cant select the PLAY or Quit buttons with a controller".)
        static bool play_focused = false;
        const bool pad_start = !g_typing && ImGui::IsKeyPressed(ImGuiKey_GamepadStart, false);
        if (ImGui::IsWindowAppearing() || (pad_start && !play_focused) || g_foot_focus == 3) ImGui::SetKeyboardFocusHere(), g_foot_focus = 0;
        // One button: PLAY once the game is installed; before that INSTALL installs from the
        // picked files. It doesn't start the game: the launcher stays open on Settings so players
        // can set things up first, and the button becomes PLAY.
        static bool install_pressed = false;
        install::Progress& ipr = install::progress();
        const bool installing = ipr.state == 1;
        const bool ready = !installing && install::installed();
        const bool can_install = !installing && !ready && have_files();
        if (install_pressed && !installing) {
            install_pressed = false;
            if (ready) g_just_installed = g_show_settings = true;
        }
        char label[96];
        if (ready) std::snprintf(label, sizeof label, "%s", TR("PLAY"));
        else if (installing) std::snprintf(label, sizeof label, TR("Installing... %d%%"), int(ipr.fraction * 100.0f));
        else if (can_install) std::snprintf(label, sizeof label, "%s", TR("INSTALL"));
        else std::snprintf(label, sizeof label, "%s", TR("PLAY (pick game files)"));
        ImGui::BeginDisabled(!ready && !can_install);
        const bool was_focused = play_focused;
        bool pressed = ImGui::Button(label, ImVec2(bw, bh));
        play_focused = ImGui::IsItemFocused();
        if (play_focused && pad_left()) g_foot_focus = 2;
        g_foot_row = g_gh_focused || quit_focused || play_focused;
        pressed = pressed || ((g_press_main || (pad_start && was_focused)) && (ready || can_install));
        g_press_main = false;
        if (pressed) {
            if (ready) {
                play = true;
                done = true;
            } else {
                settings::save();  // keep the chosen install folder
                install::start(g_files);
                install_pressed = true;
            }
        }
        ImGui::EndDisabled();
        ImGui::PopStyleColor(3);
        ImGui::PopFont();
        update_window();
        }  // (not in the lobby)
        ImGui::End();

        ImGui::Render();
        SDL_SetRenderScale(ren, io.DisplayFramebufferScale.x, io.DisplayFramebufferScale.y);
        SDL_SetRenderDrawColor(ren, 15, 18, 26, 255);
        SDL_RenderClear(ren);
        ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), ren);
        // HOTD3_LAUNCHER_AUTODIR=folder (testing): pick it as the install folder at frame 3.
        if (const char* ad = std::getenv("HOTD3_LAUNCHER_AUTODIR"); ad && ImGui::GetFrameCount() == 3) {
            std::lock_guard lk(g_pick_m);
            g_picked[2] = ad;
        }
        // HOTD3_LAUNCHER_AUTOINSTALL="zip|chd" or "netboot.bin" (testing): pick these files and press INSTALL at
        // frame 5, as a player would.
        if (const char* ai = std::getenv("HOTD3_LAUNCHER_AUTOINSTALL"); ai && ImGui::GetFrameCount() == 5) {
            const std::string v = ai;
            const size_t bar = v.find('|');
            if (bar != std::string::npos) g_files = {v.substr(0, bar), v.substr(bar + 1), {}};
            else g_files = {{}, {}, v};  // a net boot image
            g_files_init = true;
            g_press_main = true;
        }
        // HOTD3_NETPLAY_HOST=port / HOTD3_NETPLAY_JOIN=address (testing): host, or join that host, at frame 3.
        if (ImGui::GetFrameCount() == 3) {
            std::string e;
            if (const char* nh = std::getenv("HOTD3_NETPLAY_HOST")) netplay::host("Harry", uint16_t(std::atoi(nh)), e);
            if (const char* nj = std::getenv("HOTD3_NETPLAY_JOIN")) netplay::join("Tester", nj, e);
        }
        // HOTD3_NETPLAY_AUTOSTART=1 (testing): ready as soon as connected; the host starts when both are.
        if (std::getenv("HOTD3_NETPLAY_AUTOSTART")) {
            const netplay::Status ns = netplay::status();
            if (ns.state == netplay::State::Connected && ImGui::GetFrameCount() % 30 == 0) {
                if (!(ns.is_host ? ns.lobby.host_ready : ns.lobby.guest_ready)) netplay::set_ready(true);
                else if (ns.is_host && ns.lobby.guest_ready) netplay::start();
            }
        }
        if (g_start_calibration && install::installed()) {  // (Controls: Calibrate Player 1/2)
            play = true;
            done = true;
        }
        // HOTD3_LAUNCHER_AUTOPLAY=N (testing): press PLAY after N frames, as a player would.
        if (const char* ap = std::getenv("HOTD3_LAUNCHER_AUTOPLAY"); ap && ImGui::GetFrameCount() >= std::atoi(ap) &&
                                                                  install::progress().state != 1 && install::installed()) {
            play = true;
            done = true;
        }
        // HOTD3_LAUNCHER_SHOT=file.ppm: save the launcher as drawn (from frame 20, 10 frames after any
        // install has finished) and close it (testing).
        static bool shot_taken = false;
        static int idle_frames = 0;  // frames since no install is running
        const bool update_busy = updater::state() == updater::State::kChecking || updater::state() == updater::State::kDownloading;
        idle_frames = install::progress().state == 1 || update_busy ? 0 : idle_frames + 1;
        if (const char* shot = std::getenv("HOTD3_LAUNCHER_SHOT");
            shot && !shot_taken && ImGui::GetFrameCount() >= 20 && idle_frames >= 10 &&
            (!std::getenv("HOTD3_LAUNCHER_MOUSE") || ImGui::GetTime() >= 1.0)) {  // (a tooltip needs a moment)
            shot_taken = true;
            if (SDL_Surface* s = SDL_RenderReadPixels(ren, nullptr)) {
                SDL_Surface* rgb = SDL_ConvertSurface(s, SDL_PIXELFORMAT_RGB24);
                if (std::FILE* f = rgb ? std::fopen(shot, "wb") : nullptr) {
                    std::fprintf(f, "P6\n%d %d\n255\n", rgb->w, rgb->h);
                    for (int y = 0; y < rgb->h; ++y) std::fwrite(static_cast<const char*>(rgb->pixels) + y * rgb->pitch, 1, size_t(rgb->w) * 3, f);
                    std::fclose(f);
                }
                if (rgb) SDL_DestroySurface(rgb);
                SDL_DestroySurface(s);
            }
            done = true;
        }
        SDL_RenderPresent(ren);
        if (!win_shown) {
            win_shown = true;
            SDL_ShowWindow(win);
            SDL_RaiseWindow(win);
            platform::bring_to_front(SDL_GetPointerProperty(SDL_GetWindowProperties(win), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
            if (fill && !std::getenv("HOTD3_LAUNCHER_DISPLAY")) SDL_MaximizeWindow(win);  // all of a small screen
        }
    }

    music_preview::stop();
    if (netplay::game_role() == netplay::Role::None) netplay::disconnect();  // (in a netplay game: kept)
    ImGui_ImplSDLRenderer3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext();
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    // Saved on every way out, Play, Quit and the window's X (Harry): changes made before quitting are kept.
    if (!settings::save()) std::fprintf(stderr, "[launcher] could not save the settings file\n");
    return play;
}

void set_window_icon(SDL_Window* win) {
    if (!win) return;
    if (SDL_Surface* ic = game_icon()) SDL_SetWindowIcon(win, ic);
}

}  // namespace hotd3::launcher
