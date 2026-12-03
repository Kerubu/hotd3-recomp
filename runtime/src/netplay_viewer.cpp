// Netplay, the joining player's side: a window showing the host's game (picture and sound sent by
// the host), the player's own crosshair drawn here at once, and their aim and buttons sent back.
#include "netplay.h"
#include "netplay_internal.h"
#include "settings.h"
#include "game.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "stb_image.h"  // (implementation in gpu/crosshair_image.cpp, JPEG included)

namespace hotd3::netplay {
namespace {

struct Meta {
    float ext = 0;
    uint8_t on[2] = {0, 0};
    float cx[2] = {320, 320}, cy[2] = {240, 240};
};

float get_f32(const uint8_t* p) {
    uint32_t u = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// A ring with a dot, in the player's colour (P1 red, P2 blue, as the cabinet's guns).
void draw_mark(SDL_Renderer* r, float x, float y, float rad, int player) {
    if (player == 0) SDL_SetRenderDrawColor(r, 255, 60, 50, 255);
    else SDL_SetRenderDrawColor(r, 70, 140, 255, 255);
    SDL_FPoint pts[33];
    for (int k = 0; k < 3; ++k) {  // three rings: a thick line
        const float rr = rad + float(k) - 1.0f;
        for (int i = 0; i <= 32; ++i) {
            const float a = float(i) * 6.2831853f / 32.0f;
            pts[i] = {x + std::cos(a) * rr, y + std::sin(a) * rr};
        }
        SDL_RenderLines(r, pts, 33);
    }
    const SDL_FRect dot{x - 2, y - 2, 4, 4};
    SDL_RenderFillRect(r, &dot);
}

void text(SDL_Renderer* r, float x, float y, const std::string& s, float scale) {
    SDL_SetRenderScale(r, scale, scale);
    SDL_SetRenderDrawColor(r, 0, 0, 0, 200);
    SDL_RenderDebugText(r, x / scale + 1, y / scale + 1, s.c_str());
    SDL_SetRenderDrawColor(r, 240, 240, 240, 255);
    SDL_RenderDebugText(r, x / scale, y / scale, s.c_str());
    SDL_SetRenderScale(r, 1, 1);
}

}  // namespace

int run_viewer() {
    const int me = my_player(), host = remote_player();
    SDL_InitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD);
    if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) std::fprintf(stderr, "[netplay] audio: %s\n", SDL_GetError());
    const std::string title = std::string(game::window_title()) + " - Netplay with " + detail::peer_name() + " (Player " +
                              std::to_string(me + 1) + ")";
    SDL_Window* win = SDL_CreateWindow(title.c_str(), 1280, 720, SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!win) {
        std::fprintf(stderr, "[netplay] viewer window: %s\n", SDL_GetError());
        disconnect();
        return 1;
    }
    if (settings::get("fullscreen") == "1") SDL_SetWindowFullscreen(win, true);
    SDL_Renderer* ren = SDL_CreateRenderer(win, nullptr);
    if (!ren) {
        std::fprintf(stderr, "[netplay] viewer renderer: %s\n", SDL_GetError());
        SDL_DestroyWindow(win);
        disconnect();
        return 1;
    }
    SDL_SetRenderVSync(ren, 1);
    SDL_HideCursor();

    // Sound: played as it comes, after a short cushion (40 ms) against the network's unevenness.
    const SDL_AudioSpec spec{SDL_AUDIO_S16LE, 2, 48000};
    SDL_AudioStream* audio = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, nullptr, nullptr);
    if (audio) {
        // (The master volume setting is 0..1; the host's sound comes at the host's own level.)
        const std::string v = settings::get("volume");
        if (!v.empty()) SDL_SetAudioStreamGain(audio, std::clamp(float(std::atof(v.c_str())), 0.0f, 1.0f));
        detail::set_audio_out(audio);
    } else {
        std::fprintf(stderr, "[netplay] no audio device: %s\n", SDL_GetError());
    }
    bool audio_playing = false;

    std::vector<SDL_Gamepad*> pads;
    SDL_Texture* tex = nullptr;
    int tex_w = 0, tex_h = 0;
    Meta meta;
    std::vector<uint8_t> blob;
    float aim_x = 320, aim_y = 240;
    bool pad_aims = false;  // the stick moved last (else the mouse / gun)
    unsigned mouse_held = 0, key_held = 0;
    uint16_t counts[6] = {};  // presses so far: trigger, reload, pedal, change, start, coin
    Uint64 last_send = 0, last_pic = 0, leave_asked = 0, lost_at = 0;
    bool done = false;
    bool stats = false;  // F1: the connection's numbers in a corner
    int stream_step = 0, pics_this_second = 0, pics_per_second = 0;
    Uint64 second_start = 0;
    Uint64 tick = SDL_GetTicksNS();
    std::fprintf(stderr, "[netplay] viewer: Player %d, host %s\n", me + 1, detail::peer_name().c_str());

    // The picture's place in the window (render pixels), and the game coordinates across it.
    SDL_FRect pic{0, 0, 0, 0};
    auto to_game = [&](float rx, float ry, float& gx, float& gy) {
        if (pic.w <= 0 || pic.h <= 0) return;
        gx = -meta.ext + (rx - pic.x) / pic.w * (640.0f + 2 * meta.ext);
        gy = (ry - pic.y) / pic.h * 480.0f;
        gx = std::clamp(gx, -meta.ext, 640.0f + meta.ext);
        gy = std::clamp(gy, 0.0f, 480.0f);
    };
    auto to_screen = [&](float gx, float gy, float& sx, float& sy) {
        sx = pic.x + (gx + meta.ext) / (640.0f + 2 * meta.ext) * pic.w;
        sy = pic.y + gy / 480.0f * pic.h;
    };
    // Actions: 0 trigger, 1 reload (the pump), 2 pedal, 3 change, 4 start, 5 coin.
    auto press = [&](int a) { ++counts[a]; last_send = 0; };
    auto pad_action = [](int b) {
        switch (b) {
            case SDL_GAMEPAD_BUTTON_SOUTH: return 0;
            case SDL_GAMEPAD_BUTTON_EAST: case SDL_GAMEPAD_BUTTON_WEST: case SDL_GAMEPAD_BUTTON_LEFT_SHOULDER: return 1;
            case SDL_GAMEPAD_BUTTON_START: return 4;
            case SDL_GAMEPAD_BUTTON_BACK: return 5;
            default: return -1;
        }
    };
    auto key_action = [](SDL_Keycode k) {
        switch (k) {
            case SDLK_SPACE: return 0;
            case SDLK_R: return 1;
            case SDLK_RETURN: case SDLK_1: case SDLK_2: return 4;
            case SDLK_5: return 5;
            default: return -1;
        }
    };

    while (!done) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            switch (e.type) {
                case SDL_EVENT_QUIT: case SDL_EVENT_WINDOW_CLOSE_REQUESTED: done = true; break;
                case SDL_EVENT_GAMEPAD_ADDED:
                    if (SDL_Gamepad* g = SDL_OpenGamepad(e.gdevice.which)) pads.push_back(g);
                    break;
                case SDL_EVENT_GAMEPAD_REMOVED:
                    std::erase_if(pads, [&](SDL_Gamepad* g) { return SDL_GetGamepadID(g) == e.gdevice.which; });
                    break;
                case SDL_EVENT_MOUSE_MOTION: {
                    float rx = e.motion.x, ry = e.motion.y;
                    SDL_RenderCoordinatesFromWindow(ren, e.motion.x, e.motion.y, &rx, &ry);
                    to_game(rx, ry, aim_x, aim_y);
                    pad_aims = false;
                    break;
                }
                case SDL_EVENT_MOUSE_BUTTON_DOWN: case SDL_EVENT_MOUSE_BUTTON_UP: {
                    // Left: trigger; right: reload (the pump); middle: start.
                    const int a = e.button.button == SDL_BUTTON_LEFT ? 0 : e.button.button == SDL_BUTTON_RIGHT ? 1
                                : e.button.button == SDL_BUTTON_MIDDLE ? 4 : -1;
                    if (a < 0) break;
                    if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN) { mouse_held |= 1u << a; press(a); }
                    else mouse_held &= ~(1u << a);
                    break;
                }
                case SDL_EVENT_KEY_DOWN: case SDL_EVENT_KEY_UP: {
                    if (e.key.key == SDLK_ESCAPE && e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat) {
                        // Twice within 3 s leaves (once shows how).
                        if (leave_asked && SDL_GetTicksNS() - leave_asked < 3'000'000'000ull) done = true;
                        else leave_asked = SDL_GetTicksNS();
                        break;
                    }
                    if (e.key.key == SDLK_F1 && e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat) {
                        stats = !stats;
                        break;
                    }
                    if ((e.key.key == SDLK_F11 || (e.key.key == SDLK_RETURN && (e.key.mod & SDL_KMOD_ALT))) &&
                        e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat) {
                        SDL_SetWindowFullscreen(win, !(SDL_GetWindowFlags(win) & SDL_WINDOW_FULLSCREEN));
                        break;
                    }
                    const int a = key_action(e.key.key);
                    if (a < 0) break;
                    if (e.type == SDL_EVENT_KEY_DOWN) { if (!e.key.repeat) { key_held |= 1u << a; press(a); } }
                    else key_held &= ~(1u << a);
                    break;
                }
                case SDL_EVENT_GAMEPAD_BUTTON_DOWN: {
                    const int a = pad_action(e.gbutton.button);
                    if (a >= 0) press(a);
                    break;
                }
                case SDL_EVENT_GAMEPAD_AXIS_MOTION:
                    // The triggers: right fires, left reloads (pressed past half way).
                    if (e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER || e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER) {
                        static bool was[2] = {false, false};
                        const int k = e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER ? 0 : 1;
                        const bool on = e.gaxis.value > 16000;
                        if (on && !was[k]) press(k);
                        was[k] = on;
                    }
                    break;
                default: break;
            }
        }
        const Uint64 now = SDL_GetTicksNS();
        const float dt = std::min(0.1f, float(now - tick) * 1e-9f);
        tick = now;

        // Gamepads: the right stick moves the aim; held buttons.
        unsigned pad_held = 0;
        for (SDL_Gamepad* g : pads) {
            auto axis = [&](SDL_GamepadAxis a) {
                const float v = float(SDL_GetGamepadAxis(g, a)) / 32767.0f, dz = 0.15f;
                return std::fabs(v) < dz ? 0.0f : std::copysign((std::fabs(v) - dz) / (1.0f - dz), v);
            };
            const float ax = axis(SDL_GAMEPAD_AXIS_RIGHTX), ay = axis(SDL_GAMEPAD_AXIS_RIGHTY);
            if (ax != 0 || ay != 0) {
                pad_aims = true;
                aim_x = std::clamp(aim_x + ax * 700.0f * dt, -meta.ext, 640.0f + meta.ext);
                aim_y = std::clamp(aim_y + ay * 700.0f * dt, 0.0f, 480.0f);
            }
            for (int b = 0; b < SDL_GAMEPAD_BUTTON_COUNT; ++b)
                if (SDL_GetGamepadButton(g, SDL_GamepadButton(b)))
                    if (const int a = pad_action(b); a >= 0) pad_held |= 1u << a;
            if (SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) > 16000) pad_held |= 1u;
            if (SDL_GetGamepadAxis(g, SDL_GAMEPAD_AXIS_LEFT_TRIGGER) > 16000) pad_held |= 2u;
        }
        (void)pad_aims;
        // HOTD3_NETPLAY_TEST_START=1 (testing): press start 4 s after the first picture, as a player would.
        if (std::getenv("HOTD3_NETPLAY_TEST_START") && last_pic) {
            static Uint64 first_pic = now;
            static bool pressed = false;
            if (!pressed && now - first_pic > 4'000'000'000ull) { press(4); pressed = true; }
        }
        // Controls to the host: every 4 ms at most (a press goes at once).
        if (!last_send || now - last_send >= 4'000'000ull) {
            detail::send_input(aim_x, aim_y, mouse_held | key_held | pad_held, counts);
            last_send = now;
        }

        // The newest picture.
        constexpr size_t kHead = 28;  // ext, two crosshair marks, step, pad, two aims, width, height
        if (detail::take_picture(blob) && blob.size() > kHead) {
            const uint8_t* p = blob.data();
            Meta m;
            m.ext = get_f32(p);
            m.on[0] = p[4];
            m.on[1] = p[5];
            stream_step = p[6];
            for (int k = 0; k < 2; ++k) { m.cx[k] = get_f32(p + 8 + k * 8); m.cy[k] = get_f32(p + 12 + k * 8); }
            ++pics_this_second;
            if (!std::isfinite(m.ext) || m.ext < 0 || m.ext > 400) m.ext = 0;
            meta = m;
            int w = 0, h = 0, n = 0;
            if (const char* dj = std::getenv("HOTD3_NETPLAY_DUMP_JPG"))  // (testing: the last picture as sent)
                if (std::FILE* f = std::fopen(dj, "wb")) { std::fwrite(p + kHead, 1, blob.size() - kHead, f); std::fclose(f); }
            if (stbi_uc* px = stbi_load_from_memory(p + kHead, int(blob.size() - kHead), &w, &h, &n, 4)) {
                if (!tex || tex_w != w || tex_h != h) {
                    if (tex) SDL_DestroyTexture(tex);
                    tex = SDL_CreateTexture(ren, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STREAMING, w, h);
                    if (tex) SDL_SetTextureScaleMode(tex, SDL_SCALEMODE_LINEAR);
                    tex_w = w;
                    tex_h = h;
                }
                if (tex) SDL_UpdateTexture(tex, nullptr, px, w * 4);
                stbi_image_free(px);
                last_pic = now;
            }
        }
        if (audio && !audio_playing && SDL_GetAudioStreamQueued(audio) >= 48000 * 4 * 40 / 1000) {
            SDL_ResumeAudioStreamDevice(audio);
            audio_playing = true;
        }

        // Draw: the picture letterboxed, the crosshairs, and any message.
        int ow = 0, oh = 0;
        SDL_GetCurrentRenderOutputSize(ren, &ow, &oh);
        SDL_SetRenderDrawColor(ren, 0, 0, 0, 255);
        SDL_RenderClear(ren);
        if (tex && tex_h > 0) {
            const float aspect = float(tex_w) / float(tex_h);
            float w = float(ow), h = w / aspect;
            if (h > float(oh)) { h = float(oh); w = h * aspect; }
            pic = {(float(ow) - w) / 2, (float(oh) - h) / 2, w, h};
            SDL_RenderTexture(ren, tex, nullptr, &pic);
            const float rad = pic.h * 14.0f / 480.0f;
            float sx, sy;
            if (meta.on[host]) { to_screen(meta.cx[host], meta.cy[host], sx, sy); draw_mark(ren, sx, sy, rad, host); }
            if (meta.on[me]) { to_screen(aim_x, aim_y, sx, sy); draw_mark(ren, sx, sy, rad, me); }
        }
        const float ts = std::max(1.0f, float(oh) / 360.0f);
        const bool present = peer_present();
        if (!present && !lost_at) lost_at = now;
        if (!present) {
            text(ren, 16 * ts, 16 * ts, "The connection to the host ended. Press Esc to close.", ts);
            if (now - lost_at > 10'000'000'000ull) done = true;
        } else if (!tex || now - last_pic > 2'000'000'000ull) {
            text(ren, 16 * ts, 16 * ts, tex ? "Waiting for the picture from the host..." : "Waiting for the host's game to start...", ts);
        }
        if (now - second_start >= 1'000'000'000ull) {
            pics_per_second = pics_this_second;
            pics_this_second = 0;
            second_start = now;
        }
        if (stats) {
            uint64_t fr = 0, dr = 0;
            detail::picture_counts(fr, dr);
            char line[160];
            std::snprintf(line, sizeof line, "ping %d ms | %d pictures/s | step %d | lost %llu of %llu | F1 hides", detail::ping_ms(),
                          pics_per_second, stream_step, (unsigned long long)dr, (unsigned long long)(fr + dr));
            text(ren, 16 * ts, float(oh) - 52 * ts, line, ts);
        }
        if (leave_asked && now - leave_asked < 3'000'000'000ull)
            text(ren, 16 * ts, float(oh) - 28 * ts, "Press Esc again to leave the game", ts);
        // HOTD3_NETPLAY_SHOT=file.ppm (testing): save the viewer 8 s after the first picture, then close.
        if (const char* shot = std::getenv("HOTD3_NETPLAY_SHOT"); shot && last_pic) {
            static Uint64 first = now;
            if (now - first > 20'000'000'000ull) {
                if (SDL_Surface* sf = SDL_RenderReadPixels(ren, nullptr)) {
                    if (SDL_Surface* rgb = SDL_ConvertSurface(sf, SDL_PIXELFORMAT_RGB24)) {
                        if (std::FILE* f = std::fopen(shot, "wb")) {
                            std::fprintf(f, "P6\n%d %d\n255\n", rgb->w, rgb->h);
                            for (int y = 0; y < rgb->h; ++y) std::fwrite(static_cast<const char*>(rgb->pixels) + y * rgb->pitch, 1, size_t(rgb->w) * 3, f);
                            std::fclose(f);
                        }
                        SDL_DestroySurface(rgb);
                    }
                    SDL_DestroySurface(sf);
                }
                uint64_t frames = 0, dropped = 0;
                detail::picture_counts(frames, dropped);
                std::fprintf(stderr, "[netplay] viewer test: %llu pictures, %llu dropped, audio queued %d bytes\n",
                             (unsigned long long)frames, (unsigned long long)dropped, audio ? SDL_GetAudioStreamQueued(audio) : -1);
                done = true;
            }
        }
        SDL_RenderPresent(ren);
    }

    detail::set_audio_out(nullptr);
    if (audio) SDL_DestroyAudioStream(audio);
    for (SDL_Gamepad* g : pads) SDL_CloseGamepad(g);
    if (tex) SDL_DestroyTexture(tex);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    disconnect();
    return 0;
}

}  // namespace hotd3::netplay
