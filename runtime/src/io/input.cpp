#include "log.h"
#include "io/input.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
extern "C" __declspec(dllimport) BOOLEAN __stdcall HidD_GetProductString(HANDLE, PVOID, ULONG);  // hid.dll
#endif
#ifdef __linux__
#include <dirent.h>
#include <fcntl.h>
#include <linux/input.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#include "gpu/gl_backend.h"
#include "gpu/nv2a.h"
#include "gpu/crosshair_image.h"
#include "pause.h"
#include "io/jvs.h"
#include "settings.h"
#include "platform.h"
#include "netplay.h"
#include "audio/pad_speaker.h"

namespace hotd3 { bool player_in_game(int p); bool person_playing(int p); bool debug_ending_player(int p); }  // hooks.cpp

namespace hotd3::ai { bool plays(int p); }
namespace hotd3::io::input {

const char* const kActions[6] = {"trigger", "reload", "pedal", "change", "start", "coin"};
const char* const kActionLabels[6] = {"Trigger", "Reload", "Pedal (E.S. slow motion)", "Change weapon", "Start",
                                      "Insert coin"};

std::string default_binding(int player, const char* action) {
    const std::string a = action;
    if (player == 0) {
        if (a == "trigger") return "mouse:left,pad:righttrigger";
        if (a == "reload") return "mouse:right,pad:lefttrigger";
        if (a == "pedal") return "key:Space,pad:a";
        if (a == "change") return "mouse:middle,key:E,pad:x";
        if (a == "start") return "key:1,pad:start,mouse:plus";
        if (a == "coin") return "key:5,pad:back,mouse:minus";
    } else {
        if (a == "trigger") return "mouse:left,pad:righttrigger";
        if (a == "reload") return "mouse:right,pad:lefttrigger";
        if (a == "pedal") return "pad:a";
        if (a == "change") return "mouse:middle,pad:x";
        if (a == "start") return "key:2,pad:start,mouse:plus";
        if (a == "coin") return "key:6,pad:back,mouse:minus";
    }
    return "";
}

namespace {

// ---------------------------------------------------------------- raw mice / lightguns
// Linux: each device read from its evdev node on a thread of its own, grabbed (so the
// system cursor doesn't also move with it). Relative mice drive a virtual crosshair;
// absolute devices (lightguns, tablets) point at a place in the window.
struct RawState {
    std::string name;
    std::atomic<float> x{320}, y{240};  // game pixels
    std::atomic<unsigned> buttons{0};   // bit 0 left, 1 right, 2 middle, 3 x1, 4 x2
    std::atomic<int> presses[16] = {};  // per button: presses since update() last took them
};
std::mutex g_raw_m;
std::map<std::string, RawState*> g_raw;  // by name ("Name" or "Name #2")

#ifdef __linux__
struct EvDev {
    std::string path, name;
    bool rel = false, abs = false;
    unsigned vid = 0, pid = 0;  // USB ids (to pair a gun's mouse with its joystick buttons)
};
bool test_bit(const unsigned long* bits, int b) { return (bits[b / (8 * sizeof(long))] >> (b % (8 * sizeof(long)))) & 1; }

std::vector<EvDev> scan_evdev(bool* access_ok) {
    std::vector<EvDev> out;
    bool any_denied = false, any_ok = false;
    DIR* d = opendir("/dev/input");
    if (!d) {
        if (access_ok) *access_ok = false;
        return out;
    }
    std::vector<std::string> nodes;
    while (dirent* e = readdir(d))
        if (!std::strncmp(e->d_name, "event", 5)) nodes.push_back(std::string("/dev/input/") + e->d_name);
    closedir(d);
    std::sort(nodes.begin(), nodes.end(), [](const std::string& a, const std::string& b) {
        return std::atoi(a.c_str() + 16) < std::atoi(b.c_str() + 16);
    });
    std::map<std::string, int> seen;
    for (const std::string& p : nodes) {
        const int fd = open(p.c_str(), O_RDONLY | O_NONBLOCK);
        if (fd < 0) {
            any_denied = true;
            continue;
        }
        any_ok = true;
        char name[256] = "?";
        ioctl(fd, EVIOCGNAME(sizeof name), name);
        unsigned long ev[(EV_MAX + 63) / 64] = {}, key[(KEY_MAX + 63) / 64] = {}, rel[(REL_MAX + 63) / 64] = {},
                      ab[(ABS_MAX + 63) / 64] = {};
        ioctl(fd, EVIOCGBIT(0, sizeof ev), ev);
        ioctl(fd, EVIOCGBIT(EV_KEY, sizeof key), key);
        ioctl(fd, EVIOCGBIT(EV_REL, sizeof rel), rel);
        ioctl(fd, EVIOCGBIT(EV_ABS, sizeof ab), ab);
        const bool button = test_bit(ev, EV_KEY) && test_bit(key, BTN_LEFT);
        EvDev dv{p, name};
        if (input_id id{}; ioctl(fd, EVIOCGID, &id) == 0) dv.vid = id.vendor, dv.pid = id.product;
        close(fd);
        dv.rel = test_bit(ev, EV_REL) && test_bit(rel, REL_X) && test_bit(rel, REL_Y);
        dv.abs = test_bit(ev, EV_ABS) && test_bit(ab, ABS_X) && test_bit(ab, ABS_Y);
        if (!button || !(dv.rel || dv.abs)) continue;
        if (dv.name.rfind("Nintendo Wii Remote", 0) == 0) continue;  // listed as Wiimotes
        const int n = ++seen[dv.name];
        if (n > 1) dv.name += " #" + std::to_string(n);
        out.push_back(dv);
    }
    // Any device that can't be opened may be the gun: say so (issue #7: on CachyOS the RS3 Reaper wasn't listed and
    // no warning showed, as the devices logind opens to the user -- gamepads -- could be read).
    (void)any_ok;
    if (access_ok) *access_ok = !any_denied;
    return out;
}

void run_evdev(EvDev dev, RawState* st) {
    const int fd = open(dev.path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "[input] can't open %s (%s): add yourself to the 'input' group\n", dev.path.c_str(), dev.name.c_str());
        return;
    }
    if (ioctl(fd, EVIOCGRAB, 1) != 0)
        std::fprintf(stderr, "[input] %s: not grabbed (the system cursor moves with it too)\n", dev.name.c_str());
    input_absinfo ax{}, ay{};
    if (dev.abs) {
        ioctl(fd, EVIOCGABS(ABS_X), &ax);
        ioctl(fd, EVIOCGABS(ABS_Y), &ay);
    }
    std::fprintf(stderr, "[input] reading %s (%s, %s)\n", dev.name.c_str(), dev.path.c_str(), dev.abs ? "absolute" : "relative");
    float ax_v = 0.5f, ay_v = 0.5f;
    for (;;) {
        input_event ev[64];
        const ssize_t n = read(fd, ev, sizeof ev);
        if (n <= 0) {
            std::fprintf(stderr, "[input] %s disconnected\n", dev.name.c_str());
            break;
        }
        for (ssize_t i = 0; i < n / ssize_t(sizeof(input_event)); ++i) {
            const input_event& e = ev[i];
            if (e.type == EV_REL && (e.code == REL_X || e.code == REL_Y)) {
                constexpr float kScale = 0.4f;  // game pixels per count (a mouse sweep ~1600 counts)
                auto& c = e.code == REL_X ? st->x : st->y;
                const float lim = e.code == REL_X ? 640.0f : 480.0f, side = e.code == REL_X ? io::aim_extent() : 0.0f;
                c = std::clamp(c.load() + float(e.value) * kScale, -32.0f - side, lim + 32.0f + side);
            } else if (e.type == EV_ABS && (e.code == ABS_X || e.code == ABS_Y)) {
                const input_absinfo& a = e.code == ABS_X ? ax : ay;
                const float v = a.maximum > a.minimum ? float(e.value - a.minimum) / float(a.maximum - a.minimum) : 0.5f;
                (e.code == ABS_X ? ax_v : ay_v) = v;
                float gx, gy;
                gpu::window_to_game(ax_v, ay_v, gx, gy);
                st->x = gx;
                st->y = gy;
            } else if (e.type == EV_KEY) {
                int bit = -1;
                switch (e.code) {
                    case BTN_LEFT: case BTN_TRIGGER: bit = 0; break;
                    case BTN_RIGHT: bit = 1; break;
                    case BTN_MIDDLE: bit = 2; break;
                    case BTN_SIDE: bit = 3; break;
                    case BTN_EXTRA: bit = 4; break;
                    default: break;
                }
                if (bit >= 0) {
                    if (e.value) {
                        st->buttons |= 1u << bit;
                        ++st->presses[bit];
                    } else {
                        st->buttons &= ~(1u << bit);
                    }
                }
            }
        }
    }
    close(fd);
}

// Wiimotes (Linux hid-wiimote): a core device (buttons) and an IR device (the sensor bar's
// dots, ABS_HAT0X..HAT3Y, 1023 = not seen), matched by their Bluetooth address (uniq).
struct WiiDev { std::string core, ir, name; };
std::vector<WiiDev> scan_wii() {
    std::vector<WiiDev> out;
    DIR* d = opendir("/dev/input");
    if (!d) return out;
    std::map<std::string, WiiDev> by_uniq;
    std::vector<std::string> order;
    while (dirent* e = readdir(d)) {
        if (std::strncmp(e->d_name, "event", 5)) continue;
        const std::string p = std::string("/dev/input/") + e->d_name;
        const int fd = open(p.c_str(), O_RDONLY | O_NONBLOCK);
        if (fd < 0) continue;
        char name[256] = "", uniq[64] = "";
        ioctl(fd, EVIOCGNAME(sizeof name), name);
        ioctl(fd, EVIOCGUNIQ(sizeof uniq), uniq);
        close(fd);
        const std::string n = name;
        if (n.rfind("Nintendo Wii Remote", 0) != 0) continue;
        const std::string u = *uniq ? uniq : n;
        if (!by_uniq.count(u)) order.push_back(u);
        WiiDev& w = by_uniq[u];
        if (n == "Nintendo Wii Remote") w.core = p;
        else if (n == "Nintendo Wii Remote IR") w.ir = p;
    }
    closedir(d);
    std::sort(order.begin(), order.end());
    for (const std::string& u : order) {
        WiiDev w = by_uniq[u];
        if (w.core.empty() || w.ir.empty()) continue;
        w.name = "Wiimote " + std::to_string(out.size() + 1);
        out.push_back(w);
    }
    return out;
}

void run_wii(WiiDev w, RawState* st) {
    int fds[2] = {open(w.core.c_str(), O_RDONLY), open(w.ir.c_str(), O_RDONLY)};
    if (fds[0] < 0 || fds[1] < 0) {
        std::fprintf(stderr, "[input] can't open %s: add yourself to the 'input' group\n", w.name.c_str());
        return;
    }
    ioctl(fds[0], EVIOCGRAB, 1);
    std::fprintf(stderr, "[input] reading %s (%s + %s)\n", w.name.c_str(), w.core.c_str(), w.ir.c_str());
    int dot[4][2];
    for (auto& d : dot) d[0] = d[1] = 1023;
    float mx = 512, my = 384;
    for (;;) {
        pollfd pf[2] = {{fds[0], POLLIN, 0}, {fds[1], POLLIN, 0}};
        if (poll(pf, 2, -1) < 0) break;
        for (int k = 0; k < 2; ++k) {
            if (!(pf[k].revents & POLLIN)) continue;
            input_event ev[64];
            const ssize_t n = read(fds[k], ev, sizeof ev);
            if (n <= 0) {
                std::fprintf(stderr, "[input] %s disconnected\n", w.name.c_str());
                close(fds[0]);
                close(fds[1]);
                return;
            }
            for (ssize_t i = 0; i < n / ssize_t(sizeof(input_event)); ++i) {
                const input_event& e = ev[i];
                if (k == 1 && e.type == EV_ABS && e.code >= ABS_HAT0X && e.code <= ABS_HAT3Y) {
                    const int idx = (e.code - ABS_HAT0X) / 2;
                    dot[idx][(e.code - ABS_HAT0X) & 1] = e.value;
                } else if (k == 1 && e.type == EV_SYN) {
                    // The sensor bar: the midpoint of the (first two) visible dots.
                    float sx = 0, sy = 0;
                    int seen = 0;
                    for (auto& d : dot)
                        if (d[0] < 1023 && d[1] < 1023 && seen < 2) {
                            sx += float(d[0]);
                            sy += float(d[1]);
                            ++seen;
                        }
                    if (seen) {
                        mx = sx / float(seen);
                        my = sy / float(seen);
                        // Camera image -> pointing direction (mirrored), with some gain: the
                        // dots cover only part of the camera's view across a screen.
                        constexpr float kGain = 1.4f;
                        const float nx = 0.5f + (0.5f - mx / 1024.0f) * kGain, ny = 0.5f + (my / 768.0f - 0.5f) * kGain;
                        float gx, gy;
                        gpu::window_to_game(nx, ny, gx, gy);
                        st->x = gx;
                        st->y = gy;
                    }
                } else if (k == 0 && e.type == EV_KEY) {
                    int bit = -1;
                    switch (e.code) {
                        case BTN_B: bit = 0; break;
                        case BTN_A: bit = 1; break;
                        case BTN_MODE: bit = 2; break;
                        case BTN_1: bit = 3; break;
                        case BTN_2: bit = 4; break;
                        case KEY_NEXT: bit = 5; break;
                        case KEY_PREVIOUS: bit = 6; break;
                        case KEY_UP: bit = 7; break;
                        case KEY_DOWN: bit = 8; break;
                        case KEY_LEFT: bit = 9; break;
                        case KEY_RIGHT: bit = 10; break;
                        default: break;
                    }
                    if (bit >= 0) {
                        if (e.value) {
                            st->buttons |= 1u << bit;
                            ++st->presses[bit];
                        } else {
                            st->buttons &= ~(1u << bit);
                        }
                    }
                }
            }
        }
    }
}
#endif  // __linux__ (evdev mice / lightguns, Wiimotes)

#ifdef _WIN32
// ---- Windows: mice / lightguns through Raw Input, Wiimotes over HID (SDL's hidapi).
// Raw Input says which device every movement and click came from, so each player's mouse or
// lightgun drives their own crosshair. Windows can't grab a device the way Linux does: every
// mouse still moves the system cursor too (the cursor is kept inside the game window while a
// separate device is in use, so a gun pointed elsewhere can't click on other windows).
// Devices are named by their product name ("Name #2" for a second one), like on Linux.
std::string utf8(const wchar_t* w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    std::string s(n > 0 ? size_t(n - 1) : 0, '\0');
    if (n > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

struct WinMouse { HANDLE h; std::string name, path; };
std::vector<WinMouse> scan_rawinput() {
    std::vector<WinMouse> out;
    UINT n = 0;
    if (GetRawInputDeviceList(nullptr, &n, sizeof(RAWINPUTDEVICELIST)) != 0 || !n) return out;
    std::vector<RAWINPUTDEVICELIST> list(n);
    n = GetRawInputDeviceList(list.data(), &n, sizeof(RAWINPUTDEVICELIST));
    if (n == UINT(-1)) return out;
    for (UINT i = 0; i < n; ++i) {
        if (list[i].dwType != RIM_TYPEMOUSE) continue;
        wchar_t path[512];
        UINT len = UINT(std::size(path));
        if (GetRawInputDeviceInfoW(list[i].hDevice, RIDI_DEVICENAME, path, &len) == UINT(-1)) continue;
        const std::string p = utf8(path);
        std::string up = p;
        for (char& c : up) c = char(std::toupper((unsigned char)c));
        if (up.find("RDP_MOU") != std::string::npos || up.find("#ROOT#") != std::string::npos ||
            up.find("\\ROOT#") != std::string::npos)
            continue;  // remote-desktop / virtual mice
        std::string name;
        HANDLE f = CreateFileW(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (f != INVALID_HANDLE_VALUE) {
            wchar_t prod[128] = {};
            if (HidD_GetProductString(f, prod, sizeof prod) && prod[0]) name = utf8(prod);
            CloseHandle(f);
        }
        if (name.empty()) {  // no product string: "Mouse (VID_xxxx&PID_yyyy)"
            const size_t v = up.find("VID_");
            name = v != std::string::npos && v + 17 <= up.size() ? "Mouse (" + up.substr(v, 17) + ")" : "Mouse";
        }
        while (!name.empty() && name.back() == ' ') name.pop_back();
        out.push_back({list[i].hDevice, name, p});
    }
    std::sort(out.begin(), out.end(), [](const WinMouse& a, const WinMouse& b) { return a.path < b.path; });
    std::map<std::string, int> seen;
    for (WinMouse& m : out)
        if (const int k = ++seen[m.name]; k > 1) m.name += " #" + std::to_string(k);
    return out;
}

std::mutex g_win_m;
std::map<std::string, RawState*> g_win_claimed;  // device name -> the player's state
std::map<HANDLE, RawState*> g_win_by_handle;      // resolved devices (nullptr: not used by a player)
std::atomic<HWND> g_game_hwnd{nullptr};
std::atomic<bool> g_win_uses_raw{false};

RawState* win_state_for(HANDLE h) {
    std::lock_guard lk(g_win_m);
    if (auto it = g_win_by_handle.find(h); it != g_win_by_handle.end()) return it->second;
    RawState* st = nullptr;
    for (const WinMouse& m : scan_rawinput())
        if (m.h == h) {
            if (auto c = g_win_claimed.find(m.name); c != g_win_claimed.end()) {
                st = c->second;
                std::fprintf(stderr, "[input] reading %s (Raw Input)\n", m.name.c_str());
            }
            break;
        }
    g_win_by_handle[h] = st;
    return st;
}

void win_mouse(HANDLE h, const RAWMOUSE& m) {
    RawState* st = win_state_for(h);
    if (!st) return;
    {  // (for bug reports: how the device reports its place)
        static std::atomic<bool> said{false};
        if ((m.lLastX || m.lLastY) && !said.exchange(true))
            std::fprintf(stderr, "[input] %s reports %s positions (flags 0x%x)\n", st->name.c_str(),
                         (m.usFlags & MOUSE_MOVE_ABSOLUTE) ? "absolute" : "relative", unsigned(m.usFlags));
    }
    if (m.usFlags & MOUSE_MOVE_ABSOLUTE) {  // lightguns, tablets: a place on the screen
        const bool virt = m.usFlags & MOUSE_VIRTUAL_DESKTOP;
        const int ox = virt ? GetSystemMetrics(SM_XVIRTUALSCREEN) : 0, oy = virt ? GetSystemMetrics(SM_YVIRTUALSCREEN) : 0;
        const int w = GetSystemMetrics(virt ? SM_CXVIRTUALSCREEN : SM_CXSCREEN), hh = GetSystemMetrics(virt ? SM_CYVIRTUALSCREEN : SM_CYSCREEN);
        const float px = float(ox) + float(m.lLastX) / 65535.0f * float(w), py = float(oy) + float(m.lLastY) / 65535.0f * float(hh);
        float nx = w > 0 ? (px - float(ox)) / float(w) : 0.5f, ny = hh > 0 ? (py - float(oy)) / float(hh) : 0.5f;
        if (HWND gw = g_game_hwnd.load()) {  // the game window's client area, in screen pixels
            RECT r;
            POINT tl{0, 0};
            if (GetClientRect(gw, &r) && ClientToScreen(gw, &tl) && r.right > 0 && r.bottom > 0) {
                nx = (px - float(tl.x)) / float(r.right);
                ny = (py - float(tl.y)) / float(r.bottom);
            }
        }
        float gx, gy;
        gpu::window_to_game(nx, ny, gx, gy);
        st->x = gx;
        st->y = gy;
    } else if (m.lLastX || m.lLastY) {  // mice: a crosshair of their own
        constexpr float kScale = 0.4f;  // game pixels per count, as on Linux
        st->x = std::clamp(st->x.load() + float(m.lLastX) * kScale, -32.0f - io::aim_extent(), 640.0f + 32.0f + io::aim_extent());
        st->y = std::clamp(st->y.load() + float(m.lLastY) * kScale, -32.0f, 480.0f + 32.0f);
    }
    static constexpr USHORT kDown[5] = {RI_MOUSE_BUTTON_1_DOWN, RI_MOUSE_BUTTON_2_DOWN, RI_MOUSE_BUTTON_3_DOWN,
                                        RI_MOUSE_BUTTON_4_DOWN, RI_MOUSE_BUTTON_5_DOWN};
    static constexpr USHORT kUp[5] = {RI_MOUSE_BUTTON_1_UP, RI_MOUSE_BUTTON_2_UP, RI_MOUSE_BUTTON_3_UP,
                                      RI_MOUSE_BUTTON_4_UP, RI_MOUSE_BUTTON_5_UP};
    for (int b = 0; b < 5; ++b) {  // left, right, middle, x1, x2
        if (m.usButtonFlags & kDown[b]) {
            st->buttons |= 1u << b;
            ++st->presses[b];
        }
        if (m.usButtonFlags & kUp[b]) st->buttons &= ~(1u << b);
    }
}

LRESULT CALLBACK raw_wndproc(HWND hw, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_INPUT) {
        alignas(8) BYTE buf[256];
        UINT sz = sizeof buf;
        if (GetRawInputData(HRAWINPUT(lp), RID_INPUT, buf, &sz, sizeof(RAWINPUTHEADER)) != UINT(-1)) {
            const RAWINPUT* ri = reinterpret_cast<const RAWINPUT*>(buf);
            if (ri->header.dwType == RIM_TYPEMOUSE) win_mouse(ri->header.hDevice, ri->data.mouse);
        }
    } else if (msg == WM_INPUT_DEVICE_CHANGE) {  // plugged in or out: resolve devices again
        std::lock_guard lk(g_win_m);
        g_win_by_handle.clear();
    }
    return DefWindowProcW(hw, msg, wp, lp);
}

void raw_thread() {
    WNDCLASSW wc{};
    wc.lpfnWndProc = raw_wndproc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"hotd3_rawinput";
    RegisterClassW(&wc);
    HWND hw = CreateWindowExW(0, wc.lpszClassName, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, wc.hInstance, nullptr);
    // Mice (generic desktop page, usage 2), also while the game window isn't focused. SDL only
    // registers raw mouse input in relative mouse mode, which the game doesn't use.
    RAWINPUTDEVICE rid{0x01, 0x02, RIDEV_INPUTSINK | RIDEV_DEVNOTIFY, hw};
    if (!hw || !RegisterRawInputDevices(&rid, 1, sizeof rid)) {
        std::fprintf(stderr, "[input] Raw Input unavailable (error %lu): separate mice / lightguns won't work\n", GetLastError());
        return;
    }
    MSG m;
    while (GetMessageW(&m, nullptr, 0, 0) > 0) DispatchMessageW(&m);
}

// Wiimotes: Nintendo RVL-CNT-01 (and -TR), paired with Windows over Bluetooth. Set up the IR
// camera and read the buttons + IR dots (report 0x33); the pointer math is the Linux one.
struct WinWii { std::string path, name; };
std::vector<WinWii> scan_wii_win() {
    std::vector<WinWii> out;
    if (SDL_hid_init() != 0) return out;
    for (const unsigned short pid : {0x0306, 0x0330}) {
        SDL_hid_device_info* list = SDL_hid_enumerate(0x057E, pid);
        for (SDL_hid_device_info* d = list; d; d = d->next)
            if (d->path) out.push_back({d->path, ""});
        SDL_hid_free_enumeration(list);
    }
    std::sort(out.begin(), out.end(), [](const WinWii& a, const WinWii& b) { return a.path < b.path; });
    out.erase(std::unique(out.begin(), out.end(), [](const WinWii& a, const WinWii& b) { return a.path == b.path; }), out.end());
    for (size_t i = 0; i < out.size(); ++i) out[i].name = "Wiimote " + std::to_string(i + 1);
    return out;
}

void run_wii_win(WinWii w, RawState* st, int led) {
    SDL_hid_device* d = SDL_hid_open_path(w.path.c_str());
    if (!d) {
        std::fprintf(stderr, "[input] can't open %s (pair it with Windows over Bluetooth first)\n", w.name.c_str());
        return;
    }
    auto send = [&](std::initializer_list<unsigned char> bytes) {
        unsigned char b[22] = {};  // (hidapi pads to the report length the device declares)
        size_t n = 0;
        for (const unsigned char c : bytes) b[n++] = c;
        SDL_hid_write(d, b, n);
        SDL_Delay(30);
    };
    auto write_reg = [&](unsigned addr, std::initializer_list<unsigned char> data) {  // 0x16: write registers
        unsigned char b[22] = {0x16, 0x04, (unsigned char)(addr >> 16), (unsigned char)(addr >> 8), (unsigned char)addr,
                               (unsigned char)data.size()};
        size_t n = 6;
        for (const unsigned char c : data) b[n++] = c;
        SDL_hid_write(d, b, 22);
        SDL_Delay(50);
    };
    auto setup = [&] {
        send({0x11, (unsigned char)(0x10 << (led & 3))});  // player LED
        send({0x13, 0x04});                                 // IR camera on
        send({0x1A, 0x04});
        write_reg(0xB00030, {0x08});
        write_reg(0xB00000, {0x02, 0x00, 0x00, 0x71, 0x01, 0x00, 0xAA, 0x00, 0x64});  // sensitivity
        write_reg(0xB0001A, {0x63, 0x03});
        write_reg(0xB00033, {0x03});  // extended mode: x, y, size per dot
        write_reg(0xB00030, {0x08});
        send({0x12, 0x00, 0x33});  // report buttons + accelerometer + IR
    };
    setup();
    std::fprintf(stderr, "[input] reading %s (HID)\n", w.name.c_str());
    // Report bytes 1-2 -> the Linux button bits: 0 B, 1 A, 2 Home, 3 one, 4 two, 5 plus, 6 minus,
    // 7 up, 8 down, 9 left, 10 right.
    auto bits = [](unsigned char b1, unsigned char b2) {
        unsigned v = 0;
        if (b2 & 0x04) v |= 1u << 0;
        if (b2 & 0x08) v |= 1u << 1;
        if (b2 & 0x80) v |= 1u << 2;
        if (b2 & 0x02) v |= 1u << 3;
        if (b2 & 0x01) v |= 1u << 4;
        if (b1 & 0x10) v |= 1u << 5;
        if (b2 & 0x10) v |= 1u << 6;
        if (b1 & 0x08) v |= 1u << 7;
        if (b1 & 0x04) v |= 1u << 8;
        if (b1 & 0x01) v |= 1u << 9;
        if (b1 & 0x02) v |= 1u << 10;
        return v;
    };
    unsigned last = 0;
    for (;;) {
        unsigned char r[32];
        const int n = SDL_hid_read_timeout(d, r, sizeof r, 250);
        if (n < 0) {
            std::fprintf(stderr, "[input] %s disconnected\n", w.name.c_str());
            break;
        }
        if (n < 3) continue;
        if (r[0] == 0x20) send({0x12, 0x00, 0x33});  // status report (e.g. an extension plugged): resume IR reports
        if ((r[0] >= 0x30 && r[0] <= 0x37) || (r[0] >= 0x20 && r[0] <= 0x22)) {
            const unsigned now = bits(r[1], r[2]);
            for (int b = 0; b < 11; ++b)
                if ((now & ~last) >> b & 1) ++st->presses[b];
            st->buttons = now;
            last = now;
        }
        if (r[0] == 0x33 && n >= 18) {
            float sx = 0, sy = 0;
            int seen = 0;
            for (int i = 0; i < 4 && seen < 2; ++i) {  // the sensor bar: midpoint of the first two dots
                const unsigned char* o = r + 6 + 3 * i;
                const int x = o[0] | ((o[2] >> 4) & 3) << 8, y = o[1] | ((o[2] >> 6) & 3) << 8;
                if (x < 1023 && y < 1023) {
                    sx += float(x);
                    sy += float(y);
                    ++seen;
                }
            }
            if (seen) {
                const float mx = sx / float(seen), my = sy / float(seen);
                constexpr float kGain = 1.4f;  // as on Linux
                const float nx = 0.5f + (0.5f - mx / 1024.0f) * kGain, ny = 0.5f + (my / 768.0f - 0.5f) * kGain;
                float gx, gy;
                gpu::window_to_game(nx, ny, gx, gy);
                st->x = gx;
                st->y = gy;
            }
        }
    }
    SDL_hid_close(d);
}
#endif  // _WIN32

RawState* open_raw(const std::string& name) {
    std::lock_guard lk(g_raw_m);
    auto it = g_raw.find(name);
    if (it != g_raw.end()) return it->second;
    auto* st = new RawState;
    st->name = name;
    g_raw[name] = st;
#ifdef __linux__
    for (const WiiDev& w : scan_wii())
        if (w.name == name) {
            std::thread(run_wii, w, st).detach();
            return st;
        }
    for (const EvDev& d : scan_evdev(nullptr))
        if (d.name == name) {
            std::thread(run_evdev, d, st).detach();
            return st;
        }
#endif
#ifdef _WIN32
    const std::vector<WinWii> wiis = scan_wii_win();
    for (size_t i = 0; i < wiis.size(); ++i)
        if (wiis[i].name == name) {
            std::thread(run_wii_win, wiis[i], st, int(i)).detach();
            g_win_uses_raw = true;
            return st;
        }
    {
        // A mouse / lightgun: the Raw Input thread hands it its events (also if it is plugged in later).
        bool present = false;
        for (const WinMouse& m : scan_rawinput()) present |= m.name == name;
        {
            std::lock_guard lk2(g_win_m);
            g_win_claimed[name] = st;
            g_win_by_handle.clear();
        }
        static std::once_flag once;
        std::call_once(once, [] { std::thread(raw_thread).detach(); });
        g_win_uses_raw = true;
        if (present) return st;
    }
#endif
    std::fprintf(stderr, "[input] raw device \"%s\" not found\n", name.c_str());
    return st;
}

// A raw device's USB vendor and product ids (0 when unknown).
bool raw_ids(const std::string& name, unsigned& vid, unsigned& pid) {
    vid = pid = 0;
#ifdef __linux__
    for (const EvDev& d : scan_evdev(nullptr))
        if (d.name == name) { vid = d.vid, pid = d.pid; return true; }
#endif
#ifdef _WIN32
    for (const WinMouse& m : scan_rawinput())
        if (m.name == name) {
            std::string up = m.path;
            for (char& c : up) c = char(std::toupper((unsigned char)c));
            const size_t v = up.find("VID_"), q = up.find("PID_");
            if (v == std::string::npos || q == std::string::npos) return false;
            vid = unsigned(std::strtoul(up.substr(v + 4, 4).c_str(), nullptr, 16));
            pid = unsigned(std::strtoul(up.substr(q + 4, 4).c_str(), nullptr, 16));
            return true;
        }
#endif
    return false;
}

// ---------------------------------------------------------------- bindings
struct Input {
    enum Kind { kKey, kMouse, kPad, kJoy } kind;
    int code;  // SDL scancode (the key's place, whatever the layout), mouse button bit, SDL gamepad button (or 100/101 = left/right trigger), joystick button
};
struct Player {
    std::string aim = "none";
    int pad = 0;  // 1-based gamepad slot
    RawState* raw = nullptr;
    SDL_Joystick* joy = nullptr;  // the aim device's own joystick buttons (a lightgun's side buttons), paired by USB ids
    std::vector<Input> bind[6];
    std::vector<Input> recenter;  // Aim with "Gamepad (motion)": held, the crosshair goes back to the middle
    float x = 320, y = 240;  // aim (game pixels)
    unsigned mouse_buttons = 0;  // system mouse (players aiming with it)
    int presses[6] = {};         // per action: presses since the last update()
    Uint64 press_ns[6] = {};     // when the first of them happened (event time, for the log)
};
Player g_p[2];
std::vector<SDL_Gamepad*> g_pads;  // connection order
std::vector<SDL_Joystick*> g_joys;  // joysticks that aren't gamepads (lightguns' buttons: AimTrak, ...)
std::vector<SDL_Scancode> g_keys_down;  // by place on the keyboard (AZERTY etc.: issue #4)
std::vector<Input> g_test_bind, g_service_bind, g_service2_bind, g_ff_bind;  // cabinet buttons (keys; gamepad 1)
std::vector<Input> g_pause_bind;                 // the pause menu (keys; any gamepad)
Uint64 g_last_tick = 0;
Uint64 g_feedback_ns = 0;     // the last update()'s controller feedback (rumble, DualSense triggers): its time
Uint64 g_loop_gap_max_ns = 0;  // longest time between update() calls since the last report

bool pad_aim(const Player& p) { return p.aim == "pad" || p.aim == "pad_left" || p.aim == "pad_motion" || p.aim == "pad_abs" || p.aim == "pad_left_abs"; }
// The system mouse drives the players aiming with it; when none does, it also moves (and its
// buttons fire for) the first player aiming with a gamepad, so mouse and stick both work.
bool takes_system_mouse(int i) {
    if (g_p[i].aim == "mouse") return true;
    // (Not a stick that aims absolutely: it sets the place every update, so the mouse couldn't move it.)
    const auto rel = [](const Player& p) { return p.aim == "pad" || p.aim == "pad_left" || p.aim == "pad_motion"; };
    if (g_p[0].aim == "mouse" || g_p[1].aim == "mouse" || !rel(g_p[i])) return false;
    // (Not while the other player aims with a separate mouse or gun: on Windows it moves the system cursor too, so
    // its aim and clicks went to this player as well -- issue #7.)
    if (g_p[1 - i].raw) return false;
    return i == 0 || !rel(g_p[0]);
}

// Buttons of a player's aim device. Mice: left, right, middle, x1, x2. Wiimotes: B = left,
// A = right, Home = middle, 1 = x1, 2 = x2, plus the names plus, minus, up, down, left_d, right_d.
const char* const kDevButtons[] = {"left", "right", "middle", "x1", "x2", "plus", "minus", "up", "down", "dleft", "dright"};
int mouse_bit(const std::string& n) {
    for (int i = 0; i < int(std::size(kDevButtons)); ++i)
        if (n == kDevButtons[i]) return i;
    return -1;
}
int pad_code(const std::string& n) {
    if (n == "lefttrigger") return 100;
    if (n == "righttrigger") return 101;
    const SDL_GamepadButton b = SDL_GetGamepadButtonFromString(n.c_str());
    return b == SDL_GAMEPAD_BUTTON_INVALID ? -1 : int(b);
}
// A key binding -> the key's place on the keyboard. Keys are matched by place (scancode), not by the
// character they type, so bindings work on any layout (on AZERTY the "5" key types "(": issue #4).
// "sc:NAME" / "sc:#N": a place, as the launcher saves it (#N for keys whose name has a comma or colon).
// "key:NAME" (older settings, defaults): the key that types NAME on this layout, shifted or not.
SDL_Scancode key_scancode(const std::string& kind, const std::string& name) {
    if (kind == "sc") {
        if (name.size() > 1 && name[0] == '#') {
            const int n = std::atoi(name.c_str() + 1);
            return n > 0 && n < SDL_SCANCODE_COUNT ? SDL_Scancode(n) : SDL_SCANCODE_UNKNOWN;
        }
        return SDL_GetScancodeFromName(name.c_str());
    }
    const SDL_Keycode k = SDL_GetKeyFromName(name.c_str());
    SDL_Scancode sc = k != SDLK_UNKNOWN ? SDL_GetScancodeFromKey(k, nullptr) : SDL_SCANCODE_UNKNOWN;
    if (sc == SDL_SCANCODE_UNKNOWN) sc = SDL_GetScancodeFromName(name.c_str());
    return sc;
}

std::vector<Input> parse(const std::string& s) {
    std::vector<Input> out;
    size_t i = 0;
    while (i <= s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string tok = s.substr(i, j - i);
        i = j + 1;
        const size_t c = tok.find(':');
        if (c == std::string::npos) continue;
        const std::string kind = tok.substr(0, c), name = tok.substr(c + 1);
        if (kind == "key" || kind == "sc") {
            const SDL_Scancode sc = key_scancode(kind, name);
            if (sc != SDL_SCANCODE_UNKNOWN) out.push_back({Input::kKey, int(sc)});
        } else if (kind == "mouse") {
            if (const int b = mouse_bit(name); b >= 0) out.push_back({Input::kMouse, b});
        } else if (kind == "pad") {
            if (const int b = pad_code(name); b >= 0) out.push_back({Input::kPad, b});
        } else if (kind == "joy") {  // "joy:N": button N (from 1) of the aim device's joystick
            if (const int b = std::atoi(name.c_str()); b >= 1) out.push_back({Input::kJoy, b - 1});
        }
    }
    return out;
}

SDL_Gamepad* player_pad(const Player& p);

// ---- Controller feedback: vibration on shots and hits, DualSense adaptive triggers (Harry).
std::atomic<int> g_fb_shot[2] = {}, g_fb_hit[2] = {};
std::atomic<int> g_shells[2] = {-1, -1};  // each player's shells (hooks: set_shells), -1 not playing
// DualSense output report (SDL_SendGamepadEffect), as in SDL's testcontroller: the trigger effects at 10 and 21.
struct Ds5Effects {
    Uint8 enable1, enable2, rumble_right, rumble_left, headphone_vol, speaker_vol, mic_vol, audio_enable, mic_light,
        audio_mute;
    Uint8 right_trigger[11], left_trigger[11];
    Uint8 unknown1[6], led_flags, unknown2[2], led_anim, led_brightness, pad_lights, led_r, led_g, led_b;
};
// Effects (the controller's own modes): 0x05 off; 0x21 resistance per tenth of the pull, strength 1-8 each (0: free).
void zone_feedback(const int (&strength)[10], Uint8* out) {
    uint32_t force = 0, active = 0;
    for (int i = 0; i < 10; ++i)
        if (strength[i] > 0) {
            force |= uint32_t((strength[i] - 1) & 7) << (3 * i);
            active |= 1u << i;
        }
    out[0] = 0x21;
    out[1] = Uint8(active), out[2] = Uint8(active >> 8);
    out[3] = Uint8(force), out[4] = Uint8(force >> 8), out[5] = Uint8(force >> 16), out[6] = Uint8(force >> 24);
}
// The game takes a trigger as pressed past 49% of its pull (held(): axis > 16000 of 32767; the effects' positions
// are 0-255 of the pull). Gun trigger (Harry's spec): stiff for the last 10% before that point, free past it -- it
// breaks away as the shot registers -- and stiff again only once the trigger is let back up to 80% of the pull.
// (Resistance in a section of the pull, 0x02: from, to, force; it gives way past the end.) Pump: an even, light
// resistance (0x21, strength 1-8 per tenth).
constexpr int kTriggerPress = 125;                  // 49% of 255
// (The stiff part ends 3% before the press point: ending at it, the game fired while the trigger was still stiff --
// Harry. Pressing through the stiff part takes it as fired at once.)
constexpr int kBiteEnd = kTriggerPress - 8;         // 3% before
constexpr int kBiteFrom = kBiteEnd - 26;            // 10% before that
// Re-armed on the way back up: at 80% of the pull (Harry; it was 6%, then 15%, past the press point) once pulled
// deeper than that, else when let back up above the stiff part.
constexpr int kRearmDeep = 204;                     // 80% of 255
void trigger_effect(const std::string& kind, bool fired, Uint8* out) {
    std::memset(out, 0, 11);
    if (kind == "fire" && !fired) out[0] = 0x02, out[1] = Uint8(kBiteFrom), out[2] = Uint8(kBiteEnd), out[3] = 0xFF;
    // (No shells left: no break at all, a free pull -- Harry.)
    else if (kind == "pump") zone_feedback({0, 1, 1, 1, 1, 1, 1, 1, 1, 1}, out);  // (the lightest: Harry, "a bit weaker")
    else out[0] = 0x05;  // (off, or a gun trigger just fired: free until let back up)
}
struct PadTriggers {
    SDL_JoystickID id;
    bool fired[2];  // right, left: pulled past the press point, not yet let back up to re-arm
    bool deep[2];   // and since then pulled past the re-arm point
    int sent;       // the fired bits last sent (-1: none yet)
};
std::vector<PadTriggers> g_trigger_state;
void set_triggers(SDL_Gamepad* g, const std::string& right, const std::string& left, bool right_fired = false,
                  bool left_fired = false) {
    Ds5Effects e{};
    e.enable1 = 0x04 | 0x08;  // right and left trigger effects
    trigger_effect(right, right_fired, e.right_trigger);
    trigger_effect(left, left_fired, e.left_trigger);
    SDL_SendGamepadEffect(g, &e, sizeof e);
}
// Setting "ds_triggers": each trigger's feel follows what it's bound to for the pad's player -- the gun trigger's
// break for Trigger, the pump's resistance for Reload, none otherwise (Harry). Input code 101 = R2, 100 = L2.
std::string trigger_kind(int owner, int code) {
    if (owner < 0) return "off";
    for (int a = 0; a < 2; ++a)
        for (const Input& in : g_p[owner].bind[a])
            if (in.kind == Input::kPad && in.code == code) return a == 0 ? "fire" : "pump";
    return "off";
}
// The DualSense speaker (setting ds_speaker, audio/pad_speaker.cpp), wired controllers only (over Bluetooth the
// sound doesn't reach it -- Harry): each player's pad's place among the wired DualSenses, matched to the DualSense
// sound devices in the same order; and each controller told once to play its sound on the speaker -- the right
// channel there, the headphones muted, full volume, the preamp at ~30% (as Linux's hid-playstation does it).
void update_speakers() {
    if (!audio::pad_speaker::enabled()) return;
    static std::vector<SDL_JoystickID> routed;
    std::vector<SDL_Gamepad*> wired;
    // (The DualShock 4 too -- Harry: "I found my DualShock 4 controller, i will test out the motion controls and
    // speaker". Wired, its second model is a sound device named "Wireless Controller" as well; it takes none of the
    // DualSense's routing below, but its own -- further down.)
    for (SDL_Gamepad* g : g_pads)
        if (const SDL_GamepadType ty = SDL_GetGamepadType(g); (ty == SDL_GAMEPAD_TYPE_PS5 || ty == SDL_GAMEPAD_TYPE_PS4) && SDL_GetGamepadConnectionState(g) == SDL_JOYSTICK_CONNECTION_WIRED)
            wired.push_back(g);
    // (The DualSenses first, so their places are as they were: a DualShock 4 Windows shows no speaker for -- Harry's,
    // beside his DualSense: "it only shows my dualsense" -- then comes after the last sound device and gets none,
    // not the DualSense's.)
    std::stable_partition(wired.begin(), wired.end(), [](SDL_Gamepad* g) { return SDL_GetGamepadType(g) == SDL_GAMEPAD_TYPE_PS5; });
    int idx[2] = {-1, -1};
    const char* path[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++i)
        for (size_t k = 0; k < wired.size(); ++k)
            if (player_pad(g_p[i]) == wired[k]) idx[i] = int(k), path[i] = SDL_GetGamepadPath(wired[k]);
    // (Lockstep netplay: this PC's Player 1 controller plays its side -- Player 2 on the guest -- so that side's sounds
    // go to it, and the other side's, the other PC's, to none.)
    if (netplay::sync_active()) {
        const int me = netplay::my_player();
        const int i0 = idx[0];
        const char* p0 = path[0];
        idx[0] = idx[1] = -1, path[0] = path[1] = nullptr;
        idx[me] = i0, path[me] = p0;
    }
    audio::pad_speaker::set_players(idx[0], idx[1], path[0], path[1]);
    // (The DualShock 4, second model, wired: its sound device plays on the headphone socket until feature report
    // E0 00 03 sends the right channel to the speaker, and the speaker's volume is set by output report 5 -- flag
    // 0x80, the volume (up to 0x4F) at byte 22, 0x85 at byte 23 as in the one report of it working. Left as it was,
    // the game's sounds went to "Headset Earphone (2- Wireless Controller)" and nothing was heard -- Harry: "still
    // no audio from the controller speaker". Written to the pad itself: SDL's own effect packet can't set that flag.)
    // (Sent again as the game goes on -- every 2 s for the first 20, then every 10: sent once, before the sound
    // device was opened, the pad took both and stayed silent; Harry: "no sound through the controllers speaker".
    // Sent again and again, on his second-model DualShock 4: "it works now".)
    struct Ds4Route { SDL_JoystickID id; SDL_hid_device* dev; Uint64 since, next; int sent; };
    static std::vector<Ds4Route> ds4;
    const Uint64 now_ms = SDL_GetTicks();
    for (auto it = ds4.begin(); it != ds4.end();) {
        if (std::any_of(wired.begin(), wired.end(), [&](SDL_Gamepad* g) { return SDL_GetGamepadID(g) == it->id; })) { ++it; continue; }
        if (it->dev) SDL_hid_close(it->dev);
        it = ds4.erase(it);
    }
    for (SDL_Gamepad* g : wired) {
        if (SDL_GetGamepadType(g) != SDL_GAMEPAD_TYPE_PS4) continue;
        const SDL_JoystickID id = SDL_GetGamepadID(g);
        auto it = std::find_if(ds4.begin(), ds4.end(), [&](const Ds4Route& r) { return r.id == id; });
        if (it == ds4.end()) {
            const char* path = SDL_GetGamepadPath(g);
            ds4.push_back({id, path && SDL_hid_init() == 0 ? SDL_hid_open_path(path) : nullptr, now_ms, now_ms, 0});
            it = ds4.end() - 1;
            if (!it->dev) std::fprintf(stderr, "[ds-speaker] %s: a DualShock 4, can't be opened to send its sound to its speaker: %s\n", SDL_GetGamepadName(g), SDL_GetError());
        }
        if (!it->dev || now_ms < it->next) continue;
        const unsigned char route[3] = {0xE0, 0x00, 0x03};
        const int fr = SDL_hid_send_feature_report(it->dev, route, sizeof route);
        unsigned char out[32] = {};
        out[0] = 0x05, out[1] = 0x80, out[22] = 0x4F, out[23] = 0x85;
        const int wr = SDL_hid_write(it->dev, out, sizeof out);
        unsigned char back[64] = {0xE0};
        const int gr = SDL_hid_get_feature_report(it->dev, back, sizeof back);
        if (it->sent < 3 || fr < 0 || wr < 0)
            std::fprintf(stderr, "[ds-speaker] %s: a DualShock 4, its sound sent to its speaker (route %d, volume %d, read back %d: %02x %02x %02x%s%s)\n", SDL_GetGamepadName(g), fr,
                         wr, gr, back[0], back[1], back[2], fr < 0 || wr < 0 ? ": " : "", fr < 0 || wr < 0 ? SDL_GetError() : "");
        ++it->sent;
        it->next = now_ms + (now_ms < it->since + 20000 ? 2000 : 10000);
    }
    for (SDL_Gamepad* g : wired) {
        const SDL_JoystickID id = SDL_GetGamepadID(g);
        if (std::find(routed.begin(), routed.end(), id) != routed.end()) continue;
        routed.push_back(id);
        if (SDL_GetGamepadType(g) != SDL_GAMEPAD_TYPE_PS5) continue;
        Ds5Effects e{};
        e.enable1 = 0x20 | 0x80;  // speaker volume, audio control
        e.enable2 = 0x80;         // audio control 2 (the speaker's preamp)
        e.speaker_vol = 0x64;
        e.audio_enable = 0x30;    // output path 3: the right channel to the speaker, the headphones muted
        e.unknown1[5] = 0x02;     // preamp gain
        SDL_SendGamepadEffect(g, &e, sizeof e);
        std::fprintf(stderr, "[ds-speaker] %s: its speaker on\n", SDL_GetGamepadName(g));
    }
}
// Each update: a PlayStation pad's light bar in its player's crosshair colour while they play -- not before they start,
// nor once their last credit's gone (Harry: "have the lights on the DualSense to light up to be the same as the
// crosshair? Only light up when the player is in the game") -- and a red pulse when they're hit, fading back ("when
// hit make the light on the controller pulse red once, and return back to the players colour").
void update_lights(const bool (&hit)[2]) {
    static Uint64 hit_at[2] = {}, item_at[2] = {};
    static std::map<SDL_JoystickID, uint32_t> sent;
    const Uint64 now = SDL_GetTicksNS();
    for (int i = 0; i < 2; ++i) {
        if (hit[i]) hit_at[i] = now;
        if (audio::pad_speaker::take_pickup(i)) item_at[i] = now;
    }
    for (SDL_Gamepad* g : g_pads) {
        const SDL_GamepadType type = SDL_GetGamepadType(g);
        if (type != SDL_GAMEPAD_TYPE_PS5 && type != SDL_GAMEPAD_TYPE_PS4) continue;
        int owner = -1;
        for (int i = 0; i < 2; ++i)
            if (player_pad(g_p[i]) == g) owner = i;
        // (Lockstep netplay: this PC's Player 1 controller plays its side -- Player 2 on the guest -- so it shows that
        // player's colour, and a Player 2 controller none -- Harry: "the light colours on the controller dont work properly".)
        if (netplay::sync_active()) owner = owner == 0 ? netplay::my_player() : -1;
        // (Its player lights too, the number SDL shows on it: the player it plays -- in netplay the guest's showed
        // Player 1, Harry: "it says im player 1 but im actually player 2". -1: none, lights off.)
        if (SDL_GetGamepadPlayerIndex(g) != owner) SDL_SetGamepadPlayerIndex(g, owner);
        uint8_t c[3] = {0, 0, 0};
        if (owner >= 0 && (hotd3::person_playing(owner) || hotd3::debug_ending_player(owner)) && !hotd3::ai::plays(owner)) {
            gpu::crosshair::colour(owner, c);
            // (A screen's colour is gamma-encoded, the light's LEDs aren't: decoded, or the in-between values come out
            // too bright and the colour washes out -- Harry: "player one that looks peach than orange" at 246 101 32.)
            // (P1's orange lighter -- Harry: "can you make the orange a bit lighter?", "it almost looks red" at 236 33 3.)
            const double gamma = owner == 0 ? 1.35 : 2.2;
            for (int j = 0; j < 3; ++j) c[j] = uint8_t(std::lround(255.0 * std::pow(c[j] / 255.0, gamma)));
            // (Red at once, held a tenth of a second, then back to the colour over half a second -- not an even mix: red
            // into blue went through pink, Harry: "its like you see pink as its fading to blue".)
            const double t = hit_at[owner] ? double(now - hit_at[owner]) * 1e-9 : 1e9;
            // (Then together, the red fading out as the colour fades in -- Harry: "fades red out and fade blue in at the same
            // time" -- each on a curve, so the middle is dim rather than an even mix.)
            if (t < 0.6) {
                const double k = t < 0.1 ? 0.0 : (t - 0.1) / 0.5;
                const double out = (1.0 - k) * (1.0 - k), in = k * k;
                c[0] = uint8_t(std::min(255.0, std::round(255.0 * out + c[0] * in)));
                c[1] = uint8_t(std::lround(c[1] * in)), c[2] = uint8_t(std::lround(c[2] * in));
            }
            // (A bonus item: dark green and green in turn, for 0.8 s; a hit's red over it. Pure greens: with
            // red and blue in, the bright one looked white -- Harry: "maybe do dark green and green?")
            const double ti = item_at[owner] ? double(now - item_at[owner]) * 1e-9 : 1e9;
            if (ti < 0.8 && t >= 0.6) {
                const bool bright = int(ti / 0.05) % 2 == 1;  // (0.05 s each -- Harry: "make it flash faster")
                c[0] = 0, c[1] = bright ? 255 : 120, c[2] = 0;  // (the dark one brighter -- Harry: "make the lights brighter for the green bonus effect")
            }
        }
        const uint32_t packed = uint32_t(c[0]) << 16 | uint32_t(c[1]) << 8 | c[2];
        const SDL_JoystickID id = SDL_GetGamepadID(g);
        auto it = sent.find(id);
        if (it != sent.end() && it->second == packed) continue;
        if (SDL_SetGamepadLED(g, c[0], c[1], c[2])) sent[id] = packed;
    }
}
// Each update: a DualSense's gun triggers follow their pull (break away at the press, re-arm when let back up).
void update_triggers(const bool (&shot)[2]) {
    static const bool on = settings::get("ds_triggers") != "off";
    if (!on) return;
    for (SDL_Gamepad* g : g_pads) {
        if (SDL_GetGamepadType(g) != SDL_GAMEPAD_TYPE_PS5) continue;
        const SDL_JoystickID id = SDL_GetGamepadID(g);
        auto it = std::find_if(g_trigger_state.begin(), g_trigger_state.end(), [&](const PadTriggers& t) { return t.id == id; });
        if (it == g_trigger_state.end()) {
            g_trigger_state.push_back({id, {false, false}, {false, false}, -1});
            it = g_trigger_state.end() - 1;
        }
        // Only while the player this pad belongs to has a crosshair on screen without the X mark (Harry): normal
        // triggers in menus, cutscenes, the attract demo, while reloading and during RESCUE!.
        int owner = -1;
        for (int i = 0; i < 2; ++i)
            if (player_pad(g_p[i]) == g) owner = i;
        // (The game player whose state the triggers follow: in lockstep netplay this PC's Player 1 controls play its
        // side -- Player 2 for whoever plays it -- so its shells and crosshair, not Player 1's. With Player 1's, the
        // triggers went normal when the other PC's player was grabbed -- Harry: "the adaptive triggers stop working in
        // netplay when the netplay player needs rescuing".)
        const int gp = netplay::sync_active() ? (owner == 0 ? netplay::my_player() : -1) : owner;
        // (In play only -- the player's shells or RELOAD prompt on screen: normal triggers on the menu screens that are
        // shot at, the entrance choice, the floor selection and the name entry. Harry.)
        const bool in_play = gp >= 0 && !pause::active() && gpu::crosshair_wanted(gp) && gpu::pgraph::glb::shells_shown(gp);
        const bool live = in_play && !gpu::crosshair::reload_shown(gp);
        const std::string kind[2] = {trigger_kind(owner, 101), trigger_kind(owner, 100)};
        const bool fire[2] = {kind[0] == "fire", kind[1] == "fire"};
        const SDL_GamepadAxis ax[2] = {SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, SDL_GAMEPAD_AXIS_LEFT_TRIGGER};
        for (int t = 0; t < 2; ++t) {
            const int pos = std::clamp(int(SDL_GetGamepadAxis(g, ax[t])) * 255 / 32767, 0, 255);
            if (!fire[t]) {
                it->fired[t] = false;
            } else if (!it->fired[t]) {
                // (Fired: pulled through the stiff part, or the game took a shot from this player -- whichever is first.)
                if (pos > kBiteEnd || (gp >= 0 && shot[gp] && pos > kBiteFrom)) it->fired[t] = true, it->deep[t] = false;
            } else {
                if (pos > kRearmDeep) it->deep[t] = true;
                if ((it->deep[t] && pos < kRearmDeep) || pos < kBiteFrom) it->fired[t] = false;
            }
        }
        // (The gun trigger only while live; the pump whenever the player can play -- crosshair up, the X mark too, so
        // it stays on while reloading -- Harry: "always on when you are able to shoot in game".)
        // (Not during RESCUE! either: no shooting or pumping until it goes, so both triggers are normal. Harry.)
        const bool playing = in_play && !gpu::pgraph::glb::rescue_shown();
        // (Normal triggers on a pad whose player something else plays: the AI Partner, or the other PC in netplay --
        // Harry: "a Dualsense controller bound to a player that is being controlled by something else ... disable the
        // Adaptive Triggers". In lockstep netplay this PC's Player 1 controls play its side: Player 2's pad plays none.)
        bool other = false;
        if (owner >= 0) {
            if (netplay::sync_active()) other = owner != 0 || ai::plays(netplay::my_player());
            else other = (netplay::game_role() == netplay::Role::Host && owner == netplay::remote_player()) || ai::plays(owner);
        }
        const bool off[2] = {fire[0] ? !live || other : !playing || other, fire[1] ? !live || other : !playing || other};
        const bool empty = gp >= 0 && g_shells[gp].load(std::memory_order_relaxed) == 0;
        std::string eff[2] = {off[0] ? "off" : kind[0], off[1] ? "off" : kind[1]};
        for (auto& e : eff)
            if (e == "fire" && empty) e = "empty";
        const int bits = (int(it->fired[0]) | int(it->fired[1]) << 1 | int(live) << 2) ^
                         (int(eff[0] == "fire") << 3 | int(eff[0] == "pump") << 4 | int(eff[1] == "fire") << 5 | int(eff[1] == "pump") << 6 |
                          int(eff[0] == "empty") << 7 | int(eff[1] == "empty") << 8);
        if (bits != it->sent) {
            it->sent = bits;
            set_triggers(g, eff[0], eff[1], it->fired[0], it->fired[1]);
        }
    }
}

SDL_Gamepad* player_pad(const Player& p) {
    return p.pad >= 1 && p.pad <= int(g_pads.size()) ? g_pads[size_t(p.pad - 1)] : nullptr;
}

bool held(const Player& p, const Input& in) {
    switch (in.kind) {
        case Input::kKey: return std::find(g_keys_down.begin(), g_keys_down.end(), SDL_Scancode(in.code)) != g_keys_down.end();
        case Input::kMouse: {
            const unsigned b = p.raw ? p.raw->buttons.load() : p.mouse_buttons;
            return (b >> in.code) & 1;
        }
        case Input::kPad: {
            SDL_Gamepad* g = player_pad(p);
            if (!g) return false;
            if (in.code >= 100)
                return SDL_GetGamepadAxis(g, in.code == 100 ? SDL_GAMEPAD_AXIS_LEFT_TRIGGER : SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) > 16000;
            return SDL_GetGamepadButton(g, SDL_GamepadButton(in.code));
        }
        case Input::kJoy: return p.joy && SDL_GetJoystickButton(p.joy, in.code);
    }
    return false;
}

// A gun that is a mouse and a joystick at once (AimTrak: the trigger as a mouse button, the side
// buttons as joystick buttons; one USB device, so the same vendor and product ids -- the AimTrak's
// product id is its device number): the player aiming with its mouse gets its joystick's buttons.
void pair_joysticks() {
    for (int i = 0; i < 2; ++i) {
        Player& p = g_p[i];
        p.joy = nullptr;
        unsigned vid = 0, pid = 0;
        if (p.aim.rfind("raw:", 0) != 0 || !raw_ids(p.aim.substr(4), vid, pid) || !vid) continue;
        for (SDL_Joystick* j : g_joys)
            if (SDL_GetJoystickVendor(j) == vid && SDL_GetJoystickProduct(j) == pid) {
                p.joy = j;
                std::fprintf(stderr, "[input] player %d: buttons of %s (paired with the aim device)\n", i + 1, SDL_GetJoystickName(j));
                break;
            }
    }
}
void open_joystick(SDL_JoystickID id) {
    if (SDL_IsGamepad(id)) return;
    for (SDL_Joystick* j : g_joys)
        if (SDL_GetJoystickID(j) == id) return;
    if (SDL_Joystick* j = SDL_OpenJoystick(id)) g_joys.push_back(j);
}

std::string setting(int p, const char* what) {
    const std::string key = "p" + std::to_string(p + 1) + "_" + what;
    return settings::get(key.c_str());
}

}  // namespace

void apply_api_hints() {
#ifdef _WIN32
    // A Wiimote aiming for a player is read here over HID: keep SDL's own Wii remote driver off it.
    for (int p = 0; p < 2; ++p)
        if (setting(p, "aim").rfind("raw:Wiimote", 0) == 0) SDL_SetHint(SDL_HINT_JOYSTICK_HIDAPI_WII, "0");
#endif
    const std::string api = settings::get("input_api");
    // SDL picks per controller among these on Windows; restricting the set selects the API.
    if (api == "xinput") {
        SDL_SetHint(SDL_HINT_JOYSTICK_RAWINPUT, "0");
        SDL_SetHint(SDL_HINT_JOYSTICK_DIRECTINPUT, "0");
        SDL_SetHint(SDL_HINT_XINPUT_ENABLED, "1");
    } else if (api == "dinput") {
        SDL_SetHint(SDL_HINT_JOYSTICK_RAWINPUT, "0");
        SDL_SetHint(SDL_HINT_XINPUT_ENABLED, "0");
        SDL_SetHint(SDL_HINT_JOYSTICK_DIRECTINPUT, "1");
    } else if (api == "rawinput") {
        SDL_SetHint(SDL_HINT_JOYSTICK_RAWINPUT, "1");
    }
}

// Started by RecompLauncher, the game opens without our launcher and its Controls page, and Player 1's defaults are the
// mouse and keyboard: on a handheld nothing could start the game (a player's report: "Controls do not work"). So with
// Player 1's controls still at their defaults and a gamepad there, that gamepad plays as Player 1 too. The mouse and
// keyboard keep working (takes_system_mouse). For this run only: nothing is saved.
void auto_gamepad() {
    if (!platform::under_launcher() || g_pads.empty() || g_p[0].aim != "mouse") return;
    if (g_p[1].raw || g_p[1].aim == "mouse" || g_p[1].pad == g_p[0].pad) return;  // (Player 2 has the mouse or this gamepad)
    for (const settings::Option& o : settings::options())
        if (!std::strncmp(o.key, "p1_", 3) && settings::get(o.key) != o.def) return;
    Player& p = g_p[0];
    p.aim = "pad_left";
    for (int a = 0; a < 6; ++a) p.bind[a] = parse(default_binding(0, kActions[a]));
    std::fprintf(stderr, "[input] player 1: the gamepad too (controls at their defaults, started by RecompLauncher)\n");
}

void init() {
    SDL_InitSubSystem(SDL_INIT_GAMEPAD);
    int n = 0;
    if (SDL_JoystickID* ids = SDL_GetGamepads(&n)) {
        for (int i = 0; i < n; ++i)
            if (SDL_Gamepad* g = SDL_OpenGamepad(ids[i])) g_pads.push_back(g);
        SDL_free(ids);
    }
    if (SDL_JoystickID* ids = SDL_GetJoysticks(&n)) {
        for (int i = 0; i < n; ++i) open_joystick(ids[i]);
        SDL_free(ids);
    }
    for (int p = 0; p < 2; ++p) {
        Player& pl = g_p[p];
        pl.aim = setting(p, "aim");
        pl.pad = std::atoi(setting(p, "pad").c_str());
        for (int a = 0; a < 6; ++a) pl.bind[a] = parse(setting(p, kActions[a]));
        pl.recenter = parse(setting(p, "recenter"));
        if (pl.aim.rfind("raw:", 0) == 0) pl.raw = open_raw(pl.aim.substr(4));
        std::fprintf(stderr, "[input] player %d: aim %s, gamepad %d\n", p + 1, pl.aim.c_str(), pl.pad);
    }
    {  // separate mice / lightguns / Wiimotes available (for bug reports)
        std::string list;
        for (const Device& d : aim_devices())
            if (d.id.rfind("raw:", 0) == 0) list += (list.empty() ? "" : ", ") + d.id.substr(4);
        std::fprintf(stderr, "[input] separate devices: %s\n", list.empty() ? "none" : list.c_str());
    }
    auto_gamepad();
    pair_joysticks();
    g_test_bind = parse(settings::get("test"));
    g_service_bind = parse(settings::get("service"));
    g_service2_bind.clear();  // player 2's SERVICE has no button any more (it did nothing useful)
    g_ff_bind = parse(settings::get("fast_forward"));
    g_pause_bind = parse(settings::get("pause"));
    for (SDL_Gamepad* g : g_pads) std::fprintf(stderr, "[input] gamepad: %s\n", SDL_GetGamepadName(g));
    g_last_tick = SDL_GetTicksNS();
}

// A button went down: count a press for every action bound to it (update() hands each press
// to the game, so presses shorter than one update, or several within one, all count).
void count_press(Input::Kind kind, int code, Uint64 when_ns, SDL_JoystickID pad = 0) {
    for (int i = 0; i < 2; ++i) {
        Player& p = g_p[i];
        if (kind == Input::kMouse && (p.raw || !takes_system_mouse(i))) continue;
        if (kind == Input::kPad) {
            SDL_Gamepad* g = player_pad(p);
            if (!g || SDL_GetGamepadID(g) != pad) continue;
        }
        if (kind == Input::kJoy && (!p.joy || SDL_GetJoystickID(p.joy) != pad)) continue;
        for (int a = 0; a < 6; ++a)
            for (const Input& in : p.bind[a])
                if (in.kind == kind && in.code == code) {
                    if (!p.presses[a]++) p.press_ns[a] = when_ns;
                    break;
                }
    }
}

void handle_event(const SDL_Event& e) {
    switch (e.type) {
        case SDL_EVENT_MOUSE_MOTION:  // already in game coordinates (gpu::to_screen_coords)
            for (int i = 0; i < 2; ++i)
                if (takes_system_mouse(i)) {
                    g_p[i].x = std::clamp(e.motion.x, -io::aim_extent(), 640.0f + io::aim_extent());  // (widescreen sides)
                    g_p[i].y = std::clamp(e.motion.y, 0.0f, 480.0f);
                }
            break;
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP: {
            int bit = -1;
            switch (e.button.button) {
                case SDL_BUTTON_LEFT: bit = 0; break;
                case SDL_BUTTON_RIGHT: bit = 1; break;
                case SDL_BUTTON_MIDDLE: bit = 2; break;
                case SDL_BUTTON_X1: bit = 3; break;
                case SDL_BUTTON_X2: bit = 4; break;
                default: break;
            }
            if (bit < 0) break;
            if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN) count_press(Input::kMouse, bit, e.button.timestamp);
            for (int i = 0; i < 2; ++i) {
                if (!takes_system_mouse(i)) continue;
                Player& p = g_p[i];
                if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN) p.mouse_buttons |= 1u << bit;
                else p.mouse_buttons &= ~(1u << bit);
            }
            break;
        }
        case SDL_EVENT_KEY_DOWN:
            if (e.key.repeat) break;
            if (std::find(g_keys_down.begin(), g_keys_down.end(), e.key.scancode) == g_keys_down.end()) g_keys_down.push_back(e.key.scancode);
            count_press(Input::kKey, int(e.key.scancode), e.key.timestamp);
            break;
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
            count_press(Input::kPad, int(e.gbutton.button), e.gbutton.timestamp, e.gbutton.which);
            break;
        case SDL_EVENT_JOYSTICK_BUTTON_DOWN:
            if (!SDL_IsGamepad(e.jbutton.which)) count_press(Input::kJoy, int(e.jbutton.button), e.jbutton.timestamp, e.jbutton.which);
            break;
        case SDL_EVENT_JOYSTICK_ADDED:
            open_joystick(e.jdevice.which);
            pair_joysticks();
            break;
        case SDL_EVENT_JOYSTICK_REMOVED:
            for (size_t i = 0; i < g_joys.size(); ++i)
                if (SDL_GetJoystickID(g_joys[i]) == e.jdevice.which) {
                    SDL_CloseJoystick(g_joys[i]);
                    g_joys.erase(g_joys.begin() + long(i));
                    break;
                }
            pair_joysticks();
            break;
        case SDL_EVENT_GAMEPAD_AXIS_MOTION:  // analog triggers bound as buttons: count each pull
            if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER || e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) {
                static std::map<std::pair<SDL_JoystickID, int>, bool> pulled;
                bool& was = pulled[{e.gaxis.which, int(e.gaxis.axis)}];
                const bool now = e.gaxis.value > 16000;
                if (now && !was)
                    count_press(Input::kPad, e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER ? 100 : 101, e.gaxis.timestamp, e.gaxis.which);
                was = now;
            }
            break;
        case SDL_EVENT_KEY_UP:
            std::erase(g_keys_down, e.key.scancode);
            break;
        case SDL_EVENT_GAMEPAD_ADDED:
            if (std::any_of(g_pads.begin(), g_pads.end(), [&](SDL_Gamepad* g) { return SDL_GetGamepadID(g) == e.gdevice.which; }))
                break;  // already open (connected before startup)
            if (SDL_Gamepad* g = SDL_OpenGamepad(e.gdevice.which)) {
                g_pads.push_back(g);
                std::fprintf(stderr, "[input] %.1f s: gamepad connected: %s (slot %zu)\n", log::uptime(), SDL_GetGamepadName(g), g_pads.size());
                auto_gamepad();
            }
            break;
        case SDL_EVENT_GAMEPAD_REMOVED:
            for (size_t i = 0; i < g_pads.size(); ++i)
                if (SDL_GetGamepadID(g_pads[i]) == e.gdevice.which) {
                    std::fprintf(stderr, "[input] %.1f s: gamepad disconnected: %s (slot %zu)\n", log::uptime(), SDL_GetGamepadName(g_pads[i]), i + 1);
                    SDL_CloseGamepad(g_pads[i]);
                    g_pads.erase(g_pads.begin() + long(i));
                    break;
                }
            break;
        case SDL_EVENT_WINDOW_FOCUS_LOST:
            g_keys_down.clear();
            for (Player& p : g_p) p.mouse_buttons = 0;
            break;
        default: break;
    }
}

Uint64 g_reload_seen_ns[2] = {0, 0};  // a player's reload last pressed (SDL ns)
Uint64 g_start_seen_ns[2] = {0, 0};  // a player's start button last pressed / held (SDL ns)

// Netplay, Fair Input Delay: the host's own controls reach the game as late as the other player's
// do (the lobby's input delay), so neither side's shots count first.
struct Delayed { Uint64 at; float x, y; bool st[6]; int pr[6]; };
void delay_local(Uint64 now, float& x, float& y, bool st[6], int pr[6]) {
    static std::vector<Delayed> q;
    static float out_x = 320, out_y = 240;
    static bool out_st[6] = {};
    static netplay::Status s0;
    static Uint64 last_status = 0;
    if (now - last_status > 500'000'000ull) { s0 = netplay::status(); last_status = now; }  // (the ping changes slowly)
    const Uint64 delay = Uint64(netplay::input_delay_frames(s0)) * 16'666'667ull;
    Delayed d{now, x, y, {}, {}};
    for (int a = 0; a < 6; ++a) { d.st[a] = st[a]; d.pr[a] = pr[a]; pr[a] = 0; }
    q.push_back(d);
    size_t k = 0;
    for (; k < q.size() && q[k].at + delay <= now; ++k) {
        out_x = q[k].x;
        out_y = q[k].y;
        for (int a = 0; a < 6; ++a) { out_st[a] = q[k].st[a]; pr[a] += q[k].pr[a]; }
    }
    q.erase(q.begin(), q.begin() + std::ptrdiff_t(k));
    if (q.size() > 2000) q.erase(q.begin(), q.end() - 2000);
    x = out_x;
    y = out_y;
    for (int a = 0; a < 6; ++a) st[a] = out_st[a];
}

Uint64 last_feedback_ns() { return g_feedback_ns; }

void update() {
    if (io::scripted()) return;  // scripted test input drives the cabinet
    const Uint64 now = SDL_GetTicksNS();
    g_loop_gap_max_ns = std::max(g_loop_gap_max_ns, now - g_last_tick);  // (for the log)
    const float dt = std::min(0.1f, float(now - g_last_tick) * 1e-9f);
    g_last_tick = now;
#ifdef _WIN32
    // Separate devices: the absolute ones map through the game window, and the system cursor (which
    // every mouse on Windows moves) stays inside it so nothing clicks outside the game.
    if (g_win_uses_raw)
        if (SDL_Window* w = SDL_GetKeyboardFocus()) {
            if (!g_game_hwnd)
                g_game_hwnd = static_cast<HWND>(SDL_GetPointerProperty(SDL_GetWindowProperties(w), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
            if (!SDL_GetWindowMouseGrab(w)) SDL_SetWindowMouseGrab(w, true);
        }
#endif
    // Controller feedback (asked for from the game's thread, done here on the window's).
    const Uint64 fb_t0 = SDL_GetTicksNS();
    struct FbTime { Uint64 t0; ~FbTime() { g_feedback_ns = SDL_GetTicksNS() - t0; } };
    {
    FbTime fb_time{fb_t0};
        static const bool rumble = settings::get("pad_rumble") != "off";
        static Uint64 hit_until[2] = {};
        const Uint64 ms = SDL_GetTicks();
        bool shot_now[2] = {}, hit_now[2] = {};
        for (int i = 0; i < 2; ++i) {
            const int shots = g_fb_shot[i].exchange(0), hits = g_fb_hit[i].exchange(0);
            shot_now[i] = shots > 0;
            hit_now[i] = hits > 0;
            // (Lockstep netplay: game player i's pad is this PC's Player 1 controller if i is this PC's side, else none --
            // the other PC's player's shots and hits shook this PC's controller.)
            SDL_Gamepad* g = netplay::sync_active() ? (i == netplay::my_player() ? player_pad(g_p[0]) : nullptr) : player_pad(g_p[i]);
            if (!g || !rumble) continue;
            if (hits) {
                SDL_RumbleGamepad(g, 0xFFFF, 0xFFFF, 400);  // heavy
                hit_until[i] = ms + 400;
            } else if (shots && ms >= hit_until[i]) {
                // A sharp kick, as a light gun's recoil: both motors flat out for a moment (it was low and short
                // enough to barely feel -- Harry: "needs to feel like a 'CLICK' effect").
                SDL_RumbleGamepad(g, 0xFFFF, 0xFFFF, 110);
            }
        }
        update_triggers(shot_now);
        update_speakers();
        update_lights(hit_now);
    }
    // Presses on raw devices (counted by their reader threads), taken once per device.
    int raw_presses[2][16] = {};
    for (int i = 0; i < 2; ++i)
        if (RawState* r = g_p[i].raw; r && !(i == 1 && g_p[0].raw == r))
            for (int b = 0; b < 16; ++b) raw_presses[i][b] = r->presses[b].exchange(0);
    for (int i = 0; i < 2; ++i) {
        Player& p = g_p[i];
        // Aim
        if (p.raw) {
            p.x = p.raw->x;
            p.y = p.raw->y;
        } else if (p.aim == "pad_abs" || p.aim == "pad_left_abs") {
            // The stick's tilt is the place on the screen (centre = centre, full tilt = the edge): for lightguns
            // that aim as a joystick (Harry).
            if (SDL_Gamepad* g = player_pad(p)) {
                const bool left = p.aim == "pad_left_abs";
                const float sx = float(SDL_GetGamepadAxis(g, left ? SDL_GAMEPAD_AXIS_LEFTX : SDL_GAMEPAD_AXIS_RIGHTX)) / 32767.0f;
                const float sy = float(SDL_GetGamepadAxis(g, left ? SDL_GAMEPAD_AXIS_LEFTY : SDL_GAMEPAD_AXIS_RIGHTY)) / 32767.0f;
                const float ext = io::aim_extent();  // (widescreen: the stick's edge is the wide screen's edge)
                p.x = std::clamp(320.0f + std::clamp(sx, -1.0f, 1.0f) * (320.0f + ext), -ext, 640.0f + ext);
                p.y = std::clamp(240.0f + std::clamp(sy, -1.0f, 1.0f) * 240.0f, 0.0f, 480.0f);
            }
        } else if (p.aim == "pad" || p.aim == "pad_left" || p.aim == "pad_motion") {  // (pad_motion: the gyroscope, and the right stick)
            if (SDL_Gamepad* g = player_pad(p)) {
                const bool left = p.aim == "pad_left";
                auto axis = [&](SDL_GamepadAxis a) {
                    const float v = float(SDL_GetGamepadAxis(g, a)) / 32767.0f;
                    const float dz = 0.15f;
                    return std::fabs(v) < dz ? 0.0f : std::copysign((std::fabs(v) - dz) / (1.0f - dz), v);
                };
                static const float sens = [] {
                    const float v = float(std::atof(settings::get("pad_sensitivity").c_str()));
                    return v > 0.05f ? v : 1.0f;
                }();
                const float kSpeed = 900.0f * sens;  // game pixels per second at full tilt (700 felt slow at 100%: Harry)
                float dx = axis(left ? SDL_GAMEPAD_AXIS_LEFTX : SDL_GAMEPAD_AXIS_RIGHTX) * kSpeed * dt;
                float dy = axis(left ? SDL_GAMEPAD_AXIS_LEFTY : SDL_GAMEPAD_AXIS_RIGHTY) * kSpeed * dt;
                // Motion controls (Harry: "like for the dualsense or steam deck"): the gamepad's gyroscope moves the
                // crosshair too, as far as the gamepad turns -- turning left or right moves it sideways, tilting up or
                // down moves it up or down. 100%: the screen's width for about 40 degrees. (SDL: radians a second,
                // x the pitch, positive tilting up; y the yaw, positive turning left.)
                // (For a player whose Aim is "Gamepad (motion)". There was a separate On/Off setting for every
                // stick-aiming player before that choice: Harry, "you should probably remove this".)
                if (p.aim == "pad_motion") {
                    static const auto pct = [](const char* k) {
                        const float v = float(std::atof(settings::get(k).c_str()));
                        return v > 0.05f ? v : 1.0f;
                    };
                    static const float gx = pct("pad_gyro_x"), gy = pct("pad_gyro_y");
                    static SDL_JoystickID asked[2] = {0, 0};
                    const SDL_JoystickID id = SDL_GetGamepadID(g);
                    if (asked[i] != id) {
                        asked[i] = id;
                        const bool has = SDL_GamepadHasSensor(g, SDL_SENSOR_GYRO);
                        const bool ok = has && SDL_SetGamepadSensorEnabled(g, SDL_SENSOR_GYRO, true);
                        std::fprintf(stderr, "[input] player %d: motion controls %s (%s)\n", i + 1,
                                     ok ? "on" : has ? "couldn't be switched on" : "not available: this gamepad reports no gyroscope",
                                     SDL_GetGamepadName(g));
                    }
                    float r[3] = {0, 0, 0};
                    if (SDL_GamepadSensorEnabled(g, SDL_SENSOR_GYRO) && SDL_GetGamepadSensorData(g, SDL_SENSOR_GYRO, r, 3)) {
                        const auto still = [](float v) { return std::fabs(v) < 0.02f ? 0.0f : v;  };  // (a resting gyro's drift)
                        constexpr float kPerRadian = 920.0f;  // game pixels
                        dx += -still(r[1]) * kPerRadian * gx * dt;
                        dy += -still(r[0]) * kPerRadian * gy * dt;
                    }
                }
                p.x = std::clamp(p.x + dx, -io::aim_extent(), 640.0f + io::aim_extent());
                p.y = std::clamp(p.y + dy, 0.0f, 480.0f);
                // Back to the middle when play begins (Harry): held there through a cutscene and the instructions,
                // so it is there the moment the cutscene ends ("with no delays"), and put there by the start press
                // that begins or continues a game. With both players aiming this way on one PC, player 1 a little
                // to the left and player 2 a little to the right, so the two marks don't lie on each other.
                {
                    const bool both = pad_aim(g_p[0]) && pad_aim(g_p[1]) && g_p[0].aim.find("_abs") == std::string::npos &&
                                      g_p[1].aim.find("_abs") == std::string::npos && netplay::game_role() == netplay::Role::None;
                    const float cx = 320.0f + (both ? (i ? 48.0f : -48.0f) : 0.0f);
                    namespace glb = gpu::pgraph::glb;
                    const bool rescue_x = glb::rescue_shown() && glb::shells_shown(i);
                    bool hold = (glb::cutscene_hides_crosshair(i) && !rescue_x) || glb::instructions_shown(last_start_ns(i));
                    static Uint64 seen_start[2] = {0, 0};
                    if (const Uint64 st = g_start_seen_ns[i]; st != seen_start[i]) {
                        if (!hotd3::player_in_game(i) && st - seen_start[i] > 500'000'000ull) hold = true;  // (a new press, not one held)
                        seen_start[i] = st;
                    }
                    // Recenter (Controls, with "Gamepad (motion)"): a gyroscope drifts and has no middle of its own,
                    // so a button puts the crosshair back there (Harry).
                    // With motion aiming only that button does it (Harry: "Dont reset the gamepad(s) crosshairs to the
                    // middle if it is set to motion aiming"): the crosshair follows where the gamepad points.
                    if (p.aim == "pad_motion") {
                        hold = false;
                        for (const Input& in : p.recenter) hold = hold || held(p, in);
                    }
                    if (hold) p.x = cx, p.y = 240.0f;
                }
            }
        }
        bool st[6];
        int pr[6];
        for (int a = 0; a < 6; ++a) {
            st[a] = false;
            pr[a] = p.presses[a];
            p.presses[a] = 0;
            for (const Input& in : p.bind[a]) {
                st[a] = st[a] || held(p, in);
                if (in.kind == Input::kMouse && p.raw && in.code < 16) pr[a] += raw_presses[i][in.code];
            }
        }
        // For bug reports (issue #7: a gun "not working" left nothing in the log): each player's first press of
        // each button, and the first aim from a separate mouse or gun, once per session.
        {
            static bool said[2][6] = {}, aimed[2] = {};
            for (int a = 0; a < 6; ++a)
                if ((pr[a] > 0 || st[a]) && !said[i][a]) {
                    said[i][a] = true;
                    std::fprintf(stderr, "[input] player %d: first %s press\n", i + 1, kActions[a]);
                }
            if (p.raw && !aimed[i] && (std::fabs(p.x - 320.0f) > 1.0f || std::fabs(p.y - 240.0f) > 1.0f)) {
                aimed[i] = true;
                std::fprintf(stderr, "[input] player %d: first aim from %s at %.0f,%.0f\n", i + 1, p.aim.c_str(), p.x, p.y);
            }
        }
        // Netplay host: the other player's slot is played from their PC (aim, held buttons, presses);
        // with Fair Input Delay this side's own controls wait as long as theirs take to arrive.
        // (Picture streaming only: lockstep netplay trades the controls frame by frame -- io::det_latch -- and
        // this PC's Player 1 controls play whichever side this PC took.)
        if (netplay::game_role() == netplay::Role::Host && !netplay::sync_active()) {
            if (i == netplay::remote_player()) {
                unsigned held = 0;
                float rx = p.x, ry = p.y;
                netplay::remote_input(rx, ry, held, pr);
                p.x = std::clamp(rx, -io::aim_extent(), 640.0f + io::aim_extent());
                p.y = std::clamp(ry, 0.0f, 480.0f);
                for (int a = 0; a < 6; ++a) st[a] = (held >> a) & 1;
            } else if (netplay::game_lobby().buffer == netplay::Buffer::FairInputDelay) {
                delay_local(now, p.x, p.y, st, pr);
            }
        }
        // Reload = the shotgun's pump (HOTD3's cabinet gun; the JVS switch Virtua Cop 3 used for
        // its change-weapon button, io/baseboard.cpp). The screen sensor stays as aimed.
        io::set_player(i, p.x, p.y, false);
        const long long t = (long long)now;
        io::set_button(i, io::kTrigger, pr[0], st[0], (long long)p.press_ns[0], t);
        io::set_button(i, io::kPedal, pr[2], st[2], (long long)p.press_ns[2], t);
        // The Off Screen Reload cheat: aiming into the edge area pumps the shotgun once (again after
        // aiming back in), as reloading by shooting off screen does in other gun games.
        int pump = 0;
        bool pump_held = false;
        {
            static Uint64 pump_until[2] = {0, 0};
            static bool was_off[2] = {false, false};
            const bool off = offscreen_reload_area(i);
            if (off && !was_off[i]) { pump = 1; pump_until[i] = now + 120'000'000ull; g_reload_seen_ns[i & 1] = now; }
            was_off[i] = off;
            pump_held = now < pump_until[i];
        }
        io::set_button(i, io::kChange, pr[1] + pr[3] + pump, st[1] || st[3] || pump_held,
                       (long long)(pump ? now : pr[1] ? p.press_ns[1] : p.press_ns[3]), t);
        io::set_button(i, io::kStart, pr[4], st[4], (long long)p.press_ns[4], t);
        if (pr[4] > 0 || st[4]) g_start_seen_ns[i & 1] = now;
        // (The DualSense speaker: the presses as they happen, before the game's sound for them starts.)
        // (Lockstep netplay: this PC's Player 1 controls play its side -- Player 2 on the guest -- so the presses are that
        // player's; the guest's reload with a full gun, known only by its press, missed its pump -- Harry: "the controller
        // speaker wont play the reload sound when reloading with all 6 bullets".)
        const int sp = netplay::sync_active() ? (i == 0 ? netplay::my_player() : -1) : i;
        if (sp >= 0) {
            if (pr[0] > 0) audio::pad_speaker::note(sp, audio::pad_speaker::kShot);
            if (pr[1] > 0 || pump) audio::pad_speaker::note(sp, audio::pad_speaker::kReload);
            if (pr[4] > 0) audio::pad_speaker::note(sp, audio::pad_speaker::kStart);
            if (pr[5] > 0) audio::pad_speaker::note(sp, audio::pad_speaker::kCoin);
        }
        if (pr[1] > 0) g_reload_seen_ns[i & 1] = now;
        io::set_button(i, io::kCoin, pr[5], st[5], (long long)p.press_ns[5], t);
    }
    Player cab;  // test / service: keys, gamepad 1, the system mouse's buttons
    cab.pad = 1;
    cab.mouse_buttons = takes_system_mouse(0) ? g_p[0].mouse_buttons : 0;
    bool test = false, service = false, service2 = false;
    for (const Input& in : g_test_bind) test = test || held(cab, in);
    for (const Input& in : g_service_bind) service = service || held(cab, in);
    for (const Input& in : g_service2_bind) service2 = service2 || held(cab, in);
    io::set_test_service(test, service, service2);
    bool ff = false;
    for (const Input& in : g_ff_bind) ff = ff || held(cab, in);
    gpu::set_fast_forward(ff);
}

bool is_pause_event(const SDL_Event& e) {
    for (const Input& in : g_pause_bind) {
        if (in.kind == Input::kKey && e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && int(e.key.scancode) == in.code) return true;
        if (in.kind == Input::kPad && in.code < 100 && e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && int(e.gbutton.button) == in.code)
            return true;
    }
    return false;
}

void release_held() {
    g_keys_down.clear();
    for (Player& p : g_p) p.mouse_buttons = 0;
}

// Issue #9 (Harry: "Swap Player Controls", also in the pause menu): one player plays solo as Player 2 (G).
void swap_players() {
    for (const char* k : {"aim", "pad", "trigger", "reload", "pedal", "change", "start", "coin"}) {
        const std::string v1 = setting(0, k), v2 = setting(1, k);
        settings::set(("p1_" + std::string(k)).c_str(), v2);
        settings::set(("p2_" + std::string(k)).c_str(), v1);
    }
    Player& a = g_p[0];
    Player& b = g_p[1];
    std::swap(a.aim, b.aim);
    std::swap(a.pad, b.pad);
    std::swap(a.raw, b.raw);
    std::swap(a.joy, b.joy);
    for (int i = 0; i < 6; ++i) std::swap(a.bind[i], b.bind[i]);
    std::swap(a.recenter, b.recenter);
    for (Player& p : g_p) {
        p.mouse_buttons = 0;
        for (int i = 0; i < 6; ++i) p.presses[i] = 0;
    }
    g_trigger_state.clear();  // (the DualSense triggers follow the new owners)
    std::fprintf(stderr, "[input] players' controls swapped: player 1 aims with %s, player 2 with %s\n", a.aim.c_str(), b.aim.c_str());
}

double take_loop_gap_ms() {
    const double ms = double(g_loop_gap_max_ns) / 1e6;
    g_loop_gap_max_ns = 0;
    return ms;
}

Uint64 last_start_ns(int p) { return netplay::sync_active() ? net_start_ns(p) : g_start_seen_ns[p & 1]; }
Uint64 last_reload_ns(int p) { return netplay::sync_active() ? net_reload_ns(p) : g_reload_seen_ns[p & 1]; }

bool offscreen_reload_area(int p) {
    static const bool on = [] { const char* e = std::getenv("HOTD3_CHEAT_OFFSCREEN_RELOAD"); return e && !std::strcmp(e, "1"); }();
    if (!on) return false;
    const Player& pl = g_p[p & 1];
    if (pl.aim == "none") return false;
    constexpr float kEdge = 6.0f;  // game pixels in from the picture's edge
    const float ext = io::aim_extent();
    return pl.x <= -ext + kEdge || pl.x >= 640.0f + ext - kEdge || pl.y <= kEdge || pl.y >= 480.0f - kEdge;
}

bool crosshair(int p, float& x, float& y) {
    // Lockstep netplay: both players' aim as the game gets it (the other PC's player too). This PC's player
    // plays with this PC's Player 1 controls, whichever side they took: as Player 2, the crosshair went by
    // this PC's Player 2 controls (a gamepad that wasn't there) and never showed -- Harry, as P2.
    if (netplay::sync_active()) {
        aim_point(p & 1, x, y);
        if ((p & 1) != netplay::my_player()) return false;  // (each player sees only their own crosshair)
        // Crosshair mounting "Mouse Position": the crosshair is at this PC's aim as it is now, not as both games
        // got it after the input delay -- the shot still goes through the delay, and lands where the crosshair was
        // at the press (issue #42: "make the gun cursor independent from the actual input delay"; Harry: "only for
        // when the crosshair aiming is set to the mouse cursor and not the in game aim setting"). "In-Game Aim"
        // stays where the game aims (nv2a.cpp game_aim), which is after the delay.
        static const bool game_mount = [] { const char* e = std::getenv("HOTD3_CROSSHAIR_MOUNT"); return e && !std::strcmp(e, "game"); }();
        if (!game_mount) aim_point_local(x, y);
        const Player& me = g_p[0];
        if (me.aim == "none" || offscreen_reload_area(0)) return false;
        if (pad_aim(me)) return player_pad(me) != nullptr || takes_system_mouse(0);
        return true;
    }
    // The AI Partner's gun: its crosshair where it aims (ai_player.cpp), whatever this side's controls are.
    if (hotd3::ai::plays(p)) {
        aim_point(p & 1, x, y);
        // (Shown only by debug mode's "AI crosshair" -- Harry: "please leave it off by default, but add an option
        // in the debug mode to enable it".)
        static const bool show = [] { const char* e = std::getenv("HOTD3_DEBUG_AI_CROSSHAIR"); return e && *e == '1'; }();
        return show;
    }
    const Player& pl = g_p[p & 1];
    x = pl.x;
    y = pl.y;
    if (pl.aim == "none") return false;
    if (offscreen_reload_area(p)) return false;  // (Off Screen Reload: hidden while aimed off screen)
    if (pad_aim(pl)) return player_pad(pl) != nullptr || takes_system_mouse(p & 1);
    return true;  // mouse, raw mouse / lightgun / Wiimote
}


std::vector<Device> aim_devices() {
    std::vector<Device> d = {{"mouse", "System mouse"}, {"pad", "Gamepad (right stick)"},
                             {"pad_left", "Gamepad (left stick)"}, {"pad_motion", "Gamepad (motion)"}, {"pad_abs", "Gamepad (right stick, absolute)"},
                             {"pad_left_abs", "Gamepad (left stick, absolute)"}, {"none", "None"}};
    for (const std::string& n : raw_device_names()) d.push_back({"raw:" + n, n + " (raw)"});
#ifdef __linux__
    for (const WiiDev& w : scan_wii()) d.push_back({"raw:" + w.name, w.name + " (IR pointer, sensor bar)"});
#endif
#ifdef _WIN32
    for (const WinWii& w : scan_wii_win()) d.push_back({"raw:" + w.name, w.name + " (IR pointer, sensor bar; experimental)"});
#endif
    return d;
}

int take_raw_press(const std::string& aim) {
    if (aim.rfind("raw:", 0) != 0) return -1;
    RawState* st = open_raw(aim.substr(4));
    static std::map<RawState*, std::array<int, 16>> seen;
    auto [it, fresh] = seen.try_emplace(st);
    int pressed = -1;
    for (int b = 0; b < 16; ++b) {
        const int n = st->presses[b].load();
        if (!fresh && n != it->second[size_t(b)] && pressed < 0) pressed = b;
        it->second[size_t(b)] = n;
    }
    return pressed;
}

// raw_ids for the launcher's Controls page, which asks every frame: the answer is kept, and looked up again
// every 3 s (as the page's own device list is). raw_ids opens every /dev/input/event* node to find the device,
// and with a lightgun as the aim device that ran every frame for each player: on Batocera the page was "almost
// impossible" to use (issue #44: "as soon as the Controls entry is being highlighted ... lag very heavily").
// On Linux the later lookups run on a thread of their own (closing a node waits on the kernel).
static bool raw_ids_cached(const std::string& name, unsigned& vid, unsigned& pid) {
    struct Ids { unsigned vid = 0, pid = 0; bool ok = false, busy = false; Uint64 at = 0; };
    static std::mutex m;
    static std::map<std::string, Ids> cache;
    std::lock_guard lk(m);
    const Uint64 now = SDL_GetTicks();
    Ids& c = cache[name];
    if (!c.at) {
        c.ok = raw_ids(name, c.vid, c.pid);
        c.at = SDL_GetTicks() + 1;
    } else if (now > c.at + 3000 && !c.busy) {
#ifdef __linux__
        c.busy = true;
        std::thread([name] {
            unsigned v = 0, p = 0;
            const bool ok = raw_ids(name, v, p);
            std::lock_guard lk2(m);
            Ids& d = cache[name];
            d.vid = v, d.pid = p, d.ok = ok, d.busy = false, d.at = SDL_GetTicks() + 1;
        }).detach();
#else
        c.ok = raw_ids(name, c.vid, c.pid);
        c.at = SDL_GetTicks() + 1;
#endif
    }
    vid = c.vid, pid = c.pid;
    return c.ok;
}

std::string paired_joystick(const std::string& aim, SDL_JoystickID* id) {
    unsigned vid = 0, pid = 0;
    if (aim.rfind("raw:", 0) != 0 || !raw_ids_cached(aim.substr(4), vid, pid) || !vid) return "";
    int n = 0;
    std::string out;
    if (SDL_JoystickID* ids = SDL_GetJoysticks(&n)) {
        for (int i = 0; i < n && out.empty(); ++i)
            if (!SDL_IsGamepad(ids[i]) && SDL_GetJoystickVendorForID(ids[i]) == vid && SDL_GetJoystickProductForID(ids[i]) == pid) {
                const char* nm = SDL_GetJoystickNameForID(ids[i]);
                out = nm && *nm ? nm : "Joystick";
                if (id) *id = ids[i];
            }
        SDL_free(ids);
    }
    return out;
}

std::vector<std::string> raw_device_names(bool* access_ok) {
    std::vector<std::string> out;
#ifdef __linux__
    for (const EvDev& d : scan_evdev(access_ok)) out.push_back(d.name);
#elif defined(_WIN32)
    for (const WinMouse& m : scan_rawinput()) out.push_back(m.name);
    if (access_ok) *access_ok = true;
#else
    if (access_ok) *access_ok = true;
#endif
    return out;
}

void set_shells(int p, int shells) {
    if (p >= 0 && p <= 1) g_shells[p].store(shells, std::memory_order_relaxed);
}
void feedback(int p, bool shot, bool hit) {
    if (p < 0 || p > 1) return;
    if (shot) ++g_fb_shot[p];
    if (hit) ++g_fb_hit[p];
}
void reset_feedback() {
    for (SDL_Gamepad* g : g_pads)
        if (SDL_GetGamepadType(g) == SDL_GAMEPAD_TYPE_PS5) set_triggers(g, "off", "off");
    g_trigger_state.clear();
}

}  // namespace hotd3::io::input
