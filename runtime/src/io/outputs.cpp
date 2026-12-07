#include "../game.h"
#include "io/outputs.h"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <atomic>
#include <cerrno>
#include <SDL3/SDL_timer.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace hotd3::io::outputs {
namespace {

const char* const kNames[kCount] = {"P1_LmpStart", "P2_LmpStart", "P1_CtmRecoil", "P2_CtmRecoil", "P1_Ammo",
                                    "P2_Ammo",     "P1_Clip",     "P2_Clip",      "P1_Life",      "P2_Life",
                                    "P1_Damaged",  "P2_Damaged",  "Lamp2",        "Lamp3",        "Lamp5",
                                    "Lamp6"};
constexpr const char* kGame = game::kMameName;  // MAME's name for the game: the profile tools look up
constexpr int kFirstItemId = 12345;     // Windows: item ids as MAME numbers them (0 = game name, 1 = pause)

std::mutex g_mu;  // everything below
bool g_on = false;
int g_value[kCount] = {};
uint64_t g_changed_ms[kCount] = {};
unsigned g_rises[kCount] = {};
int g_paused = 0;
std::atomic<bool> g_quit{false};

// ---------------------------------------------------------------- TCP (MAME "output network")
#ifdef _WIN32
using Sock = SOCKET;
const Sock kNoSock = INVALID_SOCKET;
void close_sock(Sock s) { closesocket(s); }
bool would_block() { return WSAGetLastError() == WSAEWOULDBLOCK; }
constexpr int kSendFlags = 0;
void set_nonblocking(Sock s) {
    u_long one = 1;
    ioctlsocket(s, FIONBIO, &one);
}
#else
using Sock = int;
const Sock kNoSock = -1;
void close_sock(Sock s) { close(s); }
bool would_block() { return errno == EAGAIN || errno == EWOULDBLOCK; }
constexpr int kSendFlags = MSG_NOSIGNAL;
void set_nonblocking(Sock s) { fcntl(s, F_SETFL, fcntl(s, F_GETFL, 0) | O_NONBLOCK); }
#endif

struct Client {
    Sock s;
    std::string out;  // not sent yet
};
std::vector<Sock> g_listen;
std::vector<Client> g_clients;
std::thread g_tcp;

// Send what is queued; false: the client is gone.
bool flush(Client& c) {
    while (!c.out.empty()) {
        const int n = int(send(c.s, c.out.data(), int(c.out.size()), kSendFlags));
        if (n > 0) c.out.erase(0, size_t(n));
        else return n < 0 && would_block();
    }
    return true;
}
void send_all(const std::string& line) {  // (g_mu held)
    for (size_t i = 0; i < g_clients.size();) {
        g_clients[i].out += line;
        g_clients[i].out += '\r';
        if (flush(g_clients[i])) ++i;
        else {
            close_sock(g_clients[i].s);
            g_clients.erase(g_clients.begin() + long(i));
        }
    }
}
std::string line(int id, int v) { return std::string(kNames[id]) + " = " + std::to_string(v); }

Sock listen_on(int family) {
    const Sock s = socket(family, SOCK_STREAM, IPPROTO_TCP);
    if (s == kNoSock) return kNoSock;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof one);
    bool ok;
    if (family == AF_INET6) {
        setsockopt(s, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&one), sizeof one);
        sockaddr_in6 a{};
        a.sin6_family = AF_INET6;
        a.sin6_port = htons(8000);
        a.sin6_addr = in6addr_loopback;
        ok = bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0;
    } else {
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(8000);
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        ok = bind(s, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0;
    }
    if (!ok || listen(s, 4) != 0) {
        close_sock(s);
        return kNoSock;
    }
    set_nonblocking(s);
    return s;
}

void tcp_loop() {
    while (!g_quit.load()) {
#ifdef _WIN32
        std::vector<WSAPOLLFD> fds;
        for (Sock s : g_listen) fds.push_back({s, POLLRDNORM, 0});
        WSAPoll(fds.data(), ULONG(fds.size()), 20);
#else
        std::vector<pollfd> fds;
        for (Sock s : g_listen) fds.push_back({s, POLLIN, 0});
        poll(fds.data(), fds.size(), 20);
#endif
        std::lock_guard<std::mutex> lk(g_mu);
        for (Sock l : g_listen) {
            for (;;) {
                const Sock c = accept(l, nullptr, nullptr);
                if (c == kNoSock) break;
                set_nonblocking(c);
                int one = 1;
                setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof one);
                Client cl{c, std::string("mame_start = ") + kGame + "\r"};
                for (int i = 0; i < kCount; ++i) cl.out += line(i, g_value[i]) + "\r";
                if (g_paused) cl.out += "pause = 1\r";
                g_clients.push_back(cl);
                std::fprintf(stderr, "[outputs] a client connected (TCP)\n");
            }
        }
        for (size_t i = 0; i < g_clients.size();) {  // what couldn't be sent at once; clients that left
            char b[256];
            const int n = int(recv(g_clients[i].s, b, sizeof b, 0));
            const bool gone = n == 0 || (n < 0 && !would_block());
            if (!gone && flush(g_clients[i])) ++i;
            else {
                close_sock(g_clients[i].s);
                g_clients.erase(g_clients.begin() + long(i));
            }
        }
    }
}

// ---------------------------------------------------------------- Windows messages (MAME win32 output)
#ifdef _WIN32
UINT om_start, om_stop, om_update, om_register, om_unregister, om_get_id;
HWND g_hwnd = nullptr;
struct WinClient {
    HWND h;
    LPARAM id;
};
std::vector<WinClient> g_win_clients;  // (g_mu)
std::thread g_win;

void post_all_states(HWND h) {  // (g_mu held)
    for (int i = 0; i < kCount; ++i) PostMessageA(h, om_update, WPARAM(kFirstItemId + i), LPARAM(g_value[i]));
    PostMessageA(h, om_update, 1, g_paused);
}

LRESULT CALLBACK window_proc(HWND h, UINT m, WPARAM w, LPARAM l) {
    if (m == om_register) {
        std::lock_guard<std::mutex> lk(g_mu);
        for (auto& c : g_win_clients)
            if (c.id == l) {
                c.h = HWND(w);
                post_all_states(c.h);
                return 1;
            }
        g_win_clients.push_back({HWND(w), l});
        post_all_states(HWND(w));
        std::fprintf(stderr, "[outputs] a client registered (Windows messages)\n");
        return 0;
    }
    if (m == om_unregister) {
        std::lock_guard<std::mutex> lk(g_mu);
        for (size_t i = 0; i < g_win_clients.size(); ++i)
            if (g_win_clients[i].id == l) {
                g_win_clients.erase(g_win_clients.begin() + long(i));
                return 0;
            }
        return 1;
    }
    if (m == om_get_id) {
        const std::string name = l == 0 ? kGame
                                 : l == 1 ? "pause"
                                 : l >= kFirstItemId && l < kFirstItemId + kCount ? kNames[l - kFirstItemId]
                                                                                   : "";
        std::vector<char> buf(sizeof(uint32_t) + name.size() + 1, 0);
        const uint32_t id = uint32_t(l);
        std::memcpy(buf.data(), &id, sizeof id);
        std::memcpy(buf.data() + sizeof id, name.c_str(), name.size() + 1);
        COPYDATASTRUCT cd{};
        cd.dwData = 1;  // COPYDATA_MESSAGE_ID_STRING
        cd.cbData = DWORD(buf.size());
        cd.lpData = buf.data();
        SendMessageA(HWND(w), WM_COPYDATA, WPARAM(h), LPARAM(&cd));
        return 0;
    }
    return DefWindowProcA(h, m, w, l);
}

void win_loop() {
    WNDCLASSA wc{};
    wc.lpfnWndProc = window_proc;
    wc.hInstance = GetModuleHandleA(nullptr);
    wc.lpszClassName = "MAMEOutput";
    RegisterClassA(&wc);
    // A hidden top-level window (not message-only: clients find it with FindWindow).
    const HWND h = CreateWindowExA(0, "MAMEOutput", "MAMEOutput", WS_OVERLAPPEDWINDOW, 0, 0, 1, 1, nullptr, nullptr,
                                   wc.hInstance, nullptr);
    if (!h) {
        std::fprintf(stderr, "[outputs] no output window (error %lu)\n", GetLastError());
        return;
    }
    g_hwnd = h;
    PostMessageA(HWND_BROADCAST, om_start, WPARAM(h), 0);
    MSG msg;
    while (GetMessageA(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
}
#endif

}  // namespace

void start() {
    const char* e = std::getenv("HOTD3_OUTPUTS");
    if (e && !std::strcmp(e, "0")) return;
#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
    om_start = RegisterWindowMessageA("MAMEOutputStart");
    om_stop = RegisterWindowMessageA("MAMEOutputStop");
    om_update = RegisterWindowMessageA("MAMEOutputUpdateState");
    om_register = RegisterWindowMessageA("MAMEOutputRegister");
    om_unregister = RegisterWindowMessageA("MAMEOutputUnregister");
    om_get_id = RegisterWindowMessageA("MAMEOutputGetIDString");
    g_win = std::thread(win_loop);
    g_win.detach();
#endif
    for (int family : {AF_INET, AF_INET6})
        if (const Sock s = listen_on(family); s != kNoSock) g_listen.push_back(s);
    if (!g_listen.empty()) {
        g_tcp = std::thread(tcp_loop);
        g_tcp.detach();
    }
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_on = true;
    }
    std::fprintf(stderr, "[outputs] recoil/lamp outputs as \"%s\": %s%s\n", kGame,
                 g_listen.empty() ? "TCP port 8000 in use, not on TCP" : "TCP port 8000 (this PC only)",
#ifdef _WIN32
                 ", Windows messages (MAMEHooker)"
#else
                 ""
#endif
    );
}

void stop() {
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_on) return;
    g_on = false;
    send_all("mame_stop = 1");
    g_quit = true;
#ifdef _WIN32
    if (g_hwnd) PostMessageA(HWND_BROADCAST, om_stop, WPARAM(g_hwnd), 0);
#endif
}

void set(Id id, int value) {
    if (id < 0 || id >= kCount) return;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_value[id] == value) return;
    if (!g_value[id] && value) ++g_rises[id];
    g_value[id] = value;
    g_changed_ms[id] = SDL_GetTicks();
    if (!g_on) return;
    send_all(line(id, value));
#ifdef _WIN32
    for (const auto& c : g_win_clients) PostMessageA(c.h, om_update, WPARAM(kFirstItemId + id), LPARAM(value));
#endif
}

void set_paused(bool paused) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_paused == int(paused)) return;
    g_paused = paused;
    if (!g_on) return;
    send_all(paused ? "pause = 1" : "pause = 0");
#ifdef _WIN32
    for (const auto& c : g_win_clients) PostMessageA(c.h, om_update, 1, paused);
#endif
}

void jvs_general(const uint8_t* data, size_t n) {
    if (!n) return;
    const uint8_t b = data[0];
    set(P1_LmpStart, (b >> 7) & 1);
    set(P2_LmpStart, (b >> 4) & 1);
    set(Lamp2, (b >> 2) & 1);
    set(Lamp3, (b >> 3) & 1);
    set(Lamp5, (b >> 5) & 1);
    set(Lamp6, (b >> 6) & 1);
}

const char* name(Id id) { return id >= 0 && id < kCount ? kNames[id] : ""; }
int value(Id id) {
    std::lock_guard<std::mutex> lk(g_mu);
    return id >= 0 && id < kCount ? g_value[id] : 0;
}
uint64_t changed_ms(Id id) {
    std::lock_guard<std::mutex> lk(g_mu);
    return id >= 0 && id < kCount ? g_changed_ms[id] : 0;
}
unsigned rises(Id id) {
    std::lock_guard<std::mutex> lk(g_mu);
    return id >= 0 && id < kCount ? g_rises[id] : 0;
}
bool paused() {
    std::lock_guard<std::mutex> lk(g_mu);
    return g_paused > 0;
}

}  // namespace hotd3::io::outputs
