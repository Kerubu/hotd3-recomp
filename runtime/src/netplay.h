// Netplay: two players' launchers connect over UDP (one hosts, one joins) and share a lobby.
//
// The host owns the lobby: either side may change a setting (the guest's change goes to the host
// as a request), the host applies it and sends the whole lobby back, so both screens always show
// the same thing. Any change clears both Ready marks. Pings measure the round trip for the
// automatic input delay.
#pragma once
#include <cstdint>
#include <string>

namespace hotd3::netplay {

constexpr uint16_t kDefaultPort = 27030;

enum class State { Idle, Hosting, Joining, Connected };
enum class Buffer : uint8_t { FairInputDelay = 0, HostInputAuthority = 1 };

// Cheats both games use (applied the same on both sides).
enum Cheat : uint8_t { kCheatAmmo = 1, kCheatLives = 2, kCheatOffscreenReload = 4, kCheatShowScore = 8 };

struct Lobby {
    uint32_t seq = 0;           // any change
    uint32_t settings_seq = 0;  // a settings change (clears both Ready marks)
    uint8_t host_slot = 0;      // 0: the host plays P1 (the guest P2); 1: the other way round
    Buffer buffer = Buffer::FairInputDelay;
    uint8_t delay_auto = 1;     // input delay from the measured round trip
    uint8_t delay_frames = 2;   // the delay when not automatic (0..10 frames)
    uint8_t cheats = 0;         // Cheat bits
    uint8_t quality = 0;        // stream picture: 0 automatic (adapts to the connection), 1 low, 2 medium, 3 high
    uint8_t host_ready = 0, guest_ready = 0;
    uint8_t starting = 0;       // the host pressed Start with both ready
};

struct Status {
    State state = State::Idle;
    bool is_host = false;
    std::string my_name, peer_name;
    std::string peer_address;   // ip:port of the other side
    std::string message;        // last event ("Connection lost", "Wrong version", ...)
    int ping_ms = -1;           // round trip, smoothed (-1: not measured yet)
    Lobby lobby;
};

// Start listening on `port` (all interfaces).
bool host(const std::string& name, uint16_t port, std::string& err);
// Connect to "address" or "address:port" (port defaults to kDefaultPort).
bool join(const std::string& name, const std::string& address, std::string& err);
// Leave: tells the other side, then back to Idle.
void disconnect();

Status status();
// Change the lobby's settings (slots, buffer, delay, cheats): the host applies and sends them; the
// guest asks the host (shown at once, repeated until the host's lobby has it).
void change_settings(const Lobby& want);
void set_ready(bool ready);
// (Host) both ready: start.
void start();
// The input delay in frames the lobby settles on (automatic: half the round trip, rounded up, plus one).
int input_delay_frames(const Status& s);

// ---- In game (after START: the host runs the game and streams it; the guest watches and plays)
enum class Role { None, Host, Guest };
// The launcher closes into the game when the lobby starts: fixes this side's role for the session.
void begin_game();
Role game_role();
int my_player();     // this side's player (0: P1, 1: P2)
int remote_player(); // the other side's
Lobby game_lobby();  // the lobby as it was at START
bool peer_present(); // the other side is still there (heard from in the last few seconds)

// Host: what the guest draws over each picture (its own crosshair is drawn locally from its aim).
struct FrameMeta {
    float aim_ext = 0;               // game x runs from -aim_ext to 640 + aim_ext across the picture
    uint8_t cross_on[2] = {0, 0};    // each player's crosshair shown now
    float cx[2] = {320, 320}, cy[2] = {240, 240};  // their aim (game pixels)
};
// The stream's picture size for the picture's aspect (w x h of the game's own picture).
void stream_size(int pic_w, int pic_h, int& w, int& h);
// Host: a new picture (BGRA rows) for the guest. Encoded and sent on its own thread (the newest wins).
void host_frame(const uint8_t* bgra, int w, int h, const FrameMeta& m);
// Host: the game's sound as played (48 kHz stereo).
void host_audio(const int16_t* pcm, int frames);
// Host: the guest's controls (their player): aim in game pixels, held buttons (bit per action:
// trigger, reload, pedal, change, start, coin) and presses since the last call. False: none yet.
bool remote_input(float& x, float& y, unsigned& held, int presses[6]);

// Guest: the viewer window (picture, sound, own crosshair; aim and buttons go to the host) until
// the session ends. Returns the process exit code.
int run_viewer();

// This PC's local network addresses (for the host to tell the other player), best first.
std::string local_addresses();

}  // namespace hotd3::netplay
