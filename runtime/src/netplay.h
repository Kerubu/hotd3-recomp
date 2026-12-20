// Netplay: two players' launchers connect over UDP (one hosts, one joins) and share a lobby.
//
// The host owns the lobby: either side may change a setting (the guest's change goes to the host
// as a request), the host applies it and sends the whole lobby back, so both screens always show
// the same thing. Any change clears both Ready marks. Pings measure the round trip for the
// automatic input delay.
#pragma once
#include <cstdint>
#include <string>

namespace hotd3::io { struct PadFrame; }

namespace hotd3::netplay {

constexpr uint16_t kDefaultPort = 27030;

enum class State { Idle, Hosting, Joining, Connected };
enum class Buffer : uint8_t { FairInputDelay = 0, HostInputAuthority = 1 };

// Cheats both games use (applied the same on both sides).
// (16, 32, 64: Rapid Fire, Instant Reload and Slower reloading -- Harry: "add the new cheats to the netplay menu".)
enum Cheat : uint8_t { kCheatAmmo = 1, kCheatLives = 2, kCheatOffscreenReload = 4, kCheatShowScore = 8, kCheatTurbo = 16,
                       kCheatInstantReload = 32, kCheatSlowReload = 64 };
constexpr uint8_t kCheatMask = 127;

struct Lobby {
    uint32_t seq = 0;           // any change
    uint32_t settings_seq = 0;  // a settings change (clears both Ready marks)
    uint8_t host_slot = 0;      // 0: the host plays P1 (the guest P2); 1: the other way round
    Buffer buffer = Buffer::FairInputDelay;
    uint8_t delay_auto = 1;     // input delay from the measured round trip
    uint8_t delay_frames = 2;   // the delay when not automatic (0..10 frames)
    uint8_t cheats = 0;         // Cheat bits
    uint8_t quality = 0;        // stream picture: 0 automatic (adapts to the connection), 1 low, 2 medium, 3 high
    uint8_t synced_pause = 1;   // a player's pause menu freezes both games (else the game goes on under it)
    // The test menu's GAME ASSIGNMENTS for this game (the host's; it starts from the host's saved ones):
    uint8_t difficulty = 2;     // 0 VERY EASY .. 4 VERY HARD
    uint8_t initial_life = 3, max_life = 5;  // 1..9 (initial at most max)
    uint8_t violence = 1;       // 0 GRATUITOUS, 1 MEDIUM, 2 MILD
    uint8_t blood = 1;          // 0 RED, 1 GREEN, 2 BLUE, 3 DARK, 4 LIGHT, 5 ORANGE, 6 PURPLE, 7 YELLOW
    uint8_t advertise = 1;      // ADVERTISE SOUND: 0 OFF, 1 ON
    uint8_t game_mode = 0;      // 0 Arcade, 1 Time Attack, 2 HOTD2 Elevator
    uint8_t set_credits = 0;    // 0 free play (netplay's own), else 2..9: Set credits, a common pool (Harry: "with a minimum of 2") (the Game page's Game mode, for both PCs)
    uint8_t host_ready = 0, guest_ready = 0;
    uint8_t starting = 0;       // the host pressed Start with both ready
    // Fixed by the host at START (the game must see the same on both PCs):
    uint8_t delay_fixed = 2;    // the input delay in frames for this game
    uint8_t widescreen = 0;     // 0 4:3, 1 16:9, 2 16:10, 3 21:9 (the host's, "Match display" resolved)
    uint8_t wide_aim = 1, wide_hud = 1, cutscene_zoom = 0, subtitles = 1;
    uint8_t region = 0;         // 0 japan, 1 usa, 2 export, 3 from the board dump
    uint8_t free_play = 0;      // 0 from the board dump, 1 on, 2 off
    uint8_t coin_chute = 0;     // 0 from the board dump, 1 common, 2 individual
    uint8_t language = 0;       // 0 the test menu's (a fresh netplay save: the game's default), 1 english, 2 german, 3 french, 4 spanish, 5 italian
};

struct Status {
    State state = State::Idle;
    bool is_host = false;
    std::string my_name, peer_name;
    std::string peer_address;   // ip:port of the other side
    std::string peer_renderer;  // (host) the joining player's Renderer setting ("opengl" / "vulkan"), from their hello
    std::string message;        // last event ("Connection lost", "Wrong version", ...)
    int ping_ms = -1;           // round trip, smoothed (-1: not measured yet)
    Lobby lobby;
};

// Start listening on `port` (all interfaces).
bool host(const std::string& name, uint16_t port, std::string& err);
// Connect to "address" or "address:port" (port defaults to kDefaultPort).
bool join(const std::string& name, const std::string& address, std::string& err);
// Debug mode: the lobby with a pretend player who does nothing (no network).
void test_lobby(const std::string& name);
// Leave: tells the other side, then back to Idle.
void disconnect();

Status status();
// Change the lobby's settings (slots, buffer, delay, cheats): the host applies and sends them; the
// guest asks the host (shown at once, repeated until the host's lobby has it).
void change_settings(const Lobby& want);
void set_ready(bool ready);
// (Host) both ready: start.
void start();
// (Host) the launch was stopped over OpenGL: tells the other player why (bits: the guest's, the host's renderer).
void send_opengl_notice(bool guest_gl, bool host_gl);
// (Guest) the host's notice since the last call: 0 none, else 1 (this player's OpenGL), 2 (the host's), 3 (both).
int take_notice();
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
// This PC streams its picture and sound to the other player (the HOTD3_NETPLAY_STREAM mode; lockstep sends neither).
bool streaming();
// Host: the guest's controls (their player): aim in game pixels, held buttons (bit per action:
// trigger, reload, pedal, change, start, coin) and presses since the last call. False: none yet.
bool remote_input(float& x, float& y, unsigned& held, int presses[6]);

// Guest: the viewer window (picture, sound, own crosshair; aim and buttons go to the host) until
// the session ends. Returns the process exit code.
int run_viewer();

// ---- Lockstep (both PCs run the game in deterministic mode, det.h)
// Before the game starts: the lobby's game settings (Lobby: widescreen, region, cheats, ...), a fresh
// save folder for the session, deterministic mode on. Both roles.
void force_game_settings();
// After det::init: lockstep input for this session (nothing outside netplay).
void sync_begin();
bool sync_active();
// Each vblank (det event): pads[my_player()] holds this PC's controls; returns once both players' pads for
// `frame` are known, with them in pads (waits, the game frozen, while the other player's are late). After
// 15 s without a word from the other PC the game ends with "Timed out".
void sync_frame(uint64_t frame, io::PadFrame* pads);
// The session ended (timed out / the other player left): the message to show, empty while it goes on.
std::string sync_end_message();
// In game: the input delay now (frames; it follows the connection with automatic delay) and the buffer mode.
int sync_input_delay();
bool sync_host_authority();
// A desync was detected ("desync at frame N"), else empty.
std::string sync_desync_note();
// A start button was pressed in this session (the game was played).
bool sync_played();
// Auto start pressed START for both players this frame (on the agreed controls, so on both PCs alike).
void sync_mark_played();
// The game reached the SEGA / WOW logos after it was played (the same frame on both PCs): time to return_to_lobby().
bool sync_return_due();
// A game mode's own end with no logos after it (the HOTD2 Elevator: back to the title screen): the session ends at
// the next frame, as at the logos. Called from the game's own state, so on the same frame on both PCs.
void sync_mark_game_end();
// Synced pause: this player has the pause menu open (both games freeze at the frame the flag arrives).
void set_pause_wanted(bool want);
bool pause_wanted();
// While both games are frozen by a pause: who paused (0 = Player 1, 1 = Player 2), else -1.
int sync_paused_by();
// The game is back at the SEGA / WOW logos: restart into the launcher's Netplay lobby with the other PC
// (the host hosts again, the guest joins again). Doesn't return.
void return_to_lobby();
// The session ended (the other PC left, a time-out, the games went apart): to the launcher's main page.
void end_to_launcher();
void clear_game_env();
// (Launcher, host, after hosting again) the lobby settings the last game had.
void apply_resumed_lobby();

// This PC's local network addresses (for the host to tell the other player), best first.
std::string local_addresses();

}  // namespace hotd3::netplay
