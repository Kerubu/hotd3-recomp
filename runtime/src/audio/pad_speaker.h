// The DualSense's own speaker (wired, over USB, where Windows and other systems see the controller as a sound
// device): each player's gun sounds, hits and bonus pickups also come out of their own controller -- Harry's
// setting "ds_speaker": on, items (bonus items only), gun (gun sounds only), off.
#pragma once
#include <cstdint>

namespace hotd3::audio::pad_speaker {

// What a player just did (hooks.cpp game_outputs, once a vblank; input.cpp, their presses): a sound the game starts right after it is taken
// for that player's.
enum Event { kShot, kReload, kHurt, kLifeUp, kItem, kStart, kCoin, kSelect, kEvents };
void note(int p, Event e);
// Whether player p picked up a bonus item since last asked (by its sound; for the light bar, input.cpp).
bool take_pickup(int p);

// The sound processor (apu.cpp): a voice starting -- whose it is (a mask of players, 0 nobody's), by what its player
// just did, how the game sends it (only to the effects sends: the guns; placed around the player: the enemies), and
// what it is (its signature: length and first bytes).
// (dialogue: the game's voice for its spoken lines; looping: a sound that goes on until the game stops it.)
int tag_voice(bool fx_only, bool positioned, uint32_t sig, uint32_t sample_addr, bool dialogue = false, bool looping = false, uint32_t sig2 = 0);
// A tagged voice's sound for this frame of 32 samples (mono, at the game's level for it).
void add(int p, const float* samples, int n, float gain);
// The frame done / a chunk of frames ready for the device.
void end_frame(int frame_samples);
void flush();

// The players' controllers as sound devices (input.cpp): for each player, the index of their pad among the wired
// DualSenses (in connection order), -1 none; and its device path (SDL_GetGamepadPath), to find its own speaker by it
// (Windows), the index's place in the speakers' list otherwise.
void set_players(int p1_index, int p2_index, const char* p1_path = nullptr, const char* p2_path = nullptr);
// Who each player plays as, while a person plays them (hooks.cpp): the letter of their lines' files in VOICE_US.AFS
// (l Lisa, g G, d Daniel, r Thomas Rogan, n Dan Taylor; in the HOTD2 Elevator j James Taylor, y Gary Stewart), 0 none -- for "All, with voice dialogue".
void set_characters(char p1, char p2);
// Who's at each player's controller, each vblank (hooks.cpp): someone else -- the AI Partner, or netplay's other side --
// plays them (nothing on its speaker), and whether they've joined the game (for the sounds anyone could take: the
// menus' and the jeep's) -- Harry: "the sound of the UI and Car ... played on the controller speaker, even though that
// controller isnt playing the game", "disables the controller speaker for that player if an AI or netplay player is
// controlling that player".
void set_player_state(int p, bool someone_else, bool joined);
// Its level (setting ds_speaker_volume, 0..1; the pause menu changes it).
void set_volume(float v);
// The setting's value (on, voice, items, gun, menu, off).
bool enabled();

}  // namespace hotd3::audio::pad_speaker
