// Custom music (launcher: Audio > Custom music): the player's own audio files in place of the game's music.
// The game's music is BGM.AFS, an archive of 21 ADX tracks (48 kHz stereo). Each track given a file
// (HOTD3_MUSIC_<n>, a path) is decoded, made 48 kHz stereo, encoded to ADX -- looping from its start, if the
// game's own track loops -- and put in a copy of the archive (work/patch/BGM-custom.AFS), which is opened in place
// of the original. Made again only when the files change.
#pragma once
#include <filesystem>
#include <string>
#include <vector>

#include "audio/music_decode.h"

namespace hotd3::audio::custom_music {

struct Track {
    int index;          // in BGM.AFS
    const char* key;    // its setting (a file path; empty: the game's own)
    const char* name;   // as the launcher shows it
};
// The tracks the launcher lists, in Harry's order (the unused bgm001 left out).
const std::vector<Track>& tracks();

// What the game opens for FS/BGM.AFS: the original, or the copy with the chosen files in it.
std::filesystem::path patched_bgm(const std::filesystem::path& host);

// For the launcher's play buttons: a track's sound, from the chosen file or the game's own (the archive at
// `afs`). False, with the reason, if it can't be had.
bool track_pcm(const Track& t, const std::string& file, const std::filesystem::path& afs, Pcm& out, std::string& why);

// The AI partner's extra lines (lines the game has but never plays): entry `id` of VOICE_US.AFS, played over the
// game's sound at the sound-effects volume. Any thread; false if the archive or entry can't be read.
bool play_voice(int id);
// Mixes what's playing of them into `buf` (48 kHz stereo floats, `frames` long): apu.cpp's output.
void mix_voices(float* buf, int frames, float gain);
// Stops them (a cutscene began). True if one was playing.
bool stop_voices();

}  // namespace hotd3::audio::custom_music
