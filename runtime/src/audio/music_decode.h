// Audio file decoders for Custom music: WAV, OGG (Vorbis), MP3 and FLAC, to interleaved float samples.
#pragma once
#include <string>
#include <vector>

namespace hotd3::audio {
struct Pcm {
    unsigned channels = 0, rate = 0;
    std::vector<float> samples;  // interleaved, -1..1
};
// The whole file (path in UTF-8). False, with the reason, if it can't be read or decoded.
bool decode_music_file(const std::string& path, Pcm& out, std::string& why);
}  // namespace hotd3::audio
