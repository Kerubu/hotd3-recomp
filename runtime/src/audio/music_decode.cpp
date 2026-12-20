// Audio file decoders for Custom music (custom_music.cpp): WAV and MP3 (dr_libs) and Ogg Vorbis (stb_vorbis),
// public domain, in third_party/audio_decoders; FLAC with libchdr's own dr_flac. Kept in a file of their own: they're large and
// noisy to compile.
#include "audio/music_decode.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#define DR_WAV_IMPLEMENTATION
#include "dr_wav.h"
#define DR_MP3_IMPLEMENTATION
#include "dr_mp3.h"
#include <dr_libs/dr_flac.h>  // (libchdr has the implementation: the CHD reader decodes FLAC too)
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-value"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#endif
#undef L
#undef C
#undef R
#include "stb_vorbis.c"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace hotd3::audio {

namespace {
std::string lower_ext(const std::string& path) {
    const size_t dot = path.find_last_of('.');
    std::string e = dot == std::string::npos ? "" : path.substr(dot + 1);
    for (char& c : e) c = char(std::tolower(static_cast<unsigned char>(c)));
    return e;
}
// Read the whole file (the decoders' own file opening doesn't take UTF-8 paths on Windows).
bool read_all(const std::string& path, std::vector<unsigned char>& out) {
#ifdef _WIN32
    std::wstring w;
    {
        const int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        w.resize(size_t(n > 0 ? n : 1));
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), n);
    }
    FILE* f = _wfopen(w.c_str(), L"rb");
#else
    FILE* f = std::fopen(path.c_str(), "rb");
#endif
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n <= 0 || n > (1l << 30)) { std::fclose(f); return false; }
    out.resize(size_t(n));
    const bool ok = std::fread(out.data(), 1, out.size(), f) == out.size();
    std::fclose(f);
    return ok;
}
}  // namespace

bool decode_music_file(const std::string& path, Pcm& out, std::string& why) {
    std::vector<unsigned char> data;
    if (!read_all(path, data)) { why = "can't be read"; return false; }
    const std::string ext = lower_ext(path);
    out = Pcm{};
    unsigned ch = 0, rate = 0;
    unsigned long long frames = 0;
    float* pcm = nullptr;
    bool dr = true;  // (freed with drflac_free / drwav_free ...)
    int kind = 0;
    if (ext == "wav" || ext == "wave") {
        pcm = drwav_open_memory_and_read_pcm_frames_f32(data.data(), data.size(), &ch, &rate, &frames, nullptr), kind = 1;
    } else if (ext == "mp3") {
        drmp3_config c{};
        pcm = drmp3_open_memory_and_read_pcm_frames_f32(data.data(), data.size(), &c, &frames, nullptr), kind = 2;
        ch = c.channels, rate = c.sampleRate;
    } else if (ext == "flac") {
        pcm = drflac_open_memory_and_read_pcm_frames_f32(data.data(), data.size(), &ch, &rate, &frames, nullptr), kind = 3;
    } else if (ext == "ogg" || ext == "oga") {
        int c = 0, r = 0;
        short* s = nullptr;
        const int n = stb_vorbis_decode_memory(data.data(), int(data.size()), &c, &r, &s);
        if (n > 0 && s && c > 0) {
            out.channels = unsigned(c), out.rate = unsigned(r);
            out.samples.resize(size_t(n) * size_t(c));
            for (size_t i = 0; i < out.samples.size(); ++i) out.samples[i] = float(s[i]) / 32768.0f;
        }
        std::free(s);
        dr = false;
        if (out.samples.empty()) { why = "isn't an Ogg Vorbis file that can be read"; return false; }
        return true;
    } else {
        why = "isn't WAV, OGG, MP3 or FLAC";
        return false;
    }
    if (!pcm || !ch || !rate || !frames) {
        if (pcm) {
            if (kind == 1) drwav_free(pcm, nullptr);
            else if (kind == 2) drmp3_free(pcm, nullptr);
            else drflac_free(pcm, nullptr);
        }
        why = "couldn't be decoded";
        return false;
    }
    out.channels = ch, out.rate = rate;
    out.samples.assign(pcm, pcm + size_t(frames) * ch);
    if (dr) {
        if (kind == 1) drwav_free(pcm, nullptr);
        else if (kind == 2) drmp3_free(pcm, nullptr);
        else drflac_free(pcm, nullptr);
    }
    return true;
}

}  // namespace hotd3::audio
