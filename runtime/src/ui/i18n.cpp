#include "ui/i18n.h"

#include <cstring>
#include <mutex>
#include <string_view>
#include <unordered_map>

#include <SDL3/SDL.h>

#include "io/baseboard.h"

namespace hotd3::i18n {
namespace {
struct Row { const char* en; const char* t[5]; };  // German, French, Spanish, Italian, Japanese
const Row kRows[] = {
#include "ui/i18n_strings.inc"
};
int g_lang = -1;  // -1 English, else the column
std::string g_code = "english";
std::mutex g_m;  // (the launcher and the pause menu each draw on one thread; the lock is for the map of tails)
const std::unordered_map<std::string_view, const Row*>& table() {
    static const std::unordered_map<std::string_view, const Row*> m = [] {
        std::unordered_map<std::string_view, const Row*> r;
        for (const Row& row : kRows) r.emplace(row.en, &row);
        return r;
    }();
    return m;
}
const char* find(std::string_view en) {
    const auto& m = table();
    const auto it = m.find(en);
    if (it == m.end()) return nullptr;
    const char* t = it->second->t[g_lang];
    return t && *t ? t : nullptr;
}
}  // namespace

void set_language(const std::string& code) {
    if (code == g_code) return;
    g_code = code;
    std::string c = code;
    if (c == "system") {
        // (Japanese only here: the game's own language setting has no Japanese -- the Japan region plays in it.)
        c = io::baseboard::system_language();
        int n = 0;
        if (SDL_Locale** l = SDL_GetPreferredLocales(&n)) {
            if (n > 0 && l[0] && l[0]->language && !SDL_strcasecmp(l[0]->language, "ja")) c = "japanese";
            SDL_free(l);
        }
    }
    g_lang = c == "german" ? 0 : c == "french" ? 1 : c == "spanish" ? 2 : c == "italian" ? 3 : c == "japanese" ? 4 : -1;
}

const char* tr(const char* en) {
    if (g_lang < 0 || !en || !*en) return en;
    const char* tail = std::strstr(en, "##");
    if (!tail) {
        const char* t = find(en);
        return t ? t : en;
    }
    // "Label##id": the label translated, the id kept (so the widget stays the same one).
    const char* t = find(std::string_view(en, size_t(tail - en)));
    if (!t) return en;
    static std::unordered_map<std::string, std::string> tails;  // (never erased: the pointers stay valid)
    std::lock_guard lk(g_m);
    const std::string key = std::to_string(g_lang) + en;
    auto it = tails.find(key);
    if (it == tails.end()) it = tails.emplace(key, std::string(t) + tail).first;
    return it->second.c_str();
}
}  // namespace hotd3::i18n
