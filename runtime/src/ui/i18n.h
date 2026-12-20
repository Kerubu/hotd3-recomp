// The launcher's and the pause menu's text in the game's own languages (Launcher page: "Menu language").
// Text is written in English in the code and looked up by it: TR("Quit") gives the chosen language's text, or
// the English when there is none. The translations are in ui/i18n_strings.inc (made by tools/i18n_gen.py from
// config/i18n/*.txt).
#pragma once
#include <string>

namespace hotd3::i18n {
// "system", "english", "german", "french", "spanish", "italian" or "japanese" (the launcher_language setting). Cheap to
// call every frame.
void set_language(const std::string& code);
// The text for `en` in the current language. The pointer stays valid. A "##id" tail (ImGui) is kept as it is.
const char* tr(const char* en);
}  // namespace hotd3::i18n

#define TR(s) ::hotd3::i18n::tr(s)
// Marks text for translation where it can't be translated in place (a static table): translate at the use, TR(table[i]).
#define TRN(s) s
