#!/usr/bin/env python3
"""Turns tools/i18n/ai_lines.txt (the AI partner's lines in the game's other languages) into
runtime/src/gpu/ai_lines_i18n.inc, checking that every character is one the game's own subtitle lettering has
(SPR.AFS: spr_ag/af/as/ai_font.zip for German, French, Spanish and Italian, spr_aj_font.zip for Japanese).

Run from the repository's root: python3 tools/ai_lines_gen.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'tools', 'i18n', 'ai_lines.txt')
OUT = os.path.join(ROOT, 'runtime', 'src', 'gpu', 'ai_lines_i18n.inc')

# The game's language numbers (kernel::game_language): 1 German, 2 French, 3 Spanish, 4 Italian, 5 Japanese.
LANGS = {'de': 1, 'fr': 2, 'es': 3, 'it': 4, 'ja': 5}

# The European fonts' extra letters, z01-z36 (the same set in all four) -- ai_subtitles.cpp has the same table.
ACCENTS = 'ÀÁÄÉÈÚÜÖÑÇßúüûùéêëèâäàáçïîìíôöòóñœ¿¡'
EURO = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\',"!-.? ') | set(ACCENTS) | {'…', '’'}

# Japanese: the kana in the font's order (aj_serifu_001-075, aj_serifuk_001-082), its digits, its signs, and the
# kanji the lines use, by their number among aj_serifub_001-537 (read off the font's pictures).
HIRA = 'あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんっゃゅょがぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ'
KATA = 'アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲンッャュョガギグゲゴザジズゼゾダヂヅデドバビブベボパピプペポヴァィゥェォー'
KANJI = {
    '味': 5, '言': 8, '行': 9, '生': 10, '今': 17, '思': 28, '気': 46, '来': 57, '下': 67, '自': 75, '丈': 86,
    '夫': 87, '少': 94, '大': 102, '楽': 107, '手': 119, '出': 120, '人': 134, '年': 138, '分': 153, '見': 162,
    '道': 202, '先': 237, '笑': 389, '足': 420, '同': 463,
}
JA = set(HIRA) | set(KATA) | set(KANJI) | set('0123456789!?G、。・… ')


def parse(path):
    lines, cur = [], None
    for n, raw in enumerate(open(path, encoding='utf-8'), 1):
        s = raw.rstrip('\n')
        if not s or s.startswith('#'):
            continue
        if s.startswith('= '):
            num, _, en = s[2:].partition(' ')
            cur = {'id': int(num), 'en': en, 't': {}, 'line': n}
            lines.append(cur)
        elif s[:3].rstrip(':') in LANGS and s[2:4] == ': ':
            cur['t'][s[:2]] = (s[4:], n)
        else:
            sys.exit(f'{path}:{n}: not understood: {s}')
    return lines


def check(lang, text, n):
    t = text.replace('\\n', ' ').replace('...', '…')
    ok = JA if lang == 'ja' else EURO
    bad = sorted(set(c for c in t if c not in ok))
    if bad:
        sys.exit(f'{SRC}:{n}: {lang}: the game\'s lettering has no {"".join(bad)!r}: {text}')


def c_str(s):
    return '"' + s.replace('\\n', '\x00').replace('\\', '\\\\').replace('"', '\\"').replace('\x00', '\\n') + '"'


def main():
    lines = parse(SRC)
    out = ['// Made by tools/ai_lines_gen.py from tools/i18n/ai_lines.txt: do not edit.',
           '// The AI partner\'s lines in the game\'s other languages, by voice line: [1] German, [2] French, [3] Spanish,',
           '// [4] Italian, [5] Japanese (kernel::game_language); null: none, the English is shown.',
           '// AI_LINES_ROW(voice line, German, French, Spanish, Italian, Japanese); AI_LINES_KANJI(kanji, picture).']
    rows = []
    for l in lines:
        t = [None] * 6
        for lang, (text, n) in l['t'].items():
            check(lang, text, n)
            # (French puts a space before ! and ?: one that doesn't break, so the sign never starts a line.)
            t[LANGS[lang]] = text.replace(' !', '\u00a0!').replace(' ?', '\u00a0?') if lang == 'fr' else text
        missing = [k for k in LANGS if k not in l['t']]
        if missing:
            print(f'line {l["id"]}: no {", ".join(missing)}', file=sys.stderr)
        rows.append('AI_LINES_ROW(%d, %s)' % (l['id'], ', '.join(c_str(x) if x else 'nullptr' for x in t[1:])))
    out += ['#ifdef AI_LINES_ROW'] + rows + ['#endif']
    out.append('#ifdef AI_LINES_KANJI')
    for c, k in sorted(KANJI.items(), key=lambda x: x[1]):
        out.append('AI_LINES_KANJI("%s", %d)' % (c, k))
    out.append('#endif')
    open(OUT, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print(f'{len(lines)} lines written to {os.path.relpath(OUT, ROOT)}')


if __name__ == '__main__':
    main()
