#!/usr/bin/env python3
"""Lists every text the launcher and the pause menu show, for translation.

Usage: tools/i18n_extract.py  ->  prints one English text per line (C escapes kept).
Texts come from TR("...") / TRN("...") in the sources below and from the settings table
(runtime/src/settings.cpp: section, label, help and choice labels of every option)."""
import os, re, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runtime', 'src')
LIT = r'"((?:[^"\\\n]|\\.)*)"'
def joined(src, pos):
    """The adjacent string literals starting at pos, joined; and the end offset."""
    out = ''
    while True:
        m = re.compile(r'\s*' + LIT).match(src, pos)
        if not m: return out, pos
        out += m.group(1); pos = m.end()
def marked(path):
    src = open(path, encoding='utf-8').read()
    res = []
    for m in re.finditer(r'\bTRN?\(\s*(?=")', src):
        text, _ = joined(src, m.end())
        res.append(text.split('##')[0])
    # TR(cond ? "a" : "b") forms
    for m in re.finditer(r'\bTR\(([^;]*?)\)\s*[;,)]', src):
        if '?' in m.group(1):
            for t in re.findall(LIT, m.group(1)):
                if re.search(r'[A-Za-z]{2}', t): res.append(t)
    return res
def settings(path):
    src = open(path, encoding='utf-8').read()
    a = src.index('const std::vector<Option> kOptions') if 'const std::vector<Option> kOptions' in src else 0
    res = []
    # each option: {"key", env, "Section", "Label", "help"..., {{"v","Label"},...}, "default"}
    for m in re.finditer(r'\n    \{"([a-z0-9_]+)",\s*(?:nullptr|"[A-Z0-9_]+"),\s*"([^"]*)",\s*', src):
        pos = m.end()
        if m.group(2) == 'Debug': continue  # (the Debug page stays in English)
        res.append(m.group(2))
        label, pos = joined(src, pos)
        res.append(label)
        m2 = re.compile(r'\s*,').match(src, pos)
        if not m2: continue
        help_, pos = joined(src, m2.end())
        res.append(help_)
        end = src.find('\n    {"', pos)
        block = src[pos:end if end > 0 else len(src)]
        for c in re.finditer(r'\{' + LIT + r',\s*' + LIT + r'\}', block):
            res.append(c.group(2))
    return res
def all_texts():
    seen, out = set(), []
    lists = settings(os.path.join(ROOT, 'settings.cpp'))
    for f in ('launcher.cpp', 'pause_menu.cpp'):
        lists += marked(os.path.join(ROOT, f))
    lists += ['Trigger', 'Reload', 'Pedal (E.S. slow motion)', 'Change weapon', 'Start', 'Insert coin', 'System mouse', 'Gamepad (right stick)',
              'Gamepad (left stick)', 'Gamepad (motion)', 'Gamepad (right stick, absolute)', 'Gamepad (left stick, absolute)', 'None',
              'Controls', 'Game files', 'Netplay']
    for t in lists:
        if t and t not in seen and re.search(r'[A-Za-z]{2}', t):
            seen.add(t); out.append(t)
    return out
if __name__ == '__main__':
    for t in all_texts(): print(t)
