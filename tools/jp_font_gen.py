#!/usr/bin/env python3
"""Makes runtime/src/ui/font_jp.inc: the Japanese characters the launcher's translations use (tools/i18n/strings.txt),
cut from Noto Sans JP Medium (SIL Open Font License 1.1) and turned into TrueType outlines, for ImGui's font loader.

Run from the repository's root after changing the Japanese texts (needs fontTools):
    python3 tools/jp_font_gen.py path/to/NotoSansJP-Medium.otf
"""
import io, os, sys
from fontTools import subset
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    src = sys.argv[1]
    t = open(os.path.join(ROOT, 'tools/i18n/strings.txt'), encoding='utf-8').read()
    chars = set(c for l in t.splitlines() if l.startswith('ja: ') for c in l[4:] if ord(c) > 0x7F) | set('日本語')
    opts = subset.Options()
    opts.layout_features, opts.hinting, opts.desubroutinize = [], False, True
    f = TTFont(src)
    s = subset.Subsetter(opts)
    s.populate(text=''.join(sorted(chars)))
    s.subset(f)
    gs, order = f.getGlyphSet(), f.getGlyphOrder()
    glyf = newTable('glyf')
    glyf.glyphOrder, glyf.glyphs = order, {}
    for n in order:
        pen = TTGlyphPen(gs)
        gs[n].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
        glyf.glyphs[n] = pen.glyph()
    f['glyf'], f['loca'] = glyf, newTable('loca')
    for tag in ('CFF ', 'VORG'):
        if tag in f:
            del f[tag]
    f['maxp'].tableVersion = 0x00010000
    for a in ('maxZones', 'maxTwilightPoints', 'maxStorage', 'maxFunctionDefs', 'maxInstructionDefs', 'maxStackElements',
              'maxSizeOfInstructions', 'maxComponentElements', 'maxPoints', 'maxContours', 'maxCompositePoints',
              'maxCompositeContours', 'maxComponentDepth'):
        setattr(f['maxp'], a, 0)
    f['maxp'].maxZones = 1
    f['head'].indexToLocFormat, f['head'].glyphDataFormat = 0, 0
    f['post'].formatType = 3.0
    f.sfntVersion = '\x00\x01\x00\x00'
    b = io.BytesIO()
    f.save(b)
    data = b.getvalue()
    out = ['// Made by tools/jp_font_gen.py: the launcher\'s Japanese characters (%d), from Noto Sans JP Medium' % len(chars),
           '// (© 2014-2021 Adobe (http://www.adobe.com/), https://fonts.google.com/noto/specimen/Noto+Sans+JP; SIL Open Font License 1.1).',
           'const unsigned char kJapanese[] = {']
    for i in range(0, len(data), 24):
        out.append('    ' + ','.join('0x%02x' % x for x in data[i:i + 24]) + ',')
    out.append('};')
    open(os.path.join(ROOT, 'runtime/src/ui/font_jp.inc'), 'w').write('\n'.join(out) + '\n')
    print(f'{len(chars)} characters, {len(data)} bytes')

if __name__ == '__main__':
    main()
