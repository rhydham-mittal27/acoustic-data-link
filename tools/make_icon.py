"""Draw the ADL monitor icon (tools/assets/adl_monitor.ico + .png). Pure Pillow, no assets.

    uv run python tools/make_icon.py

Design: a dark rounded tile; a progress ring sweeping from blue to green (the run's progress);
inside, a sound wave whose bursts grow like spread-spectrum chips, with a bright "live" dot.
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent / "assets"
S = 1024                                   # drawn large, downsampled for crisp small sizes


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(len(a)))


def tile():
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    # background: rounded square with vertical gradient
    grad = Image.new("RGBA", (S, S))
    gd = ImageDraw.Draw(grad)
    top, bot = (22, 30, 46), (8, 11, 18)
    for y in range(S):
        gd.line([(0, y), (S, y)], fill=lerp(top, bot, y / S) + (255,))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([24, 24, S - 24, S - 24], radius=210, fill=255)
    img.paste(grad, (0, 0), mask)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([24, 24, S - 24, S - 24], radius=210, outline=(48, 58, 78, 255), width=10)

    c, r, w = S / 2, 330, 58
    box = [c - r, c - r, c + r, c + r]
    d.arc(box, 0, 360, fill=(36, 44, 60, 255), width=w)              # ring track
    blue, green = (108, 182, 255), (63, 214, 120)
    start, sweep = -90, 290                                          # progress ~80 %
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    n = 120
    for i in range(n):                                               # gradient arc in slices
        a0 = start + sweep * i / n
        a1 = start + sweep * (i + 1) / n + 0.6
        col = lerp(blue, green, i / n) + (255,)
        d.arc(box, a0, a1, fill=col, width=w)
        gd.arc(box, a0, a1, fill=col[:3] + (150,), width=w + 40)
    glow = glow.filter(ImageFilter.GaussianBlur(28))
    img = Image.alpha_composite(img, glow)
    # redraw crisp arc over its glow
    d = ImageDraw.Draw(img)
    for i in range(n):
        a0 = start + sweep * i / n
        a1 = start + sweep * (i + 1) / n + 0.6
        d.arc(box, a0, a1, fill=lerp(blue, green, i / n) + (255,), width=w)
    # rounded caps on the arc ends
    for ang, col in ((start, blue), (start + sweep, green)):
        rr = r - w / 2                     # PIL arc width grows inward: centre line at r - w/2
        x = c + rr * math.cos(math.radians(ang))
        y = c + rr * math.sin(math.radians(ang))
        d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=col + (255,))
    # live dot at the head of the progress
    rr = r - w / 2
    hx, hy = c + rr * math.cos(math.radians(start + sweep)), c + rr * math.sin(math.radians(start + sweep))
    halo = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(halo).ellipse([hx - 70, hy - 70, hx + 70, hy + 70], fill=(140, 255, 180, 170))
    img = Image.alpha_composite(img, halo.filter(ImageFilter.GaussianBlur(22)))
    d = ImageDraw.Draw(img)
    d.ellipse([hx - 30, hy - 30, hx + 30, hy + 30], fill=(235, 255, 240, 255))

    # sound wave inside: bursts with growing envelope (chips), cyan -> green
    # one smooth stroke drawn into a mask, then filled with a horizontal cyan -> green gradient
    x0, x1, amp, lw = c - 200, c + 200, 135, 40
    pts = []
    for i in range(1201):
        t = i / 1200
        env = math.sin(math.pi * t) ** 1.6
        pts.append((x0 + (x1 - x0) * t, c - amp * env * math.sin(2 * math.pi * 4 * t)))
    mask = Image.new("L", (S, S), 0)
    md = ImageDraw.Draw(mask)
    md.line(pts, fill=255, width=lw, joint="curve")
    for (x, y) in (pts[0], pts[-1]):                                   # round line ends
        md.ellipse([x - lw / 2, y - lw / 2, x + lw / 2, y + lw / 2], fill=255)
    for (x, y) in pts[::3]:                                            # fill gaps PIL leaves in steep segments
        md.ellipse([x - lw / 2, y - lw / 2, x + lw / 2, y + lw / 2], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(2))                    # anti-aliased edge
    fill = Image.new("RGBA", (S, S))
    fd = ImageDraw.Draw(fill)
    for x in range(S):
        fd.line([(x, 0), (x, S)], fill=lerp((120, 220, 255), (90, 240, 160), min(1, max(0, (x - x0) / (x1 - x0)))) + (255,))
    wave = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    wave.paste(fill, (0, 0), mask)
    img = Image.alpha_composite(img, wave.filter(ImageFilter.GaussianBlur(20)))
    return Image.alpha_composite(img, wave)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    img = tile()
    img.save(OUT / "adl_monitor.png")
    img.save(OUT / "adl_monitor.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    print("wrote", OUT / "adl_monitor.ico")


if __name__ == "__main__":
    main()
