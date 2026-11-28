# ============================================================
# ui/architecture.py — the drawing on the two intro screens
#
# An original flat illustration of what Lendisi deals with: under a
# tall arched window, a ringgit coin, a pair of bank cards, a car on the
# road and, in front, a stack of coins and a bundle of notes. It is
# drawn in code (no image file) so it stays sharp at any size and
# re-colours itself for night mode: every fill is a class, and every
# class reads a --ln-arch-* token from ui/theme.py.
# (No clipPath or masks: Streamlit's HTML sanitiser drops them.)
# ============================================================

import functools

W, H = 320, 800            # drawing units; the SVG fills its column (centred, cropped at the sides)


def _card(x, y, w, h, rot, body, stripe=True):
    """A bank card, rotated about its centre."""
    cx, cy = x + w / 2, y + h / 2
    p = [f'<g transform="rotate({rot} {cx:.1f} {cy:.1f})">',
         f'<rect class="{body}" x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/>']
    if stripe:
        p += [f'<rect class="a-slab2" x="{x + 18}" y="{y + 30}" width="30" height="23" rx="4"/>',   # chip
              f'<path class="a-chipline" d="M{x + 18} {y + 41.5} h30 M{x + 33} {y + 30} v23"/>',
              # contactless waves
              f'<path class="a-wave" d="M{x + w - 40} {y + 32} q6 9 0 18 M{x + w - 32} {y + 28} q9 13 0 26 '
              f'M{x + w - 24} {y + 24} q12 17 0 34"/>']
        for g in range(4):                                         # card number, as dots
            for d in range(4):
                p.append(f'<circle class="a-slab" cx="{x + 20 + g * 34 + d * 6:.1f}" cy="{y + h - 34}" r="2.1"/>')
        p.append(f'<rect class="a-slab" x="{x + 20}" y="{y + h - 20}" width="52" height="5" rx="2.5" opacity=".7"/>')
    p.append('</g>')
    return "".join(p)


def _coin_stack(x, base, n, rx=26, ry=8, step=9):
    """Coins stacked upwards from `base` (the bottom coin's centre line)."""
    p = []
    for i in range(n):
        cy = base - i * step
        p.append(f'<path class="a-coin2" d="M{x - rx} {cy} v{step} a{rx} {ry} 0 0 0 {2 * rx} 0 v-{step} z"/>')
        p.append(f'<ellipse class="a-coin" cx="{x}" cy="{cy}" rx="{rx}" ry="{ry}"/>')
    top = base - (n - 1) * step
    p.append(f'<ellipse class="a-coin3" cx="{x}" cy="{top}" rx="{rx * 0.62:.1f}" ry="{ry * 0.62:.1f}"/>')
    return "".join(p)


def _notes(x, y):
    """A small bundle of banknotes with a paper band."""
    p = []
    for i, (dx, dy) in enumerate(((10, 14), (5, 7), (0, 0))):
        tone = "a-note2" if i < 2 else "a-note"
        p.append(f'<rect class="{tone}" x="{x + dx}" y="{y + dy}" width="92" height="46" rx="5"/>')
    p += [f'<rect class="a-noteline" x="{x + 6}" y="{y + 6}" width="80" height="34" rx="3"/>',
          f'<circle class="a-slab" cx="{x + 46}" cy="{y + 23}" r="11"/>',
          f'<text class="a-rm" x="{x + 46}" y="{y + 27.5}" text-anchor="middle">RM</text>',
          f'<rect class="a-band" x="{x + 62}" y="{y - 3}" width="12" height="66" rx="2"/>']
    return "".join(p)


def _car(x, y):
    """A compact hatchback, side view; (x, y) is the left end of the road line under the wheels."""
    body = (f"M{x + 14} {y - 22} C{x + 10} {y - 44} {x + 26} {y - 52} {x + 52} {y - 55} "
            f"L{x + 86} {y - 86} C{x + 98} {y - 96} {x + 118} {y - 98} {x + 150} {y - 98} "
            f"L{x + 172} {y - 98} C{x + 192} {y - 98} {x + 204} {y - 92} {x + 216} {y - 70} "
            f"L{x + 226} {y - 54} C{x + 240} {y - 50} {x + 246} {y - 40} {x + 244} {y - 22} Z")
    return "".join([
        f'<ellipse class="a-shadow" cx="{x + 130}" cy="{y + 2}" rx="128" ry="7"/>',
        f'<path class="a-car" d="{body}"/>',
        # windows: windscreen side and rear, split by the pillar
        f'<path class="a-window" d="M{x + 66} {y - 58} L{x + 94} {y - 84} C{x + 102} {y - 90} {x + 116} {y - 91} '
        f'{x + 136} {y - 91} L{x + 136} {y - 58} Z"/>',
        f'<path class="a-window" d="M{x + 146} {y - 58} L{x + 146} {y - 91} L{x + 168} {y - 91} '
        f'C{x + 184} {y - 91} {x + 194} {y - 86} {x + 204} {y - 70} L{x + 210} {y - 58} Z"/>',
        f'<path class="a-carline" d="M{x + 30} {y - 40} H{x + 234}"/>',
        f'<rect class="a-light" x="{x + 232}" y="{y - 48}" width="10" height="7" rx="3"/>',
        f'<rect class="a-light2" x="{x + 14}" y="{y - 46}" width="8" height="8" rx="3"/>',
        f'<rect class="a-car2" x="{x + 120}" y="{y - 50}" width="14" height="3.5" rx="1.75"/>',  # door handle
        f'<rect class="a-car2" x="{x + 170}" y="{y - 50}" width="14" height="3.5" rx="1.75"/>',
        *[f'<circle class="a-tyre" cx="{x + cx}" cy="{y - 16}" r="22"/>'
          f'<circle class="a-hub" cx="{x + cx}" cy="{y - 16}" r="10"/>'
          f'<circle class="a-tyre" cx="{x + cx}" cy="{y - 16}" r="3.5"/>' for cx in (62, 196)],
    ])


@functools.lru_cache(maxsize=4)
def finance_svg(label: str = "") -> str:
    parts = [
        # the tall arched window behind everything
        f'<path class="a-wall" d="M 14 {H} V 170 A 146 146 0 0 1 306 170 V {H} Z"/>',
        f'<path class="a-wall2" d="M 14 {H} V 610 H 306 V {H} Z" opacity=".55"/>',
        # a large ringgit coin, like a sun in the window
        '<circle class="a-coin2" cx="160" cy="176" r="74"/>',
        '<circle class="a-coin" cx="160" cy="170" r="74"/>',
        '<circle class="a-coinring" cx="160" cy="170" r="58"/>',
        '<text class="a-rmbig" x="160" y="188" text-anchor="middle">RM</text>',
        # two bank cards, fanned
        _card(54, 292, 196, 122, -14, "a-card2", stripe=False),
        _card(70, 306, 196, 122, -5, "a-card"),
        # the road and the car
        f'<path class="a-road" d="M 14 618 H 306"/>',
        _car(36, 612),
        # the ground form in front, then coins and notes on it
        f'<path class="a-ground" d="M 0 {H} V 700 C 80 676 200 672 320 694 V {H} Z"/>',
        _coin_stack(78, 726, 6),
        _coin_stack(126, 738, 3),
        _notes(186, 676),
    ]
    aria = f'role="img" aria-label="{label}"' if label else 'aria-hidden="true"'
    return (f'<svg class="ln-arch" viewBox="0 0 {W} {H}" preserveAspectRatio="xMidYMax slice" {aria} '
            f'xmlns="http://www.w3.org/2000/svg">' + "".join(parts) + "</svg>")


# The old name, kept so imports elsewhere keep working
building_svg = finance_svg


ARCH_CSS = """
<style>
.ln-arch { display: block; width: 100%; height: 100%; }
.ln-arch .a-wall { fill: var(--ln-arch-wall); }
.ln-arch .a-wall2 { fill: var(--ln-arch-wall2); }
.ln-arch .a-ground { fill: var(--ln-arch-ground); }
.ln-arch .a-coin { fill: var(--ln-arch-leaf3); }
.ln-arch .a-coin2 { fill: var(--ln-arch-leaf2); }
.ln-arch .a-coin3 { fill: var(--ln-arch-leaf2); opacity: .55; }
.ln-arch .a-coinring { fill: none; stroke: var(--ln-arch-slab); stroke-width: 3; opacity: .8; }
.ln-arch .a-rmbig { fill: var(--ln-arch-slab); font: 800 50px/1 'Manrope', 'Inter', sans-serif; letter-spacing: -1px; }
.ln-arch .a-card { fill: var(--ln-arch-glass); }
.ln-arch .a-card2 { fill: var(--ln-arch-leaf2); }
.ln-arch .a-slab { fill: var(--ln-arch-slab); }
.ln-arch .a-slab2 { fill: var(--ln-arch-slab2); }
.ln-arch .a-chipline { stroke: var(--ln-arch-glass2); stroke-width: 1.4; fill: none; }
.ln-arch .a-wave { stroke: var(--ln-arch-slab); stroke-width: 2.6; stroke-linecap: round; fill: none; opacity: .85; }
.ln-arch .a-road { stroke: var(--ln-arch-mull); stroke-width: 2; opacity: .35; }
.ln-arch .a-shadow { fill: var(--ln-arch-mull); opacity: .18; }
.ln-arch .a-car { fill: var(--ln-arch-leaf1); }
.ln-arch .a-car2 { fill: var(--ln-arch-glass); }
.ln-arch .a-window { fill: var(--ln-arch-wall); }
.ln-arch .a-carline { stroke: var(--ln-arch-glass); stroke-width: 1.6; opacity: .6; }
.ln-arch .a-light { fill: var(--ln-arch-slab); }
.ln-arch .a-light2 { fill: var(--ln-arch-leaf3); }
.ln-arch .a-tyre { fill: var(--ln-arch-mull); }
.ln-arch .a-hub { fill: var(--ln-arch-slab2); }
.ln-arch .a-note { fill: var(--ln-arch-leaf1); }
.ln-arch .a-note2 { fill: var(--ln-arch-leaf2); }
.ln-arch .a-noteline { fill: none; stroke: var(--ln-arch-leaf3); stroke-width: 1.4; }
.ln-arch .a-band { fill: var(--ln-arch-slab); }
.ln-arch .a-rm { fill: var(--ln-arch-leaf1); font: 800 9px/1 'Manrope', 'Inter', sans-serif; }
</style>
"""
