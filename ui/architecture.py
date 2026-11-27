# ============================================================
# ui/architecture.py — the architectural drawing on the landing and
# the two intro screens
#
# An original line-and-plane drawing of a curved building: a tall wall
# with one rounded corner, a facade of stacked curved balconies with
# glazing between them, a low curved ground form and a stand of trees.
# It is drawn in code (no image file) so it stays sharp at any size and
# re-colours itself for night mode: every fill is a class, and every
# class reads a --ln-arch-* token from ui/theme.py.
# ============================================================

import functools
import math
import random

W, H = 420, 760            # drawing units; the SVG scales to its column
CX = 440                   # facade cylinder centre (just past the right edge)


def _pt(rx, ry, cy, deg):
    """A point on the upper-left quarter of an ellipse centred at (CX, cy):
    seen from below, each floor sweeps up and away to the right."""
    a = math.radians(deg)
    return CX - rx * math.cos(a), cy - ry * math.sin(a)


def _arc(rx, ry, cy, a0, a1, n=24):
    return [_pt(rx, ry, cy, a0 + (a1 - a0) * i / n) for i in range(n + 1)]


def _poly(points):
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in points) + " Z"


@functools.lru_cache(maxsize=4)
def building_svg(label: str = "") -> str:
    floors = 6
    gap, slab, lip = 112, 30, 8          # floor height, balcony depth, shadow under it
    y_top = 250
    wall = f"M 58 {H} V 190 A 178 178 0 0 1 236 12 H {W} V {H} Z"
    # (no clipPath: Streamlit's HTML sanitiser drops it; the floors already sit inside the wall)
    parts = [f'<path class="a-wall" d="{wall}"/>']
    # one ellipse per floor; lower floors reach further out (a slight perspective)
    rings = [(170 + i * 26, 150 + i * 8, y_top + i * gap) for i in range(floors + 1)]
    for i in range(floors):
        rx, ry, cy = rings[i]
        nrx, nry, ncy = rings[i + 1]
        # recessed glazing between this balcony's underside and the next balcony
        top = _arc(rx, ry, cy + slab + lip, 0, 90)
        bottom = _arc(nrx, nry, ncy, 90, 0)
        parts.append(f'<path class="a-glass" d="{_poly(top + bottom)}"/>')
        # a thin band of reflected light just under the balcony
        sheen = _arc(rx, ry, cy + slab + lip, 0, 90) + _arc(rx - 2, ry, cy + slab + lip + 12, 90, 0)
        parts.append(f'<path class="a-glass2" d="{_poly(sheen)}"/>')
        for a in (16, 34, 52, 70):              # mullions
            x0, y0 = _pt(rx, ry, cy + slab + lip, a)
            x1, y1 = _pt(nrx, nry, ncy, a)
            parts.append(f'<path class="a-mull" d="M{x0:.1f} {y0:.1f} L{x1:.1f} {y1:.1f}"/>')
        # the balcony: a curved band, with a darker lip underneath
        band = _arc(rx, ry, cy, 0, 90) + _arc(rx, ry, cy + slab, 90, 0)
        under = _arc(rx, ry, cy + slab, 0, 90) + _arc(rx, ry, cy + slab + lip, 90, 0)
        parts.append(f'<path class="a-slab2" d="{_poly(under)}"/>')
        parts.append(f'<path class="a-slab" d="{_poly(band)}"/>')

    # a stand of trees at the foot of the building: layered round crowns
    rnd = random.Random(7)
    leaves = []
    for tone, n, (r0, r1), lift in (("a-leaf3", 150, (7, 15), -10), ("a-leaf2", 150, (6, 12), 0),
                                    ("a-leaf1", 110, (5, 10), 14)):
        for _ in range(n):
            x, y, r = rnd.uniform(70, 300), rnd.uniform(520, 730), rnd.uniform(r0, r1)
            # an irregular rounded crown, denser and darker towards its foot
            if ((x - 186) / 110) ** 2 + ((y - 640 - lift) / 98) ** 2 > 1:
                continue
            leaves.append(f'<circle class="{tone}" cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/>')
    parts += leaves
    # the low curved ground form in front
    parts.append(f'<path class="a-ground" d="M -4 {H} V 702 C 86 668 196 662 286 684 '
                 f'C 352 700 398 724 {W + 4} 748 V {H} Z"/>')

    aria = f'role="img" aria-label="{label}"' if label else 'aria-hidden="true"'
    return (f'<svg class="ln-arch" viewBox="0 0 {W} {H}" preserveAspectRatio="xMaxYMax slice" {aria} '
            f'xmlns="http://www.w3.org/2000/svg">' + "".join(parts) + "</svg>")


ARCH_CSS = """
<style>
.ln-arch { display: block; width: 100%; height: 100%; }
.ln-arch .a-wall { fill: var(--ln-arch-wall); }
.ln-arch .a-wall2 { fill: var(--ln-arch-wall2); }
.ln-arch .a-slab { fill: var(--ln-arch-slab); }
.ln-arch .a-slab2 { fill: var(--ln-arch-slab2); }
.ln-arch .a-glass { fill: var(--ln-arch-glass); }
.ln-arch .a-glass2 { fill: var(--ln-arch-glass2); }
.ln-arch .a-mull { stroke: var(--ln-arch-mull); stroke-width: 2.4; }
.ln-arch .a-leaf1 { fill: var(--ln-arch-leaf1); }
.ln-arch .a-leaf2 { fill: var(--ln-arch-leaf2); }
.ln-arch .a-leaf3 { fill: var(--ln-arch-leaf3); }
.ln-arch .a-ground { fill: var(--ln-arch-ground); }
</style>
"""
