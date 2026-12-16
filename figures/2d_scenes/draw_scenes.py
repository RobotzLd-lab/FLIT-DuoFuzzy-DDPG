#!/usr/bin/env python3
"""Draw the four delivered 2D maps, using configuration geometry at true scale.

Run from any directory. Native coordinates are translated by (+0.5, +0.5)
for the paper's [0, 1]^2 coordinate convention; no geometry is rescaled.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
DEPS = ROOT / 'paper_training' / '.deps'
if DEPS.is_dir():
    sys.path.insert(0, str(DEPS))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent
SCENES = ['NP', 'RR', 'DW', 'GE']
NAMES = {'NP': 'Narrow Passage', 'RR': 'Random Rectangles',
         'DW': 'Dividing Walls', 'GE': 'Goal Enclosure'}
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif'],
    'mathtext.fontset': 'stix', 'font.size': 10,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
    'axes.linewidth': 0.7, 'savefig.facecolor': 'white',
})
GRAY = '#b8b8b8'
INK = '#252525'
START = '#168d72'
GOAL = '#db3651'


def load_scene(name):
    guide = ROOT / 'visualization' / (name + '2Duse.md')
    config = Path(re.search(r'./bin/visualization -c (\S+)', guide.read_text())[1])
    demo = json.loads(config.read_text())
    context = Path(next(iter(demo['context'].values()))['contextFile'])
    key, c = next(iter(json.loads(context.read_text())['context'].items()))
    assert c['dimensions'] == 2 and c['boundarySideLengths'] == [1, 1]
    return c, {'guide': str(guide.relative_to(ROOT)),
               'demo_config': str(config.relative_to(ROOT)),
               'context_file': str(context.relative_to(ROOT)),
               'context_key': key,
               'context_sha256': hashlib.sha256(context.read_bytes()).hexdigest()}


def rectangles(c):
    """Return native (x_min, y_min, width, height), matching PDT constructors."""
    kind = c['type']
    if kind == 'RandomRectangles':
        return [(o['center'][0] - o['widths'][0] / 2,
                 o['center'][1] - o['widths'][1] / 2,
                 o['widths'][0], o['widths'][1]) for o in c['fixedObstacles']]
    if kind == 'NarrowPassage':
        t, gap, p = c['wallThickness'], c['passageWidth'], c['passageOffset']
        x = c['wallOffset'] - t / 2
        return [(x, -0.5, t, p - gap / 2 + 0.5),
                (x, p + gap / 2, t, 0.5 - p - gap / 2)]
    if kind == 'GoalEnclosure':
        # Exact obstacle-minus-anti-obstacles geometry, split into five rectangles.
        gx, gy = c['goal']
        outer, inner, gap = c['goalOutsideWidth'], c['goalInsideWidth'], c['goalGapWidth']
        xl, xr = gx - outer / 2, gx + outer / 2
        yb, yt = gy - outer / 2, gy + outer / 2
        il, ir = gx - inner / 2, gx + inner / 2
        ib, it = gy - inner / 2, gy + inner / 2
        # PDT's opening is centered at native y=0, not at goal.y.
        gl, gh = -gap / 2, gap / 2
        assert ib <= gl < gh <= it
        return [(xl, yb, il-xl, yt-yb), (il, it, xr-il, yt-it),
                (il, yb, xr-il, ib-yb), (ir, ib, xr-ir, gl-ib),
                (ir, gh, xr-ir, it-gh)]
    raise ValueError(kind)


def fmt(v):
    return ('%.3f' % v).rstrip('0').rstrip('.')


def line(ax, x, y, **kw):
    ax.plot(x, y, color=INK, lw=0.45, zorder=3, **kw)


def arrow(ax, a, b):
    ax.annotate('', xy=b, xytext=a,
                arrowprops=dict(arrowstyle='<->', color=INK, lw=0.5,
                                mutation_scale=5, shrinkA=0, shrinkB=0), zorder=3)


def hdim(ax, x1, x2, y, edge, label=None):
    for x in [x1, x2]:
        line(ax, [x, x], [edge, y + (0.012 if y > edge else -0.012)])
    arrow(ax, (x1, y), (x2, y))
    ax.text((x1+x2)/2, y+0.012, label or fmt(x2-x1), ha='center', va='bottom',
            fontsize=9, color=INK, zorder=4,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.4))


def vdim(ax, y1, y2, x, edge, label=None):
    for y in [y1, y2]:
        line(ax, [edge, x + (0.012 if x > edge else -0.012)], [y, y])
    arrow(ax, (x, y1), (x, y2))
    ax.text(x-0.012, (y1+y2)/2, label or fmt(y2-y1), ha='right', va='center',
            rotation=90, fontsize=9, color=INK, zorder=4,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.4))


def gapdim(ax, y1, y2, x, edge, text_x=None, label=None):
    """Outside-facing arrow tails keep the true 0.02-wide aperture visible."""
    for y, sign in [(y1, -1), (y2, 1)]:
        line(ax, [edge, x], [y, y])
        ax.annotate('', xy=(x, y), xytext=(x, y + sign*0.043),
                    arrowprops=dict(arrowstyle='->', color=INK, lw=0.5,
                                    mutation_scale=5, shrinkA=0, shrinkB=0), zorder=3)
    tx = x + 0.018 if text_x is None else text_x
    ax.text(tx, (y1+y2)/2, label or fmt(y2-y1), ha='left', va='center',
            fontsize=9, color=INK, zorder=4,
            bbox=dict(facecolor='white', edgecolor='none', pad=0.4))


def endpoint(ax, xy, title, label_xy, coordinate_xy, color):
    ax.plot(*xy, 'o', ms=3.6, color=color, zorder=6,
            markeredgecolor='white', markeredgewidth=0.35)
    ax.text(*label_xy, title, ha='center', va='center', fontsize=10, color=color, zorder=6)
    ax.text(*coordinate_xy, '(' + ', '.join(fmt(v) for v in xy) + ')',
            ha='center', va='center', fontsize=9, color=INK, zorder=6)


def draw(ax, name, c, caption):
    ax.set(xlim=(-0.12, 1.13), ylim=(-0.225, 1.195), aspect='equal')
    ax.axis('off')
    for x, y, w, h in rectangles(c):
        ax.add_patch(Rectangle((x+0.5, y+0.5), w, h,
                               facecolor=GRAY, edgecolor='none', zorder=1))
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor='none', edgecolor='black', lw=0.8, zorder=2))
    hdim(ax, 0, 1, -0.065, 0, '1.0')
    vdim(ax, 0, 1, -0.065, 0, '1.0')
    start = tuple(v+0.5 for v in c['start'])
    goal = tuple(v+0.5 for v in c['goal'])
    if name == 'NP':
        endpoint(ax, start, 'Start', (start[0], start[1]+.065),
                 (start[0], start[1]-.045), START)
        endpoint(ax, goal, 'Goal', (goal[0], goal[1]+.065),
                 (goal[0], goal[1]-.045), GOAL)
        xl = c['wallOffset'] + .5 - c['wallThickness']/2
        xr = xl + c['wallThickness']
        cy = .5+c['passageOffset']
        hdim(ax, xl, xr, 1.055, 1)
        gapdim(ax, cy-c['passageWidth']/2, cy+c['passageWidth']/2, xr+.075, xr)
        # Passage-center position from bottom; dashed line stops before opening.
        vdim(ax, 0, cy, xl-.075, xl, fmt(cy))
    elif name == 'RR':
        endpoint(ax, start, 'Start', (.43, .485), (.43, .445), START)
        endpoint(ax, goal, 'Goal', (.87, .975), (.87, .935), GOAL)
        ax.text(.5, 1.085, '%d fixed rectangles' % len(c['fixedObstacles']),
                ha='center', va='center', fontsize=10, color=INK)
    elif name == 'DW':
        endpoint(ax, start, 'Start', (.078, .565), (.09, .455), START)
        endpoint(ax, goal, 'Goal', (.94, .565), (.925, .455), GOAL)
        walls = {}
        for x, y, w, h in rectangles(c):
            walls.setdefault((round(x, 8), round(w, 8)), []).append((y, y+h))
        for (x, w), intervals in sorted(walls.items()):
            hdim(ax, x+.5, x+w+.5, 1.045, 1, fmt(w))
        gap_widths = [b[0]-a[1] for intervals in walls.values()
                      for a, b in zip(sorted(intervals), sorted(intervals)[1:])]
        assert max(gap_widths)-min(gap_widths) < 1e-9
        (x, w), intervals = sorted(walls.items())[0]
        intervals.sort()
        lo, hi = intervals[1][1]+.5, intervals[2][0]+.5
        gapdim(ax, lo, hi, x+.5-.055, x+.5, text_x=.023)
        ax.text(.5, 1.15, 'All gaps: ' + fmt(gap_widths[0]),
                ha='center', va='center', fontsize=10, color=INK)
    elif name == 'GE':
        endpoint(ax, start, 'Start', (start[0], start[1]+.065),
                 (start[0], start[1]-.045), START)
        endpoint(ax, goal, 'Goal', (goal[0], goal[1]+.065),
                 (goal[0], goal[1]-.045), GOAL)
        gx, gy = goal
        outer, inner = c['goalOutsideWidth'], c['goalInsideWidth']
        xl, xr = gx-outer/2, gx+outer/2
        yb, yt = gy-outer/2, gy+outer/2
        il, ir = gx-inner/2, gx+inner/2
        ib, it = gy-inner/2, gy+inner/2
        vdim(ax, yb, yt, xl-.055, xl)
        hdim(ax, il, ir, ib+.055, ib)
        hdim(ax, xl, xr, yb-.07, yb)
        vdim(ax, it, yt, xr+.045, xr)
        gapdim(ax, .5-c['goalGapWidth']/2, .5+c['goalGapWidth']/2, xr+.045, xr)
    ax.text(.5, -.155, caption, ha='center', va='center', fontsize=12, color='black')


def validate(c, rects):
    for label in ['start', 'goal']:
        px, py = c[label]
        assert -.5 <= px <= .5 and -.5 <= py <= .5
        assert not any(x < px < x+w and y < py < y+h for x, y, w, h in rects), label
    # Integrate the exact rectangle union; also checks overlap handling in RR.
    xs = sorted(set([-.5, .5] + [max(-.5, min(.5, v))
                    for x, y, w, h in rects for v in [x, x+w]]))
    area = 0.
    for a, b in zip(xs, xs[1:]):
        mid = (a+b)/2
        spans = sorted((max(-.5, y), min(.5, y+h)) for x, y, w, h in rects
                       if x < mid < x+w and y+h > -.5 and y < .5)
        top, length = -.5, 0.
        for low, high in spans:
            length += max(0., high-max(top, low))
            top = max(top, high)
        area += (b-a)*length
    assert abs(1-area-c['freeSpaceVolume']) < 1e-9, (1-area, c['freeSpaceVolume'])
    return 1-area


def save(fig, stem):
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / (stem + '.' + suffix), dpi=400)
    plt.close(fig)


def main():
    scenes, manifest = {}, {}
    for index, name in enumerate(SCENES):
        c, source = load_scene(name)
        rects = rectangles(c)
        source.update({'native_start': c['start'], 'native_goal': c['goal'],
                       'figure_start': [v+.5 for v in c['start']],
                       'figure_goal': [v+.5 for v in c['goal']],
                       'rectangles_native_xywh': rects,
                       'verified_free_space_area': validate(c, rects)})
        scenes[name] = c
        manifest[name] = source
        fig, ax = plt.subplots(figsize=(4.8, 5.4))
        fig.subplots_adjust(left=.015, right=.985, bottom=.015, top=.985)
        draw(ax, name, c, NAMES[name] + ' (' + name + ')')
        save(fig, name + '2D')
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 10.8))
    fig.subplots_adjust(left=.015, right=.985, bottom=.015, top=.985, wspace=.015, hspace=.015)
    for index, (ax, name) in enumerate(zip(axes.flat, SCENES)):
        draw(ax, name, scenes[name], '(' + chr(97+index) + ') ' + NAMES[name] + ' (' + name + ')')
    save(fig, 'four_2d_scenes')
    (OUT / 'geometry_manifest.json').write_text(json.dumps({
        'coordinate_convention': 'figure = native + (0.5, 0.5); lengths unchanged',
        'scenes': manifest}, indent=2) + '\n')
    print('Saved four individual maps and a 2x2 composite as PNG, PDF, SVG.')
    print('Checked start/goal validity and exact free-space area for all four maps.')


if __name__ == '__main__':
    main()
