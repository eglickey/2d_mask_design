#!/usr/bin/env python3
"""
Finder-grid mask for a quarter of a 4" (100 mm) wafer, diced into 5 x 5 mm chips.
Built with phidl.

Every chip contains (all identical except the chip ID):
  * Coordinate labels: a N x N lattice (default 100 x 100) on lattice_pitch.
    Each lattice point carries a two-line label: column number (X) on top,
    row number (Y) below. (1,1) is the bottom-left lattice point of the chip.
  * Shape markers: a marker_pitch grid of small markers drawn from 16 shapes. Shapes
    are assigned randomly and then repaired so that every marker_window x marker_window
    patch of marker sites is unique within the chip. Markers are dropped wherever
    they would touch a label or a frame.
  * Device frames: in the centre of every lattice square, an open
    frame_open x frame_open area marked by four corner brackets (picture frame).
    The open area is kept free of markers.
  * Margin: chip ID (bottom-left and top-right), label legend, and four corner
    alignment crosses.

Wafer level: chip-ID text, dicing-street alignment crosses, a wafer label, and
reference-only outlines.

Layers
  1/0   coordinate labels          -- write
  1/1   shape markers              -- write
  1/2   device frames              -- write
  1/3   chip IDs, legend, chip alignment crosses, wafer label -- write
  1/4   dicing-street crosses      -- write
  100/0 quarter-wafer outline      -- reference only, do NOT expose
  101/0 edge-exclusion boundary    -- reference only
  102/0 chip outlines (5 mm pitch) -- reference only
  103/0 dicing streets             -- reference only

Units are um. Origin = wafer centre = the 90-degree corner of the quarter piece;
the quarter occupies x >= 0, y >= 0. Drawn polygons = exposed areas (polarity
depends on your resist/process).

All tunable settings live in `Params`; see tune_mask.ipynb for interactive tuning.

Usage (conda activate 2d_mask_design):
    python patterned_wafer.py              # writes output/quarter_wafer_finder.gds
    python patterned_wafer.py --preview    # also writes PNG previews
"""

import argparse
import os
import string
import time
from dataclasses import dataclass

import numpy as np
import phidl.geometry as pg
from numpy.lib.stride_tricks import sliding_window_view
from phidl import Device


# ----------------------------------------------------------------------------
# Parameters (um)
# ----------------------------------------------------------------------------
@dataclass
class Params:
    # wafer / dicing
    wafer_diameter: float = 100_000.0
    edge_exclusion: float = 2_500.0   # keep chips this far inside the wafer edge (arc)
    cleave_margin: float = 1_000.0    # keep chips this far from the two straight (cleaved) edges
    chip: float = 5_000.0             # chip pitch (dicing grid)
    street: float = 100.0             # dicing street width, centred on chip boundaries; kept empty

    # coordinate labels
    n_labels: int = 100               # labels 1..N along each axis
    lattice_pitch: float = 48.0       # 100 points must fit inside 5 mm minus street; 50 um does not
    label_height: float = 5.0         # height of ONE number; font pixel (= min feature) is 1/5 of this

    # device frames
    frame_open: float = 25.0          # clear opening inside the brackets
    frame_lw: float = 1.0             # bracket line width
    frame_arm: float = 6.0            # bracket arm length (outer edge)

    # shape markers
    marker_pitch: float = 10.0
    marker_size: float = 3.0          # marker bounding box
    marker_lw: float = 1.0            # stroke width for L / T / + markers
    marker_clearance: float = 1.5     # min gap between a marker and any label or frame
    marker_window: int = 5            # every WINDOW x WINDOW patch of sites is unique within a chip
    seed: int = 20261213

    # margin / wafer decorations
    chip_id_height: float = 30.0
    legend_height: float = 12.0
    chip_cross_half: float = 20.0     # chip corner alignment cross: half arm length
    chip_cross_width: float = 4.0
    dice_cross_half: float = 150.0    # dicing-street cross: half arm length
    dice_cross_width: float = 10.0
    wafer_label_height: float = 300.0

    @property
    def label_pixel(self):
        return self.label_height / GLYPH_H


L_LABEL = (1, 0)
L_MARKER = (1, 1)
L_FRAME = (1, 2)
L_TEXT = (1, 3)
L_DICE = (1, 4)
L_REF_WAFER = (100, 0)
L_REF_EXCL = (101, 0)
L_REF_CHIP = (102, 0)
L_REF_STREET = (103, 0)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
GDS_NAME = "quarter_wafer_finder.gds"

# ----------------------------------------------------------------------------
# Fonts and small geometry helpers
# ----------------------------------------------------------------------------
DIGITS_3X5 = {
    "0": ["111", "101", "101", "101", "111"],
    "1": ["010", "110", "010", "010", "111"],
    "2": ["111", "001", "111", "100", "111"],
    "3": ["111", "001", "111", "001", "111"],
    "4": ["101", "101", "111", "001", "001"],
    "5": ["111", "100", "111", "001", "111"],
    "6": ["111", "100", "111", "101", "111"],
    "7": ["111", "001", "001", "001", "001"],
    "8": ["111", "101", "111", "101", "111"],
    "9": ["111", "101", "111", "001", "111"],
}
GLYPH_W, GLYPH_H, GLYPH_GAP, LINE_GAP = 3, 5, 1, 1  # in font pixels


def rect_pts(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def merged(polys, layer, name):
    """Union a list of point-lists into a single Device."""
    tmp = Device()
    for pts in polys:
        tmp.add_polygon(pts, layer=layer)
    D = pg.union(tmp, by_layer=False, layer=layer)
    D.name = name
    return D


def bitmap_polys(rows, px, x_off=0.0, y_off=0.0):
    """Bitmap -> list of row-run rectangles, lower-left of bitmap at (x_off, y_off)."""
    out = []
    nr = len(rows)
    for r, row in enumerate(rows):
        y0 = y_off + (nr - 1 - r) * px
        c = 0
        while c < len(row):
            if row[c] == "1":
                c0 = c
                while c < len(row) and row[c] == "1":
                    c += 1
                out.append(rect_pts(x_off + c0 * px, y0, x_off + c * px, y0 + px))
            else:
                c += 1
    return out


def rotate_pts(pts, k):
    a = k * np.pi / 2
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (np.asarray(pts, float) @ R.T).round(9)


def add_text(D, s, height, layer, x, y, align="left", valign="bottom"):
    """Add phidl text to D (flattened) with its bounding box anchored at (x, y)."""
    T = pg.text(s, size=height, justify="left", layer=layer)
    (x0, y0), (x1, y1) = T.bbox
    dx = {"left": x - x0, "center": x - (x0 + x1) / 2, "right": x - x1}[align]
    dy = {"bottom": y - y0, "center": y - (y0 + y1) / 2}[valign]
    for pts in T.get_polygons():
        D.add_polygon(pts + np.array([dx, dy]), layer=layer)


def arc_pts(r, n=720):
    t = np.linspace(0, np.pi / 2, n)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


# ----------------------------------------------------------------------------
# Library devices
# ----------------------------------------------------------------------------
def make_number_devices(p):
    px = p.label_pixel
    devs = {}
    for n in range(1, p.n_labels + 1):
        s = str(n)
        w = len(s) * GLYPH_W + (len(s) - 1) * GLYPH_GAP
        polys = []
        for k, ch in enumerate(s):
            polys += bitmap_polys(DIGITS_3X5[ch], px,
                                  (k * (GLYPH_W + GLYPH_GAP) - w / 2) * px, -GLYPH_H / 2 * px)
        devs[n] = merged(polys, L_LABEL, f"NUM_{n:03d}")
    return devs


def label_half_extent(p):
    nd = len(str(p.n_labels))
    hw = (nd * GLYPH_W + (nd - 1) * GLYPH_GAP) / 2 * p.label_pixel
    hh = (2 * GLYPH_H + LINE_GAP) / 2 * p.label_pixel
    return hw, hh


def frame_rects(p):
    """Bracket rectangles (cell-centred coords), used for both drawing and marker keep-out."""
    h, o, a = p.frame_open / 2, p.frame_open / 2 + p.frame_lw, p.frame_arm
    out = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            out.append(sorted_rect(sx * o, sy * o, sx * (o - a), sy * h))  # horizontal arm
            out.append(sorted_rect(sx * o, sy * o, sx * h, sy * (o - a)))  # vertical arm
    return out


def sorted_rect(xa, ya, xb, yb):
    return (min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb))


def make_frame(p):
    return merged([rect_pts(*r) for r in frame_rects(p)], L_FRAME, "FRAME")


def make_markers(p):
    s, w = p.marker_size / 2, p.marker_lw / 2
    shapes = {
        "SQUARE": [rect_pts(-s, -s, s, s)],
        "DIAMOND": [[(0, -s), (s, 0), (0, s), (-s, 0)]],
        "PLUS": [rect_pts(-s, -w, s, w), rect_pts(-w, -s, w, s)],
    }
    tri = [[(-s, -s), (s, -s), (0, s)]]
    ell = [rect_pts(-s, -s, -s + 2 * w, s), rect_pts(-s, -s, s, -s + 2 * w)]
    tee = [rect_pts(-s, s - 2 * w, s, s), rect_pts(-w, -s, w, s)]
    for k, nm in enumerate(["N", "W", "S", "E"]):
        shapes[f"TRI_{nm}"] = [rotate_pts(q, k) for q in tri]
        shapes[f"L_{nm}"] = [rotate_pts(q, k) for q in ell]
        shapes[f"T_{nm}"] = [rotate_pts(q, k) for q in tee]
    devs = [merged(polys, L_MARKER, f"MK_{nm}") for nm, polys in shapes.items()]
    circ = pg.circle(radius=s, angle_resolution=2.5, layer=L_MARKER)
    circ.name = "MK_CIRCLE"
    devs.insert(1, circ)
    return devs


def make_cross(half, width, layer, name):
    return merged([rect_pts(-half, -width / 2, half, width / 2),
                   rect_pts(-width / 2, -half, width / 2, half)], layer, name)


# ----------------------------------------------------------------------------
# Marker placement
# ----------------------------------------------------------------------------
def lattice_x1(p):
    return -(p.n_labels - 1) * p.lattice_pitch / 2


def marker_sites(p):
    """Site coordinates (1-D, same for x and y) and boolean keep-mask [ix, iy]."""
    x1 = lattice_x1(p)
    span = (p.n_labels - 1) * p.lattice_pitch
    xs = x1 + np.arange(int(np.floor(span / p.marker_pitch + 1e-9)) + 1) * p.marker_pitch
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    e = p.marker_clearance + p.marker_size / 2
    P = p.lattice_pitch
    drop = np.zeros(X.shape, bool)

    # labels, centred on lattice points
    hw, hh = label_half_extent(p)
    dx = np.mod(X - x1 + P / 2, P) - P / 2
    dy = np.mod(Y - x1 + P / 2, P) - P / 2
    drop |= (np.abs(dx) < hw + e) & (np.abs(dy) < hh + e)

    # frames, centred on lattice squares: open area + brackets
    rx = np.mod(X - x1, P) - P / 2
    ry = np.mod(Y - x1, P) - P / 2
    h = p.frame_open / 2
    drop |= (np.abs(rx) < h + e) & (np.abs(ry) < h + e)
    for (a0, b0, a1, b1) in frame_rects(p):
        drop |= (rx > a0 - e) & (rx < a1 + e) & (ry > b0 - e) & (ry < b1 + e)
    return xs, ~drop


def assign_markers(keep, n_shapes, W, rng, max_iter=500):
    """Random shapes, repaired until every WxW window (with >=1 marker) is unique."""
    S = np.where(keep, rng.integers(0, n_shapes, keep.shape), -1).astype(np.int8)
    counts = sliding_window_view(keep, (W, W)).sum(axis=(2, 3)).ravel()
    occupied = counts > 0
    sparsest = int(counts[occupied].min()) if occupied.any() else 0
    if sparsest * np.log(n_shapes) < np.log(counts.size):
        raise ValueError(f"sparsest {W}x{W} marker window has only {sparsest} markers: "
                         f"{n_shapes}^{sparsest} patterns < {counts.size} windows. "
                         f"Increase marker_window.")
    for it in range(max_iter):
        win = sliding_window_view(S, (W, W))
        A, B = win.shape[:2]
        flat = np.ascontiguousarray(win.reshape(A * B, W * W))
        v = flat.view(np.dtype((np.void, W * W))).ravel()
        _, first, inv, cnt = np.unique(v, return_index=True, return_inverse=True,
                                       return_counts=True)
        inv = inv.ravel()
        dup = np.nonzero((cnt[inv] > 1) & (np.arange(v.size) != first[inv]) & occupied)[0]
        if dup.size == 0:
            return S, it
        for d in dup:
            a, b = divmod(int(d), B)
            ii, jj = np.nonzero(keep[a:a + W, b:b + W])
            k = rng.integers(ii.size)
            S[a + ii[k], b + jj[k]] = rng.integers(n_shapes)
    raise RuntimeError(f"marker windows not unique after {max_iter} iterations; "
                       f"increase marker_window")


N_SHAPES = 16


# ----------------------------------------------------------------------------
# Quick feasibility check (no geometry built)
# ----------------------------------------------------------------------------
def summarize(p):
    """Key numbers and warnings for a parameter set. Fast: numpy only."""
    hw, hh = label_half_extent(p)
    pattern_edge = -lattice_x1(p) + max(hw, hh)
    street_edge = p.chip / 2 - p.street / 2
    margin = street_edge - pattern_edge

    # gap between a label and the nearest frame bracket (needs overlap in both axes to touch)
    d = p.lattice_pitch / 2 - (p.frame_open / 2 + p.frame_lw)
    label_frame_gap = max(d - hw, d - hh)

    xs, keep = marker_sites(p)
    W = p.marker_window
    wc = sliding_window_view(keep, (W, W)).sum(axis=(2, 3))
    min_win = int(wc.min())
    # unique windows are realistic only if the sparsest window has far more patterns than windows exist
    window_ok = min_win > 0 and min_win * np.log(N_SHAPES) > np.log(20 * wc.size)

    s = dict(
        lattice_span_um=(p.n_labels - 1) * p.lattice_pitch,
        pattern_edge_from_chip_centre_um=pattern_edge,
        margin_pattern_to_street_um=margin,
        label_size_um=(2 * hw, 2 * hh),
        min_feature_label_um=p.label_pixel,
        label_to_frame_gap_um=label_frame_gap,
        marker_sites=int(keep.size),
        markers_per_chip=int(keep.sum()),
        marker_fill_fraction=float(keep.mean()),
        markers_per_lattice_square=float(keep.sum()) / (p.n_labels - 1) ** 2,
        unique_patch_um=(W - 1) * p.marker_pitch,
        min_markers_per_patch=min_win,
        chips_on_quarter=len(chip_positions(p)),
    )
    warn = []
    if margin < p.chip_id_height + 2 * 5:
        warn.append(f"only {margin:.0f} um between pattern and street: too little room for "
                    f"dicing tolerance / chip ID ({p.chip_id_height:g} um). Reduce n_labels or lattice_pitch.")
    if label_frame_gap < p.marker_clearance:
        warn.append(f"labels and frames are {label_frame_gap:.1f} um apart (overlap if < 0). "
                    "Shrink label_height or frame_open, or increase lattice_pitch.")
    if p.label_pixel < 1.0:
        warn.append(f"label stroke {p.label_pixel:.2f} um is below ~1 um (laser-writer limit).")
    if p.marker_lw < 1.0 or p.marker_size < 2.5:
        warn.append("marker features may be below laser-writer resolution.")
    if not window_ok:
        warn.append(f"sparsest {W}x{W} marker window has only {min_win} markers: uniqueness likely "
                    "impossible. Increase marker_window.")
    s["warnings"] = warn
    return s


def smallest_window(p, w_max=12):
    """Smallest marker_window for which every patch can realistically be unique."""
    _, keep = marker_sites(p)
    for W in range(2, w_max + 1):
        wc = sliding_window_view(keep, (W, W)).sum(axis=(2, 3))
        m = int(wc.min())
        if m > 0 and m * np.log(N_SHAPES) > np.log(20 * wc.size):
            return W
    return None


# ----------------------------------------------------------------------------
# Chip and wafer
# ----------------------------------------------------------------------------
def build_chip(p, n_cells=None):
    """Build the chip Device.

    n_cells: if given, only the bottom-left n_cells x n_cells lattice squares are
    built (fast preview); marker shapes are identical to the full chip.
    """
    t0 = time.time()
    nums = make_number_devices(p)
    frame = make_frame(p)
    markers = make_markers(p)
    chip = Device("CHIP")
    P = p.lattice_pitch
    x1 = lattice_x1(p)
    n_pts = p.n_labels if n_cells is None else min(n_cells + 1, p.n_labels)
    lat = x1 + np.arange(n_pts) * P
    dy = (GLYPH_H + LINE_GAP) / 2 * p.label_pixel

    # labels: column (X) on top, row (Y) below
    for ix in range(n_pts):
        for iy in range(n_pts):
            chip.add_ref(nums[ix + 1]).move((lat[ix], lat[iy] + dy))
            chip.add_ref(nums[iy + 1]).move((lat[ix], lat[iy] - dy))

    # frames at the centre of each lattice square
    chip.add_array(frame, columns=n_pts - 1, rows=n_pts - 1,
                   spacing=(P, P)).move((x1 + P / 2, x1 + P / 2))

    # markers (assigned over the full chip so previews match the real mask)
    xs, keep = marker_sites(p)
    rng = np.random.default_rng(p.seed)
    S, iters = assign_markers(keep, len(markers), p.marker_window, rng)
    if n_cells is not None:
        S = S.copy()
        lim = x1 + (n_pts - 1) * P
        S[xs > lim, :] = -1
        S[:, xs > lim] = -1
    ii, jj = np.nonzero(S >= 0)
    for i, j in zip(ii, jj):
        chip.add_ref(markers[S[i, j]]).move((xs[i], xs[j]))

    # margin: corner alignment crosses + legend
    half = p.chip / 2
    pattern_edge = -x1 + max(label_half_extent(p))
    band_mid = (pattern_edge + (half - p.street / 2)) / 2
    if n_cells is None:
        cc = make_cross(p.chip_cross_half, p.chip_cross_width, L_TEXT, "CHIP_CROSS")
        for sx in (-1, 1):
            for sy in (-1, 1):
                chip.add_ref(cc).move((sx * band_mid, sy * band_mid))
        add_text(chip, f"label: top=X(col) bottom=Y(row)  pitch {P:g}um", p.legend_height,
                 L_TEXT, band_mid - p.chip_cross_half - 6, -band_mid,
                 align="right", valign="center")
    stats = dict(markers=int(ii.size), sites=int(keep.size), repair_iters=iters,
                 pattern_edge=pattern_edge, band_mid=band_mid, seconds=time.time() - t0)
    return chip, stats


def chip_positions(p):
    R = p.wafer_diameter / 2
    out = []
    n = int(R // p.chip) + 1
    for j in range(n):
        for i in range(n):
            x0, y0 = p.cleave_margin + i * p.chip, p.cleave_margin + j * p.chip
            if np.hypot(x0 + p.chip, y0 + p.chip) <= R - p.edge_exclusion:
                out.append((i, j, x0, y0))
    return out


def chip_name(i, j):
    return f"{string.ascii_uppercase[j]}{i + 1}"


def build_wafer(p, chip, stats):
    top = Device("QUARTER_WAFER")
    R = p.wafer_diameter / 2
    half = p.chip / 2
    band_mid = stats["band_mid"]
    pos = chip_positions(p)
    corners = set()
    id_dx = p.chip_cross_half + 10
    for i, j, x0, y0 in pos:
        cx, cy = x0 + half, y0 + half
        top.add_ref(chip).move((cx, cy))
        name = chip_name(i, j)
        add_text(top, name, p.chip_id_height, L_TEXT, cx - band_mid + id_dx, cy - band_mid,
                 valign="center")
        add_text(top, name, p.chip_id_height, L_TEXT, cx + band_mid - id_dx, cy + band_mid,
                 align="right", valign="center")
        top.add_polygon(rect_pts(x0, y0, x0 + p.chip, y0 + p.chip), layer=L_REF_CHIP)
        corners.update({(x0, y0), (x0 + p.chip, y0), (x0, y0 + p.chip), (x0 + p.chip, y0 + p.chip)})

    # dicing streets (reference) and alignment crosses at street intersections (written)
    w = p.street / 2
    for x in sorted({c[0] for c in corners}):
        col = [c[1] for c in corners if c[0] == x]
        top.add_polygon(rect_pts(x - w, min(col), x + w, max(col)), layer=L_REF_STREET)
    for y in sorted({c[1] for c in corners}):
        row = [c[0] for c in corners if c[1] == y]
        top.add_polygon(rect_pts(min(row), y - w, max(row), y + w), layer=L_REF_STREET)
    dc = make_cross(p.dice_cross_half, p.dice_cross_width, L_DICE, "DICE_CROSS")
    for (x, y) in sorted(corners):
        top.add_ref(dc).move((x, y))

    # wafer label in the strip along the bottom cleave edge
    add_text(top, f"QTR 4IN  {p.chip / 1000:g}MM DIE  {p.n_labels}x{p.n_labels} @ "
                  f"{p.lattice_pitch:g}UM  {time.strftime('%Y-%m-%d')}",
             p.wafer_label_height, L_TEXT, p.cleave_margin + 1000, p.cleave_margin / 2,
             valign="center")

    # reference outlines
    top.add_polygon(np.vstack([[0, 0], arc_pts(R)]), layer=L_REF_WAFER)
    r_ex = R - p.edge_exclusion
    top.add_polygon(np.vstack([arc_pts(r_ex), arc_pts(r_ex - 10)[::-1]]), layer=L_REF_EXCL)
    return top, pos


def write_gds(top, path):
    top.write_gds(path, unit=1e-6, precision=1e-9, cellname="QUARTER_WAFER")


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
WRITE_COLORS = {L_LABEL: ("#1f3b73", "none"), L_MARKER: ("#c0392b", "none"),
                L_FRAME: ("#2e8b57", "none"), L_TEXT: ("#444", "none"),
                L_DICE: ("#8e44ad", "none")}
REF_COLORS = {L_REF_WAFER: ("none", "k"), L_REF_EXCL: ("none", "orange"),
              L_REF_CHIP: ("#e8eef8", "#1f3b73"), L_REF_STREET: ("#f4e3c1", "none")}


def plot(D_or_polys, bbox, ax=None, title="", colors=None):
    """Plot a Device (or a get_polygons(by_spec=True) dict) inside bbox ((x0, y0), (x1, y1)).

    Layers missing from `colors` are not drawn. Returns the matplotlib Axes.
    """
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    colors = colors or WRITE_COLORS
    by_spec = D_or_polys if isinstance(D_or_polys, dict) else D_or_polys.get_polygons(by_spec=True)
    (x0, y0), (x1, y1) = bbox
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8 * (y1 - y0) / (x1 - x0)), dpi=120)
    for key, polys in by_spec.items():
        if key not in colors:
            continue
        sel = [q for q in polys
               if q[:, 0].max() >= x0 and q[:, 0].min() <= x1
               and q[:, 1].max() >= y0 and q[:, 1].min() <= y1]
        face, edge = colors[key]
        ax.add_collection(PolyCollection(sel, facecolors=face, edgecolors=edge, linewidths=0.6))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("um")
    return ax


def previews(p, top, chip, pos, out_dir=OUT_DIR):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(ax, name):
        ax.figure.tight_layout()
        ax.figure.savefig(os.path.join(out_dir, name))
        plt.close(ax.figure)

    polys = chip.get_polygons(by_spec=True)
    P, x1, h = p.lattice_pitch, lattice_x1(p), p.chip / 2
    save(plot(polys, ((x1 - 10, x1 - 10), (x1 + 3 * P + 10, x1 + 3 * P + 10)),
              title="Chip, bottom-left 3x3 lattice squares"), "preview_cells.png")
    save(plot(polys, ((-h, -h), (-h + 450, -h + 450)), title="Chip bottom-left corner"),
         "preview_chip_corner.png")
    R = p.wafer_diameter / 2
    save(plot(top.get_polygons(by_spec=True, depth=0), ((-1000, -1000), (R + 1000, R + 1000)),
              title=f"Quarter wafer: {len(pos)} chips",
              colors={**REF_COLORS, L_DICE: WRITE_COLORS[L_DICE], L_TEXT: WRITE_COLORS[L_TEXT]}),
         "preview_wafer.png")


# ----------------------------------------------------------------------------
def build_and_write(p=None, path=None, preview=False):
    p = p or Params()
    path = path or os.path.join(OUT_DIR, GDS_NAME)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    chip, st = build_chip(p)
    top, pos = build_wafer(p, chip, st)
    write_gds(top, path)

    print(f"chips: {len(pos)}  ({', '.join(chip_name(i, j) for i, j, _, _ in pos)})")
    print(f"per chip: {p.n_labels}x{p.n_labels} labels @ {p.lattice_pitch:g} um, "
          f"{(p.n_labels - 1) ** 2} frames, {st['markers']} markers "
          f"({st['markers'] / st['sites']:.0%} of {p.marker_pitch:g} um sites; "
          f"every {p.marker_window}x{p.marker_window} patch unique, "
          f"{st['repair_iters']} repair passes)")
    print(f"pattern edge {st['pattern_edge']:.1f} um from chip centre; "
          f"street edge {p.chip / 2 - p.street / 2:.1f} um")
    print(f"wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB); chip built in {st['seconds']:.1f} s")
    if preview:
        previews(p, top, chip, pos, os.path.dirname(path))
        print(f"previews in {os.path.dirname(path)}")
    return top, chip, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true", help="also write PNG previews")
    args = ap.parse_args()
    p = Params()
    for w in summarize(p)["warnings"]:
        print("WARNING:", w)
    build_and_write(p, preview=args.preview)


if __name__ == "__main__":
    main()
