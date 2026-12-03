#!/usr/bin/env python3
"""m-spec: does a Playwright screenshot follow its Figma spec?   (numpy / scipy / pillow; no ML, no OCR, no network)

    python mspec.py FIGMA.png PLAYWRIGHT.png [--out DIR]
    -> JSON {verdict, score, regions: [{x, y, w, h, kind, score}]} in figma logical px; exit 0 IN_SPEC, 1 DRIFT, 2 error

Same layout with other DATA (strings, numbers, photos, chart values, bar lengths, number of list rows, trailing blank
page) is IN_SPEC; a missing / added / moved / resized / recoloured component is DRIFT.  What each stage really does:

 1. load        both images are composited on white and box-resampled to one logical width (the figma width, halved
                for a retina export), so every constant below is in logical px.
 2. tone        per-channel affine tone map (gain + lift) between the renders = the map under which their intensity
                histograms intersect best.  It is removed; beyond TONE_T it is reported once ("tone").
 3. structure   per image: base = text-free container colours (grey opening / closing, polarity by local support);
                ink = |image - base|; hairlines = thin ink joined to a long straight stretch (borders, dividers);
                text runs = the remaining ink fused horizontally into one blob per run (the "averaged text");
                placeholders (content is data, only the slot is judged) = pictures (boxes whose Hilbert-scan
                differential entropy is high: photos, maps), graphics (a connected outline that is neither straight
                nor small: the polyline of a line chart, the sectors of a donut) and the slots of bar charts / bar
                lists (>= BARS flat bars sharing a baseline).
                The Hilbert curve is used ONLY for the entropy: it turns a 16x16 tile into a 1D signal whose step
                statistics are isotropic.  The step quantum is scaled by the noise floor measured on the image itself.
 4. strips      the page is cut at full-height gutters into column strips that may have different vertical offsets
                (a gutter that the row dividers of a table cross is none; a rule across the whole page may cross).
 5. alignment   per strip: Needleman-Wunsch with affine gaps over row signatures (binned colour, ink, picture).
                Unmatched stretches are classified: spacing, trailing (page length), repeat (1..REP_K more / fewer
                list rows: self-similar at a period of at most REP_MAX), wrap (only further lines of a paragraph),
                or a missing / added band.  Rows that fill blank space of their column and repeat the rows next to
                them are list rows too.
 6. comparison  in the aligned frame.  Elements (text runs, outline boxes) are paired across the renders: anchored
                (left edge first, then centre / right, and one of top / middle / bottom: text length is data),
                chained (same gap to the same settled neighbour, or to a settled member of the same flow: pushed by
                longer text), sibling (one more tag / wrapped line), reflowed (a whole table column shifted as
                one); what is left is missing, added or moved - unless the other render shows the same pixels in
                that very place (correlation), i.e. the two were only segmented differently.
                Then container colour (a thin difference hugging text of another length is data), the flat fill
                around a text run (a recoloured button), and placeholder slots without a counterpart or elsewhere.
 7. decision    every region carries score = measured size / the smallest size that counts for its kind; a region
                with score >= 1 is drift, the verdict is DRIFT if there is one, the page score is their sum.
                A fill difference and unpaired ink in one place add up ("control").
                Regions with score 0 (data: repeat_*, trailing_*, wrap_*, hug, reflow) or below the size test are
                listed for information only.

Honest limits: constants are logical px of ~1000..1440 px wide desktop layouts with 12..36 px type (a 2x export
narrower than RETINA_W is read as 1x; strokes of 56 px bold type and gutters under K_STROKE confuse ink and
container); anything smaller than CTRL px on both sides, a fill-only shape under ATOM px, hairlines on their own, text
colour, ink fainter than INK_T, a move of less than MOVE_T px, and what sits on, or in the grown slot of, a
placeholder (also its colours) are not judged; list rows of unequal height (titles wrapping at narrow widths) are
not recognised as repeats; the element rules are heuristics about how flex layouts reflow; see the README for
the measured accuracy."""
import json, os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# ---- every threshold lives here (lengths in logical px, colours in 0..1) --------------------------------------
RETINA_W = 2000   # a figma export wider than this is taken as a 2x export of a <= 1000..1440 px layout
TONE_GAINS = np.arange(0.5, 1.505, 0.01)      # search grid of the tone fit: gain ...
TONE_LIFTS = np.arange(-0.15, 0.155, 0.01)    # ... and lift (0..1 intensity)
TONE_BLUR = 5     # histogram smoothing in 1/255 levels: the residual a fit on that grid may leave
TONE_PRIOR = 0.01 # overlap a non-identity tone map must gain per unit of gain / lift change (ties -> identity)
TONE_T = 0.08     # tone within +-8 % of full scale is a renderer / colour-profile difference; beyond, the page is dimmer
K_STROKE = 11     # morphological size: anything thinner is "ink" (text, icons, hairlines); below the 12 px chip gutters
INK_T = 0.08      # |pixel - base| above this is ink (~20/255; the faintest grey-on-white text is ~0.25)
HAIR = 3          # ink this thin is a hairline (divider / border): a mild blur erases it, so never drift alone
LINE = 20         # ... if it is connected to a straight stretch this long (longer than any stroke of body text)
RING = 3          # hairlines are thickened to this before they are labelled (bridges antialiased corners)
RUN_W = 11        # horizontal closing that fuses glyphs and words of one text run into one blob
TILE = 16         # Hilbert tile (order 4) of the picture detector
ENT_T = 2.2       # bits; measured: sharp text / charts / flat UI <= 1.3, photos >= 3.1
NOISE_K = 6       # step quantum = 1/255 * (1 + NOISE_K * median |step|): ~4 sigma of the image's own pixel noise
FLAT_T = 0.95     # a high-entropy box whose base is >= 95 % one colour is (blurred) text; photos <= 0.15, a map 0.89
PIC_MIN = 40      # a picture placeholder is at least this big in both dims (one atom; blurred icons are smaller)
PIC_COVER = 0.5   # a picture slot / run / outline less than half covered by the other side's has moved or been resized
BARS = 4          # a bar chart / bar list has at least this many bars (so 2 * BARS - 1 strips: bars and gaps)
COL_T = 0.05      # container colour tolerance after tone removal (~13/255); also where the colour cost saturates
BIN = 60          # width of one signature bin
STEP = 2          # rows pooled before alignment (= alignment precision)
ALPHA = 0.4       # weight of ink vs colour / picture in the row cost; < 0.5 so text alone can never open a gap
GAP_O = 1.0       # gap opening = 2 fully mismatching rows; only prevents fragmented gaps
GAP_E = 0.25      # gap extension: a row is unmatched when more than half (2 * GAP_E) of its width differs
SIM_T = 0.1       # mean row cost below which two stretches are "the same" (repetition, flat continuation)
REP_R = 0.55      # correlation of a gap's content with the page one period away, above which it is a repeated row
REP_PEAK = 0.1    # ... and by which it must beat the correlation at half that period (a flat block correlates at any lag)
REP_K = 8         # at most this many list rows may be added / removed in one stretch
REP_MIN = 24      # shortest period of a repeated list row (one control high)
REP_MAX = 300     # longest period of a repeated list row / list card; a taller repeating thing is a section
MIN_STRIP = 120   # narrowest independent column strip (2 bins)
GUTTER = 16       # a full-height ink-free gutter at least this wide separates independent strips
SPACE_T = 10      # an unmatched stretch at least this long is drift (measured renderer jitter is <= 3 px)
EDGE_T = 20       # same test for a stretch touching the first / last row (framing of a crop or scroll position)
SHIFT_TOL = 2     # +-px positional tolerance of the aligned-frame comparison
MIN_AREA = 144    # smallest container blob looked at (12 x 12)
INK_COVER = 0.1   # a picture slot has no counterpart when < 10 % of it faces anything on the other side; line work
                  # (a chart's polyline) covers less than this of its box
CTRL = 24         # smallest control (icon button, chip, toggle): an unmatched ink run at least this long is drift
ATOM = 40         # height of one UI atom: a recoloured blob at least this long is drift; a thinner strip whose one
                  # end moved is a data bar
TEXT_TOL = 4      # +-px for the top / bottom of a text run and for gaps between runs: ascenders and descenders are data
FLOW = 48         # elements further apart than this (two controls) are not neighbours in a flow
STYLE = 1.5       # two text runs are of one type style if their weights are within this ratio (a bold title is ~2x)
SIBLING = 24      # runs of one fill closer than this on a line are items of one list (tags); buttons sit further apart
COLUMN = 3        # a table column = at least this many aligned runs moved sideways by one common amount
PAD = 16          # padding of a control around its text: where its fill may differ when the text does
HUG = 0.9         # share of a thin fill difference that must lie around such text to be a hugging container
MOVE_T = 12       # an element none of whose anchors is within this has moved; content-sized table columns shift
                  # by up to ~10 px with their data, layout grids step by 16


def load(src, width=None):
    """path or uint8 array -> float RGB on white at the logical width."""
    im = (Image.fromarray(src) if isinstance(src, np.ndarray) else Image.open(src)).convert("RGBA")
    im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
    width = width or (im.width // 2 if im.width > RETINA_W else im.width)
    if im.width != width:
        im = im.resize((width, round(im.height * width / im.width)), Image.BOX)
    return np.asarray(im, np.float32) / 255


def tone_fit(A, B):
    """per-channel affine tone map B ~ gain * A + lift (a colour profile, or a translucent overlay of another
    opacity): the map under which A's intensity histogram best intersects B's; ties go to the identity."""
    lv = np.arange(256) / 255
    def hist(v):                                  # of the flat pixels only: UI fills, not text edges or photo content
        f = v[ndi.maximum_filter(v, 3) - ndi.minimum_filter(v, 3) < COL_T / 2]
        return np.bincount((f * 255).round().astype(int), minlength=256) / max(f.size, 1)
    fit = []
    for c in range(3):
        ha, hb = hist(A[..., c]), ndi.uniform_filter1d(hist(B[..., c]), TONE_BLUR)

        def overlap(p):
            to = np.clip((p[0] * lv + p[1]) * 255, 0, 255).round().astype(int)
            mapped = ndi.uniform_filter1d(np.bincount(to, weights=ha, minlength=256), TONE_BLUR)
            return np.minimum(mapped, hb).sum() - TONE_PRIOR * (abs(p[0] - 1) + abs(p[1]))
        fit.append(max(((g, l) for g in TONE_GAINS for l in TONE_LIFTS), key=overlap))
    return np.array(fit, np.float32).T


def hilbert(order):
    """(y, x) of the Hilbert curve through a 2^order square."""
    n = 1 << order
    out = np.zeros((n * n, 2), int)
    for d in range(n * n):
        x = y = 0; t = d; s = 1
        while s < n:
            rx, ry = 1 & (t // 2), 1 & (t ^ (t // 2))
            if ry == 0:
                if rx == 1:
                    x, y = s - 1 - x, s - 1 - y
                x, y = y, x
            x += s * rx; y += s * ry; t //= 4; s *= 2
        out[d] = y, x
    return out


HIL = hilbert(4)


def hilbert_entropy(g):
    """per pixel: entropy (bits) of the quantised steps along a Hilbert scan of the 16x16 tile around it.
    Flat UI = 0, text / charts ~1 (mostly zero steps), photos > 3 (every step differs)."""
    H, W = g.shape
    out = np.zeros((H, W), np.float32)
    quantum = None
    for oy in (0, TILE // 2):
        for ox in (0, TILE // 2):
            h, w = (H - oy) // TILE, (W - ox) // TILE
            t = g[oy:oy + h * TILE, ox:ox + w * TILE].reshape(h, TILE, w, TILE).transpose(0, 2, 1, 3)[:, :, HIL[:, 0], HIL[:, 1]]
            d = np.diff(t, axis=-1) * 255
            if quantum is None:                   # noise floor of this image: most of a UI is flat, so the median
                quantum = 1 + NOISE_K * float(np.median(np.abs(d).round()))    # |step| is 0 unless every pixel is noisy
            d = np.clip(np.round(d / quantum), -8, 8)
            e = np.zeros((h, w), np.float32)
            for s in range(-8, 9):
                p = (d == s).mean(-1)
                e -= p * np.log2(np.maximum(p, 1e-9))
            view = out[oy:oy + h * TILE, ox:ox + w * TILE]
            np.maximum(view, np.repeat(np.repeat(e, TILE, 0), TILE, 1), out=view)
    return out


def dilate(m, h, w):
    return ndi.maximum_filter(m.astype(np.uint8), (h, w)) > 0


def runs_of(change):
    """change[i, j] = pixel j starts a new constant run along axis 1 -> (start, length) of the run through each pixel."""
    idx = np.arange(change.shape[1])
    start = np.maximum.accumulate(np.where(change, idx, 0), 1)
    last = np.concatenate([change[:, 1:], np.ones((len(change), 1), bool)], 1)
    end = np.minimum.accumulate(np.where(last, idx, idx[-1])[:, ::-1], 1)[:, ::-1]
    return start, end - start + 1


def grow(img, sl, ax, step):
    """a box extended along one axis, one way (step +-1), over the lines that are one flat colour and the same colour
    as the first one taken: the slot of a chart must not depend on its longest bar."""
    lim = [[s.start, s.stop] for s in sl]
    line = lambda i: img[i, lim[1][0]:lim[1][1]] if ax == 0 else img[lim[0][0]:lim[0][1], i]
    i, ref = (lim[ax][1] - 1 if step > 0 else lim[ax][0]), None
    while 0 <= i + step < img.shape[ax]:
        px = line(i + step)
        if np.ptp(px, 0).max() >= COL_T or (ref is not None and np.abs(px[0] - ref).max() >= COL_T):
            break
        ref, i = px[0] if ref is None else ref, i + step
    lim[ax][step > 0] = i + (step > 0)
    return tuple(slice(*l) for l in lim)


def bar_charts(img):
    """slots of bar charts / bar lists: >= BARS flat bars, each at most ATOM thick, next to one another, that share
    one end (the baseline) and differ at the other.  Their lengths are data, so the comb becomes one placeholder
    like a picture.  A bar is a connected piece of constant colour whose longest run along it ends where the piece
    ends (the blank between two text lines is thin too, but its runs go on past the text), and between two bars
    the baseline shows another colour (the slivers between the letters of blurred text are of the page's own).
    ponytail: bars that touch (a histogram) are not found; group by colour instead if one turns up."""
    out = []
    for T in (0, 1):                                          # bars along y (column chart), then along x (bar list)
        im = img.transpose(1, 0, 2) if T else img
        new = lambda ax: np.insert(np.abs(np.diff(im, axis=ax)).max(2) > COL_T / 2, 0, True, axis=ax)
        nx, ny = new(1), new(0)
        thick, length = runs_of(nx)[1], runs_of(ny.T)[1].T
        lab, n = ndi.label((thick > HAIR) & (thick <= ATOM) & (length > HAIR) & ~nx & ~ny)
        idx = np.flatnonzero(np.bincount(lab.ravel(), minlength=n + 1)[1:] >= TILE * (HAIR + 1)) + 1
        found = ndi.find_objects(lab)
        box = [found[i - 1] for i in idx]
        x0, x1, lo, hi = (np.array([getattr(sl[ax], end) for sl in box], int) for ax, end in ((1, "start"), (1, "stop"), (0, "start"), (0, "stop")))
        ok = np.flatnonzero(ndi.maximum(length, lab, idx) <= hi - lo + x1 - x0)   # + thickness: round ends
        for fixed, free in ((lo, hi), (hi, lo)):              # the shared end, the free end
            order = ok[np.lexsort((x0[ok], fixed[ok]))]
            wide = (x1 - x0)[order]                           # bars stand closer than they are wide (tags in rows do not)
            cut = np.flatnonzero((np.diff(fixed[order]) > SHIFT_TOL) | (np.abs(x0[order][1:] - x1[order][:-1]) > np.maximum(wide[1:], wide[:-1]))) + 1
            for g in np.split(order, cut):
                mid, row = (x1[g][:-1] + x0[g][1:]) // 2, (fixed[g][:-1] + 1 if fixed is lo else fixed[g][:-1] - 2)
                own = im[(lo[g] + hi[g]) // 2, (x0[g] + x1[g]) // 2]
                gap = np.abs(im[row, mid] - own[:-1]).max(1)
                past = np.clip(free[g] + (2 * HAIR + 1 if free is hi else -2 * HAIR - 2), 0, len(im) - 1)   # a bar ends; a stripe
                end = np.abs(im[past, (x0[g] + x1[g]) // 2] - own).max(1)                                    # crossed by a line goes on
                if len(g) >= BARS and np.std(free[g]) > 2 * SHIFT_TOL and np.median(gap) > COL_T and np.median(end) > COL_T:
                    slot = slice(max(lo[g].min() - HAIR, 0), hi[g].max() + HAIR), slice(max(x0[g].min() - HAIR, 0), x1[g].max() + HAIR)
                    out.append(grow(img, slot[::-1] if T else slot, T, 1 if free is hi else -1))
    return out


def structure(img):
    """-> base (text-free container colours), text (ink runs: text averaged into blobs), pic (picture / chart
    placeholders), hair (hairlines: borders, dividers), weak (may be a picture: not flat within a tile, yet no text or line), contrast of the text ink,
    the image."""
    k = (K_STROKE, K_STROKE, 1)
    op, cl = ndi.grey_opening(img, size=k), ndi.grey_closing(img, size=k)
    # polarity (dark-on-light vs light-on-dark): ink is by definition the minority colour of its neighbourhood, so the
    # base is whichever candidate has the more common grey level around it (histogram at half resolution); a tie
    # stays with the image (per-channel morphology mixes colours next to antialiased text on a saturated fill)
    grey = lambda v: np.minimum((v.mean(2) * 16).astype(np.int8), 15)
    q, gop, gcl = grey(img[::2, ::2]), grey(op), grey(cl)
    pref = np.zeros(img.shape[:2], np.float32)                # support of the closing minus support of the opening
    for v in range(16):
        share = np.repeat(np.repeat(ndi.uniform_filter((q == v).astype(np.float32), K_STROKE), 2, 0), 2, 1)[:img.shape[0], :img.shape[1]]
        pref += share * ((gcl == v).astype(np.float32) - (gop == v))
    near = np.abs(cl - img).max(2) <= np.abs(op - img).max(2)
    base = np.where(np.where(pref != 0, pref > 0, near)[..., None], cl, op)
    ink = np.abs(img - base).max(2) > INK_T
    pic = np.zeros(ink.shape, bool)
    lum = img.mean(2)
    ent = hilbert_entropy(lum)
    lab, _ = ndi.label(ent > ENT_T)
    for i, sl in enumerate(ndi.find_objects(lab)):
        # tile grid -> pixel accuracy: trim uniform margin rows/cols so the box does not depend on the 8 px tile phase
        sub = img[sl]
        ys = np.flatnonzero((sub.max(1) - sub.min(1)).max(-1) > COL_T)
        xs = np.flatnonzero((sub.max(0) - sub.min(0)).max(-1) > COL_T)
        if len(ys) and len(xs) and min(ys[-1] - ys[0], xs[-1] - xs[0]) + 1 >= PIC_MIN:
            sl = (slice(sl[0].start + ys[0], sl[0].start + ys[-1] + 1), slice(sl[1].start + xs[0], sl[1].start + xs[-1] + 1))
            b = base[sl].reshape(-1, 3)
            # high entropy that is fully explained as ink on ONE flat container is (blurred) text, not a picture
            if (np.abs(b - np.median(b, 0)).max(1) < COL_T).mean() < FLAT_T:
                pic[sl] |= ndi.binary_fill_holes(lab[sl] == i + 1)   # placeholder = its tiles (a map goes round a dialog)
    # graphics: UI is rectilinear, so a connected outline that is neither straight nor small (the polyline of a line
    # chart in the ink, the sectors of a donut in the container colours) is a drawing; its values are data
    edge = np.zeros(ink.shape, bool)
    edge[:, 1:] = np.abs(np.diff(base, axis=1)).max(2) > COL_T
    edge[1:] |= np.abs(np.diff(base, axis=0)).max(2) > COL_T
    for k, mask in enumerate((ink & ~pic, edge & ~dilate(pic, TILE + 1, TILE + 1))):   # (photos are placeholders already)
        straight = ndi.binary_opening(mask, np.ones((1, LINE))) | ndi.binary_opening(mask, np.ones((LINE, 1)))
        curve = mask & ~dilate(straight, 3, 3)               # ... rejoined where a gridline crossed it; and sparse: a
        lab, _ = ndi.label(dilate(curve, 2 * HAIR + 1, 2 * HAIR + 1))            # block of text lines is connected too
        lab *= curve
        part = np.zeros(ink.shape, bool)
        for i, sl in enumerate(ndi.find_objects(lab)):
            if sl and min(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) >= PIC_MIN and \
                    (k or (lab[sl] == i + 1).mean() < INK_COVER):
                part[sl] = True
        lab, _ = ndi.label(dilate(part, PIC_MIN, PIC_MIN))   # the pieces of one drawing: one slot
        for sl in ndi.find_objects(lab * part):
            pic[sl] = True
    for sl in bar_charts(img):
        pic[sl] = True
    ink &= ~pic
    # hairlines = ink that is nowhere thick and connected to a long straight stretch (a border with its rounded
    # corners, a divider); kept apart so that a border never fuses with the text next to it
    # straight = >= LINE px in a row with no ink HAIR + 1 px to either side (the crossbars of "etr" in a row have)
    faint = (np.abs(img - base).max(2) > INK_T / 2) & ~pic
    line = lambda ax, k: ndi.binary_opening(faint & ~np.roll(faint, HAIR + 1, ax) & ~np.roll(faint, -HAIR - 1, ax), np.ones(k))
    # ... grown through faint ink too (hysteresis): the antialiased arc of a rounded corner is fainter than its sides
    thin = faint & ~dilate(ndi.binary_opening(ink, np.ones((HAIR + 1, HAIR + 1))), 3, 3)
    lab, _ = ndi.label(dilate(thin, RING, RING))
    hair = thin & np.isin(lab, np.unique(lab[(line(0, (1, LINE)) | line(1, (LINE, 1))) & thin]))
    lab, _ = ndi.label(faint & ~hair, np.ones((3, 3)))        # what touches a hairline is line work too (two borders
    hair |= np.isin(lab, np.unique(lab[dilate(hair, 3, 3)])[1:])              # 2 px apart look like one thick stroke)
    text = ~dilate(~dilate(ink & ~hair, 3, RUN_W), 3, RUN_W)  # closing: glyphs -> one soft run
    text = ndi.binary_opening(text, np.ones((2, 1)))          # less the one-row bridges (a dot that faces a serif)
    weak = pic | (ndi.maximum_filter(lum, TILE) - ndi.minimum_filter(lum, TILE) > INK_T / 4) & ~dilate(text | hair, TILE, TILE)
    return np.where(pic[..., None], 0.5, base), text & ~pic, pic, hair, weak, \
        np.abs(img - base).max(2) * (ink & ~hair), img


def signature(base, ink, pic):
    """one vector per STEP rows: (rows, bins, 5) of [r, g, b, ALPHA * ink, pic]."""
    f = np.concatenate([base, ALPHA * ink[..., None], ALPHA * pic[..., None]], 2).astype(np.float32)
    n = f.shape[0] // STEP * STEP
    f = f[:n].reshape(n // STEP, STEP, f.shape[1], 5).mean(1)
    edges = np.linspace(0, f.shape[1], max(1, f.shape[1] // BIN) + 1).astype(int)
    return np.add.reduceat(f, edges[:-1], axis=1) / np.diff(edges)[:, None]


def pair_cost(sa, sb, content=True):
    """cost between broadcastable signatures (..., bins, 5): share of bins that differ, in [0, ~2].
    Colour saturates at COL_T and is not compared under pictures."""
    c = np.clip(2 * np.abs(sa[..., :3] - sb[..., :3]).max(-1) / COL_T - 1, 0, 1) * (1 - np.maximum(sa[..., 4], sb[..., 4]) / ALPHA)
    if content:
        c = c + np.abs(sa[..., 3] + sa[..., 4] - sb[..., 3] - sb[..., 4])
    return c.mean(-1)


def nw(C):
    """global alignment with affine gaps (Gotoh, row-vectorised); gaps at either end open for free. -> a2b, b2a (-1 = gap)."""
    n, m = C.shape
    o, e = GAP_O, GAP_E
    M = np.full((n + 1, m + 1), 1e9, np.float32); X = M.copy(); Y = M.copy()
    j = np.arange(m + 1, dtype=np.float32)
    M[0, 0] = 0
    Y[0, 1:] = e * j[1:]                           # a gap at the first / last row opens for free:
    for i in range(1, n + 1):
        M[i, 1:] = C[i - 1] + np.minimum(np.minimum(M[i - 1], X[i - 1]), Y[i - 1])[:-1]
        X[i] = np.minimum(np.minimum(M[i - 1], Y[i - 1]) + o, X[i - 1]) + e      # skip a row of A
        X[i, 0] = e * i                              # where a page or crop starts is framing
        h = np.minimum(M[i], X[i]) - e * j                                       # skip cells of B: running minimum
        Y[i, 1:] = np.minimum.accumulate(h)[:-1] + o + e * j[1:]
    best = np.minimum(np.minimum(M, X), Y)
    last_row, last_col = best[n] + e * (m - j), best[:, m] + e * (n - np.arange(n + 1))
    i, jj = (n, int(last_row.argmin())) if last_row.min() <= last_col.min() else (int(last_col.argmin()), m)
    a2b, b2a = np.full(n, -1), np.full(m, -1)
    st = int(np.argmin([M[i, jj], X[i, jj], Y[i, jj]]))
    while i > 0 or jj > 0:
        if st == 0:
            a2b[i - 1], b2a[jj - 1] = jj - 1, i - 1
            i, jj = i - 1, jj - 1
            st = int(np.argmin([M[i, jj], X[i, jj], Y[i, jj]]))
        elif st == 1:
            i -= 1
            st = int(np.argmin([M[i, jj] + o, X[i, jj], Y[i, jj] + o]))
        else:
            jj -= 1
            st = int(np.argmin([M[i, jj] + o, X[i, jj] + o, Y[i, jj]]))
    return a2b, b2a


def runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def still(seg, ref):
    """the rows of seg only continue the row ref: one flat colour each bin, no ink but the vertical lines of ref."""
    return np.abs(seg[..., :3] - ref[..., :3]).max(initial=0) < COL_T and np.abs(seg[..., 3:] - ref[..., 3:]).max(initial=0) < ALPHA * HAIR / BIN


def classify_gap(sig, a, b, whole=True):
    """unmatched stretch sig[a:b]: 'spacing' (continues a neighbouring row), 'repeat' (1..REP_K whole periods of
    REP_MIN..REP_MAX px at which the page is self-similar: that many more / fewer list rows; not whole = the
    stretch is only the inked part of those rows, so any period it fits in), else 'struct'."""
    seg, n = sig[a:b], len(sig)
    content = seg[..., 3:]                                    # ink + picture channels
    edge = [sig[i] for i in (a - 1, b) if 0 <= i < n]
    if any(still(seg, r) for r in edge):
        return "spacing"
    def like(s, lo, hi):                                      # (container cost, content correlation) of sig[lo:hi] at lag s
        if lo + s < 0 or hi + s > n:
            return 9, 0
        own, other = sig[lo:hi], sig[lo + s:hi + s]
        u, v = own[..., 3:].ravel() - own[..., 3:].mean(), other[..., 3:].ravel() - other[..., 3:].mean()
        return pair_cost(own, other, False).mean(), u @ v / (np.sqrt((u @ u) * (v @ v)) + 1e-9)
    for p in {q for k in range(1, REP_K + 1) for q in range((b - a) // k - 2, (b - a) // k + 3 if whole else REP_MAX // STEP + 1)}:
        for s in (-p, p) if REP_MIN <= p * STEP <= REP_MAX else ():
            # the inked part alone: its first (last) row against the row before (after) the stretch, not against itself
            lo, hi = (a, b) if whole else (a, min(a + p, b)) if s < 0 else (max(b - p, a), b)
            c, r = like(s, lo, hi)
            if c < SIM_T and r > REP_R and r - like(s // 2, lo, hi)[1] > REP_PEAK:
                return "repeat"
    return "struct"


def gaps(sa, sb, a2b, b2a):
    """yield (side, kind, start, stop, anchor_in_other, at_edge) in pooled rows for every unmatched stretch.
    Spacing with nothing but blank after it on both sides is 'trailing' (page length, not layout)."""
    for side, sig, mp, other in (("missing", sa, a2b, sb), ("added", sb, b2a, sa)):
        for a, b in runs(mp < 0):
            nxt = mp[b:][mp[b:] >= 0]
            anchor = int(nxt[0]) if len(nxt) else len(other)
            kind = classify_gap(sig, a, b)
            if kind == "spacing" and still(sig[b:], sig[a]) and still(other[anchor:], other[min(anchor, len(other) - 1)]):
                kind = "trailing"
            yield side, kind, a, b, anchor, a == 0 or b == len(mp)


def size(sl):
    return max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)


def anchor(p0, p1, q0, q1):
    """how far two intervals are from sharing an anchor: the smallest displacement of start, centre or end.
    An interval that only got longer or shorter (other text, another value) scores 0."""
    return np.minimum(np.minimum(np.abs(p0 - q0), np.abs(p1 - q1)), np.abs(p0 + p1 - q0 - q1) / 2)


def elements(S, pics, rows, ymap):
    """one side's elements: text runs (kind 0) and outline boxes (kind 1: rings of hairlines) on the rows to judge.
    -> (n, 12) float: x0, x1, y0, y1 (own frame), Y0, Y1 (y in the figma frame), kind, fill r g b (nan if a text run
    shows no one colour), weight (contrast per stroke crossed along
    the rows and the columns ~ stroke width x contrast: size, boldness and colour of the type, whatever the string;
    0 for a solid shape such as a thin bar), tag (the fill is the run's own: PAD further out the colour is another)."""
    out, (H, W) = [], S[1].shape
    wall = dilate(S[3], RING, RING)                           # outline box = what a closed hairline encloses
    for kind, mask in enumerate((S[1], ndi.binary_fill_holes(wall) & ~wall)):
        lab, _ = ndi.label(mask & rows[:, None])
        for i, (ys, xs) in enumerate(ndi.find_objects(lab)):
            own = lab[ys, xs] == i + 1
            if ys.start <= 0 or ys.stop >= H or min(ys.stop - ys.start, xs.stop - xs.start) < (CTRL // 2 if kind else HAIR + 1) \
                    or pics[ys, xs][own].mean() > 0.5:        # cut by the page / crop edge, a lone line, a speck,
                continue                                      # something on a picture
            con = S[5][ys, xs] * own
            weight = 0 if kind or (con > 0).mean() > HUG else \
                con.sum() / max(sum((np.diff(con > 0, axis=ax, prepend=False) > 0).sum() for ax in (0, 1)), 1)
            def ring(k):                                      # the container colours k px around the box
                u, d, l, r = max(ys.start - k, 0), min(ys.stop + k, H) - 1, max(xs.start - k, 0), min(xs.stop + k, W) - 1
                return np.concatenate([S[0][u, l:r], S[0][d, l:r], S[0][u:d, l], S[0][u:d, r]])
            # fill: of a box its inside; of text the one colour around it, or (text on a tile that was itself taken for
            # ink) the one colour most of its bounding box shows
            fill = np.nan * np.ones(3)
            for px, share in ((S[0][ys, xs][own], 0),) if kind else ((ring(HAIR), HUG), (S[6][ys, xs].reshape(-1, 3), PIC_COVER)) if weight else ():
                if np.isnan(fill[0]) and (np.abs(px - np.median(px, 0)).max(1) < COL_T).mean() >= share:
                    fill = np.median(px, 0)
            out.append((xs.start, xs.stop, ys.start, ys.stop, ymap[ys.start], ymap[ys.stop - 1] + 1, kind, *fill, weight,
                        np.abs(np.median(ring(PAD), 0) - fill).max() > COL_T / 2))
    return np.array(out, np.float32).reshape(-1, 12)


def neighbours(E):
    """per direction (r, l: on the same line; d, u: in the same column) the nearest element, the gap to it and the
    pitch (r, l: the gap; d, u: centre to centre, which ascenders and descenders disturb least)."""
    x0, x1, y0, y1 = E[:, :4].T
    h = y1 - y0
    line = np.minimum(y1[:, None], y1) - np.maximum(y0[:, None], y0) > 0.5 * np.minimum(h[:, None], h)
    col = np.minimum(x1[:, None], x1) > np.maximum(x0[:, None], x0)
    out = {}
    for d, ok, gap in (("r", line, x0[None] - x1[:, None]), ("l", line, x0[:, None] - x1[None]),
                       ("d", col, y0[None] - y1[:, None]), ("u", col, y0[:, None] - y1[None])):
        g = np.where(ok & (gap > -HAIR) & (E[:, None, 6] >= E[None, :, 6]), gap, np.inf)
        np.fill_diagonal(g, np.inf)
        j = g.argmin(1) if len(g) else np.zeros(0, int)
        out[d] = j, g[np.arange(len(g)), j], g[np.arange(len(g)), j] if d in "rl" else np.abs(y0 + y1 - (y0 + y1)[j]) / 2
    return out


def match(EA, EB):
    """pair the elements of the two sides.  -> partner of each A / B element (-1 none), the kind of each A pairing
    (0 anchored, 1 chained, 2 moved) with its distance, and which unpaired elements are repeats (data).
     anchored: an x anchor and a y anchor agree (text length is data, so extent is free);
     chained:  the gap to the neighbour before it in a flow (a row of buttons, a stack of lines) is the same and that
               neighbour is settled: it moved only because its neighbour's text got longer or wrapped;
     repeat:   an unpaired run next to a settled sibling of the same fill: one more tag in a row, one more line of
               a wrapped paragraph;
     moved:    what is left and still faces something of its kind nearby; COLUMN or more aligned runs that moved
               sideways by one common amount are a table column that was sized by its content (3: reflowed)."""
    nA, nB = len(EA), len(EB)
    mA, mB, how, dist = np.full(nA, -1), np.full(nB, -1), np.zeros(nA, int), np.zeros(nA)
    exA, exB = np.zeros(nA, bool), np.zeros(nB, bool)
    same = (EA[:, None, 6] == EB[None, :, 6]) & (np.maximum(EA[:, None, 10], EB[None, :, 10]) <= STYLE * np.minimum(EA[:, None, 10], EB[None, :, 10]))
    dx = anchor(EA[:, None, 0], EA[:, None, 1], EB[None, :, 0], EB[None, :, 1])
    dy = anchor(EA[:, None, 4], EA[:, None, 5], EB[None, :, 4], EB[None, :, 5])
    d = np.maximum(dx, dy)

    def pair(ok, tag):
        ok = ok & same & (mA < 0)[:, None] & (mB < 0)[None] & ~exA[:, None] & ~exB[None]
        cand = np.argwhere(ok)
        for i, j in cand[np.argsort(d[ok], kind="stable")]:
            if mA[i] < 0 and mB[j] < 0:
                mA[i], mB[j], how[i], dist[i] = j, i, tag, d[i, j]
    nbA, nbB = neighbours(EA), neighbours(EB)
    sides = ((EA, mA, exA, nbA), (EB, mB, exB, nbB))
    settled = lambda: (mA >= 0).sum() + (mB >= 0).sum() + exA.sum() + exB.sum()
    grp = {}                                                  # B's flows: runs linked by gaps of at most FLOW
    for dr, back in ("rl", "du") if nB else ():
        j, g, _ = nbB[dr]
        k = np.flatnonzero(g <= FLOW)
        grp[dr] = grp[back] = connected_components(coo_matrix((np.ones(len(k)), (k, j[k])), (nB, nB)), False)[1]

    def flows(dx, siblings):
        while nA and nB:
            n = settled()
            for dr in "rlud":
                (ia, ga, pa), (ib, gb, pb) = nbA[dr], nbB[dr]
                near = (ga <= FLOW)[:, None] & (gb <= FLOW)[None]     # the neighbours are one and the same pair (at any
                sa, sb = (mA >= 0)[ia], (mB >= 0)[ib]                 # distance), or settled members of one flow
                flow = (sa[:, None] & sb[None] & ((mA[ia][:, None] == ib[None]) | (near & (grp[dr][mA[ia]][:, None] == grp[dr][ib][None]))) |
                        (near & ((exA[ia][:, None] & (sb | exB[ib])[None]) | (exB[ib][None] & sa[:, None])))) & \
                    (np.abs(np.minimum(pa, 1e6)[:, None] - np.minimum(pb, 2e6)[None]) <= TEXT_TOL)
                pair(flow & ((dy <= TEXT_TOL) if dr in "rl" else (dx <= SHIFT_TOL) & (np.abs(EA[:, None, 4] - EB[None, :, 4]) <= FLOW)), 1)
            if settled() == n and siblings:
                for E, m, ex, nb in sides:
                    h, fill, st = E[:, 3] - E[:, 2], E[:, 7:10], E[:, 10]
                    for dr in "rlud":
                        j, g, _ = nb[dr]
                        # on a line: words of one sentence (no further apart than the type is high) or tags (each on its own fill)
                        near = (g <= SIBLING) & (np.minimum(h, h[j]) >= 0.5 * np.maximum(h, h[j])) & \
                            ((g <= np.maximum(h, h[j])) | ((E[:, 11] > 0) & (E[j, 11] > 0))) if dr in "rl" else \
                            (g <= np.maximum(h, h[j])) & (anchor(E[:, 0], E[:, 1], E[j, 0], E[j, 1]) <= SHIFT_TOL)
                        ex |= (m < 0) & ((m >= 0) | ex)[j] & near & (E[:, 6] == 0) & (np.abs(fill - fill[j]).max(1) < COL_T) & \
                            (st > 0) & (np.maximum(st, st[j]) <= STYLE * np.minimum(st, st[j]))
            if settled() == n:
                break
    # an edge that agrees may be chance when the run is pushed by its neighbour: the left edge (or both) first, then
    # the flows they start, only then the right-aligned and the centred runs
    left = np.abs(EA[:, None, 0] - EB[None, :, 0])
    pair((left <= SHIFT_TOL) & (dy <= TEXT_TOL), 0)
    flows(left, False)
    pair((dx <= SHIFT_TOL) & (dy <= TEXT_TOL), 0)
    pair((dx < MOVE_T) & (dy <= TEXT_TOL) & (np.abs(EA[:, None, 7:10] - EB[None, :, 7:10]).max(2) < COL_T), 2)   # nudged
    flows(dx, True)
    for E, m, ex, nb, O in ((EA, mA, exA, nbA, EB), (EB, mB, exB, nbB, EA)):
        # a run that the other side has fused with its neighbour (their gap is about RUN_W): covered by a run there
        over = np.clip(np.minimum(E[:, None, 1], O[None, :, 1]) - np.maximum(E[:, None, 0], O[None, :, 0]), 0, None) * \
            np.clip(np.minimum(E[:, None, 5], O[None, :, 5]) - np.maximum(E[:, None, 4], O[None, :, 4]), 0, None)
        covered = (over >= PIC_COVER * ((E[:, 1] - E[:, 0]) * (E[:, 5] - E[:, 4]))[:, None]).any(1) if len(O) else np.zeros(len(E), bool)
        for dr in "rl":
            j, g, _ = nb[dr]
            ex |= (m < 0) & (E[:, 6] == 0) & covered & (g <= RUN_W + SHIFT_TOL) & ((m >= 0) | ex)[j]
    pair(d <= 2 * FLOW, 2)
    mv = np.flatnonzero((mA >= 0) & (how == 2))
    for k in (0, 1):                                          # a column of left- (right-) aligned runs moved as one
        at, by = EA[mv, k], EB[mA[mv], k] - EA[mv, k]
        col = (np.abs(at[:, None] - at) <= SHIFT_TOL) & (np.abs(by[:, None] - by) <= SHIFT_TOL)
        how[mv[(col.sum(1) >= COLUMN) & (dy[mv, mA[mv]] <= TEXT_TOL)]] = 3
    return mA, mB, how, dist, exA, exB


def compare_strip(sA, sB, x0, regions):
    """align + compare one column strip; appends regions (figma coords, 'pw' = the playwright box)."""
    W = sA[0].shape[1]

    def add(kind, score, fig, pw):
        (x, y, w, h), pw = fig, [int(pw[0] + x0)] + [int(v) for v in pw[1:]]
        regions.append(dict(x=int(x + x0), y=int(y), w=int(w), h=int(h), kind=kind, score=round(float(score), 2), pw=pw))

    # ---- vertical alignment of row signatures; unmatched stretches -------------------------------------------
    ra, rb = (signature(S[0], S[1] | S[3], S[2]) for S in (sA, sB))
    a2b, b2a = nw(np.concatenate([pair_cost(ra[i:i + 64, None], rb[None]) for i in range(0, len(ra), 64)]))
    rep = {"missing": [], "added": []}                    # rows within one stretch of a repeat gap: the same list
    short = []                                            # bands that may turn out to be a wrapped line of text
    for side, kind, a, b, anchor_row, edge in gaps(ra, rb, a2b, b2a):
        h = (b - a) * STEP
        if kind == "repeat":
            rep[side].append((a * STEP - h, b * STEP + h))
        elif h < REP_MIN and not edge:
            short.append((len(regions), side, a * STEP, b * STEP))
        here, there = (0, a * STEP, W, h), (0, anchor_row * STEP, W, 1)
        data = kind in ("repeat", "trailing")             # one more / fewer list row, page length
        add({"struct": "band_", "spacing": "spacing_"}.get(kind, kind + "_") + side, 0 if data else h / (EDGE_T if edge else SPACE_T),
            *((here, there) if side == "missing" else (there, here)))
    # a list may also grow into blank space of its own column (no gap then: ink on blank still matches): ink facing
    # rows that hold nothing but what runs down the whole strip, and repeating the rows next to it
    for side, sig, mp, other in (("missing", ra, a2b, rb), ("added", rb, b2a, ra)):
        ink, bare = sig[..., 3:].max((1, 2)), other[..., 3:] - other[..., 3:].min(0)
        for a, b in runs((mp >= 0) & (bare[np.maximum(mp, 0)].max((1, 2)) < ALPHA * HAIR / BIN)):
            rows = a + np.flatnonzero(ink[a:b] >= ALPHA * HAIR / BIN)
            if len(rows) and (rows[-1] + 1 - rows[0]) * STEP >= REP_MIN and classify_gap(sig, rows[0], rows[-1] + 1, False) == "repeat":
                rep[side].append((rows[0] * STEP - TEXT_TOL, (rows[-1] + 1) * STEP + TEXT_TOL))

    # ---- each side's own row frame with the other side warped in ---------------------------------------------
    t = 2 * SHIFT_TOL + 1

    def frame(P, Q, p2q):
        """-> P, warped Q, matched rows, rows to judge (matched + interior gaps too short to be a list row: NW likes
        to hide small differences there), and for every row the nearest matched row of Q above (for reporting)."""
        rmap = np.repeat(p2q * STEP, STEP) + np.tile(np.arange(STEP), len(p2q))
        valid = np.repeat(p2q >= 0, STEP)
        small = np.zeros(len(valid), bool)
        for a, b in runs(p2q < 0):
            small[a * STEP:b * STEP] = (b - a) * STEP < REP_MIN and a > 0 and b < len(p2q)
        fill = np.maximum.accumulate(np.where(valid, rmap, 0))
        Qw = [m[np.maximum(rmap, 0)] * valid.reshape(-1, *[1] * (m.ndim - 1)) for m in Q]
        return [m[:len(valid)] for m in P], Qw, valid, valid | small, fill

    FA, FB = frame(sA, sB, a2b), frame(sB, sA, b2a)
    (baseA, textA, picA, hairA, _, _, _), (baseB, textB, picB, hairB, _, _, _), valid, _, fillA = FA
    fillB = FB[4]
    box = lambda e: (int(e[0]), int(e[2]), int(e[1] - e[0]), int(e[3] - e[2]))            # own frame
    there = lambda e, fill: (int(e[0]), int(fill[int(e[2])]), int(e[1] - e[0]), int(fill[int(e[3]) - 1] - fill[int(e[2])] + 1))

    # ---- elements: text runs and outline boxes, paired across the sides ----------------------------------------
    EA, EB = (elements(P, dilate(P[2] | Q[2], TILE + 1, TILE + 1), rows, np.arange(len(rows)) if F is FA else fill)
              for F in (FA, FB) for P, Q, _, rows, fill in [F])
    mA, mB, how, dist, exA, exB = match(EA, EB)
    for k, side, y0, y1 in short:                             # the band (cut anywhere in the line pitch) holds a further
        E, ex, m = (EA, exA, mA) if side == "missing" else (EB, exB, mB)                  # line of a settled paragraph
        inside = (E[:, 2] < y1) & (E[:, 3] > y0)              # and nothing else that is new
        if (inside & ex).any() and not (inside & ~ex & (m < 0)).any():
            regions[k].update(kind="wrap_" + side, score=0.0)
    flex = np.zeros(valid.shape + (W,), bool)                 # where a fill may differ because the text it hugs does

    def soft(*boxes):
        x, y = min(b[0] for b in boxes), min(b[1] for b in boxes)
        flex[max(y - PAD, 0):max(b[1] + b[3] for b in boxes) + PAD, max(x - PAD, 0):max(b[0] + b[2] for b in boxes) + PAD] = True

    free = {"missing": np.zeros(valid.shape + (W,), bool), "added": np.zeros(FB[2].shape + (W,), bool)}
    for side, boxes in (("missing", [(f[0], f[4], f[1], f[5]) for f in EB[mB < 0]]),      # where the other side has
                        ("added", [(x, y, x + w, y + h) for x, y, w, h in (there(e, fillA) for e in EA[mA < 0])])):
        for l, u, r, d in boxes:                                                           # unpaired runs
            free[side][int(u):int(d), int(l):int(r)] = True

    def same(side, y0, y1, x0, x1):
        """the other render shows the same pixels in this box (best correlation within +-SHIFT_TOL): whatever the
        segmentation made of them on either side, nothing is missing, added or moved here."""
        p, q = (F[6] for F in (FA if side == "missing" else FB)[:2])
        y0, x0, y1, x1 = max(y0, t), max(x0, t), min(y1, len(p) - t), min(x1, W - t)   # the box only: no shared surroundings
        if y1 <= y0 or x1 <= x0:
            return False
        u = p[y0:y1, x0:x1].mean(2)
        u = u - u.mean()
        best = 0
        for dy in range(-SHIFT_TOL, SHIFT_TOL + 1):
            for dx in range(-SHIFT_TOL, SHIFT_TOL + 1):
                v = q[y0 + dy:y1 + dy, x0 + dx:x1 + dx].mean(2)
                v = v - v.mean()
                best = max(best, (u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1e-9))
        return best > REP_R

    listed = lambda side, u, d: any(y0 <= u and d <= y1 for y0, y1 in rep[side])       # in a list that got longer / shorter

    def lone(e, side):
        """score of an unpaired element: its size in controls; 0 next to a repeat gap (NW may cut a list anywhere
        in its period, so a piece of the extra row can end up just outside the gap)."""
        P, Q = (FA if side == "missing" else FB)[:2]
        _, oy, _, oh = there(e, fillA if side == "missing" else fillB)
        if listed(side, e[2], e[3]) or min(e[2], oy) <= TEXT_TOL or \
                e[3] >= len(P[1]) - TEXT_TOL or oy + oh >= len(Q[1]) - TEXT_TOL:
            return 0                                          # ... or cut by the edge of a crop on either side
        x0, x1, y0, y1 = e[:4].astype(int)
        if same(side, y0, y1, x0, x1):
            return 0
        if e[6]:                                              # the other side draws the box too: an outline that
            ring = lambda m, k: np.concatenate([m[max(y0 - k, 0), x0:x1], m[min(y1 + k, len(m)) - 1, x0:x1],   # did not
                                                m[y0:y1, max(x0 - k, 0)], m[y0:y1, min(x1 + k, W) - 1]])       # close
            tint = np.abs(np.median(Q[0][y0:y1, x0:x1], (0, 1)) - np.median(ring(Q[0], RING + t), 0)).max()    # (blur),
            if ring(dilate(Q[3], t, t), RING).mean() >= PIC_COVER or tint > COL_T / 4:                         # or a tint
                return 0
        elif dilate((Q[1] & free[side])[y0:y1, x0:x1], t, t)[P[1][y0:y1, x0:x1]].mean() >= PIC_COVER:
            return 0                                          # the same ink is there, only cut into other runs
        return max(e[1] - e[0], e[3] - e[2]) / CTRL
    for i, e in enumerate(EA):
        if mA[i] < 0:
            if exA[i]:
                soft(box(e))
            else:
                add("ink_missing", lone(e, "missing"), box(e), there(e, fillA))
            continue
        f = EB[mA[i]]
        if np.abs(e[[0, 1, 4, 5]] - f[[0, 1, 4, 5]]).max() > SHIFT_TOL:
            soft(box(e), (int(f[0]), int(f[4]), int(f[1] - f[0]), int(f[5] - f[4])))
        if how[i] >= 2:                                       # score grows with the distance moved
            here = same("missing", *e[[2, 3, 0, 1]].astype(int)) or listed("missing", e[2], e[3]) or listed("added", f[2], f[3])
            add(("moved", "reflow")[how[i] - 2], 0 if here else (3 - how[i]) * dist[i] / MOVE_T, box(e), box(f))
        elif e[6] == 0 and np.abs(e[7:10] - f[7:10]).max() > COL_T:                # the fill under the text changed
            add("recolor", max(e[1] - e[0], e[3] - e[2]) / CTRL, box(e), box(f))
    for j, f in enumerate(EB):
        if mB[j] < 0 and exB[j]:
            soft(there(f, fillB))
        elif mB[j] < 0:
            add("ink_added", lone(f, "added"), there(f, fillB), box(f))

    # ---- containers (A's frame): colour outside the range the other side takes within +-SHIFT_TOL ------------
    def outside(p, q):
        lo, hi = ndi.minimum_filter(q, (t, t, 1)), ndi.maximum_filter(q, (t, t, 1))
        return np.maximum(np.maximum(lo - p, p - hi), 0).max(2)
    # not under pictures, and not under ink of either side: where a render shows fine detail its container colour
    # is uncertain, and whether a ~K_STROKE wide chart bar counts as ink or as fill must not matter
    diff = (np.maximum(outside(baseA, baseB), outside(baseB, baseA)) > COL_T) & ~dilate(~valid[:, None], t, 1) & \
        ~dilate(picA | picB, TILE + 1, TILE + 1)
    lab, n = ndi.label(ndi.binary_opening(diff & ~dilate(textA | textB | hairA | hairB, t, t), np.ones((3, 3))))
    idx = np.arange(1, n + 1)
    for sl, area, hug in zip(ndi.find_objects(lab), ndi.sum(lab > 0, lab, idx), ndi.mean(flex, lab, idx)):
        thick = min(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)
        if area >= MIN_AREA and thick >= MOVE_T:              # thinner = an edge displaced within tolerance
            data = thick < ATOM and hug >= HUG                # a button / chip / tag that hugs text of another length
            add("hug" if data else "container", 0 if data else size(sl) / ATOM,
                (sl[1].start, sl[0].start, sl[1].stop - sl[1].start, sl[0].stop - sl[0].start),
                (sl[1].start, fillA[sl[0].start], sl[1].stop - sl[1].start, fillA[sl[0].stop - 1] - fillA[sl[0].start] + 1))

    # ---- picture slots, each side in its own frame: the place is structure, the content data -------------------
    for side, swap, ((_, _, pic, _, _, _, _), (_, _, _, _, qweak, _, _), _, rows, fill) in (("missing", 0, FA), ("added", 1, FB)):
        lab, _ = ndi.label(pic & rows[:, None])
        for i, sl in enumerate(ndi.find_objects(lab)):
            own = (sl[1].start, sl[0].start, sl[1].stop - sl[1].start, sl[0].stop - sl[0].start)
            oth = (sl[1].start, fill[sl[0].start], own[2], fill[sl[0].stop - 1] - fill[sl[0].start] + 1)
            faced = qweak[sl][lab[sl] == i + 1].mean()        # share of the slot where the other side shows anything
            if faced < PIC_COVER and not same(side, sl[0].start, sl[0].stop, sl[1].start, sl[1].stop) and not listed(side, sl[0].start, sl[0].stop):
                add("picture_" + (side if faced < INK_COVER else "moved"), size(sl) / PIC_MIN, *((oth, own) if swap else (own, oth)))


def analyse(figma, playwright):
    """paths or uint8 arrays -> (result dict, debug tuple for overlay())."""
    A = load(figma); B = load(playwright, A.shape[1])
    W, regions = A.shape[1], []
    gain, lift = tone_fit(A, B)
    tone = float(max(np.abs(lift).max(), np.abs(gain + lift - 1).max()) / TONE_T)     # largest change over 0..1
    if tone >= 1:
        regions.append(dict(x=0, y=0, w=W, h=len(A), kind="tone", score=round(tone, 2), pw=[0, 0, W, len(B)]))
    Bn = np.clip((B - lift) / gain, 0, 1)
    sA, sB = structure(A), structure(Bn)
    # independent column strips: cut gutters that are ink / picture free top to bottom in BOTH renders, widest first,
    # along a column that no rule crosses (the row dividers of a table tie its columns together; a rule across the
    # whole page, e.g. under a header, belongs to no column) and that crosses the fewest container edges
    busy = (sA[1] | sA[2]).any(0) | (sB[1] | sB[2]).any(0)
    tv = sum(np.abs(np.diff(s[0], axis=0)).sum((0, 2)) for s in (sA, sB))
    tv[np.any([(s[3] & (s[3].mean(1) < HUG)[:, None]).any(0) for s in (sA, sB)], 0)] = np.inf
    cuts = [0, W]
    for a, b in sorted(runs(~busy), key=lambda g: g[0] - g[1]):
        if b - a >= GUTTER and np.isfinite(tv[a:b].min()):
            x = a + int(np.median(np.flatnonzero(tv[a:b] <= tv[a:b].min() + 1e-3)))
            if min(abs(x - c) for c in cuts) >= MIN_STRIP:
                cuts.append(x)
    cuts.sort()
    for x0, x1 in zip(cuts[:-1], cuts[1:]):
        compare_strip([m[:, x0:x1] for m in sA], [m[:, x0:x1] for m in sB], x0, regions)
    # a small control that went with its glyph: its fill and its ink, each below its own size test, in one place
    weak = lambda *kinds: [r for r in regions if 0 < r["score"] < 1 and r["kind"] in kinds]
    for c in weak("container"):
        ink = [r["score"] for r in weak("ink_missing", "ink_added")
               if r["x"] < c["x"] + c["w"] and c["x"] < r["x"] + r["w"] and r["y"] < c["y"] + c["h"] and c["y"] < r["y"] + r["h"]]
        if ink and c["score"] + max(ink) >= 1:
            regions.append(dict(c, kind="control", score=round(c["score"] + max(ink), 2)))
    regions.sort(key=lambda r: -r["score"])
    score = sum(r["score"] for r in regions if r["score"] >= 1)
    return dict(verdict="DRIFT" if score else "IN_SPEC", score=round(score, 2), regions=regions), (A, B)


def overlay(path, res, dbg):
    """figma | playwright side by side; drift regions in red, informational ones (score < 1) in grey."""
    A, B = dbg
    W = A.shape[1]
    cv = Image.new("RGB", (2 * W + 8, max(len(A), len(B))), "black")
    cv.paste(Image.fromarray((A * 255).astype(np.uint8)), (0, 0))
    cv.paste(Image.fromarray((B * 255).astype(np.uint8)), (W + 8, 0))
    d = ImageDraw.Draw(cv, "RGBA")
    for r in res["regions"][::-1]:
        c = (255, 0, 0) if r["score"] >= 1 else (120, 120, 120)
        for ox, (x, y, w, h) in ((0, (r["x"], r["y"], r["w"], r["h"])), (W + 8, r["pw"])):
            d.rectangle([ox + x, y, ox + x + w, y + h], outline=c + (255,), fill=c + (0 if r["kind"] == "tone" else 50,), width=2)
            if r["score"] >= 1:
                d.text((ox + x + 3, y + 1), "%s %.1f" % (r["kind"], r["score"]), fill=(160, 0, 0, 255))
    cv.save(path)


if __name__ == "__main__":
    args = sys.argv[1:]
    out = args.pop(args.index("--out") + 1) if "--out" in args[:-1] else None
    args = [a for a in args if a != "--out"]
    if len(args) != 2:
        print(__doc__.split("\n\n")[1], file=sys.stderr)
        sys.exit(2)
    try:
        res, dbg = analyse(*args)
        if out:
            os.makedirs(out, exist_ok=True)
            overlay(os.path.join(out, "overlay.png"), res, dbg)
    except Exception as e:                        # unreadable file, not an image, ...
        print("mspec: %s" % e, file=sys.stderr)
        sys.exit(2)
    print(json.dumps(dict(res, regions=[{k: v for k, v in r.items() if k != "pw"} for r in res["regions"]])))
    sys.exit(res["verdict"] == "DRIFT")
