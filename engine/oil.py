"""An oil-paint engine. A painting is a program: every mark is a brush stroke made of bristles.

Canvas units: x and y run 0..100, (0,0) is the TOP LEFT, y grows downwards. Resolution is free: the same program
can be painted at 512 px for training and at 4096 px for print, because every texture is defined in canvas units.

State per pixel: pigment (3), paint height, wetness. Bristles carry their own paint, run dry, and drag wet paint along.
"""
import math, random as _random
import numpy as np
from numba import njit

GAMMA = 0.25          # pigment is mixed as reflectance ** 0.25: between averaging light and multiplying dyes


@njit(cache=True, fastmath=True)
def _h(ix, iy, seed):
    n = (ix * 374761393 + iy * 668265263 + seed * 974711) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / 16777215.0


@njit(cache=True, fastmath=True)
def _vn(x, y, seed):
    """Smooth value noise in [0, 1]."""
    ix = math.floor(x); iy = math.floor(y); fx = x - ix; fy = y - iy
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); ix = int(ix); iy = int(iy)
    a = _h(ix, iy, seed); b = _h(ix + 1, iy, seed); c = _h(ix, iy + 1, seed); d = _h(ix + 1, iy + 1, seed)
    return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy


@njit(cache=True, fastmath=True)
def _grain(n, s):
    """Linen: two crossed threads plus irregularity, in canvas units."""
    g = np.empty((n, n), np.float32)
    for y in range(n):
        for x in range(n):
            u = x / s; v = y / s
            wob = _vn(u * 0.6, v * 0.6, 5) * 2.0
            t = 0.5 + 0.25 * math.sin(u * 15.7 + wob * 2) + 0.25 * math.sin(v * 15.7 + wob * 2.6)
            g[y, x] = 0.28 * t + 0.42 * _vn(u * 3.1, v * 3.1, 9) + 0.30 * _vn(u * 9.7, v * 9.7, 13)
    return g


@njit(cache=True, fastmath=True)
def _sweep(C, H, W, G, P, Q, col, halfw, load, opacity, seed, s, jitter, smear, ridge, t0, t1, M):
    """Drag one brush along the points P (canvas units, evenly spaced). Q is the pressure at each point.
    t0/t1: how far the round ends taper, in units."""
    n = C.shape[0]; m = P.shape[0]
    if m < 2:
        return
    nb = int(math.ceil(2 * halfw * s * 1.5)) + 2
    step = math.hypot(P[1, 0] - P[0, 0], P[1, 1] - P[0, 1]); total = step * (m - 1)
    cap = 30.0 + 14.0 * halfw                                # how far a full brush goes before it is dry
    R = np.empty((nb, 3), np.float32); B = np.empty(nb, np.float32); V = np.empty(nb, np.float32); T = np.empty(nb, np.float32)
    for j in range(nb):
        u = -1 + 2 * j / (nb - 1); v = u * halfw
        V[j] = u
        B[j] = 0.6 * _vn(v * 2.6 + 50, 0.5, seed) + 0.4 * _vn(v * 7.5 + 90, 0.5, seed + 1)
        T[j] = _vn(v * 1.1 + 20, 0.5, seed + 2) - 0.5          # slow tone drift across the brush
        for k in range(3):
            R[j, k] = col[k] * (1 + jitter * (1.1 * T[j] + 0.8 * (B[j] - 0.5)))
    for i in range(m):
        i0 = max(i - 1, 0); i1 = min(i + 1, m - 1)
        dx = P[i1, 0] - P[i0, 0]; dy = P[i1, 1] - P[i0, 1]; L = math.hypot(dx, dy) + 1e-9
        nx = -dy / L; ny = dx / L; d = i * step; e = total - d; pr = Q[i]
        for j in range(nb):
            u = V[j]; rag = (B[j] - 0.5) * halfw * 0.9
            a0 = (d - rag * 0.4) / t0; a1 = (e - rag - halfw * 0.15) / t1
            if a0 < 0 or a1 < 0:
                continue
            c0 = 1.0 if a0 >= 1 else math.sqrt(1 - (1 - a0) ** 2); c1 = 1.0 if a1 >= 1 else math.sqrt(1 - (1 - a1) ** 2)
            if abs(u) > min(c0, c1):
                continue
            v = u * halfw * pr; X = P[i, 0] + nx * v; Y = P[i, 1] + ny * v
            px = int(X * s); py = int(Y * s)
            if px < 0 or py < 0 or px >= n or py >= n:
                continue
            if M.shape[0] > 1:                          # keep inside the shape being filled, with a slightly loose hand
                o = (_vn(X * 0.9, Y * 0.9, seed + 6) - 0.5) * 0.9 * s
                mx = min(max(int(px + o), 0), n - 1); my = min(max(int(py - o), 0), n - 1)
                if not M[my, mx]:
                    continue
            left = load * max(0.0, 1 - 0.75 * d / cap)
            amt = left * (0.62 + 0.8 * B[j]) + 0.10 * (_vn(v * 3.0, d * 0.35, seed + 3) - 0.5)
            edge = 1 - 0.25 * max(0.0, abs(u) - 0.8) / 0.2
            q = (amt * edge - G[py, px] * 0.62 + 0.06) / 0.16
            if q <= 0:
                continue
            a = (1.0 if q >= 1 else q * q * (3 - 2 * q)) * opacity
            wet = W[py, px]; pick = smear * wet * 0.022
            along = 1 + jitter * 0.7 * (_vn(v * 0.9 + 7, d * 0.12, seed + 4) - 0.5)
            for k in range(3):
                R[j, k] += (C[py, px, k] - R[j, k]) * pick
                R[j, k] += (col[k] * (1 + jitter * 1.1 * T[j]) - R[j, k]) * 0.012
                C[py, px, k] += (R[j, k] * along - C[py, px, k]) * a
            hh = ridge * left * (0.25 + 1.0 * B[j] + 0.35 * max(0.0, abs(u) - 0.78) / 0.22)
            H[py, px] += (0.45 * H[py, px] + hh - H[py, px]) * a
            W[py, px] += (1 - W[py, px]) * a


@njit(cache=True, fastmath=True)
def _smudge(C, H, W, P, halfw, strength, seed, s):
    n = C.shape[0]; m = P.shape[0]; nb = int(math.ceil(2 * halfw * s * 1.5)) + 2
    R = np.zeros((nb, 3), np.float32); on = np.zeros(nb, np.uint8)
    for i in range(m):
        i0 = max(i - 1, 0); i1 = min(i + 1, m - 1)
        dx = P[i1, 0] - P[i0, 0]; dy = P[i1, 1] - P[i0, 1]; L = math.hypot(dx, dy) + 1e-9
        for j in range(nb):
            u = -1 + 2 * j / (nb - 1); v = u * halfw
            px = int((P[i, 0] - dy / L * v) * s); py = int((P[i, 1] + dx / L * v) * s)
            if px < 0 or py < 0 or px >= n or py >= n:
                continue
            a = strength * (1 - u * u) * (0.6 + 0.7 * _vn(v * 4, 0.5, seed))
            if a > 0.97: a = 0.97
            if not on[j]:
                on[j] = 1
                for k in range(3): R[j, k] = C[py, px, k]
            for k in range(3):
                old = C[py, px, k]; C[py, px, k] += (R[j, k] - old) * a; R[j, k] += (old - R[j, k]) * 0.10
            H[py, px] *= 1 - 0.25 * a


def _lin(rgb): return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
def _srgb(l): return np.where(l <= 0.0031308, l * 12.92, 1.055 * np.maximum(l, 1e-9) ** (1 / 2.4) - 0.055)
NAMED = dict(white="#ffffff", black="#111111", red="#c8281e", orange="#e8842c", yellow="#f2c832", green="#4a8040", blue="#2f5fae", purple="#6b4a96", pink="#e79aa8",
             brown="#6e4a2e", gray="#8a8a88", grey="#8a8a88", cream="#f3e8cf", gold="#d9a441", navy="#1f2f55", teal="#2f7f7d", sepia="#6b4a2f", ochre="#c48a34", crimson="#a51c30")


NOMASK = np.zeros((1, 1), np.uint8)


class PaintError(ValueError):
    """Said to the model in plain words."""


def rgb(c):
    if isinstance(c, str):
        t = NAMED.get(c.strip().lower(), c).strip().lstrip("#")
        if len(t) == 3: t = "".join(q * 2 for q in t)
        try: return np.array([int(t[i:i + 2], 16) / 255 for i in (0, 2, 4)])
        except ValueError: raise PaintError(f"unknown color {c!r}: use a hex string such as '#c8743a'") from None
    v = np.array([float(q) for q in c][:3])
    if len(v) != 3: raise PaintError("a color needs 3 numbers or a hex string")
    return np.clip(v / 255 if v.max() > 1 else v, 0, 1)


def pig(c): return (np.clip(_lin(rgb(c)), 0.002, 1) ** GAMMA).astype(np.float32)
def mix(a, b, t=0.5):
    """Mix two paints the way the canvas does. t=0 gives a, t=1 gives b."""
    t = min(1.0, max(0.0, float(t))); v = _srgb((pig(a) * (1 - t) + pig(b) * t) ** (1 / GAMMA))
    return "#" + "".join(f"{int(round(min(1, max(0, q)) * 255)):02x}" for q in v)


def _curve(pts, step, closed=False, smooth=True):
    """Catmull-Rom through the points, resampled at an even spacing."""
    try: p = np.asarray(pts, float)
    except (TypeError, ValueError): raise PaintError("points must be a list of (x, y) pairs, all plain numbers") from None
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2: raise PaintError("points must be a list of at least two (x, y) pairs")
    if not np.isfinite(p).all(): raise PaintError("points contain a number that is not finite")
    p = np.clip(p, -60, 160)
    keep = np.r_[True, np.hypot(*np.diff(p, axis=0).T) > 1e-6]; p = p[keep]
    if len(p) < 2: p = np.array([p[0], p[0] + [0.4, 0]])
    if smooth and len(p) > 2:
        q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); t = np.linspace(0, 1, 16, endpoint=False)[:, None]; out = []
        for i in range(1, len(q) - 2):
            a, b, c, d = q[i - 1:i + 3]
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
        p = np.vstack(out + [p[-1:]])
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]; n = max(2, int(seg[-1] / step) + 1); at = np.linspace(0, seg[-1], n)
    return np.stack([np.interp(at, seg, p[:, 0]), np.interp(at, seg, p[:, 1])], 1)


class Canvas:
    MAX_STROKES, MAX_AREA = 6000, 220000.0          # total brush area in square units (the canvas is 10,000)

    def __init__(self, size=512, seed=0, over=2):
        self.size, self.n = size, size * over; self.s = self.n / 100
        self.C = np.empty((self.n, self.n, 3), np.float32); self.H = np.zeros((self.n, self.n), np.float32); self.W = np.zeros((self.n, self.n), np.float32)
        self.G = _grain(self.n, self.s); self.C[:] = pig("#e9dfca"); self.seed = seed; self.k = 0; self.strokes = 0; self.area = 0.0
        self.R = _random.Random(seed)

    # ---- the brush
    def _count(self, w, length):
        self.strokes += 1; self.area += w * (length + w)
        if self.strokes > self.MAX_STROKES: raise PaintError(f"too many strokes (limit {self.MAX_STROKES} per painting)")
        if self.area > self.MAX_AREA: raise PaintError("too much paint: use fewer or smaller strokes")

    def stroke(self, points, color, width=3, load=1.0, opacity=1.0, taper=0.0, smooth=True, thick=1.0, _j=0.10, _smear=1.0, _mask=None, _round=False):
        """One brush stroke through the points. load<0.6 gives a dry, broken stroke. taper 0..1 thins the end (negative thins both ends)."""
        w = float(np.clip(width, 0.25, 40)); P = _curve(points, 0.62 / self.s, smooth=bool(smooth)); L = math.hypot(*(P[1] - P[0])) * (len(P) - 1)
        self._count(w, L); self.k += 1; t = np.linspace(0, 1, len(P)); tp = float(np.clip(taper, -1, 1))
        q = 1 - abs(tp) * (t ** 1.6 if tp >= 0 else np.abs(2 * t - 1) ** 1.8)
        hw = w / 2; end = hw if _round else max(0.15, min(hw * 0.7, L * 0.45))
        _sweep(self.C, self.H, self.W, self.G, P.astype(np.float32), q.astype(np.float32), pig(color), hw, float(np.clip(load, 0.05, 1.4)), float(np.clip(opacity, 0, 1)),
               (self.seed * 7919 + self.k * 104729) & 0x7FFFFFF, self.s, _j, _smear, 0.55 * float(np.clip(thick, 0, 3)) * min(1.0, 0.35 + w / 6), end, end, NOMASK if _mask is None else _mask)

    def dab(self, x, y, color, size=2, angle=0, length=None, load=1.0, opacity=1.0, thick=1.2):
        """One touch of the brush: a round spot, or a short mark when length is larger than size."""
        l = max(float(length) if length is not None else size, size * 1.02) / 2; a = math.radians(angle)
        dx, dy = math.cos(a) * l, math.sin(a) * l
        self.stroke([(x - dx, y - dy), (x + dx, y + dy)], color, size, load=load, opacity=opacity, thick=thick, _round=True)

    def _mask(self, p):
        from PIL import Image, ImageDraw
        im = Image.new("L", (self.n, self.n)); ImageDraw.Draw(im).polygon([(float(x) * self.s, float(y) * self.s) for x, y in p], fill=1); return np.asarray(im, np.uint8)

    # ---- areas are made of strokes too
    def ellipse(self, x, y, rx, ry, color, color2=None, width=None, angle=0, light=225, vary=0.08, thick=1.0, load=1.0, opacity=1.0):
        """A round form painted with strokes that follow its curve. color is the side facing the light, color2 the side in shadow.
        light is the direction the light comes FROM in degrees (225 = top left, 315 = top right). angle tilts the ellipse."""
        rx, ry = [float(np.clip(q, 0.4, 90)) for q in (rx, ry)]; x, y = float(x), float(y); w = float(np.clip(width or min(rx, ry) * 0.3, 0.5, 20)); a = math.radians(angle); ca, sa = math.cos(a), math.sin(a); g = math.radians(light); R = self.R
        at = lambda k, t: (x + k * (rx * math.cos(t) * ca - ry * math.sin(t) * sa), y + k * (rx * math.cos(t) * sa + ry * math.sin(t) * ca))
        mask = self._mask([at(1, 2 * math.pi * i / 90) for i in range(90)]); rings = max(2, int(min(rx, ry) / (w * 0.55))); jobs = []
        for i in range(rings + 1):
            k = 1 - i / rings * 0.98; n = max(3, int(2 * math.pi * k * max(rx, ry) / (w * 3.2)))
            for j in range(n): jobs.append((k, 2 * math.pi * (j + R.random() * .6) / n, 2 * math.pi / n * 1.25))
        R.shuffle(jobs)
        for k, t, dt in jobs:
            c = color
            if color2 is not None: c = mix(color, color2, 0.5 - 0.62 * k * math.cos(t + dt / 2 + a - g) + R.gauss(0, .06))
            if vary: c = mix(c, "#ffffff" if R.random() < .5 else "#1a1a22", abs(R.gauss(0, float(vary) * .55)))
            self.stroke([at(k, t + dt * q) for q in (0, .33, .67, 1)], c, w * R.uniform(.85, 1.15), load=load, opacity=opacity, thick=thick, _mask=mask)

    def fill(self, points, color, color2=None, width=5, angle=0, gradient=90, load=1.0, opacity=1.0, vary=0.12, thick=0.8, length=None, smooth=False):
        """Cover a polygon with many brush strokes running along `angle`. With color2 the paint changes from color to color2
        along the direction `gradient` (90 = top to bottom, 0 = left to right)."""
        try: p = np.asarray(points, float)
        except (TypeError, ValueError): raise PaintError("fill needs a list of (x, y) pairs, all plain numbers") from None
        if p.ndim != 2 or len(p) < 3 or p.shape[1] != 2: raise PaintError("fill needs a polygon: a list of at least three (x, y) pairs")
        if not np.isfinite(p).all(): raise PaintError("points contain a number that is not finite")
        if smooth: p = _curve(np.vstack([p, p[:1]]), 0.8)[:-1]
        p = np.clip(p, -40, 140); p = np.where(p <= 0.6, p - 6, np.where(p >= 99.4, p + 6, p)); mask = self._mask(p); w = float(np.clip(width, 0.6, 30)); a = math.radians(angle); ca, sa = math.cos(a), math.sin(a)
        q = np.stack([p[:, 0] * ca + p[:, 1] * sa, -p[:, 0] * sa + p[:, 1] * ca], 1); g = math.radians(gradient); gd = p @ [math.cos(g), math.sin(g)]; g0, g1 = gd.min(), gd.max()
        R = self.R; jobs = []; v = q[:, 1].min() + w * 0.2
        while v < q[:, 1].max():
            xs = []
            for (x0, y0), (x1, y1) in zip(q, np.roll(q, -1, 0)):
                if (y0 <= v) != (y1 <= v): xs.append(x0 + (v - y0) / (y1 - y0) * (x1 - x0))
            xs.sort()
            for lo, hi in zip(xs[::2], xs[1::2]):
                lo -= w * 0.35; hi += w * 0.35
                if hi - lo < 0.2: continue
                x = lo - 0
                while x < hi:
                    ln = min(hi - x, (length or w * 4.5) * R.uniform(0.6, 1.4)); jobs.append((x, min(hi, x + ln + w * 0.5), v + R.uniform(-.12, .12) * w)); x += ln
            v += w * 0.62
        R.shuffle(jobs)
        if len(jobs) > 2500: raise PaintError("this fill needs too many strokes: use a larger width")
        for x0, x1, v in jobs:
            bend = R.uniform(-.10, .10) * w; tilt = R.uniform(-.03, .03) * (x1 - x0); pts = [(x0, v - tilt), ((x0 + x1) / 2, v + bend), (x1, v + tilt)]
            if R.random() < .5: pts = pts[::-1]
            pts = [(x * ca - y * sa, x * sa + y * ca) for x, y in pts]; c = color
            if color2 is not None:
                mx, my = pts[1]; c = mix(color, color2, ((mx * math.cos(g) + my * math.sin(g)) - g0) / (g1 - g0 + 1e-9) + R.gauss(0, .05))
            if vary: c = mix(c, "#ffffff" if R.random() < .5 else "#1a1a22", abs(R.gauss(0, float(vary) * .55)))
            self.stroke(pts, c, w * R.uniform(.85, 1.15), load=load * R.uniform(.88, 1.1), opacity=opacity, thick=thick, _mask=mask)

    def smudge(self, points, width=4, strength=0.7):
        """Drag a clean, dry brush through the paint to soften an edge."""
        P = _curve(points, 0.62 / self.s); w = float(np.clip(width, .5, 30)); self._count(w, math.hypot(*(P[1] - P[0])) * len(P)); self.k += 1
        _smudge(self.C, self.H, self.W, P.astype(np.float32), w / 2, float(np.clip(strength, 0, .95)), self.k, self.s)

    def glow(self, x, y, radius, color, strength=0.5):
        """A soft transparent veil of color, strongest in the middle: light, mist, shadow."""
        r = float(np.clip(radius, 1, 120)) * self.s; cx, cy = float(x) * self.s, float(y) * self.s; self._count(4, 40)
        x0, x1, y0, y1 = [int(np.clip(v, 0, self.n)) for v in (cx - r, cx + r, cy - r, cy + r)]
        if x1 <= x0 or y1 <= y0: return
        yy, xx = np.mgrid[y0:y1, x0:x1]; d = np.clip(1 - np.hypot(xx - cx, yy - cy) / r, 0, 1); a = (d * d * (3 - 2 * d) * np.clip(strength, 0, 1))[..., None].astype(np.float32)
        self.C[y0:y1, x0:x1] += (pig(color) - self.C[y0:y1, x0:x1]) * a

    def ground(self, color): self.C[:] = pig(color); self.H[:] = 0; self.W[:] = 0
    def dry(self, left=0.15): self.W *= left

    # ---- light on the paint
    def image(self):
        n, o = self.n, self.n // self.size; rel = self.H + 0.10 * self.G * np.exp(-2.2 * self.H)
        gy, gx = np.gradient(rel); k = 0.9 * self.s / 5.12; nx, ny = -gx * k, -gy * k; nz = 1 / np.sqrt(1 + nx * nx + ny * ny); nx *= nz; ny *= nz
        lx, ly, lz = -0.48, -0.62, 0.62; diff = nx * lx + ny * ly + nz * lz; base = lz
        lin = self.C.astype(np.float32) ** (1 / GAMMA); lin = lin * np.clip(1 + 0.95 * (diff - base), 0.45, 1.6)[..., None]
        hz = 1.9 ** -1 * 1.0; hx, hy, hzv = lx * hz, ly * hz, (lz + 1) * hz; m = math.sqrt(hx * hx + hy * hy + hzv * hzv)
        spec = np.clip((nx * hx + ny * hy + nz * hzv) / m, 0, 1) ** 42; flat = (hzv / m) ** 42; lin = lin + 0.16 * np.clip(spec - flat, 0, 1)[..., None]
        lin = lin.reshape(self.size, o, self.size, o, 3).mean((1, 3)); return (np.clip(_srgb(lin), 0, 1) * 255 + 0.5).astype(np.uint8)
