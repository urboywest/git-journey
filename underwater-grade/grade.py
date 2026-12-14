import numpy as np, cv2
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)

def s2l(x): x=np.asarray(x,np.float32); return np.where(x <= 0.04045, x/12.92, ((np.maximum(x,0)+0.055)/1.055)**2.4).astype(np.float32)
def l2s(x):
    x = np.maximum(x, 0); return np.where(x <= 0.0031308, x*12.92, 1.055*np.power(x, 1/2.4)-0.055).astype(np.float32)
def smoothstep(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)

# --- OKLab (Björn Ottosson) on linear sRGB
M1 = np.array([[0.4122214708,0.5363325363,0.0514459929],[0.2119034982,0.6806995451,0.1073969566],[0.0883024619,0.2817188376,0.6299787005]],np.float32)
M2 = np.array([[0.2104542553,0.7936177850,-0.0040720468],[1.9779984951,-2.4285922050,0.4505937099],[0.0259040371,0.7827717662,-0.8086757660]],np.float32)
M1i = np.linalg.inv(M1).astype(np.float32); M2i = np.linalg.inv(M2).astype(np.float32)
def lin2ok(c): lms = np.cbrt(np.maximum(c @ M1.T, 0)); return lms @ M2.T
def ok2lin(o): lms = o @ M2i.T; return (lms**3) @ M1i.T

def box(img, r): return cv2.blur(img, (2*r+1, 2*r+1), borderType=cv2.BORDER_REFLECT)
def guided(I, p, r, eps):
    mI, mp = box(I, r), box(p, r)
    a = (box(I*p, r) - mI*mp)/(box(I*I, r) - mI*mI + eps); b = mp - a*mI
    return box(a, r)*I + box(b, r)

def huedist(h, c):  # signed angular distance in degrees
    return (h - c + 180) % 360 - 180

DEFAULT = dict(
    mR=0.18, mG=0.80, mB=0.52, aR=0.7, aB=0.3,
    rg0=0.37, rg_k=3.0, rg_min=0.3,
    sand=None,                       # compensated sand ref; None -> derived from defaults
    sand_raw=(0.33, 0.90, 0.57),     # typical raw sand colour across clip
    warm=(1.0, 0.975, 0.93),         # sand target tint
    expo=-0.2,                        # stops, linear
    black=(0.06, 0.12, 0.09),        # clip-wide linear veil level (used if no per-frame value)
    black_cap=(0.11, 0.19, 0.17),    # cap for adaptive per-frame veil level
    black_pct=0.5, black_amt=0.85,
    # tone curve: monotone spline on OKLab L (in -> out)
    curve_in =(0.0, 0.20, 0.40, 0.60, 0.75, 0.85, 0.93, 1.06),
    curve_out=(0.0, 0.07, 0.25, 0.50, 0.68, 0.80, 0.885, 0.975),
    # colour
    water_center=248.0, water_width=38.0, water_target=222.0, water_pull=0.65, water_chroma=1.6,
    vib=0.25, sat=1.0,
    hl_clip_lo=0.87, hl_clip_hi=0.975, hl_r_lo=0.24, hl_r_hi=0.34, hl_blur=3.0,
    dn_r=4, dn_eps=0.0004, dn_amt=1.0,     # guided chroma denoise of R/B using G as guide
    adapt=0.7, adapt_clamp=0.12,
    vignette=0.12,
    prop_k=0.75, prop_sigma=64,             # highlight colour propagation strength / radius (px)                         # subtle corner falloff (fraction of linear light)
    clarity=0.35, clarity_r=40,
    dehaze=0.0,
)

def sand_ref(P):
    R,G,B = P['sand_raw']
    return np.array([R + P['aR']*(P['mG']-P['mR'])*(1-R)*G, G, B + P['aB']*(P['mG']-P['mB'])*(1-B)*G], np.float32)

def wb_gains(P):
    ref = s2l(P['_ref'] if '_ref' in P else sand_ref(P)); tgt = np.array(P['warm'],np.float32)
    g = tgt/ref
    return g / (ref*g @ LUMA) * (ref @ LUMA)  # keep sand luminance, change only colour (exposure handled separately)

def compensate(R, G, B, P):
    # range-aware: pixels that already carry real red (close to camera) need less rebuilt red
    rg = R/np.maximum(G, 1e-3)
    w = np.clip(1 - (rg - P['rg0'])*P['rg_k'], P['rg_min'], 1)
    Rc = R + P['aR']*(P['mG']-P['mR'])*(1-R)*G*w
    Bc = B + P['aB']*(P['mG']-P['mB'])*(1-B)*G
    return Rc, Bc

def black_estimate(img_u8, P, ref):
    s = cv2.resize(img_u8, (320, 180), interpolation=cv2.INTER_AREA)
    lin, _ = stage1(s, dict(P, dn_amt=0, hl_blur=0), ref)  # mask unused
    return np.percentile(lin.reshape(-1,3), P['black_pct'], axis=0).astype(np.float32)

def sand_estimate(img_u8, P):
    """per-frame sand colour in compensated display space; returns (ref, weight)"""
    s = cv2.resize(img_u8, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)/255
    R, G, B = s[...,0], s[...,1], s[...,2]
    sel = (G > 0.55) & (G < 0.965) & (R/np.maximum(G,1e-3) > 0.26) & (B/np.maximum(G,1e-3) < 0.75)
    frac = sel.mean()
    if sel.sum() < 50: return None, 0.0
    Rc, Bc = compensate(R, G, B, P)
    Y = Rc*0.3 + G*0.6 + Bc*0.1
    thr = np.percentile(Y[sel], 40); sel2 = sel & (Y >= thr)
    ref = np.array([Rc[sel2].mean(), G[sel2].mean(), Bc[sel2].mean()], np.float32)
    return ref, float(smoothstep(0.02, 0.15, frac))

def blend_ref(P, ref, w):
    glob = sand_ref(P)
    if ref is None or w <= 0: return glob
    lg, la = s2l(glob), s2l(ref)
    ratio = np.clip(la/lg, 1-P['adapt_clamp'], 1+P['adapt_clamp'])
    ratio = ratio / (ratio @ LUMA)                       # colour only, not exposure
    return l2s(lg * ratio**(P['adapt']*w))

def stage1(img_u8, P, ref=None):
    """denoise + compensation + WB -> linear RGB, plus highlight-clip mask"""
    x = img_u8.astype(np.float32)/255.0
    R, G, B = x[...,0], x[...,1], x[...,2]
    if P['dn_amt'] > 0:
        r, e, k = P['dn_r'], P['dn_eps'], P['dn_amt']
        R = R + k*(guided(G, R, r, e) - R); B = B + k*(guided(G, B, r, e) - B)
    bg = B/np.maximum(G, 1e-3)
    clip = (smoothstep(P['hl_clip_lo'], P['hl_clip_hi'], np.maximum(np.maximum(R,G),B))
            * smoothstep(P['hl_r_lo'], P['hl_r_hi'], R)          # only things with real red (sand, skin, shirts) ...
            * (1 - smoothstep(0.68, 0.76, bg)))                   # ... and not sunlit water (water B/G ~0.78, sand ~0.62)
    # cool clipped whites (bubbles, surface glare): high G, real red, water-like B/G
    white = smoothstep(0.88, 0.98, G) * smoothstep(0.38, 0.52, R) * smoothstep(0.70, 0.78, bg)
    white = np.maximum(white, smoothstep(0.90, 0.985, G) * smoothstep(0.50, 0.65, R))  # anything truly white
    clip = np.maximum(clip, white)
    if P['hl_blur'] > 0:
        k = np.ones((5,5), np.uint8)   # grow masks ~2px so tiny bubbles get full coverage, then feather
        clip = cv2.GaussianBlur(cv2.dilate(clip, k), (0,0), P['hl_blur']); white = cv2.GaussianBlur(cv2.dilate(white, k), (0,0), P['hl_blur'])
    clip = np.dstack([clip, white])
    Rc, Bc = compensate(R, G, B, P)
    Q = dict(P); 
    if ref is not None: Q['_ref'] = ref
    lin = s2l(np.stack([Rc, G, Bc], -1)) * wb_gains(Q) * (2.0**P['expo'])
    return lin, clip

from scipy.interpolate import PchipInterpolator
_LUTS = {}
def tone(y, P):
    key = (P['curve_in'], P['curve_out'])
    if key not in _LUTS:
        xs = np.linspace(-0.1, 1.3, 4097, dtype=np.float32)
        f = PchipInterpolator(np.array(key[0]), np.array(key[1]), extrapolate=True)
        ys = f(np.clip(xs, key[0][0], key[0][-1])).astype(np.float32)
        ys = np.where(xs > key[0][-1], key[1][-1] + (1-key[1][-1])*(1-np.exp(-(xs-key[0][-1])*3)), ys)
        _LUTS[key] = (xs, np.maximum.accumulate(ys))
    xs, ys = _LUTS[key]
    return np.interp(y, xs, ys).astype(np.float32)

def tone_old(y, P):
    # y display-referred-ish [0..~1.2]; filmic S around pivot with soft shoulder
    p, c = P['pivot'], P['contrast']
    lo = p * np.power(np.clip(y/p, 0, None), c)                   # below pivot: power (deepens shadows)
    hi = 1 - (1-p) * np.power(np.clip((1-y)/(1-p), 0, None), c)   # above pivot: mirrored
    s = np.where(y < p, lo, hi)
    # soft shoulder for >1 inputs
    sh = P['shoulder']; over = y > sh
    s = np.where(y >= 1.0, 1.0, s)
    return np.clip(s, 0, 1)

def grade(img_u8, P=DEFAULT, black=None, ref=None):
    lin, cw = stage1(img_u8, P, ref)
    clip, white = cw[...,0], cw[...,1]
    # --- veil (backscatter) removal: per-channel black point
    if black is None: black = P['black']
    black = np.minimum(np.asarray(black, np.float32), np.asarray(P['black_cap'], np.float32))
    blk = np.asarray(black, np.float32) * P['black_amt']
    # soft black point: ~(x - b) for x >> b, but shadows below b roll off quadratically instead of clipping
    lin = np.maximum(lin, 0); lin = lin*lin/(lin + blk + 1e-6) * (1 + blk)
    # --- to OKLab
    ok = lin2ok(lin)
    L, a, b = ok[...,0], ok[...,1], ok[...,2]
    C = np.hypot(a, b); h = np.degrees(np.arctan2(b, a)) % 360
    # highlight-clip repair: kill chroma where the sensor clipped
    C = C * (1 - clip)
    # water hue: rotate toward teal & lift chroma (Hue-vs-Hue / Hue-vs-Sat)
    d = huedist(h, P['water_center']); wmask = np.exp(-0.5*(d/P['water_width'])**2)
    wmask = wmask * smoothstep(0.003, 0.03, C)       # leave neutrals (sand, white shirt) alone
    h = h - P['water_pull']*wmask*huedist(h, P['water_target'])   # hue attractor
    C = C * (1 + (P['water_chroma']-1)*wmask)
    # magenta guard: bright magenta/violet can only be a clipping artefact in this scene
    mg = np.exp(-0.5*(huedist(h, 320.0)/35.0)**2) * smoothstep(0.72, 0.88, L)
    C = C * (1 - 0.85*mg)
    # vibrance: boost low-chroma more than high-chroma, then global sat
    C = C * (1 + P['vib']*(1 - smoothstep(0.0, 0.12, C))) * P['sat']
    hr = np.radians(h); a = C*np.cos(hr); b = C*np.sin(hr)
    # clipped highlights: propagate a softened version of the surrounding colour into them
    # (clipped sand amid sand -> neutral, glare amid water -> pale blue, bubbles -> blue-white)
    if P['prop_k'] > 0:
        Hh, Ww = a.shape; sm = (Ww//4, Hh//4)
        vw = (1 - clip) * smoothstep(0.45, 0.62, L)        # only bright, unclipped neighbours donate colour
        valid = cv2.resize(vw, sm, interpolation=cv2.INTER_AREA)
        sa = cv2.resize(a*vw, sm, interpolation=cv2.INTER_AREA); sb = cv2.resize(b*vw, sm, interpolation=cv2.INTER_AREA)
        sg = P['prop_sigma']/4
        bv = cv2.GaussianBlur(valid, (0,0), sg); fa = cv2.GaussianBlur(sa, (0,0), sg)/(bv+1e-4); fb = cv2.GaussianBlur(sb, (0,0), sg)/(bv+1e-4)
        conf = smoothstep(0.03, 0.25, bv)
        fa = cv2.resize(fa*conf, (Ww, Hh), interpolation=cv2.INTER_LINEAR); fb = cv2.resize(fb*conf, (Ww, Hh), interpolation=cv2.INTER_LINEAR)
        a = a + clip*P['prop_k']*fa; b = b + clip*P['prop_k']*fb
    # --- tone on OKLab L (perceptual, ~display gamma) + local contrast (clarity)
    if P['clarity'] > 0:
        r = P['clarity_r']; Lb = guided(L, L, r, 0.01)
        L = L + P['clarity']*(L - Lb)
    L = tone(L, P)
    out = ok2lin(np.stack([L, a, b], -1))
    if P['vignette'] > 0:
        H, W = L.shape
        key = (H, W, P['vignette'])
        if key not in _VIG:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            r2 = ((xx-(W-1)/2)/(W/2))**2 + ((yy-(H-1)/2)/(H/2))**2   # 2 at the corners
            _VIG[key] = (1 - P['vignette']*smoothstep(0.35, 2.0, r2))[..., None].astype(np.float32)
        out = out * _VIG[key]
    return np.clip(l2s(out), 0, 1)
_VIG = {}

_RNG = np.random.default_rng(7)
def to_u8(x, dither=True):
    # triangular-PDF dither (+/-1 LSB) to avoid banding in smooth water gradients on 8-bit delivery
    if dither: x = x*255 + (_RNG.random(x.shape, np.float32) - _RNG.random(x.shape, np.float32))
    else: x = x*255
    return np.clip(x+0.5, 0, 255).astype(np.uint8)
