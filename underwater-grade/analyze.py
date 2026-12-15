import subprocess, numpy as np, sys, importlib.util, json
from scipy.ndimage import gaussian_filter1d
spec = importlib.util.spec_from_file_location('grade', sys.argv[1]); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
src, out = sys.argv[2], sys.argv[3]
P = dict(g.DEFAULT); P.update(json.loads(sys.argv[4]) if len(sys.argv) > 4 else {})
SIG_WB, SIG_BLK = 50, 75
W, H = 320, 180
p = subprocess.Popen(['ffmpeg','-v','error','-i',src,'-vf',f'scale={W}:{H}:flags=area','-f','rawvideo','-pix_fmt','rgb24','-'], stdout=subprocess.PIPE)
frames = []
while True:
    b = p.stdout.read(W*H*3)
    if len(b) < W*H*3: break
    frames.append(np.frombuffer(b, np.uint8).reshape(H, W, 3))
n = len(frames); print('frames', n)
# --- pass A: white-balance reference per frame (clamped/blended), smoothed in log-linear space
refs, ws = [], []
for f in frames:
    r, w = g.sand_estimate(f, P); refs.append(g.blend_ref(P, r, w)); ws.append(w)
refs = np.array(refs); ws = np.array(ws)
lref = np.log(g.s2l(refs))
lref_s = gaussian_filter1d(lref, SIG_WB, axis=0, mode='nearest')
refs_s = g.l2s(np.exp(lref_s))
# --- pass B: black (veil) level per frame using smoothed WB, capped, smoothed
blks = np.array([g.black_estimate(f, P, refs_s[i]) for i, f in enumerate(frames)])
blks = np.minimum(blks, np.array(P['black_cap'], np.float32))
blks = 0.75*blks + 0.25*np.array(P['black'], np.float32)
blks_s = gaussian_filter1d(blks, SIG_BLK, axis=0, mode='nearest')
# --- pass C: output luminance per frame (for exposure QC)
Lmed = []
for i, f in enumerate(frames):
    o = g.grade(f, dict(P, clarity_r=max(4, P['clarity_r']//4), dn_r=1), ref=refs_s[i], black=blks_s[i])
    Lmed.append(np.median(g.lin2ok(g.s2l(o))[...,0]))
Lmed = np.array(Lmed)
np.savez(out, refs=refs, refs_s=refs_s, ws=ws, blks=blks, blks_s=blks_s, Lmed=Lmed)
print('WB ref smoothed range R %.3f-%.3f  B %.3f-%.3f' % (refs_s[:,0].min(), refs_s[:,0].max(), refs_s[:,2].min(), refs_s[:,2].max()))
print('black smoothed range', blks_s.min(0).round(3), blks_s.max(0).round(3))
print('output median L: min %.3f max %.3f mean %.3f; max frame-to-frame jump %.4f' % (Lmed.min(), Lmed.max(), Lmed.mean(), np.abs(np.diff(Lmed)).max()))
