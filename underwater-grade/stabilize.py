"""Custom stabilizer: LK feature tracking + RANSAC similarity motion, Gaussian path smoothing, fixed crop with soft limits."""
import subprocess, numpy as np, cv2, sys, json
from scipy.ndimage import gaussian_filter1d
SRC, OUT = sys.argv[1], sys.argv[2]
cfg = dict(sigma=4, zoom=1.14, rot_sigma=5, max_rot=1.2); cfg.update(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
W, H = 1280, 720; S = 2                         # track at half res
w, h = W//S, H//S

def frames(path, scale=None):
    vf = ['-vf', f'scale={w}:{h},format=gray'] if scale else []
    fmt = 'gray' if scale else 'rgb24'; ch = 1 if scale else 3; ww, hh = (w, h) if scale else (W, H)
    p = subprocess.Popen(['ffmpeg','-v','error','-i',path]+vf+['-f','rawvideo','-pix_fmt',fmt,'-'], stdout=subprocess.PIPE)
    while True:
        b = p.stdout.read(ww*hh*ch)
        if len(b) < ww*hh*ch: return
        yield np.frombuffer(b, np.uint8).reshape(hh, ww, ch) if ch == 3 else np.frombuffer(b, np.uint8).reshape(hh, ww)

# ---- 1. per-frame motion (dx, dy, da) via tracked features + RANSAC, fallback phase correlation
clahe = cv2.createCLAHE(3.0, (8, 8))
mot = []; prev = None; win = cv2.createHanningWindow((w, h), cv2.CV_32F); weak = 0
for g in frames(SRC, scale=True):
    g = clahe.apply(g)                           # murky water: boost texture so features exist
    if prev is not None:
        pts = cv2.goodFeaturesToTrack(prev, 400, 0.005, 8, blockSize=7)
        m = None
        if pts is not None and len(pts) >= 20:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(25, 25), maxLevel=4)
            ok = st.ravel() == 1
            if ok.sum() >= 15:
                M, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=3000, confidence=0.995)
                if M is not None and inl.sum() >= 12:
                    m = (M[0, 2], M[1, 2], np.arctan2(M[1, 0], M[0, 0]))
        if m is None:
            (dx, dy), _ = cv2.phaseCorrelate(prev.astype(np.float32), g.astype(np.float32), win); m = (dx, dy, 0.0); weak += 1
        mot.append(m)
    prev = g
mot = np.array([(0, 0, 0)] + mot, np.float64); mot[:, :2] *= S
n = len(mot); print('frames', n, '| fallback frames', weak)

# ---- 2. bounded smooth path: as smooth as possible, but never needing more correction than the crop allows
path = np.cumsum(mot, 0)
mx, my = (cfg['zoom']-1)*W/2*0.80, (cfg['zoom']-1)*H/2*0.62   # keep part of the vertical margin for rotation
ma = np.radians(cfg['max_rot'])
lim = np.array([mx, my, ma]); sig = [cfg['sigma'], cfg['sigma'], cfg['rot_sigma']]
sm = path.copy()
for it in range(200):                                   # projected smoothing (bounded camera path)
    sm = np.stack([gaussian_filter1d(sm[:, k], sig[k], mode='nearest') for k in range(3)], 1)
    sm = np.clip(sm, path - lim, path + lim)
corr = np.clip(gaussian_filter1d(sm, 2.0, axis=0, mode='nearest') - path, -lim, lim)
print('correction px: x max %.1f y max %.1f | rot max %.2f deg | crop %.0f%%' % (np.abs(corr[:,0]).max(), np.abs(corr[:,1]).max(), np.degrees(np.abs(corr[:,2]).max()), (cfg['zoom']-1)*100))
np.save(OUT + '.corr.npy', corr); np.save(OUT + '.path.npy', path)

# ---- 3. apply: one warp per frame = rotate/translate about centre then zoom (Lanczos)
enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','60','-i','-',
    '-i', SRC, '-map','0:v','-map','1:a','-c:a','copy',
    '-vf','unsharp=5:5:0.35:3:3:0.0,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
    '-c:v','libx264','-preset','slow','-crf','15','-profile:v','high','-tune','film','-x264-params','aq-mode=3',
    '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv','-movflags','+faststart', OUT], stdin=subprocess.PIPE)
cx, cy = (W-1)/2, (H-1)/2
for i, f in enumerate(frames(SRC)):
    dx, dy, da = corr[min(i, n-1)]
    M = cv2.getRotationMatrix2D((cx, cy), -np.degrees(da), cfg['zoom'])   # cv2 angle convention is opposite to estimateAffine
    M[0, 2] += dx*cfg['zoom']; M[1, 2] += dy*cfg['zoom']
    o = cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
    enc.stdin.write(o.tobytes())
enc.stdin.close(); enc.wait(); print('done')
