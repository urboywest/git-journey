"""Grade + stabilize one underwater clip. Audio is copied bit-for-bit (never re-encoded).

usage: grade_video.py SRC OUT [json overrides]
  overrides: {"zoom":1.14, "sigma":4, "bad":[[166,183],[643,659]], "bad_y":1008, "grade":{...reef params...}}
  "bad": frame ranges whose bottom rows (y >= bad_y) are corrupt; the stabilizer keeps them out of frame.
"""
import subprocess, json, sys, time, os
import numpy as np, cv2
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import reef

# Video look: a fully neutral grade reads as bleached rock on a painted backdrop in motion, so video keeps some
# underwater feel: a touch darker, cool shadows / warm highlights, deeper water, and far haze painted as water
VIDEO_LOOK = dict(exposure=0.85, veil_tint=1.0, split_c=0.035, split_sh_hue=205.0, split_hi_hue=85.0, split_hi_k=0.3,
                  clarity=0.2, detail=0.06, water_target=232.0, water_ct=0.11, water_L=0.87, water_dn=0.0015, vib=0.3,
                  veil_pow=1.5, wg_dL=0.10, wg_dh=12.0,   # water: lighter and more cyan toward the surface, deeper at the reef line
                  hl_rec=1.0, hl_max=1.4, hl_pop_cut=1.0, hl_fill=1.0)   # rebuild blown-out green from surviving blue

WM_SIZE = (240, 136)   # stored water mask per frame (smoothed over time in calibrate)

def probe(src):
    j = json.loads(subprocess.run(['ffprobe','-v','error','-show_streams','-of','json',src],capture_output=True,text=True).stdout)
    v = [s for s in j['streams'] if s['codec_type']=='video'][0]; a = [s for s in j['streams'] if s['codec_type']=='audio']
    num, den = map(int, v['r_frame_rate'].split('/'))
    return int(v['width']), int(v['height']), num/den, v['r_frame_rate'], bool(a)

def frames(src, size=None, fmt='rgb24'):
    W, H = size; ch = 1 if fmt=='gray' else 3
    p = subprocess.Popen(['ffmpeg','-v','quiet','-i',src,'-vf',f'scale={W}:{H}:flags=area','-f','rawvideo','-pix_fmt',fmt,'-'],stdout=subprocess.PIPE)
    while True:
        b = p.stdout.read(W*H*ch)
        if len(b) < W*H*ch: return
        yield np.frombuffer(b,np.uint8).reshape((H,W) if ch==1 else (H,W,3))

def smooth_log(x, sig): return np.exp(gaussian_filter1d(np.log(np.maximum(x,1e-6)), sig, axis=0, mode='nearest'))

def calibrate(src, W, H, fps, P):
    """per-frame calibration on a 640px proxy, then smoothed over time so nothing pumps or flickers"""
    pw = 640; ph = int(round(H*pw/W/2))*2
    cals, wms = [], []
    for f in frames(src, (pw, ph)):
        cals.append(reef.analyze(f, P)); x = f.astype(np.float32)/255
        wms.append(cv2.resize(reef.water_mask(x, P, reef.water_bg(x)), WM_SIZE, interpolation=cv2.INTER_AREA))
    n = len(cals); s = fps/60
    wf = np.array([c['water_frac'] for c in cals])
    wfs = gaussian_filter1d(wf, 20*s, mode='nearest')   # haze brightness eases in as open water enters the frame
    # water vs. distant hazy reef is a close call that can flip from one frame to the next, and the water is graded
    # deeper than the haze, so decide it over neighbouring frames (each frame still snaps it to its own edges)
    wmt = gaussian_filter1d(np.array(wms, np.float32), 10*s, axis=0, mode='nearest').astype(np.float16)
    # veil colour: from frames that show open water, interpolated across frames that don't
    hasA = np.array([c['A'] is not None for c in cals])
    if hasA.any():
        A = np.array([c['A'] if c['A'] is not None else [np.nan]*3 for c in cals]); idx = np.arange(n)
        for k in range(3): A[:,k] = np.interp(idx, idx[hasA], A[hasA,k])
        A = smooth_log(A, 30*s)
        dh = gaussian_filter1d(hasA.astype(float), 20*s, mode='nearest')   # ramp veil removal in/out smoothly
    else: A, dh = None, np.zeros(n)
    m = gaussian_filter1d(np.array([[c['mR'],c['mG'],c['mB']] for c in cals]), 30*s, axis=0, mode='nearest')
    bgw = gaussian_filter1d(np.array([c['bgw'] for c in cals]), 30*s, mode='nearest')
    # frames of one clip are white-balanced on their own (each with its own red rebuild) and smoothed over time;
    # the shared prior only catches outliers. (A tight shared band, as used for photo series, mixes frames whose
    # red rebuild differs a lot between reef close-ups and open-water shots, and tints the latter pink.)
    prior = reef.prior_gain(cals); b = P['video_wb_band']
    cons = [reef.constrain(c, prior, 1-b, 1+b) for c in cals]
    gain = smooth_log(np.array([c['gain'] for c in cons]), 50*s)
    black = gaussian_filter1d(np.array([c['black'] for c in cons]), 75*s, axis=0, mode='nearest')
    out = []
    for i in range(n):
        out.append(dict(mR=m[i,0], mG=m[i,1], mB=m[i,2], bgw=float(bgw[i]), gain=gain[i].tolist(), black=black[i].tolist(),
                        A=None if A is None else A[i].tolist(), dehaze_w=float(dh[i]), water_frac=float(wf[i]), water_frac_s=float(wfs[i])))
    return out, dict(prior=prior, water_frac=wf.tolist(), hasA=hasA.tolist()), wmt

def motion(src, W, H):
    """frame-to-frame similarity motion (dx, dy, rotation) at half resolution"""
    S = 2; w, h = W//S, H//S
    clahe = cv2.createCLAHE(3.0, (8, 8)); win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    mot = [(0., 0., 0.)]; prev = None; weak = 0
    for g in frames(src, (w, h), 'gray'):
        g = clahe.apply(g)
        if prev is not None:
            m = None; pts = cv2.goodFeaturesToTrack(prev, 400, 0.005, 8, blockSize=7)
            if pts is not None and len(pts) >= 20:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(25,25), maxLevel=4); ok = st.ravel()==1
                if ok.sum() >= 15:
                    M, inl = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5, maxIters=3000, confidence=0.995)
                    if M is not None and inl.sum() >= 12: m = (M[0,2], M[1,2], np.arctan2(M[1,0], M[0,0]))
            if m is None:
                (dx, dy), _ = cv2.phaseCorrelate(prev.astype(np.float32), g.astype(np.float32), win); m = (dx, dy, 0.); weak += 1
            mot.append(m)
        prev = g
    mot = np.array(mot); mot[:, :2] *= S
    return mot, weak

def warp_matrix(W, H, zoom, c):
    dx, dy, da = c; M = cv2.getRotationMatrix2D(((W-1)/2, (H-1)/2), -np.degrees(da), zoom)
    M[0,2] += dx*zoom; M[1,2] += dy*zoom; return M

def src_bottom(W, H, zoom, c):
    Mi = cv2.invertAffineTransform(warp_matrix(W, H, zoom, c))
    pts = np.array([[0, H-1, 1], [(W-1)/2, H-1, 1], [W-1, H-1, 1]], np.float64)
    return (pts @ Mi.T)[:, 1].max()

def stabilize(mot, W, H, fps, cfg):
    s = fps/60; zoom = cfg['zoom']
    path = np.cumsum(mot, 0)
    lim = np.array([(zoom-1)*W/2*0.80, (zoom-1)*H/2*0.62, np.radians(cfg['max_rot'])])
    sig = [cfg['sigma']*s, cfg['sigma']*s, cfg['rot_sigma']*s]; sm = path.copy()
    for _ in range(200):
        sm = np.stack([gaussian_filter1d(sm[:,k], sig[k], mode='nearest') for k in range(3)], 1)
        sm = np.clip(sm, path-lim, path+lim)
    corr = np.clip(gaussian_filter1d(sm, 2.0*s, axis=0, mode='nearest') - path, -lim, lim)
    # keep corrupt bottom rows out of frame on the listed frames (smooth push, no jump)
    bad = cfg.get('bad') or []
    if bad:
        n = len(corr); need = np.full(n, -1e9)
        for _ in range(6):
            for a, b in bad:
                for i in range(max(0,a), min(n, b+1)):
                    over = src_bottom(W, H, zoom, corr[i]) - cfg['bad_y']
                    need[i] = max(need[i], corr[i,1] + over + 1.0) if over > 0 else need[i]
            excess = np.maximum(need - corr[:,1], 0); excess[need < -1e8] = 0
            if excess.max() <= 0: break
            excess = gaussian_filter1d(maximum_filter1d(excess, int(12*s)+1), 4*s, mode='nearest')*1.25
            corr[:,1] = np.minimum(corr[:,1] + excess, lim[1])
        viol = [i for a, b in bad for i in range(max(0,a), min(len(corr), b+1)) if src_bottom(W, H, zoom, corr[i]) > cfg['bad_y']]
        print('corrupt rows kept out of frame:', 'all frames' if not viol else f'{len(viol)} frames still show them')
    return corr, path

G = {}
def _init(W, H, zoom, corr, cals, P, wmt):
    G.update(W=W, H=H, zoom=zoom, corr=corr, cals=cals, P=P, wmt=wmt)
def _work(args):
    i, buf = args; W, H = G['W'], G['H']
    f = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    wm = cv2.resize(G['wmt'][min(i, len(G['wmt'])-1)].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    if G['corr'] is not None:
        M = warp_matrix(W, H, G['zoom'], G['corr'][min(i, len(G['corr'])-1)])
        f = cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)
        wm = cv2.warpAffine(wm, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)   # same framing as the frame
    c = dict(G['cals'][min(i, len(G['cals'])-1)], _wm_t=wm); P = dict(G['P'], dehaze=G['P']['dehaze']*c['dehaze_w'])
    return reef.to_u8(reef.grade(f, c, P)).tobytes()

def main():
    src, out = sys.argv[1], sys.argv[2]
    cfg = dict(zoom=1.14, sigma=4, rot_sigma=5, max_rot=1.2, bad=[], bad_y=None, stabilize=True, crf=15, grade={})
    if len(sys.argv) > 3: cfg.update(json.loads(sys.argv[3]))
    W, H, fps, rate, has_audio = probe(src); P = dict(reef.P0, **VIDEO_LOOK, **cfg['grade'])
    t0 = time.time(); print(f'{W}x{H} @ {fps:g} fps, audio: {has_audio}', flush=True)
    cals, info, wmt = calibrate(src, W, H, fps, P); n = len(cals)
    print(f'calibrated {n} frames ({time.time()-t0:.0f}s); open water in {np.mean(np.array(info["water_frac"])>0.03)*100:.0f}% of frames', flush=True)
    corr = None
    if cfg['stabilize']:
        mot, weak = motion(src, W, H)
        corr, path = stabilize(mot, W, H, fps, cfg)
        np.save(out+'.corr.npy', corr); np.save(out+'.path.npy', path)
        print(f'stabilizer: fallback frames {weak}; max correction x {np.abs(corr[:,0]).max():.1f}px y {np.abs(corr[:,1]).max():.1f}px rot {np.degrees(np.abs(corr[:,2]).max()):.2f} deg; crop {(cfg["zoom"]-1)*100:.0f}% ({time.time()-t0:.0f}s)', flush=True)
    json.dump(dict(cals=cals, info=info, cfg={k:v for k,v in cfg.items()}), open(out+'.json','w'))
    dec = subprocess.Popen(['ffmpeg','-v','quiet','-i',src,'-f','rawvideo','-pix_fmt','rgb24','-'], stdout=subprocess.PIPE)
    amap = ['-i', src, '-map', '0:v', '-map', '1:a', '-c:a', 'copy'] if has_audio else []
    enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',rate,'-i','-']+amap+
        ['-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','slow','-crf',str(cfg['crf']),
         '-profile:v','high','-tune','film','-x264-params','aq-mode=3','-color_primaries','bt709','-color_trc','bt709',
         '-colorspace','bt709','-color_range','tv','-movflags','+faststart',out], stdin=subprocess.PIPE)
    def gen():
        i = 0
        while True:
            b = dec.stdout.read(W*H*3)
            if len(b) < W*H*3: return
            yield i, b; i += 1
    k = 0
    with Pool(4, initializer=_init, initargs=(W, H, cfg['zoom'], corr, cals, P, wmt)) as pool:
        for o in pool.imap(_work, gen(), chunksize=2):
            enc.stdin.write(o); k += 1
            if k % 60 == 0: print(f'  {k}/{n} frames, {time.time()-t0:.0f}s', flush=True)
    enc.stdin.close(); enc.wait(); dec.wait()
    print(f'done: {k} frames in {time.time()-t0:.0f}s')

if __name__ == '__main__': main()
