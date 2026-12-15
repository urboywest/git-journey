"""Sound design for the graded dive clip: synced bubbles + ocean bed + cleaned original + original score."""
import numpy as np, subprocess, sys
from scipy import signal
SR = 48000
rng = np.random.default_rng(42)
src, outdir = sys.argv[1], sys.argv[2]

def load(path):
    raw = subprocess.run(['ffmpeg','-v','error','-i',path,'-map','0:a','-f','f32le','-ac','2','-ar',str(SR),'-'], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()
def save(path, x):
    subprocess.run(['ffmpeg','-v','error','-y','-f','f32le','-ar',str(SR),'-ac','2','-i','-',path], input=x.astype(np.float32).tobytes(), check=True)
def sos(kind, f, order=4): return signal.butter(order, f, btype=kind, fs=SR, output='sos')
def filt(s, x): return signal.sosfiltfilt(s, x, axis=0)
def db(x): return 10**(x/20)

orig = load(src)
N = int(35.5*SR)                      # match video length exactly
orig = np.pad(orig, ((0, max(0, N-len(orig))), (0, 0)))[:N]
t = np.arange(N)/SR

# ---------------------------------------------------------------- 1. exhale envelope from the real audio
band = filt(sos('bandpass', [900, 2500]), orig.mean(1))
env = filt(sos('lowpass', 6, 2), np.abs(band))
lo, hi = np.percentile(env, 30), np.percentile(env, 99)
act = np.clip((env-lo)/(hi-lo), 0, 1)**1.3          # 0..1 exhale activity, follows the diver's breathing

# ---------------------------------------------------------------- 2. physically-modelled bubbles (Minnaert resonance, rising pitch, exp decay)
def bubble(f0, amp, pan, start, out):
    tau = np.clip(14.0/f0 + rng.uniform(0.004, 0.02), 0.006, 0.06)   # decay
    L = int(tau*6*SR); tt = np.arange(L)/SR
    xi = rng.uniform(0.08, 0.35)                                      # pitch glide as bubble rises
    ph = 2*np.pi*f0*(tt + xi*tt*tt/(2*tau))
    w = np.sin(ph)*np.exp(-tt/tau)*(1-np.exp(-tt/0.0006))             # soft onset (no click)
    e = min(N, start+L); w = w[:e-start]*amp
    out[start:e, 0] += w*np.sqrt(0.5*(1-pan)); out[start:e, 1] += w*np.sqrt(0.5*(1+pan))
bub = np.zeros((N, 2))
rate = 4 + 110*act                                   # bubbles/second: sparse background, dense on exhales
cum = np.cumsum(rate)/SR; k = 0.0; n_b = 0
while True:
    k += rng.exponential(1.0)
    i = np.searchsorted(cum, k)
    if i >= N: break
    big = rng.random() < 0.25
    f0 = np.exp(rng.uniform(np.log(180), np.log(700))) if big else np.exp(rng.uniform(np.log(500), np.log(2400)))
    amp = (1.0 if big else 0.45)*rng.uniform(0.3, 1.0)*(0.35+0.65*act[i])*(700/f0)**0.35
    bubble(f0, amp, rng.uniform(-0.55, 0.55), i, bub); n_b += 1
bub = filt(sos('lowpass', 5500), bub)
print('bubbles synthesized:', n_b)

# ---------------------------------------------------------------- 3. ocean bed: deep, slowly breathing rumble (decorrelated stereo)
def brown(n):
    w = rng.standard_normal(n); b = np.cumsum(w); b -= filt(sos('lowpass', 2, 2), b); return b/np.abs(b).max()
bed = np.stack([brown(N), brown(N)], 1)
bed = filt(sos('bandpass', [45, 300], 2), bed)
swell = 0.65 + 0.35*np.sin(2*np.pi*0.06*t + 0.7)*np.sin(2*np.pi*0.023*t + 2.1)
bed *= swell[:, None]
hiss = filt(sos('bandpass', [2500, 7000], 2), rng.standard_normal((N, 2)))  # faint particle shimmer
bed = bed/np.sqrt((bed**2).mean()) + 0.035*hiss/np.sqrt((hiss**2).mean())

# ---------------------------------------------------------------- 4. original audio, cleaned: keep body/thumps, tame the harsh 1-2.5k band
clean = filt(sos('highpass', 90, 2), orig)
b_, a_ = signal.iirpeak(1600, 0.9, fs=SR)                          # isolate the harsh band...
harsh = signal.filtfilt(b_, a_, clean, axis=0)
clean = clean - 0.75*harsh                                           # ...and pull it down ~-12 dB
clean = filt(sos('lowpass', 4000, 2), clean)

# ---------------------------------------------------------------- 5. original score
def midi(n): return 440*2**((n-69)/12)
def pad_voice(freq, dur, att=2.8, rel=3.2, bright=1.4):
    L = int(dur*SR); tt = np.arange(L)/SR; x = np.zeros((L, 2))
    for det, pan in [(-6, -0.6), (0, 0.0), (6, 0.6)]:                 # three detuned layers (cents) = ensemble width
        f = freq*2**(det/1200)
        vib = 1 + 0.0018*np.sin(2*np.pi*rng.uniform(4.2, 5.4)*tt + rng.uniform(0, 6))
        ph = 2*np.pi*f*np.cumsum(vib)/SR + rng.uniform(0, 6)
        s = np.zeros(L)
        for h in range(1, 14):
            if f*h > 7000: break
            s += np.sin(h*ph)/h**bright                                 # string-like, rolled-off harmonics
        x[:, 0] += s*np.sqrt(0.5*(1-pan)); x[:, 1] += s*np.sqrt(0.5*(1+pan))
    e = np.minimum(1, tt/att)**2 * np.minimum(1, np.maximum(0, (dur-tt)/rel))
    return x*e[:, None]
def bell(freq, dur=4.5):
    L = int(dur*SR); tt = np.arange(L)/SR
    parts = [(1, 1.0, 2.2), (2.0, 0.35, 1.2), (3.01, 0.18, 0.7), (4.16, 0.10, 0.45), (5.43, 0.05, 0.3)]
    s = sum(a*np.sin(2*np.pi*freq*r*tt)*np.exp(-tt/d) for r, a, d in parts)*(1-np.exp(-tt/0.003))
    return s
score = np.zeros((N+SR*6, 2))
#            start  dur   bass  chord tones (MIDI)                 -> D major / Lydian colour, "sense of wonder"
chords = [(0.0, 10.5, 38, [57, 62, 66, 73, 76]),    # Dmaj9
          (8.5, 10.5, 35, [54, 59, 62, 69, 73]),    # Bm9
          (17.0, 10.5, 31, [50, 59, 66, 69, 73]),   # Gmaj9(#11 colour from C#)
          (25.5, 12.0, 38, [57, 62, 64, 66, 69, 76])]  # D6/9 resolve (fish moment, ending)
for st, dur, bass, notes in chords:
    i0 = int(st*SR); chunk = sum(pad_voice(midi(n), dur)*(0.5 if n > 70 else 1.0) for n in notes)
    sub = np.sin(2*np.pi*midi(bass)*np.arange(int(dur*SR))/SR); se = np.minimum(1, np.arange(len(sub))/SR/3)**2*np.minimum(1, (dur-np.arange(len(sub))/SR)/3.5).clip(0)
    chunk += 0.9*(sub*se)[:, None]
    score[i0:i0+len(chunk)] += chunk
# bells: sparse motif on chord changes + phrase as the snapper appears (~26.6 s)
for tb, n, a, p in [(1.2, 78, .5, .3), (9.3, 74, .45, -.3), (17.8, 81, .4, .2), (19.6, 78, .3, -.2),
                    (26.6, 81, .55, .25), (27.4, 78, .45, -.15), (28.2, 76, .45, .1), (29.6, 74, .5, -.25), (32.5, 69, .35, 0)]:
    b = bell(midi(n))*a; i0 = int(tb*SR); e = min(len(score), i0+len(b))
    score[i0:e, 0] += b[:e-i0]*np.sqrt(0.5*(1-p)); score[i0:e, 1] += b[:e-i0]*np.sqrt(0.5*(1+p))
score = score[:N]
fade = np.minimum(1, t/2.5) * np.minimum(1, (35.5-t)/4.0)
score *= fade[:, None]

# ---------------------------------------------------------------- 6. reverb (synthetic stereo hall IR, convolution)
def reverb(x, rt=3.2, wet=0.35, pre=0.025):
    L = int(rt*1.3*SR); tt = np.arange(L)/SR
    ir = rng.standard_normal((L, 2))*np.exp(-6.9*tt/rt)[:, None]
    ir = filt(sos('lowpass', 6000, 2), ir); ir[:int(pre*SR)] = 0; ir /= np.sqrt((ir**2).sum(0))
    y = np.stack([signal.fftconvolve(x[:, c], ir[:, c])[:len(x)] for c in range(2)], 1)
    return (1-wet)*x + wet*y/np.sqrt((y**2).mean()+1e-12)*np.sqrt((x**2).mean()+1e-12)
score = reverb(score, 3.6, 0.45)
bub = reverb(bub, 1.1, 0.25, 0.01)                                   # small "underwater room" for bubbles

# ---------------------------------------------------------------- 7. mix (relative levels by RMS)
def norm(x): return x/np.sqrt((x**2).mean()+1e-12)
natural = norm(bub)*db(-6) + norm(bed)*db(-21) + norm(clean)*db(-16)
mix_score = natural + norm(score)*db(-5.5)
nat_only = natural
hp = sos('highpass', 32, 4)
mix_score = filt(hp, mix_score); nat_only = filt(hp, nat_only)
def bands(x, name):
    f, P = signal.welch(x.mean(1), SR, nperseg=8192); tot = P.sum()
    print(name.ljust(12), '  '.join('%s %4.1f%%' % (lab, 100*P[(f>=a)&(f<b)].sum()/tot) for lab, a, b in [('<60',0,60),('60-150',60,150),('150-2k',150,2000),('2k-8k',2000,8000),('>8k',8000,24000)]))
bands(mix_score, 'mix_score'); bands(nat_only, 'natural')
for name, x in [('mix_score', mix_score), ('mix_natural', nat_only), ('stem_score', norm(score)*db(-5.5)), ('stem_bubbles', norm(bub)*db(-6))]:
    x = x/np.abs(x).max()*0.7
    save(f'{outdir}/{name}.wav', x)
print('wrote stems & mixes')
