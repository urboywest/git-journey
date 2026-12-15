import subprocess, numpy as np, sys, importlib.util, json, time
from multiprocessing import Pool
GRADE, SRC, PARAMS, OUT = sys.argv[1:5]
OVER = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
W, H, FPS = 1280, 720, 60
def init():
    global g, P, prm
    spec = importlib.util.spec_from_file_location('grade', GRADE); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    P = dict(g.DEFAULT); P.update(OVER); prm = np.load(PARAMS)
def work(args):
    i, buf = args
    f = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    o = g.grade(f, P, ref=prm['refs_s'][i], black=prm['blks_s'][i])
    return g.to_u8(o).tobytes()
def frames(pipe):
    i = 0
    while True:
        b = pipe.read(W*H*3)
        if len(b) < W*H*3: return
        yield i, b; i += 1
if __name__ == '__main__':
    dec = subprocess.Popen(['ffmpeg','-v','error','-i',SRC,'-f','rawvideo','-pix_fmt','rgb24','-'], stdout=subprocess.PIPE)
    enc = subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r',str(FPS),'-i','-',
        '-i',SRC,'-map','0:v','-map','1:a','-c:a','copy',
        '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
        '-c:v','libx264','-preset','slow','-crf','14','-profile:v','high','-tune','film','-x264-params','aq-mode=3',
        '-color_primaries','bt709','-color_trc','bt709','-colorspace','bt709','-color_range','tv',
        '-movflags','+faststart', OUT], stdin=subprocess.PIPE)
    t0 = time.time(); n = 0
    with Pool(4, initializer=init) as pool:
        for out in pool.imap(work, frames(dec.stdout), chunksize=4):
            enc.stdin.write(out); n += 1
            if n % 300 == 0: print(f'{n}/2130 frames  {time.time()-t0:.0f}s elapsed', flush=True)
    enc.stdin.close(); enc.wait(); dec.wait()
    print(f'done: {n} frames in {time.time()-t0:.0f}s')
