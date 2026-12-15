"""Grade a set of underwater photos with reef.py.

usage: grade_photos.py OUT_DIR photo1.jpg [photo2.jpg ...] [--json '{"crop_bottom": {"photo3.jpg": 1136}}']

Photos given together are treated as one dive: each photo calibrates itself, then its white balance is
kept within a band around a shared prior (wide for photos with lots of seafloor, narrow for hazy
open-water shots), so a series looks consistent. Run it once per dive.
"""
import sys, os, json, numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import reef

args = sys.argv[1:]; opts = {}
if '--json' in args:
    i = args.index('--json'); opts = json.loads(args[i+1]); args = args[:i] + args[i+2:]
out, files = args[0], args[1:]; os.makedirs(out, exist_ok=True)
crop = opts.get('crop_bottom', {}); P = dict(reef.P0, **opts.get('grade', {}))
ims, cals = {}, {}
for f in files:
    im = np.array(Image.open(f).convert('RGB')); b = os.path.basename(f)
    if b in crop: im = im[:crop[b]]                     # cut away corrupt / unwanted bottom rows
    ims[f] = im; cals[f] = reef.analyze(im, P)
prior = reef.prior_gain(list(cals.values()))
for f in files:
    g = reef.to_u8(reef.grade(ims[f], reef.constrain(cals[f], prior), P))
    dst = os.path.join(out, os.path.splitext(os.path.basename(f))[0] + '_graded.jpg')
    Image.fromarray(g).save(dst, quality=95, subsampling=0, optimize=True); print('wrote', dst)
