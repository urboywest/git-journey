# underwater-grade

Color-grades green/murky underwater phone and action-cam footage (built for a 720p60 dive clip).
Requires `ffmpeg` on PATH.

## What it does
- Rebuilds the missing red channel from green, white-balances on sand
- Removes veil/haze with a soft black point, applies a filmic tone curve in OKLab
- Pulls water hues toward one consistent teal-blue
- Repairs clipped highlights (bubbles, glare, bright sand) so they don't go pink
- Smooths all per-frame parameters over time (no flicker), keeps original audio

## Usage
```
pip install -r requirements.txt
python3 analyze.py grade.py input.mp4 params.npz    # per-frame analysis, ~40s
python3 render.py grade.py input.mp4 params.npz out.mp4   # ~4 min for 35s of 720p60 on 4 cores
```
Tune the look via `DEFAULT` in `grade.py` (or pass a JSON override as the last argument).

## Notes
- `render.py` assumes 1280x720 @ 60fps; change `W, H, FPS` at the top for other sources.
- Tuned for one clip. Expect to adjust `sand_raw`, `mR/mG/mB` and `black_cap` for different water/cameras.
