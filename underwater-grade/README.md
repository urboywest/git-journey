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

## Sound (`sound.py`)
Builds a documentary-style soundtrack from the clip's own audio:
- tracks the diver's exhales and triggers physically-modelled bubbles (Minnaert resonance) in sync
- low ocean ambience bed, cleaned original audio underneath
- original ambient score (D major / Lydian pads + bell motif), synthetic hall reverb
```
python3 sound.py input.mp4 out_dir/     # writes mix_score.wav, mix_natural.wav + stems
```
Master to -16 LUFS with ffmpeg `loudnorm` (two-pass) and mux with `-c:v copy`.
Chord and bell timings in `sound.py` are set for this clip; adjust them for new footage.

## Stabilization (`stabilize.py`)
Feature tracking (contrast-boosted for murky water) + RANSAC to ignore moving divers/particles,
then a bounded smooth camera path: removes hand shake (>~1.5 Hz) and roll, keeps deliberate pans,
never exceeds the crop margin (no black edges).
```
python3 stabilize.py graded.mp4 stabilized.mp4 '{"zoom":1.14,"sigma":4}'
```
`zoom` is the crop (1.14 = 14%): more crop = steadier but softer. Audio is passed through untouched.

## Notes
- `render.py` assumes 1280x720 @ 60fps; change `W, H, FPS` at the top for other sources.
- Tuned for one clip. Expect to adjust `sand_raw`, `mR/mG/mB` and `black_cap` for different water/cameras.
