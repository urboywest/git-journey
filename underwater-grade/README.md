# underwater-grade

Color-grades green/murky underwater phone and action-cam footage and photos.
Requires `ffmpeg` on PATH.

## v2: `reef.py`, self-calibrating, for photos and video
Each image or frame measures itself, so no per-clip tuning is needed. In order, it:
1. Removes the water veil in raw linear light. The veil color comes from the open water in the shot.
2. Rebuilds red from green.
3. White-balances on the bright seafloor.
4. Turns open water a clean ocean blue.
5. Adds a selective chroma boost for coral, sponge and fish hues ("reef pop").

Safeguards against the usual failures of automatic underwater correction:
- Open water vs. sand: water must have open water above it, and bright sand still shows red and texture
  (water has neither), so sunlit sand doesn't turn into blue patches.
- Haze removal skips bright, close sand (surviving red means a short water path). Otherwise it strips
  the blue and leaves orange blotches.
- Where the camera blew out green, highlights can only go wrong toward pink, lavender or blue-violet. Those pixels take
  their color from nearby unclipped sand.
```
pip install -r requirements.txt
python3 grade_photos.py out/ dive1/*.jpg                 # one call per dive: the set shares a color baseline
python3 grade_video.py clip.mov clip_graded.mp4          # grade + stabilize, audio copied untouched
python3 grade_video.py clip.mov out.mp4 '{"stabilize": false}'
python3 grade_video.py clip.mov out.mp4 '{"bad": [[166,183]], "bad_y": 1008}'   # keep corrupt rows out of frame
```
Video: the calibration is computed per frame, then smoothed over time, so there's no pumping or flicker.
Any resolution and frame rate work. Speed is about 1 s per 1080p frame on 4 cores.

Video uses its own look (`VIDEO_LOOK` in `grade_video.py`). A fully neutral grade looks fine on a still
but strange in motion: rock goes bleached gray and the water looks like a painted backdrop. So video:
- is a little darker (`exposure`),
- tints distant haze to match the graded water, so the reef fades into the blue instead of ending at a hard line (`veil_tint`),
- adds cool shadows and warm highlights (`split_c`),
- uses softer sharpening,
- grades open water as a gradient instead of one flat color: lighter and a little more cyan toward the surface,
  deeper at the reef line. The gradient is measured from the reef line, so it follows camera tilts (`wg_dL`, `wg_dh`).
  This matters most when the camera blew the water out to pure cyan: there's no water detail left to keep, and a flat fill
  looks like a painted wall.

It also rebuilds blown-out green from the blue that survived there (`hl_rec`), using the green/blue
ratio of the same surface just outside the blown area. Without this, a blown-out yellow coral comes out
with flat gray blotches. Areas where blue is blown out too, and open water, are left alone. Spots
where both green and blue are blown out have no color left at all; they're lifted to the brightness and color of the lit
sand around them (`hl_fill`), so they don't show up as gray holes.
Video decides "open water vs. distant hazy reef" over neighboring frames (about 0.1 s), then snaps the result to
each frame's own edges. That's a close call that can flip from frame to frame, and because the water is graded
deeper than the haze, a flip shows up as a pulse.
Any of these can be overridden: `'{"grade": {"exposure": 1.0}}'`.

What it can't do: when the camera recorded no red at all (common past ~10 m), red is rebuilt from green.
The result is plausible, not measured. Reds and oranges pop most in close-ups, where real red survived.

## v1 (the scripts below): hand-tuned for one 720p clip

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
