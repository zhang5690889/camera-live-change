# camlive — live camera tweaks for Zoom, Google Meet, Teams…

camlive reads your real webcam, applies effects in real time, and publishes the result as a
**virtual camera**. In your meeting app you pick that virtual camera instead of your webcam.

```
webcam ──► MediaPipe (face mesh + hair/skin segmentation) ──► effects ──► virtual camera ──► Zoom / Meet
                                                              ▲
                                     web control panel (http://127.0.0.1:8765)
```

## Effects
| Effect | What it does |
|---|---|
| **Eye gaze** | Moves the irises inside the eye. "Look at camera" centres them (eye-contact correction); sliders point the gaze left/right/up/down. |
| **Skin tone** | Moves skin toward a preset tone (porcelain → deep) in LAB space, keeping texture. Optional smoothing. |
| **Hair color** | Recolors segmented hair (black, brown, blonde, red, silver, blue, pink, green). |
| **Hair volume** | Warps the hair region outward (fuller) or inward (slimmer). The face itself is not warped. |
| **Background blur**, **mirror** | Extra options. |

## Setup (macOS, works on Linux/Windows too)
1. **Install a virtual camera driver.** On macOS and Windows, install [OBS Studio](https://obsproject.com) 30+,
   open it once, click **Start Virtual Camera**, approve the system extension in
   *System Settings → Privacy & Security*, then stop it and quit OBS. (Linux: `sudo modprobe v4l2loopback`.)
2. `./setup.sh` (needs Python 3.10–3.12).
3. `./run.sh`. The first time, macOS asks to give your terminal **Camera** access. Allow it and re-run.

## Usage
1. Run `./run.sh`. A preview window opens, and so does the control panel at http://127.0.0.1:8765.
2. In Zoom: *Settings → Video → Camera → "OBS Virtual Camera"*. In Google Meet: *⋮ → Settings → Video → Camera → "OBS Virtual Camera"*.
3. Change the sliders. The meeting sees the change right away.

Options: `--camera 1` (another webcam), `--width/--height/--fps`, `--no-preview`,
`--input-video file.mp4` (test without a webcam), `--no-virtualcam`.

## Tests
```
.venv/bin/python -m pytest -q
```
Unit tests cover each effect on synthetic frames. Integration tests run the real models on a
public MediaPipe sample portrait and check the HTTP control API.

## Limitations
- Gaze redirection is a geometric iris warp, not a neural re-render. It looks best with small
  offsets and good lighting.
- "Hair style" means color plus volume. It cannot swap you to a totally different haircut.
- Everything runs locally on the CPU, at about 30 fps for 720p on Apple Silicon.
