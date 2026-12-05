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

## Setup (macOS)
1. **Install the virtual camera driver (one time).**
   ```
   brew install --cask obs
   open -a OBS
   ```
   - In OBS, skip the setup wizard, then click **Start Virtual Camera** (bottom right).
   - macOS shows "System Extension Blocked". Go to **System Settings → Privacy & Security**,
     scroll down, click **Allow** next to OBS, and enter your password.
   - Click **Start Virtual Camera** again to confirm it works. Then click **Stop Virtual Camera**
     and **quit OBS (⌘Q)**. camlive needs the virtual camera to itself.
   - Restart the Mac if macOS asks you to.
   - Check it: `systemextensionsctl list | grep -i obs` should show `[activated enabled]`.
2. `./setup.sh` (needs Python 3.10–3.12; creates `.venv` and downloads the MediaPipe models).
3. `./run.sh`. The first time, macOS asks to give your terminal **Camera** access. Allow it and re-run.

Windows: install OBS 30+, click Start Virtual Camera once, then stop it.
Linux: `sudo modprobe v4l2loopback`.

## Usage
1. Run `./run.sh`. A preview window opens, and so does the control panel at http://127.0.0.1:8765.
   The panel's status line should read `virtual camera: OBS Virtual Camera`.
2. Choose the camera in your meeting app:
   - **Google Meet:** **refresh the Meet tab first (⌘R)**. Chrome only lists cameras that existed
     when the page loaded. Then go to *⋮ → Settings → Video → Camera → "OBS Virtual Camera"*.
   - **Zoom:** *Settings → Video → Camera → "OBS Virtual Camera"*.
3. Change the sliders. The meeting sees the change right away.
4. Press `q` in the preview window (or Ctrl-C in the terminal) to quit.

Options: `--camera 1` (another webcam), `--width/--height/--fps`, `--no-preview`,
`--input-video file.mp4` (test without a webcam), `--no-virtualcam`.

## Troubleshooting
| Symptom | Fix |
|---|---|
| Panel says `virtual camera: NOT AVAILABLE` | The OBS driver is not installed or not approved. Redo setup step 1, then restart camlive. |
| Meet/Zoom has no "OBS Virtual Camera" option | Refresh the Meet tab, or restart Zoom. Confirm the extension with `systemextensionsctl list`. |
| Meet shows a black screen or the OBS logo | camlive is not running, or OBS itself is running its virtual camera. Quit OBS, start `./run.sh`, then rejoin or refresh. |
| `could not read from camera` | Give your terminal Camera access in *System Settings → Privacy & Security → Camera*, then re-run. Use `--camera 1` if you have several webcams. |
| Low FPS | Turn off effects you don't need (each needs model inference), or run with `--width 960 --height 540`. |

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
