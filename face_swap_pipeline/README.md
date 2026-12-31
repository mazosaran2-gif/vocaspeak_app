# Face Swap Pipeline

A complete Python pipeline using **InsightFace (`buffalo_l` + `inswapper_128.onnx`)**, LAB lighting/color matching, soft-feathered masks, temporal smoothing, optional **GFPGAN** restoration, a subtle disclosure watermark, and **FFmpeg** H.264 encoding with original audio preserved.

## 1. Install Prerequisites

### FFmpeg
Install FFmpeg so `ffmpeg` and `ffprobe` are on your `PATH`:
- Windows (winget): `winget install Gyan.FFmpeg`
- Verify: `ffmpeg -version` and `ffprobe -version`

### Python Environment
On Windows where `pip.exe` may be blocked by Application Control, invoke pip via `python -m pip`:

```powershell
python -m pip install --upgrade pip
python -m pip install -r "d:\mobile app\face_swap_pipeline\requirements.txt"
```

If you have an **NVIDIA GPU**, replace `onnxruntime` with `onnxruntime-gpu`:
```powershell
python -m pip uninstall -y onnxruntime
python -m pip install onnxruntime-gpu
```

If you want optional **GFPGAN** face restoration (sharper eyes and skin texture):
```powershell
python -m pip install torch torchvision gfpgan
```

## 2. Download Model Weights
- **Required**: `inswapper_128.onnx` (InsightFace face-swap model) — place it at e.g. `models\inswapper_128.onnx`.
- **Optional**: `GFPGANv1.4.pth` — place it at e.g. `models\GFPGANv1.4.pth`.

`buffalo_l` detection weights are downloaded automatically by InsightFace on first run.

## 3. Run on Your Video

```powershell
python "d:\mobile app\face_swap_pipeline\face_swap.py" `
  --source "C:\Users\Admin\.gemini\antigravity\brain\39750a0a-399a-46f8-b564-85d2a804b3f4\.user_uploaded\media_1798625043285_f4841ff9.mp4" `
  --reference "C:\Users\Admin\.gemini\antigravity\brain\39750a0a-399a-46f8-b564-85d2a804b3f4\.user_uploaded\media_1798625062511_3fe70391.jpg" `
  --model "models\inswapper_128.onnx" `
  --output "d:\mobile app\face_swap_pipeline\output_swapped.mp4" `
  --upscale 1080p `
  --crf 16 `
  --disclosure "Face digitally altered"
```

Add `--gfpgan-model "models\GFPGANv1.4.pth" --enhance-weight 0.45` if you installed GFPGAN.

## Notes Specific to This Source Video
- Source resolution is **576×1280** (vertical portrait), **28.37 fps**, **1,125 frames**, **39.65s**, `h264`.
- The video is a **screen recording** with a phone status bar at the top and social-app UI chrome (including a tiny profile avatar in the bottom-left corner). The script automatically ignores detections inside those UI zones without cropping the video.
- Several scenes show the subject in side profile or partially occluded (e.g., behind a raised arm or red paper curtain). Lower `--min-score` cautiously (e.g. `0.35`) only if valid profile frames are being skipped; keeping it around `0.45` prevents artifacts on occluded frames.
- `--upscale 1080p` uses Lanczos scaling to preserve aspect ratio without cropping. Keep `--upscale none` to stay at native `576×1280`.
