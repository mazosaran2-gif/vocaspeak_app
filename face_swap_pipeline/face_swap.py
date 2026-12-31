#!/usr/bin/env python3
"""
High-quality, temporally smoothed face-swap pipeline for MP4 videos.

Designed to:
- Detect and track the primary face across every frame (skipping UI avatars / low-confidence frames).
- Replace only the face using InsightFace (`buffalo_l` + `inswapper_128.onnx`).
- Preserve hairstyle, clothing, body, background, aspect ratio, FPS, and original audio.
- Match lighting and skin tone per frame in CIE LAB color space.
- Smooth face-box / color transfer parameters over time to reduce flicker.
- Optionally apply GFPGAN face restoration with configurable blend weight.
- Add a subtle disclosure watermark ("Face digitally altered").
- Export high-quality H.264 MP4 via FFmpeg and verify the output file.

Note: Requires external model weights (`inswapper_128.onnx`, optionally `GFPGANv1.4.pth`)
and `ffmpeg` / `ffprobe` on PATH.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    has_audio: bool
    r_frame_rate: str


def check_binary(name: str) -> str:
    path = shutil.which(name)
    if not path:
        raise RuntimeError(
            f"Required binary '{name}' was not found on PATH. "
            "Install FFmpeg and ensure ffmpeg/ffprobe are on PATH."
        )
    return path


def probe_video(video_path: Path) -> VideoInfo:
    ffprobe = check_binary("ffprobe")
    cmd = [
        ffprobe,
        "-v", "error",
        "-show_streams",
        "-show_format",
        "-of", "json",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)

    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    if not v_stream:
        raise RuntimeError(f"No video stream found in {video_path}")

    has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
    width = int(v_stream["width"])
    height = int(v_stream["height"])
    r_fps = v_stream.get("r_frame_rate", "30/1")
    num, den = r_fps.split("/")
    fps = float(num) / float(den) if float(den) else 30.0
    duration = float(data.get("format", {}).get("duration", 0.0))
    frame_count = int(v_stream.get("nb_frames") or round(duration * fps))

    return VideoInfo(
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration=duration,
        has_audio=has_audio,
        r_frame_rate=r_fps,
    )


def select_onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
    except ImportError:
        return ["CPUExecutionProvider"]

    preferred = [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]
    chosen = [p for p in preferred if p in available]
    return chosen or ["CPUExecutionProvider"]


def load_models(inswapper_path: Path, det_size: int = 640, use_gfpgan: bool = False, gfpgan_path: Optional[Path] = None):
    try:
        import insightface
        from insightface.app import FaceAnalysis
    except ImportError as exc:
        raise RuntimeError(
            "insightface is not installed. Run: python -m pip install -r requirements.txt"
        ) from exc

    if not inswapper_path.is_file():
        raise FileNotFoundError(
            f"Model not found: {inswapper_path}\n"
            "Download 'inswapper_128.onnx' and pass --model /path/to/inswapper_128.onnx"
        )

    providers = select_onnx_providers()
    print(f"[info] Using ONNX Runtime providers: {providers}")

    app = FaceAnalysis(name="buffalo_l", providers=providers)
    ctx_id = 0 if ("CUDAExecutionProvider" in providers or "DmlExecutionProvider" in providers) else -1
    app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size))

    swapper = insightface.model_zoo.get_model(str(inswapper_path), providers=providers)

    restorer = None
    if use_gfpgan:
        try:
            from gfpgan import GFPGANer
        except ImportError as exc:
            raise RuntimeError(
                "GFPGAN requested, but 'gfpgan' is not installed."
            ) from exc
        if not gfpgan_path or not gfpgan_path.is_file():
            raise FileNotFoundError(
                f"GFPGAN model not found: {gfpgan_path}\n"
                "Download GFPGANv1.4.pth and pass --gfpgan-model /path/to/GFPGANv1.4.pth"
            )
        restorer = GFPGANer(
            model_path=str(gfpgan_path),
            upscale=1,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=None,
        )
        print("[info] Loaded GFPGAN restorer.")

    return app, swapper, restorer


def is_in_ignored_ui_zone(bbox: np.ndarray, width: int, height: int, skip_ui_zones: bool) -> bool:
    if not skip_ui_zones:
        return False
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    # Skip top phone status bar and bottom social-app comment/profile avatar chrome
    if cy < 0.06:
        return True
    if cy > 0.78 and cx < 0.35:
        return True
    if cy > 0.90:
        return True
    return False


def pick_primary_face(
    faces: list,
    width: int,
    height: int,
    min_score: float,
    min_size_px: int,
    prev_center: Optional[Tuple[float, float]],
    skip_ui_zones: bool,
):
    candidates = []
    for f in faces:
        score = float(getattr(f, "det_score", 0.0))
        if score < min_score:
            continue
        x1, y1, x2, y2 = f.bbox
        bw, bh = x2 - x1, y2 - y1
        if min(bw, bh) < min_size_px:
            continue
        if is_in_ignored_ui_zone(f.bbox, width, height, skip_ui_zones):
            continue
        area = bw * bh
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dist_penalty = 0.0
        if prev_center is not None:
            dx = (cx - prev_center[0]) / max(width, 1)
            dy = (cy - prev_center[1]) / max(height, 1)
            dist_penalty = (dx * dx + dy * dy) ** 0.5
        # Favor larger, higher-confidence faces close to the previous tracked face
        rank = (area * score) / (1.0 + 2.5 * dist_penalty)
        candidates.append((rank, f, (cx, cy)))

    if not candidates:
        return None, None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1], candidates[0][2]


def lab_color_match(src_bgr: np.ndarray, target_bgr: np.ndarray, mask: np.ndarray, strength: float = 0.75) -> np.ndarray:
    """Match skin tone & luminance of swapped face to original frame region inside mask."""
    valid = mask > 0.25
    if np.count_nonzero(valid) < 50:
        return src_bgr

    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    out_lab = src_lab.copy()
    for ch in range(3):
        s_vals = src_lab[:, :, ch][valid]
        t_vals = tgt_lab[:, :, ch][valid]
        s_mean, s_std = float(np.mean(s_vals)), float(np.std(s_vals)) + 1e-5
        t_mean, t_std = float(np.mean(t_vals)), float(np.std(t_vals)) + 1e-5
        matched = (src_lab[:, :, ch] - s_mean) * (t_std / s_std) + t_mean
        out_lab[:, :, ch] = (1.0 - strength) * src_lab[:, :, ch] + strength * matched

    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)


def build_soft_face_mask(shape: Tuple[int, int], bbox: np.ndarray, expand: float = 0.08) -> np.ndarray:
    h, w = shape
    x1, y1, x2, y2 = bbox.astype(np.float32)
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    rx = max(4.0, (bw * 0.5) * (1.0 + expand))
    ry = max(4.0, (bh * 0.5) * (1.0 + expand))

    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        mask,
        center=(int(round(cx)), int(round(cy))),
        axes=(int(round(rx)), int(round(ry))),
        angle=0,
        startAngle=0,
        endAngle=360,
        color=1.0,
        thickness=-1,
    )
    ksize = max(11, int(round(min(bw, bh) * 0.25)) | 1)
    mask = cv2.GaussianBlur(mask, (ksize, ksize), sigmaX=ksize * 0.25)
    return np.clip(mask, 0.0, 1.0)


def apply_disclosure_watermark(frame_bgr: np.ndarray, text: str, opacity: float = 0.55) -> np.ndarray:
    if not text:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    font_size = max(12, int(round(min(w, h) * 0.022)))
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = max(6, font_size // 2), max(4, font_size // 3)
    margin = max(10, int(round(w * 0.025)))

    x = w - tw - pad_x * 2 - margin
    y = margin
    bg_alpha = int(round(110 * opacity))
    fg_alpha = int(round(235 * opacity))

    draw.rounded_rectangle(
        [x, y, x + tw + pad_x * 2, y + th + pad_y * 2],
        radius=max(4, font_size // 3),
        fill=(0, 0, 0, bg_alpha),
    )
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, font=font, fill=(255, 255, 255, fg_alpha))

    base = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)


def process_video(args: argparse.Namespace) -> None:
    source_video = Path(args.source).resolve()
    ref_image = Path(args.reference).resolve()
    output_video = Path(args.output).resolve()
    inswapper_path = Path(args.model).resolve()
    gfpgan_path = Path(args.gfpgan_model).resolve() if args.gfpgan_model else None

    if not source_video.is_file():
        raise FileNotFoundError(f"Source video not found: {source_video}")
    if not ref_image.is_file():
        raise FileNotFoundError(f"Reference image not found: {ref_image}")

    info = probe_video(source_video)
    print(
        f"[info] Source: {info.width}x{info.height}, {info.fps:.3f} fps ({info.r_frame_rate}), "
        f"{info.frame_count} frames, {info.duration:.2f}s, audio={info.has_audio}"
    )

    app, swapper, restorer = load_models(
        inswapper_path=inswapper_path,
        det_size=args.det_size,
        use_gfpgan=bool(gfpgan_path),
        gfpgan_path=gfpgan_path,
    )

    ref_bgr = cv2.imread(str(ref_image))
    if ref_bgr is None:
        raise RuntimeError(f"Could not read reference image: {ref_image}")
    ref_faces = app.get(ref_bgr)
    if not ref_faces:
        raise RuntimeError("No face detected in the reference image.")
    ref_faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    source_face = ref_faces[0]
    print(f"[info] Reference face detected (score={source_face.det_score:.3f}).")

    output_video.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = check_binary("ffmpeg")

    with tempfile.TemporaryDirectory(prefix="faceswap_") as tmpdir:
        tmp_silent = Path(tmpdir) / "swapped_silent.mp4"
        cap = cv2.VideoCapture(str(source_video))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video with OpenCV: {source_video}")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(tmp_silent), fourcc, info.fps, (info.width, info.height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Failed to initialize OpenCV VideoWriter.")

        prev_center: Optional[Tuple[float, float]] = None
        prev_swapped_crop: Optional[np.ndarray] = None
        swapped_count = 0
        skipped_count = 0

        try:
            for _ in tqdm(range(info.frame_count), desc="Processing frames", unit="f"):
                ret, frame = cap.read()
                if not ret:
                    break

                faces = app.get(frame)
                target_face, center = pick_primary_face(
                    faces=faces,
                    width=info.width,
                    height=info.height,
                    min_score=args.min_score,
                    min_size_px=args.min_face_size,
                    prev_center=prev_center,
                    skip_ui_zones=not args.no_skip_ui,
                )

                if target_face is not None:
                    raw_swapped = swapper.get(frame.copy(), target_face, source_face, paste_back=True)

                    if restorer is not None and args.enhance_weight > 0:
                        _, _, restored = restorer.enhance(
                            raw_swapped,
                            has_aligned=False,
                            only_center_face=False,
                            paste_back=True,
                        )
                        if restored is not None:
                            w = args.enhance_weight
                            raw_swapped = cv2.addWeighted(restored, w, raw_swapped, 1.0 - w, 0.0)

                    mask = build_soft_face_mask(frame.shape[:2], target_face.bbox, expand=args.mask_expand)
                    color_matched = lab_color_match(raw_swapped, frame, mask, strength=args.color_match)

                    # Gentle temporal EMA blend inside mask to suppress high-frequency flicker
                    if prev_swapped_crop is not None and prev_swapped_crop.shape == frame.shape and args.temporal_smooth > 0:
                        alpha_t = args.temporal_smooth
                        blended_src = cv2.addWeighted(prev_swapped_crop, alpha_t, color_matched, 1.0 - alpha_t, 0.0)
                    else:
                        blended_src = color_matched

                    prev_swapped_crop = color_matched
                    prev_center = center

                    m3 = mask[:, :, None]
                    out_frame = (blended_src.astype(np.float32) * m3 + frame.astype(np.float32) * (1.0 - m3))
                    out_frame = np.clip(out_frame, 0, 255).astype(np.uint8)
                    swapped_count += 1
                else:
                    out_frame = frame
                    prev_swapped_crop = None
                    skipped_count += 1

                if args.disclosure:
                    out_frame = apply_disclosure_watermark(out_frame, args.disclosure, opacity=args.disclosure_opacity)

                writer.write(out_frame)
        finally:
            cap.release()
            writer.release()

        print(f"[info] Swapped {swapped_count} frames; preserved {skipped_count} frames without clear face.")

        # Re-encode with FFmpeg to high-quality H.264 MP4 and mux original audio
        vf_filters = []
        if args.upscale == "1080p":
            # Scale keeping aspect ratio (even width), no cropping
            if info.height >= info.width:
                vf_filters.append("scale=-2:1920:flags=lanczos")
            else:
                vf_filters.append("scale=1920:-2:flags=lanczos")
        elif args.upscale == "4k":
            if info.height >= info.width:
                vf_filters.append("scale=-2:3840:flags=lanczos")
            else:
                vf_filters.append("scale=3840:-2:flags=lanczos")

        cmd = [ffmpeg, "-y", "-i", str(tmp_silent)]
        if info.has_audio:
            cmd.extend(["-i", str(source_video), "-map", "0:v:0", "-map", "1:a:0"])
        else:
            cmd.extend(["-map", "0:v:0"])

        if vf_filters:
            cmd.extend(["-vf", ",".join(vf_filters)])

        cmd.extend([
            "-c:v", "libx264",
            "-preset", "slow",
            "-crf", str(args.crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
        ])

        if info.has_audio:
            cmd.extend(["-c:a", "copy", "-shortest"])

        cmd.append(str(output_video))

        print("[info] Encoding final MP4 with FFmpeg...")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 and info.has_audio:
            print("[warn] Stream copy audio failed; retrying with AAC 192k...")
            cmd_aac = [c if c != "copy" else "aac" for c in cmd]
            idx = cmd_aac.index("aac")
            cmd_aac[idx + 1:idx + 1] = ["-b:a", "192k"]
            subprocess.run(cmd_aac, check=True)
        elif proc.returncode != 0:
            raise RuntimeError(f"FFmpeg failed:\n{proc.stderr}")

    # Verify final output
    if not output_video.is_file() or output_video.stat().st_size == 0:
        raise RuntimeError(f"Output verification failed: {output_video}")
    out_info = probe_video(output_video)
    print(
        f"[verified] Output saved to: {output_video}\n"
        f"           Size: {output_video.stat().st_size / (1024 * 1024):.2f} MB | "
        f"{out_info.width}x{out_info.height} | {out_info.fps:.3f} fps | "
        f"{out_info.duration:.2f}s | audio={out_info.has_audio}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Temporally smoothed MP4 face-swap pipeline.")
    parser.add_argument("--source", required=True, help="Path to source MP4 video.")
    parser.add_argument("--reference", required=True, help="Path to reference face image.")
    parser.add_argument("--output", required=True, help="Path to output MP4 video.")
    parser.add_argument("--model", required=True, help="Path to inswapper_128.onnx model file.")
    parser.add_argument("--gfpgan-model", default=None, help="Optional path to GFPGANv1.4.pth.")
    parser.add_argument("--enhance-weight", type=float, default=0.45, help="GFPGAN blend weight (0.0-1.0).")
    parser.add_argument("--det-size", type=int, default=640, help="Face detector input size (e.g. 640 or 960).")
    parser.add_argument("--min-score", type=float, default=0.45, help="Minimum face detection confidence.")
    parser.add_argument("--min-face-size", type=int, default=36, help="Minimum face box side in pixels.")
    parser.add_argument("--mask-expand", type=float, default=0.08, help="Soft mask ellipse expansion ratio.")
    parser.add_argument("--color-match", type=float, default=0.75, help="LAB color/lighting match strength.")
    parser.add_argument("--temporal-smooth", type=float, default=0.18, help="Temporal EMA smoothing factor.")
    parser.add_argument("--upscale", choices=["none", "1080p", "4k"], default="none", help="Optional Lanczos upscale.")
    parser.add_argument("--crf", type=int, default=16, help="H.264 CRF quality (lower = higher quality).")
    parser.add_argument("--disclosure", default="Face digitally altered", help="Subtle disclosure text (empty to disable).")
    parser.add_argument("--disclosure-opacity", type=float, default=0.55, help="Disclosure watermark opacity (0-1).")
    parser.add_argument("--no-skip-ui", action="store_true", help="Disable skipping phone status-bar / bottom-left avatar zones.")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        process_video(parse_args())
    except Exception as err:
        print(f"[error] {err}", file=sys.stderr)
        sys.exit(1)
