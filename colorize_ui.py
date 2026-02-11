"""
Night Vision Video Colorizer + Enhancer — Web UI
==================================================
Specialized for Nest/Ring/security camera IR night vision footage.

Key features:
  - IR pre-processing to normalize night vision frames for better colorization
  - DDColor with temporal consistency
  - Enhancement tools (CLAHE, sharpening, super-res) for identification
  - PearlGAN available as alternative

Launch:  python colorize_ui.py
Opens:   http://127.0.0.1:7865
"""

import os
import sys
import time
import shutil
import subprocess
import threading

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DDCOLOR_ROOT = os.path.join(SCRIPT_DIR, "DDColor")
PEARLGAN_ROOT = os.path.join(SCRIPT_DIR, "PearlGAN")
for p in [SCRIPT_DIR, DDCOLOR_ROOT, PEARLGAN_ROOT]:
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2
import numpy as np
import torch
import gradio as gr
from pathlib import Path

MODEL_CACHE = {}
CANCEL_FLAG = threading.Event()


# ─── Model Loading ────────────────────────────────────────────
def get_ddcolor(model_name="ddcolor_modelscope", input_size=512):
    cache_key = f"ddcolor_{model_name}_{input_size}"
    if cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]
    from huggingface_hub import PyTorchModelHubMixin
    from ddcolor import DDColor, ColorizationPipeline

    class DDColorHF(DDColor, PyTorchModelHubMixin):
        def __init__(self, config=None, **kwargs):
            if isinstance(config, dict):
                kwargs = {**config, **kwargs}
            super().__init__(**kwargs)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    hf_name = model_name if os.path.isdir(model_name) else f"piddnad/{model_name}"
    model = DDColorHF.from_pretrained(hf_name)
    model = model.to(device)
    model.eval()
    colorizer = ColorizationPipeline(model, input_size=input_size, device=device)
    MODEL_CACHE[cache_key] = colorizer
    return colorizer


def get_pearlgan():
    cache_key = "pearlgan_flir"
    if cache_key in MODEL_CACHE:
        return MODEL_CACHE[cache_key]
    from pearlgan_inference import load_pearlgan
    colorizer = load_pearlgan()
    MODEL_CACHE[cache_key] = colorizer
    return colorizer


# ─── IR Pre-Processing ───────────────────────────────────────
def preprocess_ir_frame(frame_bgr, clahe_strength=2.0, denoise_strength=5):
    """
    Pre-process a near-IR night vision frame to look more like standard B&W,
    which dramatically improves DDColor's colorization quality.
    
    Steps:
    1. Convert to grayscale 
    2. Apply CLAHE (adaptive histogram equalization) for better contrast
    3. Light denoising to reduce IR noise
    4. Normalize brightness range
    5. Convert back to 3-channel BGR (fake RGB from gray)
    """
    # Convert to grayscale
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    
    # Apply CLAHE - adaptive contrast enhancement  
    # This brings out detail that IR tends to wash out
    clip_limit = max(1.0, clahe_strength)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Light denoising (preserves edges while reducing IR noise)
    if denoise_strength > 0:
        enhanced = cv2.fastNlMeansDenoising(enhanced, h=denoise_strength, 
                                             templateWindowSize=7, searchWindowSize=21)
    
    # Normalize the brightness range to use full 0-255
    enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
    
    # Convert back to 3-channel (DDColor expects BGR input)
    result = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    
    return result


def enhance_output(frame_bgr, sharpen_amount=0.5, brightness_boost=0):
    """Post-process colorized frame for better identification."""
    result = frame_bgr.copy()
    
    # Sharpening via unsharp mask
    if sharpen_amount > 0:
        gaussian = cv2.GaussianBlur(result, (0, 0), 3)
        result = cv2.addWeighted(result, 1.0 + sharpen_amount, gaussian, -sharpen_amount, 0)
    
    # Brightness boost
    if brightness_boost != 0:
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + brightness_boost, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    
    return result


# ─── Frame Colorization ──────────────────────────────────────
def colorize_frame_smoothed(colorizer, frame_bgr, prev_ab, smooth_factor, 
                             use_ir_preprocess=True, clahe_strength=2.0, 
                             denoise_strength=5, sharpen=0.3, brightness=0,
                             is_pearlgan=False):
    """Colorize one frame with optional IR pre-processing and temporal smoothing."""
    
    # Pre-process for DDColor (not PearlGAN which handles IR natively)
    if use_ir_preprocess and not is_pearlgan:
        processed = preprocess_ir_frame(frame_bgr, clahe_strength, denoise_strength)
    else:
        processed = frame_bgr
    
    # Colorize
    if is_pearlgan:
        colorized = colorizer.colorize(processed)
    else:
        colorized = colorizer.process(processed)
    
    # Temporal smoothing in Lab space
    original_lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    colorized_lab = cv2.cvtColor(colorized, cv2.COLOR_BGR2Lab).astype(np.float32)
    current_ab = colorized_lab[:, :, 1:]
    
    if prev_ab is not None and prev_ab.shape == current_ab.shape:
        smoothed_ab = smooth_factor * prev_ab + (1.0 - smooth_factor) * current_ab
    else:
        smoothed_ab = current_ab
    
    # Use pre-processed lightness (better contrast) + smoothed color
    if use_ir_preprocess and not is_pearlgan:
        enhanced_lab = cv2.cvtColor(processed, cv2.COLOR_BGR2Lab).astype(np.float32)
        output_lab = np.zeros_like(enhanced_lab)
        output_lab[:, :, 0] = enhanced_lab[:, :, 0]  # L from CLAHE-enhanced
    else:
        output_lab = np.zeros_like(original_lab)
        output_lab[:, :, 0] = original_lab[:, :, 0]
    
    output_lab[:, :, 1:] = smoothed_ab
    output_bgr = cv2.cvtColor(output_lab.astype(np.uint8), cv2.COLOR_Lab2BGR)
    
    # Post-processing enhancement
    output_bgr = enhance_output(output_bgr, sharpen, brightness)
    
    return output_bgr, smoothed_ab


# ─── Video Processing ────────────────────────────────────────
def process_video(video_path, model_choice, ddcolor_variant, smooth_factor,
                  input_size, use_ir_preprocess, clahe_strength, denoise_strength,
                  sharpen, brightness, progress=gr.Progress(track_tqdm=False)):
    CANCEL_FLAG.clear()
    if video_path is None:
        raise gr.Error("Please upload a video first!")

    stem = Path(video_path).stem
    output_dir = os.path.join(SCRIPT_DIR, "outputs")
    os.makedirs(output_dir, exist_ok=True)
    
    is_pearlgan = model_choice == "PearlGAN (Thermal IR)"
    tag = "pearlgan" if is_pearlgan else "ddcolor"
    if use_ir_preprocess and not is_pearlgan:
        tag += "_ir"
    output_path = os.path.join(output_dir, f"{stem}_{tag}_colorized.mp4")

    work_dir = os.path.join(output_dir, f"_work_{int(time.time())}")
    colorized_dir = os.path.join(work_dir, "colorized")
    os.makedirs(colorized_dir, exist_ok=True)

    log_lines = []
    def log(msg):
        log_lines.append(msg)
        print(msg)

    try:
        progress(0, desc="Loading model...")
        if is_pearlgan:
            log("Loading PearlGAN...")
            colorizer = get_pearlgan()
        else:
            log(f"Loading DDColor ({ddcolor_variant})...")
            colorizer = get_ddcolor(ddcolor_variant, input_size)
        log("Model loaded!")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise gr.Error(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        log(f"Video: {width}x{height}, {fps:.1f}fps, {total_frames} frames, {total_frames/fps:.1f}s")
        log(f"Model: {'PearlGAN' if is_pearlgan else 'DDColor ' + ddcolor_variant}")
        log(f"IR pre-processing: {'ON' if use_ir_preprocess else 'OFF'}")
        log(f"CLAHE: {clahe_strength}, Denoise: {denoise_strength}, Sharpen: {sharpen}")
        log(f"Temporal smoothing: {smooth_factor:.0%}")

        start_time = time.time()
        frame_idx = 0
        prev_ab = None
        preview_frame = None

        while True:
            if CANCEL_FLAG.is_set():
                log("Cancelled.")
                cap.release()
                return None, None, "\n".join(log_lines)

            ret, frame = cap.read()
            if not ret:
                break

            colorized, prev_ab = colorize_frame_smoothed(
                colorizer, frame, prev_ab, smooth_factor,
                use_ir_preprocess, clahe_strength, denoise_strength,
                sharpen, brightness, is_pearlgan
            )

            frame_path = os.path.join(colorized_dir, f"frame_{frame_idx:06d}.png")
            cv2.imwrite(frame_path, colorized)

            if frame_idx == 0 or frame_idx == total_frames // 3:
                comparison = np.hstack([frame, colorized])
                preview_frame = cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB)

            frame_idx += 1
            elapsed = time.time() - start_time
            fps_proc = frame_idx / elapsed if elapsed > 0 else 0
            eta = (total_frames - frame_idx) / fps_proc if fps_proc > 0 else 0

            if frame_idx % 10 == 0:
                progress(frame_idx / total_frames,
                         desc=f"Frame {frame_idx}/{total_frames} | {fps_proc:.1f} fps | ETA: {eta/60:.1f}min")

        cap.release()
        total_time = time.time() - start_time
        log(f"Done: {frame_idx} frames in {total_time/60:.1f} min ({frame_idx/total_time:.1f} fps)")

        progress(0.95, desc="Assembling video with audio...")
        log("Assembling final video...")

        frame_pattern = os.path.join(colorized_dir, "frame_%06d.png")
        cmd = [
            'ffmpeg', '-y',
            '-framerate', str(fps),
            '-i', frame_pattern,
            '-i', video_path,
            '-c:v', 'libx264', '-preset', 'slow', '-crf', '18',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '192k',
            '-map', '0:v:0', '-map', '1:a:0?',
            '-shortest', output_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            log(f"ffmpeg error: {result.stderr[-300:]}")
            raise gr.Error("ffmpeg failed")

        file_size = os.path.getsize(output_path) / (1024 * 1024)
        log(f"Output: {output_path} ({file_size:.1f} MB)")
        progress(1.0, desc="Done!")
        return output_path, preview_frame, "\n".join(log_lines)

    finally:
        if os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


def cancel_processing():
    CANCEL_FLAG.set()
    return "Cancelling..."


def preview_single_frame(video_path, model_choice, ddcolor_variant, smooth_factor,
                          input_size, use_ir_preprocess, clahe_strength, denoise_strength,
                          sharpen, brightness):
    if video_path is None:
        raise gr.Error("Please upload a video first!")

    is_pearlgan = model_choice == "PearlGAN (Thermal IR)"
    
    if is_pearlgan:
        colorizer = get_pearlgan()
    else:
        colorizer = get_ddcolor(ddcolor_variant, input_size)

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 3)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise gr.Error("Failed to read frame")

    colorized, _ = colorize_frame_smoothed(
        colorizer, frame, None, 0.0,
        use_ir_preprocess, clahe_strength, denoise_strength,
        sharpen, brightness, is_pearlgan
    )

    # Show original | pre-processed | colorized (3-way comparison)
    if use_ir_preprocess and not is_pearlgan:
        preprocessed = preprocess_ir_frame(frame, clahe_strength, denoise_strength)
        comparison = np.hstack([frame, preprocessed, colorized])
    else:
        comparison = np.hstack([frame, colorized])

    return cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB)


def preview_enhance_only(video_path, clahe_strength, denoise_strength, sharpen, brightness):
    """Preview just the enhancement without colorization — faster."""
    if video_path is None:
        raise gr.Error("Please upload a video first!")

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 3)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise gr.Error("Failed to read frame")

    enhanced = preprocess_ir_frame(frame, clahe_strength, denoise_strength)
    enhanced = enhance_output(enhanced, sharpen, brightness)
    
    comparison = np.hstack([frame, enhanced])
    return cv2.cvtColor(comparison, cv2.COLOR_BGR2RGB)


# ─── Gradio UI ───────────────────────────────────────────────
def build_ui():
    theme = gr.themes.Soft(
        primary_hue="blue", secondary_hue="cyan", neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
    )

    css = """
    .main-header { text-align: center; padding: 20px 0 10px 0; }
    .main-header h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-size: 2.2rem; font-weight: 800; margin-bottom: 4px;
    }
    .main-header p { color: #94a3b8; font-size: 0.95rem; }
    .info-box {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155; border-radius: 12px;
        padding: 14px; color: #cbd5e1; font-size: 0.83rem; line-height: 1.6;
    }
    .info-box strong { color: #93c5fd; }
    .info-box .hl { color: #fbbf24; font-weight: 600; }
    """

    with gr.Blocks(theme=theme, css=css, title="Night Vision Colorizer") as app:
        gr.HTML("""
        <div class="main-header">
            <h1>🌙 Night Vision Video Colorizer</h1>
            <p>IR Pre-processing + AI Colorization + Enhancement · For security camera footage</p>
        </div>
        """)

        with gr.Row():
            # ── Left: Controls ──
            with gr.Column(scale=1):
                video_input = gr.Video(label="📹 Input Video", sources=["upload"])

                model_choice = gr.Radio(
                    choices=[
                        "DDColor + IR Pre-processing (Recommended)",
                        "DDColor (No pre-processing)",
                        "PearlGAN (Thermal IR)",
                    ],
                    value="DDColor + IR Pre-processing (Recommended)",
                    label="🤖 Colorization Mode",
                )

                ddcolor_variant = gr.Dropdown(
                    choices=[
                        ("ModelScope (realistic)", "ddcolor_modelscope"),
                        ("Artistic (vibrant)", "ddcolor_artistic"),
                        ("Paper (balanced)", "ddcolor_paper"),
                    ],
                    value="ddcolor_modelscope",
                    label="DDColor Model",
                )

                with gr.Accordion("🔧 IR Enhancement Settings", open=True):
                    clahe_strength = gr.Slider(0.5, 5.0, value=2.5, step=0.5,
                        label="CLAHE Contrast Enhancement",
                        info="Brings out hidden detail. Higher = more contrast")
                    denoise_strength = gr.Slider(0, 15, value=5, step=1,
                        label="Denoise Strength",
                        info="Reduces IR noise grain. 0=off, 5=light, 10=heavy")
                    sharpen = gr.Slider(0.0, 1.5, value=0.4, step=0.1,
                        label="Sharpening",
                        info="Makes edges/details crisper for identification")
                    brightness = gr.Slider(-30, 30, value=5, step=5,
                        label="Brightness Adjustment",
                        info="Boost or reduce brightness of output")

                smooth_slider = gr.Slider(0.0, 0.95, value=0.85, step=0.05,
                    label="🔄 Temporal Smoothing",
                    info="Prevents color flickering between frames. 0.85 recommended.")

                input_size = gr.Slider(256, 1024, value=512, step=128,
                    label="📐 DDColor Resolution")

                with gr.Row():
                    enhance_btn = gr.Button("⚡ Preview Enhancement Only", variant="secondary", size="sm")
                    preview_btn = gr.Button("👁 Preview Colorized", variant="secondary", size="sm")
                with gr.Row():
                    run_btn = gr.Button("🚀 Colorize Full Video", variant="primary", size="lg")
                    cancel_btn = gr.Button("⛔ Cancel", variant="stop", size="sm")

                gr.HTML("""
                <div class="info-box">
                    <span class="hl">🎯 For identifying people in night vision footage:</span><br>
                    1. Start with <b>⚡ Preview Enhancement Only</b> to find the best CLAHE/sharpen settings<br>
                    2. Then <b>👁 Preview Colorized</b> to see the AI colorization result<br>
                    3. The preview shows: Original | Pre-processed | Colorized<br>
                    4. <b>🚀 Colorize Full Video</b> when you're happy with the settings<br><br>
                    <strong>Why IR pre-processing helps:</strong> Night vision cameras use infrared light which 
                    inverts normal brightness relationships. CLAHE normalizes contrast so the AI colorizer 
                    can better recognize skin, clothing, hair etc.
                </div>
                """)

            # ── Right: Output ──
            with gr.Column(scale=1):
                preview_image = gr.Image(label="🖼 Preview", type="numpy")
                video_output = gr.Video(label="🎬 Colorized Video")
                log_output = gr.Textbox(label="📋 Log", lines=8, max_lines=15, interactive=False)

        # ── Helper to determine if IR preprocess is on ──
        def get_ir_flag(model_choice):
            return model_choice == "DDColor + IR Pre-processing (Recommended)"

        # ── Events ──
        enhance_btn.click(
            fn=preview_enhance_only,
            inputs=[video_input, clahe_strength, denoise_strength, sharpen, brightness],
            outputs=[preview_image],
        )

        preview_btn.click(
            fn=lambda vp, mc, dv, sf, isz, cs, ds, sh, br: preview_single_frame(
                vp, mc, dv, sf, isz,
                mc == "DDColor + IR Pre-processing (Recommended)",
                cs, ds, sh, br
            ),
            inputs=[video_input, model_choice, ddcolor_variant, smooth_slider, input_size,
                    clahe_strength, denoise_strength, sharpen, brightness],
            outputs=[preview_image],
        )

        run_btn.click(
            fn=lambda vp, mc, dv, sf, isz, cs, ds, sh, br, prog=gr.Progress(): process_video(
                vp, mc, dv, sf, isz,
                mc == "DDColor + IR Pre-processing (Recommended)",
                cs, ds, sh, br, prog
            ),
            inputs=[video_input, model_choice, ddcolor_variant, smooth_slider, input_size,
                    clahe_strength, denoise_strength, sharpen, brightness],
            outputs=[video_output, preview_image, log_output],
        )

        cancel_btn.click(fn=cancel_processing, outputs=[log_output])

    return app


if __name__ == "__main__":
    print("Starting Night Vision Video Colorizer...")
    print("=" * 50)
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  GPU: {gpu} ({vram:.1f} GB VRAM)")
    print(f"  Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print("=" * 50)

    app = build_ui()
    host = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7865"))
    in_docker = os.path.exists("/.dockerenv")
    app.launch(server_name=host, server_port=port, share=False, inbrowser=not in_docker)
