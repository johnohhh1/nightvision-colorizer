# ─────────────────────────────────────────────────────────────
# Night Vision Video Colorizer — Docker Image
# DDColor + PearlGAN with GPU acceleration
# ─────────────────────────────────────────────────────────────
FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime

# Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7865

# System deps: ffmpeg + opencv requirements
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ─── Python Dependencies ─────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─── DDColor (from cloned repo — just the needed modules) ────
COPY DDColor/ddcolor /app/DDColor/ddcolor
COPY DDColor/basicsr /app/DDColor/basicsr

# ─── PearlGAN (from cloned repo + pretrained weights) ────────
COPY PearlGAN/models /app/PearlGAN/models
COPY PearlGAN/util /app/PearlGAN/util
COPY PearlGAN/data /app/PearlGAN/data
COPY PearlGAN/options /app/PearlGAN/options
COPY PearlGAN/checkpoints /app/PearlGAN/checkpoints

# ─── Application Code ────────────────────────────────────────
COPY colorize_ui.py .
COPY pearlgan_inference.py .

# Pre-download DDColor model on build (optional — speeds up first run)
# Uncomment to bake the ~912MB model into the image:
# RUN python -c "from colorize_ui import get_ddcolor; get_ddcolor('ddcolor_modelscope', 512)"

# ─── Output volume ───────────────────────────────────────────
RUN mkdir -p /app/outputs
VOLUME ["/app/outputs"]

# HuggingFace cache volume (so models persist between runs)
VOLUME ["/root/.cache/huggingface"]

EXPOSE 7865

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7865')" || exit 1

CMD ["python", "colorize_ui.py"]
