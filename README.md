# 🌙 Night Vision Video Colorizer

> AI-powered colorization and enhancement for security camera night vision footage.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c?logo=pytorch)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)
![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?logo=nvidia)
![License](https://img.shields.io/badge/License-MIT-green)

Transform monochrome night vision / IR security camera footage into colorized video using state-of-the-art AI models, with specialized preprocessing for near-infrared cameras (Nest, Ring, Arlo, etc.).

---

## ✨ Features

- 🔧 **IR Pre-Processing** — CLAHE contrast enhancement + denoising to normalize night vision frames before colorization
- 🎨 **Dual AI Engines** — DDColor (ICCV 2023) for general B&W and PearlGAN for thermal IR
- 🔄 **Temporal Smoothing** — prevents color flickering between video frames
- 🔍 **Enhancement Tools** — sharpening + brightness controls for better identification
- 👁 **Live Preview** — test single frames with different settings before processing
- 🎬 **Audio Preservation** — colorized video retains original audio track
- 🐳 **Dockerized** — one-command launch with GPU passthrough

## 🖼 How It Works

1. **Pre-process** — IR footage has inverted tonal relationships. CLAHE (Contrast Limited Adaptive Histogram Equalization) normalizes contrast so the AI can recognize objects properly.
2. **Colorize** — DDColor uses a dual-decoder transformer architecture to predict realistic colors from grayscale input.
3. **Smooth** — Temporal smoothing in Lab color space prevents per-frame color jitter.
4. **Enhance** — Post-processing sharpening and brightness adjustment for identification.

## 🚀 Quick Start

### Docker (Recommended)

```bash
git clone https://github.com/johnohhh1/nightvision-colorizer.git
cd nightvision-colorizer
docker compose up --build -d
```

Open **http://localhost:7865** in your browser.

### Local (Without Docker)

```bash
git clone https://github.com/johnohhh1/nightvision-colorizer.git
cd nightvision-colorizer
pip install -r requirements.txt
python colorize_ui.py
```

> **Note:** You'll need PyTorch with CUDA support installed separately.  
> See: https://pytorch.org/get-started/locally/

## 📋 Requirements

| Component | Requirement |
|-----------|-------------|
| **GPU** | NVIDIA with 8+ GB VRAM |
| **CUDA** | 12.1+ (included in Docker image) |
| **Docker** | [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) |
| **FFmpeg** | Required for video assembly (included in Docker image) |
| **Python** | 3.10+ (if running locally) |

## 🤖 Models

### DDColor (ICCV 2023)
State-of-the-art image colorization using dual decoders with a multi-scale transformer. Works best with the IR pre-processing pipeline enabled for night vision footage.

- **Paper:** [DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders](https://arxiv.org/abs/2212.11613)
- **Weights:** Downloaded automatically from HuggingFace on first run (~912MB)
- **Variants:** ModelScope (realistic), Artistic (vibrant), Paper (balanced)

### PearlGAN
GAN-based thermal IR to visible color translation, trained on FLIR/KAIST nighttime driving datasets. Best suited for true thermal cameras (not near-IR).

- **Paper:** [Thermal Infrared Image Colorization on Nighttime Driving Scenes](https://arxiv.org/abs/2207.08910)
- **Weights:** Must be downloaded separately (see below)

## 📦 Model Weights Setup

The PearlGAN weights are too large for Git. Download them manually:

```bash
# Install gdown
pip install gdown

# Download FLIR pretrained model
gdown "https://drive.google.com/uc?id=19L1OPaLaAFcRoO6g6Hxws5Z9wVtX1A_h" -O pearlgan_flir.zip

# Extract to checkpoints
mkdir -p PearlGAN/checkpoints/FLIR_NTIR2DC
unzip pearlgan_flir.zip -d PearlGAN/checkpoints/FLIR_NTIR2DC/
rm pearlgan_flir.zip
```

DDColor weights are handled automatically via HuggingFace Hub.

## 🎯 Tips for Security Footage

1. **Start with Enhancement Only** — Use the ⚡ button to tune CLAHE/sharpen settings before colorizing
2. **Use IR Pre-processing** — Essential for Nest/Ring/Arlo cameras that use near-IR LEDs
3. **High temporal smoothing** — Set to 0.85+ to prevent distracting color flicker
4. **Compare models** — Try DDColor with both ModelScope and Artistic variants on a preview frame

## 🗂 Project Structure

```
nightvision-colorizer/
├── colorize_ui.py           # Gradio web UI (main entry)
├── pearlgan_inference.py    # PearlGAN inference wrapper
├── Dockerfile               # CUDA + PyTorch container
├── docker-compose.yml       # GPU passthrough config
├── requirements.txt         # Python dependencies
├── DDColor/
│   ├── ddcolor/             # DDColor model + pipeline
│   └── basicsr/             # Architecture utilities
└── PearlGAN/
    ├── models/              # ComboGAN generator/discriminator
    ├── util/                # Image utilities
    ├── data/                # Dataset loaders
    ├── options/             # Config parsers
    └── checkpoints/         # Pretrained weights (not in git)
```

## 📄 License

MIT License — See [LICENSE](LICENSE) for details.

## 🙏 Credits

- **DDColor** — [piddnad/DDColor](https://github.com/piddnad/DDColor) (ICCV 2023)
- **PearlGAN** — [FuyaLuo/PearlGAN](https://github.com/FuyaLuo/PearlGAN) (CVPR 2022)
- Built with [Gradio](https://gradio.app/), [PyTorch](https://pytorch.org/), and [OpenCV](https://opencv.org/)
