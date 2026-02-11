"""
PearlGAN Inference Wrapper
==========================
Standalone inference for PearlGAN (Thermal IR → Daytime Color).
Does NOT use PearlGAN's argparse-based options system — loads the model directly.
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import cv2

# Add PearlGAN to path
PEARLGAN_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PearlGAN")
if PEARLGAN_ROOT not in sys.path:
    sys.path.insert(0, PEARLGAN_ROOT)

from models.networks import define_G


class PearlGANColorizer:
    """
    Wraps PearlGAN's generator for direct frame-by-frame inference.
    
    PearlGAN uses a ComboGAN structure with domain-specific encoders/decoders:
      - Domain 0 = Visible (RGB/color)
      - Domain 1 = Thermal IR (night vision)
    
    To colorize IR → color: encode with encoder[1], decode with decoder[0].
    """
    
    def __init__(self, checkpoint_dir, epoch=80, device=None, load_size=288):
        """
        Args:
            checkpoint_dir: Path to checkpoint folder (e.g., PearlGAN/checkpoints/FLIR_NTIR2DC)
            epoch: Which epoch's weights to load (default: 80)
            device: torch device
            load_size: Input image size for the model (default: 288, as per PearlGAN config)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.load_size = load_size
        
        # Build the generator network — same args as PearlGAN's test command
        # input_nc=3, output_nc=3, ngf=64, net_Gen_type='gen_v1', 
        # n_blocks=9, n_shared=0, n_domains=2, norm='instance'
        self.netG = define_G(
            input_nc=3,
            output_nc=3,
            ngf=64,
            net_Gen_type='gen_v1',
            n_blocks=9,
            n_blocks_shared=0,
            n_domains=2,
            norm='instance',
            use_dropout=False,
            gpu_ids=[0] if self.device.type == 'cuda' else []
        )
        
        # Load pretrained weights
        save_path = os.path.join(checkpoint_dir, f'{epoch}_net_G')
        self.netG.load(save_path)
        
        if self.device.type == 'cuda':
            self.netG.cuda(0)
        
        # Eval mode
        for net in self.netG.networks:
            net.eval()
        
        # Transform: resize + normalize to [-1, 1]
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((self.load_size, self.load_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
    
    def colorize(self, img_bgr):
        """
        Colorize a single BGR frame (OpenCV format).
        
        Args:
            img_bgr: Input BGR image (numpy uint8)
        Returns:
            Colorized BGR image (numpy uint8), same size as input
        """
        h, w = img_bgr.shape[:2]
        
        # Convert BGR to RGB for model input
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        tensor = self.transform(img_rgb).unsqueeze(0)  # (1, 3, H, W)
        
        if self.device.type == 'cuda':
            tensor = tensor.cuda()
        
        with torch.no_grad():
            # Encode with IR encoder (domain 1), decode with visible decoder (domain 0)
            encoded, _, _, _, _ = self.netG.encode(tensor, 1)
            output = self.netG.decode(encoded, 0)
        
        # Convert output tensor back to image
        # Output is in [-1, 1] range
        output_np = output[0].cpu().float().numpy()
        # Normalize to [0, 255]
        output_np = (((output_np - output_np.min()) * 255) / 
                     (output_np.max() - output_np.min() + 1e-8))
        output_np = output_np.transpose(1, 2, 0).astype(np.uint8)
        
        # Convert RGB to BGR for OpenCV
        output_bgr = cv2.cvtColor(output_np, cv2.COLOR_RGB2BGR)
        
        # Resize back to original dimensions
        if output_bgr.shape[:2] != (h, w):
            output_bgr = cv2.resize(output_bgr, (w, h), interpolation=cv2.INTER_LANCZOS4)
        
        return output_bgr


def load_pearlgan(checkpoint_dir=None, epoch=80, load_size=288):
    """Convenience function to load PearlGAN colorizer."""
    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(PEARLGAN_ROOT, "checkpoints", "FLIR_NTIR2DC")
    
    print(f"[*] Loading PearlGAN from: {checkpoint_dir}")
    colorizer = PearlGANColorizer(checkpoint_dir, epoch=epoch, load_size=load_size)
    print(f"[+] PearlGAN loaded on {colorizer.device}!")
    return colorizer


# Quick test
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('input', help='Input image path')
    parser.add_argument('--output', '-o', default='pearlgan_output.png')
    args = parser.parse_args()
    
    colorizer = load_pearlgan()
    img = cv2.imread(args.input)
    result = colorizer.colorize(img)
    cv2.imwrite(args.output, result)
    print(f"Saved to {args.output}")
