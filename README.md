# MSS-MambaNet

> Sensors, 2026

## Architecture

MSS-MambaNet adopts a U-shaped encoder-decoder architecture with three key innovations:

1. **MSS-Mamba Block** -- Multi-scale state space block with dual-path M3S2D module (Enhanced SS2D Global Pathway + LSK Local Pathway) for long-range dependency modeling with linear complexity.
2. **DDCGF (Dual-Domain Cross-Gated Fusion)** -- Jointly exploits spatial (SCRM) and frequency (SDEM) domain features with Cross-Gated Fusion (CGFM) for robust multi-scale feature interaction.
3. **PADW Loss (Pixel-Aware Dynamic Weighting)** -- Adaptively adjusts pixel-wise weights based on disaster phase priors and local pixel statistics to handle cross-phase class imbalance.

## Project Structure

```
MSS-MambaNet/
├── models/
│   ├── mss_mambanet.py          # MSSMambaNet, DDCGF, PKI
│   ├── MambaBlock.py            # VSSBlock (MSS-Mamba block)
│   └── selective_scan_interface.py
├── losses/
│   ├── dynamic_phase_aware_loss.py  # PADW loss 
│   ├── sie_loss.py              
│   └── dice.py, focal.py, soft_ce.py, joint_loss.py, functional.py
├── configs/
│   ├── mss_mambanet.py           # Final model
├── datasets/
│   ├── disaster_building_dataset.py  
│   ├── disaster_building_dynamic_dataset.py  # Dynamic dataset
│   └── transform.py
├── tools/
│   ├── cfg.py, metric.py, utils.py
├── data/                        # dataset here
│   └── disaster_building
├── train.py
├── test.py
└── requirements.txt
```

## Installation

**Requirements:** CUDA 11.8+, Python 3.10+

```bash
# Create and activate conda environment
conda create -n mamba python=3.10 -y
conda activate mamba

# Install PyTorch with CUDA support
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# Install other dependencies
pip install -r requirements.txt
```

## Training

**Final model:**

```bash
python train.py -c configs/mss_mambanet.py
```

## Testing

```bash
# Without TTA
python test.py -c configs/mss_mambanet.py -o results --rgb

# With TTA 
python test.py -c configs/mss_mambanet.py -o results --rgb -t lr

# With full TTA (d4)
python test.py -c configs/mss_mambanet.py -o results --rgb -t d4
```
