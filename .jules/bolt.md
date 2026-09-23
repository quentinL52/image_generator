## 2026-07-05 - [Disable VAE Slicing/Tiling on A100]
**Learning:** When deploying Flux/SD models on high-VRAM GPUs (like A100 40GB+) via Modal, VAE slicing and tiling cause unnecessary sequential processing overhead during the decoding step.
**Action:** Always disable VAE slicing and tiling when running on high-VRAM GPUs to maximize decoding speed.
