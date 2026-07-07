## 2024-11-20 - VAE Slicing/Tiling Bottleneck on High-VRAM GPUs (A100)
**Learning:** VAE slicing and tiling were enabled for Flux model generation on Modal (using an A100 GPU with 40GB VRAM). While these techniques save memory on low-VRAM devices, they introduce significant sequential processing overhead during the decoding step.
**Action:** Always disable VAE slicing and tiling (`disable_slicing()` and `disable_tiling()`) when deploying Flux models on high-VRAM instances like A100 to maximize decoding speed and overall generation performance.
