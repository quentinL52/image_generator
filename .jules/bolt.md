## 2024-03-24 - [Disable VAE Slicing/Tiling on High-VRAM GPUs]
**Learning:** VAE slicing and tiling are designed to save VRAM by processing images in smaller chunks, but they introduce significant sequential processing overhead. On high-VRAM GPUs like A100s (40GB+), this overhead actually slows down the decoding step unnecessarily because the GPU can handle the full image in memory.
**Action:** When deploying models to environments with ample VRAM (like Modal A100 instances), explicitly disable `enable_slicing()` and `enable_tiling()` to maximize generation speed.
