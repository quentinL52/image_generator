## 2024-03-24 - VAE Slicing/Tiling Overhead on A100 GPUs
**Learning:** While VAE slicing and tiling are useful for saving VRAM on lower-end GPUs, enabling them on high-VRAM instances like A100s (40GB+) introduces unnecessary sequential processing overhead, creating a bottleneck during the VAE decode step and significantly slowing down generation with Flux models.
**Action:** When deploying memory-intensive models on A100s where VRAM is abundant, ensure `enable_slicing()` and `enable_tiling()` are disabled to maximize parallel processing and decoding speed.
