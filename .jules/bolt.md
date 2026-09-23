## 2024-05-18 - Disable VAE Slicing and Tiling on High-VRAM GPUs
**Learning:** In diffusers pipelines (like Flux or SDXL), `enable_slicing` and `enable_tiling` are used to save VRAM but add sequential processing overhead, making generation slower.
**Action:** When deploying models on high-VRAM GPUs (like A100 40GB+) where memory isn't an issue, explicitly disable VAE slicing and tiling to speed up the decoding step.
