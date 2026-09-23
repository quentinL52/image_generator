## 2024-05-18 - Avoid VAE Slicing and Tiling on High-VRAM GPUs
**Learning:** VAE slicing and tiling features are meant to save memory but introduce significant sequential processing overhead. On high-VRAM GPUs like A100 (40GB+) where memory is not a constraint, these optimizations actually slow down the decoding step.
**Action:** Always verify the target GPU's memory capacity before enabling VAE slicing or tiling. Disable these features when deploying to A100 or similar high-capacity GPUs to maximize speed.
