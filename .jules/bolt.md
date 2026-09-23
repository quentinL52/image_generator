## 2024-05-24 - VAE Slicing/Tiling on A100 GPUs
**Learning:** Using `enable_slicing()` and `enable_tiling()` on the VAE is a performance anti-pattern when running Flux on A100 GPUs (which have 40GB+ VRAM). These methods drastically reduce VRAM usage but significantly slow down the decoding step. Since the A100 has plenty of VRAM, the speed penalty is unnecessary.
**Action:** Avoid enabling VAE slicing or tiling for high-VRAM deployments. Always check the available VRAM and only enable these features if memory is a bottleneck.
