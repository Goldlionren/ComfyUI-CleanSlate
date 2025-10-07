# ComfyUI-CleanSlate

**CleanSlate: Post-Sample Cleanup** — put it between **Sampler** and **VAE Decode** to free memory aggressively.

## v1.2 (Ultra Mode)
- New `ultra_mode` option: also unload **VAE**, repeat GC/empty cycles, call `torch.cuda.ipc_collect()` and OS-level trim.
- Intended for scenarios where sampling used ~90% VRAM / ~98% RAM and **decode would OOM** without a full purge.

## Install
Copy this folder to `ComfyUI/custom_nodes/` and restart ComfyUI.

## Typical placement
```
Sampler  ->  CleanSlate (ultra_mode=True)  ->  VAE Decode / Tiled Decode
```

## Inputs
- `samples (LATENT)` — passthrough.
- `offload_managers` (optional) — Wan BlockSwap/VRAM managers to close.
- Toggles: `ultra_mode`, `aggressive_gc`, `clear_cuda`, `clear_xpu`, `free_cpu_ram`.

## Notes
- In **ultra_mode** the node will try to unload *everything* (UNet/CLIP/LoRA/Control/VAE).
- For large videos, still prefer **tiled decode / frame chunking** to keep the decode peak low.
- Windows: `free_cpu_ram` trims working set; Linux: calls `malloc_trim(0)`.
