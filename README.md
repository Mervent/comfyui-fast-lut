# comfyui-fast-lut

GPU-accelerated .cube LUT node for ComfyUI. Applies 3D and 1D LUTs using `torch.grid_sample` trilinear interpolation — no CPU round-trips, no NumPy in the hot path.

## Performance

| Image size | Original (colour-science CPU) | This node (GPU) | Speedup |
|---|---|---|---|
| 4K (3840x2160) | ~40 s | ~50 ms | ~780x |

Benchmarked on Apple M-series (MPS). CUDA GPUs will be even faster.

## Install

Clone into your ComfyUI custom nodes directory:

```
cd ComfyUI/custom_nodes
git clone https://github.com/YOUR_USERNAME/comfyui-fast-lut.git
```

Dependencies install automatically via ComfyUI Manager. Manual install:

```
pip install -r requirements.txt
```

## Usage

The node appears under **essentials/image processing** as **Apply LUT (Fast)**.

| Input | Description |
|---|---|
| image | IMAGE tensor |
| lut_file | .cube file from the `luts/` directory |
| gamma_correction | Apply 2.2 gamma before/after LUT |
| clip_values | Clamp LUT table to its declared domain |
| strength | Blend between original and LUT result (0.0–1.0) |

Drop your `.cube` files into the `luts/` folder and restart ComfyUI.

## License

MIT
