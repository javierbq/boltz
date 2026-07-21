# On-device benchmark — iPhone 15 Pro

Real-device run of the int8 MLX port via `examples/BoltzMLXDemo` (`BenchmarkRunner`),
signed + installed over cable, artifacts pushed into the app container with `devicectl`.

## Result (`prot_no_msa`, 117 tokens / 899 atoms; recycling 0, 20 diffusion steps)

| Metric | Value |
| --- | --- |
| Device | iPhone 15 Pro (iPhone16,1), iOS 26.5.2 |
| Status | ok (full trunk + diffusion, coordinates produced) |
| Wall-clock (cold: load + trunk + diffusion) | **12.98 s** |
| MLX peak memory | **~1.15 GB** (1,153,261,815 B) |
| Process footprint after predict | ~678 MB (677,856,680 B) |
| int8 model weights on disk | 504 MB |

Raw: `validation/device/prot_no_msa_iphone15pro.json`.

## Takeaways

- The int8 port **runs end-to-end on the baseline device** (iPhone 15 Pro / iOS 17+),
  producing a structure in ~13 s at ~1.15 GB peak — comfortably inside the 8 GB device's
  jetsam budget.
- Consistent with the Mac proxy (~1.66 GB peak footprint for the same input); the device
  MLX-tracked peak (1.15 GB) is the GPU/unified allocation high-water mark.
- Larger proteins scale ~N² and hit MLX's 22.6 GB single-buffer limit around 384 tokens
  (see `validation/quality/report.md`); on-device large-complex support needs the memory
  optimization / chunking work.

## Reproduce

See `examples/BoltzMLXDemo/DEVICE_BENCHMARK.md` (build+sign+install, push artifacts to
`Documents/model` + `Documents/features`, launch, read `Documents/result.json`).
