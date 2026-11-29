# FLUX.1 Schnell PG 0.9.5 adapter merges

Install this supplemental package inside the original FLUX.1 Schnell PG 0.9.5 inference environment (`ps_flux_native95`, Particle Sliders core 0.14.1). The [original product revision](https://github.com/HyperGAN/flux-particle-sliders/tree/01ac3bb2166656427252776b591ba47a82ba35d7) supplies the exact native runtime and initializer used by the trained files. It accepts the native inference-v2 RAW exports for the pinned model, factory and branch protocol.

```sh
python -m pip install ./merge-pg095
particle-slider-merge --model flux-1-schnell-pg095 --slider first.pt 0.7 --slider second.pt -0.25 --out merged.safetensors
```

The output contains the original RAW packets. Each native projection evaluates its sources independently and applies the stored signed weights. Use the provider's `merge.open_inference` with the same local model options used by the original factory. The resulting session accepts the original response and render calls and the original global strength range.
