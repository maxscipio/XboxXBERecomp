# D3D12 UMA and cache-coherent paths

An experiment to see whether the D3D12 renderer ([runtime/gpu/d3d12.cpp](../runtime/gpu/d3d12.cpp)) runs faster on
unified-memory adapters (integrated GPUs, some handhelds) by skipping the upload ring and copy for textures. Nothing
in [runtime/xdk/d3d8.cpp](../runtime/xdk/d3d8.cpp) changes: it makes no D3D12 resource calls.

## Build switches

Both default to OFF. Pass them to CMake (`-DXBE_D3D12_UMA=ON`); [cmake/XbeRecomp.cmake](../cmake/XbeRecomp.cmake)
turns them into compile definitions of the game executable.

| Option | What it enables |
| --- | --- |
| `XBE_D3D12_UMA` | Textures written by the CPU straight into their memory, no upload ring or copy |
| `XBE_D3D12_CACHE_COHERENT` | Write-back (cached) CPU memory for those textures and the upload ring |

A switch only compiles the path in. Device creation still asks `D3D12_FEATURE_ARCHITECTURE1`: `UMA` must be true for
the first, `CacheCoherentUMA` for the second. On any other adapter (a discrete GPU on a hybrid laptop is the usual
one) the renderer behaves as before. The log says which paths are on: `d3d12: uma ...`.

## What changes

All in `d3d12.cpp`.

1. **Guest textures** (`CreateTexture`, `UploadTexture`): a new texture is made in a custom CPU-visible heap
   (`CUSTOM`, pool `L0`; page property `WRITE_BACK` when coherent, else `WRITE_COMBINE`), in the pixel shader resource
   state, and every mip and face is written with `ID3D12Resource::WriteToSubresource` (`WriteTextureLevel`).
   Only a texture that was just made is written this way: the GPU cannot be using it yet. A texture that changes
   again (`same` is true: dynamic text, movie frames) keeps the upload ring and `CopyTextureRegion`, which orders the
   write against the draws still in flight. A failed write falls back to that copy path for the rest of the texture.
2. **One-shot textures** that are written once when made go the same way, falling back to the default heap if the
   custom heap or the write fails: `CreatePixelTexture` (`UploadTarget`), `SmaaLookup`, `CreatePackTexture`.
3. **Upload ring** (`CreateFrames`, the overflow buffers in `Upload`): a custom `WRITE_BACK` buffer when coherent.
   Vertex, index and constant data were already read by the GPU straight from the ring, so UMA alone changes nothing
   there.

## Left as it is, and why

- Render targets, depth, MSAA, SMAA and shrink targets: they need the GPU's own layout.
- The gamma LUT (`UploadGammaRamp`): it is rewritten while the GPU may be sampling it.
- `LoadUiImage`: one-shot, not worth a second path.
- Readback buffers (`StartFetch`, `RecordLateCopy`, `ReadBack`, the query buffer): the `READBACK` heap is already
  write-back, and a render target cannot be mapped, so the copy stays. No gain.
- `kUploadSize` (64 MB x 3 frames of system memory on an iGPU) is unchanged; shrinking it is a later experiment.

## How to compare

Build twice, with and without `-DXBE_D3D12_UMA=ON` (add `-DXBE_D3D12_CACHE_COHERENT=ON` for the second tier), on the
same save and scene, and compare the F1 perf counters (`texup`, `texup_bytes`, `upload`, `overflow`) and frame time.
Textures in CPU-visible memory may sample slower on some drivers (the driver can keep them linear), so judge frame
time, not upload time alone.

## First A/B result (Demon Stone, Intel Iris Xe, 2026-12-05)

Release (`-O3` host, `-O2` game code), `render_scale = 225`, vsync off, `fps_cap = 0`, `XBE_PERF` on, the unattended
startup scene for 100 s, three variants (`off`, `uma`, `uma + coherent`), 2-3 runs each. The log line
`d3d12: uma 1, cache coherent 1; texture writes in place on/off, write-back upload ring on/off` confirmed each switch.

| variant | runs | fps (per run) | host ms | upload ms/frame | tex uploads in 100 s |
|---|---|---|---|---|---|
| off | 3 | 29.9, 30.5, 25.4 | 15.0-16.7 | 0.012-0.015 | 3.0-3.5 |
| uma | 2 | 32.4, 32.2 | 14.5-16.0 | 0.012-0.013 | 2.6-2.8 |
| uma + coherent | 2 | 31.5, 23.4 | 15.0-16.3 | 0.014-0.015 | 3.5-4.0 |

Reading: no measurable difference. Run-to-run spread (23-32 fps) is bigger than any gap between variants. This scene
is bound by ~1600 draws and ~14 ms of draw recording per frame, and uploads almost no textures once loaded (about
0.03 per frame, 0.15-0.2 MB in the whole run), so the in-place texture path has nothing to speed up. The test did not
show harm either: no texture corruption or errors were logged, and the first frames were the same.

What it does not cover: a level or area load, where hundreds of textures are created. That is where `texup` time and
load time should differ. Measure that next (time from load start to the first frame of the new area).
