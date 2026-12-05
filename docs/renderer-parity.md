# Renderer parity: what only Direct3D 12 has

TODO. The F1 window lists every graphics option on all three renderers (Direct3D 11, Direct3D 12, Vulkan), but the work below was done in `runtime/gpu/d3d12.cpp` only. Found by comparing the three backends after merging `official/main` (the new D3D11 and Vulkan backends are upstream's, adapted to our `Backend` interface). Checked by reading the code, not by running each feature. Tick an item when it is done and tested on D3D11 and Vulkan.

Titles with a graphics extension always use D3D12, so the extension hooks stay D3D12 only.

## Correctness: small fixes, both D3D11 and Vulkan

- [ ] **Vertex defaults.** Call `FillVertexDefaults(s, c)` after `FillDepthConstants` in the constants upload (`d3d12.cpp` does at `UploadConstants`). Without it a vertex program that reads an input no stream supplies gets zeros (the default white material).
- [ ] **Depth buffer larger than the colour target.** In the draw's target setup replace `rt->w != ds->w || rt->h != ds->h` with `rt->w > ds->w || rt->h > ds->h` (the depth buffer covers the target's top left corner; Gun and Valkyrie).
- [ ] **Colour and depth on the same memory.** Port `SharedTargetUse` and `DepthOnlySampled` as `d3d12.cpp`'s draw setup uses them.
- [ ] **Opaque texture flag.** `if (!t.depth && NoAlphaFormat(d.format)) info.flags |= kTexOpaque;` where texture info is made.
- [ ] **Constant alpha blend.** `0x8003`/`0x8004` are `CONSTANT_ALPHA`/`ONE_MINUS_CONSTANT_ALPHA`, but both backends map them to the colour factor (`vulkan.cpp` blend factor switch, `d3d11.cpp` likewise; D3D11 needs the alpha variant of the blend factor).
- [ ] **Video overlay.** Implement `Backend::SetOverlay` (the console's video scaler, with colour key); D3D12 only now, so a title that plays movies through `D3DDevice_UpdateOverlay` shows nothing.
- [ ] **IsBusy read-backs.** Implement `Fetching`, `StartFetch` and `Fetched`, and `WaitGpuFrame` on D3D11.
- [ ] **Sprite UV clamp.** `FillUvRectConstants` is called from D3D12's draw only.
- [ ] **F12 screenshot.** Call `app::TakeScreenshotRequest` / `app::SaveScreenshot` at present. Vulkan had it before the merge (`9ee5e60`) and lost it.
- [ ] **Vulkan fixes from before the merge** that did not move onto upstream's `vulkan.cpp`: Gun and Valkyrie gamepad and depth (`4f1dd60`), `CopyRects` of a scaled frame buffer (`c0dd643`). Check each against the current file.

## Features: D3D12 only today

Either port each, or have the F1 rows (`Graphics()` in `runtime/app/overlay.cpp`) hidden on a renderer that lacks it.

- [ ] MSAA, and alpha edge coverage (`alpha_coverage`).
- [ ] FXAA, SMAA, sharpen and the scale filter on the finished frame (`kFinalBlitHlsl` in `d3d12.cpp`; `pass_hlsl.h`'s `kBlitHlsl` is shared with D3D11, leave it alone).
- [ ] CRT filter.
- [ ] Low latency swap chain.
- [ ] `upscale_videos` (bicubic and deinterlaced video frames).
- [ ] Console look.
- [ ] Widescreen and ultrawide: the `screen` aspect, stretched screen targets, `app::FillsScreen()`, `g_wide_2d`, `g_widen_3d`, `g_hud_4x3` and `g_native_render`. D3D11 and Vulkan only pillarbox at 4:3 or 16:9 (`BlitFrame`). The widescreen rule in `widescreen.md` (854 x 480, 1120 x 480) needs this.
- [ ] Frame capture window (`CapWindow`, the `CAP_*` diagnostics).

## Also

- [ ] Remove the `LOGR("TMP apply c158...")` line in `runtime/xdk/d3d8.cpp` (around line 2675); it floods the log.
- [ ] Update `gun-recomp`'s `src/common/graphics.cpp` from `render_percent` to `render_scale`.
