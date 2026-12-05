# Xbox XBE Recomp

A tool for creating unofficial native PC ports of original Xbox games. Games are statically recompiled from their x86 XBE into native 64 bit Windows executables. The game's x86 code is translated to C++ ahead of time. The Xbox kernel and the XDK libraries (Direct3D 8, DirectSound, XAPI, XNet) are implemented at the API level on Windows. Everything is drawn with a native Direct3D 12, Direct3D 11 or Vulkan renderer and played through XAudio2.

For Xbox 360 games, see [Xbox 360 XEX Recomp](https://github.com/TGP482/Xbox360XEX-Recomp).

This tool was originally created for porting [Tom Clancy's Splinter Cell: Double Agent](https://github.com/TGP482/SCDoubleAgent-XBERecomp) and was later used to port:
- [BLACK](https://github.com/TGP482/BLACK-XBERecomp)
- [007: From Russia With Love](https://github.com/TGP482/007FRWL-XBERecomp)
- [007: Nightfire](https://github.com/TGP482/007Nightfire-XBERecomp)
- [Red Dead Revolver](https://github.com/TGP482/RDR-XBERecomp)

> [!NOTE]
> This project does not include any game assets. You must provide the files from your own legally acquired copy of the game to install or build.

## Installation

- Put this repository in your game repository as `sdk/`. This can be a copy or a submodule.
- In the game's `CMakeLists.txt`:
   ```cmake
   include(sdk/cmake/XbeRecomp.cmake)
   file(GLOB XBE_HOST_SOURCES CONFIGURE_DEPENDS src/*/*.cpp)
   list(FILTER XBE_HOST_SOURCES EXCLUDE REGEX "/src/game/")
   add_xbe_image(MyGame default.xbe game.toml 128 game)
   ```
- Build with Clang and Ninja (`clang++`, `-fuse-ld=lld`). Zydis, toml++, Dear ImGui and SDL3 are fetched by CMake.

## Game Setup

1. Copy `templates/game` to a new repository and put this SDK in it as `sdk/`. Set `GAME_TITLE`, `GAME_XBE` and `GAME_EXE` at the top of `build.bat` (`GAME_EXE` in `release.bat` too), and the target and xbe in `add_xbe_image` in `CMakeLists.txt`.
2. Put the game's XBE and its data folders in the `assets` folder. No game files, keys or generated code belong in any repository.
3. Run `xbe_symbols`, which `build.bat` does on the first build:
   ```
   xbe_symbols assets\default.xbe sdk\xdk --library MyGame.dll --out config\game.toml
   ```
   This prints the XBE's library versions, picks `xdk/<build>/signatures.toml` and finds the XDK functions and data the host replaces, then writes the config: `[xbe]` with a partition count and the code sections, the `layout.toml` include, `[symbols]` and `[data]`. Misses and ambiguous names are listed and left at 0, which become trapping stubs. It stops when no `signatures.toml` exists for the XBE's build.
4. Fill in `app::kGame` in `src/common/game_info.cpp`: title, window name, log and settings file names, splash, the xbe to exe table, game options, and the hooks for loading, the window, drawing, the pads and where the hard disk (the saves) lives.
5. Game hooks go in `src/game`. Define `X86_FUNC(sub_XXXXXXXX)` to replace a recompiled function, and call `__imp__sub_XXXXXXXX` to reach the original. `python sdk/tools/symbols/xbe2pe.py config/game.toml game.exe` writes a flat PE with the recompiled functions as exports for Ghidra.
6. Run `build.bat`. One game repo can build several images, one config and `add_xbe_image` each; `--name` sets the config's `generated/<name>`, which is the folder argument of `add_xbe_image`.

A new XDK build needs `xdk/<build>/layout.toml` and signatures made from titles whose configs are complete: `xbe_symbols --sign config/a.toml [config/b.toml] --out sdk/xdk/<build>/signatures.toml`. Signatures are lengths and hashes of the functions with addresses masked, never library code.

## Features

### Recompiler
- **Function Discovery** - Finds every function in the XBE by following direct calls, code pointers and the gaps between known functions.
- **Jump Tables** - Resolves switch tables of every form the Xbox compiler writes, including byte indexed and backwards tables, memcpy tables and copy sleds.
- **C++ Exceptions** - Supports C++ exceptions, with try and catch blocks working as on the Xbox.
- **x87, SSE and MMX** - Translates x87, SSE and MMX instructions, with the x87 register stack tracked at run time.
- **Overridable Functions** - Makes every recompiled function replaceable, allowing a game to override any of them without editing generated code.
- **Instruction Hooks** - Adds `[[hook]]`, which calls a game function before or after any instruction, and can return from or jump within the function.
- **Analysis Overrides** - Adds `[[function]]`, `[[switch]]` and `[xbe] data_ranges` to add functions, set switch targets and mark data the analysis gets wrong.
- **Incremental Builds** - Only rewrites generated files when their content changes, keeping rebuilds fast.
- **Game Code on the Player's PC** - Builds the recompiled code into `<exe>.dll` on the first start of a release, from the player's own XBE, with the bundled recompiler, Clang and LLD behind a progress window. A release ships no game code.
- **XDK Signatures** - Finds the XDK functions and data in a new game automatically and writes its config.
- **LTCG Libraries** - Supports games built with link time code generation, where library functions take their arguments in registers.

### CPU and Kernel
- **Guest Calls** - Adds indirect calls and host calls into game code, with the Xbox's 733 MHz timer and Pentium III CPUID.
- **x87 Precision** - Follows the game's x87 precision setting, giving the same results as on the Xbox.
- **CRT Math** - Computes the game's math functions on the host, fixing math that returned invalid results at random.
- **Kernel** - Implements threads, waits, files, memory, crypto and EEPROM settings, with game files read from host folders or a disc image.
- **Image Switching** - Relaunches into the matching executable when the game loads another XBE, keeping the window on screen without a gap.

### Graphics
- **Direct3D 8** - Implements Direct3D 8 as the XDK does it, including immediate mode draws, palettes, gamma ramps and Direct3D code built into the game.
- **Native Direct3D 12, Direct3D 11 and Vulkan Renderers** - Translates the Xbox's vertex programs, pixel combiners and fixed function pipeline to HLSL, with rendering on its own thread. The `renderer` setting picks one and switches it while the game runs. By default it is the best one for the PC, and one that fails falls back to the others.
- **Render scale (reference assumption)** - `render_scale` in the settings file, a slider in F1: a percent of the console's own resolution, never of the screen's. **100% is the console's 480 lines, 640 x 480 at 4:3, 854 x 480 at 16:9 and 1120 x 480 at 21:9** (the width is the aspect times the lines); 225% is 1080 lines, 450% is 2160. The aspect setting picks the shape and the render scale how much the frame is oversampled or downsampled on its way to the screen. A title that draws at another height has 100% at its own. Default 200%. Old settings files with `render_percent` (a percent of the screen's height) are ignored.
- **Ultrawide** - The aspect setting "screen" shows the frame at the screen's shape (D3D12): screen shaped targets get more pixels across than down, and 2D drawn without a depth test that does not span the frame is squeezed into a centred 16:9 part. The game widens its own 3D views; a title that sets `app::g_aspect` picks its shape itself and is left alone. The rule for a port (game size 854 x 480 at 16:9 and 1120 x 480 at 21:9, then the render scale and the stretch) is in [docs/widescreen.md](docs/widescreen.md).
- **MSAA** - 2x, 4x or 8x (F1 settings or `msaa` in the settings file; D3D12): screen sized colour and depth targets draw through multisampled twins that are resolved before anything else reads them. Off for a title with a `gpu::Extension`, which does its own anti-aliasing.
- **FXAA, SMAA and sharpening** - on the finished frame, HUD included (F1 settings, or `fxaa`, `smaa` and `sharpen`, 0 to 100, in the settings file): one final pass applies FXAA, then contrast adaptive sharpening. SMAA (D3D12) runs its own three passes in place of FXAA; Vulkan uses FXAA for it. A sharp scaling filter (`scale_filter` 1: Catmull-Rom going up, an area filter going down) replaces bilinear when the render scale's lines differ from the screen's. Not applied to a title whose `gpu::Extension` displays its own frame.
- **Smooth alpha edges** - With MSAA on (D3D12, `alpha_coverage`): a greater-than alpha test becomes partial coverage over a pixel's width of alpha, so fences and leaves are smoothed too. Off by default.
- **Low latency** - `low_latency`, at the next start (D3D12): a waitable swap chain holding one frame, less input lag. Off by default.
- **Console look** - `console_look`, at the next start: the picture as the console drew it, 4:3 at the game's own resolution with bars on a wide screen, whatever the aspect and render scale settings say. A title that sets `app::g_aspect` is left alone. Off by default.
- **CRT filter** - `crt`, `crt_scanlines`, `crt_softness`, `crt_mask`, `crt_curve` (D3D12): the finished frame as a CRT television showed the game's lines, with scanlines, a soft beam, phosphor dots and curved glass, each a percent. It replaces edge smoothing, sharpening and the scaling filter. Off by default; best with Console look.
- **Renderer Extensions** - Allows a game to change render targets, add passes and add to the generated shaders through `gpu::Extension`, set with `gpu::SetExtension` from `GameInfo::init`.

### Audio
- **DirectSound** - Mixes sound in software through XAudio2, with Xbox ADPCM, streams, mix bins and the effects image.
- **Audio Output** - Plays in 5.1 surround, stereo or mono.

### Input
- **Controller** - Supports Xbox, PlayStation and Switch controllers through SDL3, with hot plugging and rumble.

### General
- **Disc Images** - Runs the game from an ISO in the `assets` folder, either a whole disc dump or the game partition, or from the extracted data files.
- **System Link** - System Link can be played over LAN, or by directly connecting to a friend's IP address.
- **Bink Movies** - Fixes Bink movies playing too fast above 30 FPS and crashing on fast reads, for games that use Bink.
- **Crash Dumps** - Writes crash dumps to a `CrashDumps` folder beside the exe.

### Miscellaneous
- **Boot Splash** - Place a `splash.png` (or `.bmp`) beside the exe to display a splash screen at launch.
- **Diagnostics** - Logs frame timing with `XBE_PERF`, captures a frame with F3 when `XBE_CAPTURE_DIR` is set and enables the Direct3D 12 debug layer with `XBE_D3D12_DEBUG`.
- **Scripted Controller** - `XBE_INPUT_SCRIPT` presses buttons and moves the left or right stick on a controller in port 1 at set times for unattended runs, and can hold its clock until the game logs a given line (a file open, say), so a script follows loading times. The syntax is in the comment above `LoadScript` in `runtime/core/input.cpp`.

## Credits

- [XenonRecomp](https://github.com/hedge-dev/XenonRecomp) for the overridable function layout and instruction hooks this follows.
- [Zydis](https://github.com/zyantific/zydis) for decoding x86 instructions, [toml++](https://github.com/marzer/tomlplusplus) for the configs, [Dear ImGui](https://github.com/ocornut/imgui) for the settings overlay and [SDL](https://github.com/libsdl-org/SDL) for the window, input and controllers.
- [xemu](https://github.com/xemu-project/xemu) and [Cxbx-Reloaded](https://github.com/Cxbx-Reloaded/Cxbx-Reloaded) as references for the Xbox's hardware and API behaviour. This project does not use emulation or any emulator code.
