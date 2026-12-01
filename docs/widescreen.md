# Widescreen and ultrawide in a port

The rule for every title, set by the maintainer:

- **The game's size is widened, not stretched.** At 4:3 the game is 640 x 480. At **16:9 it is 854 x 480** and at **21:9 (ultrawide) it is 1120 x 480**: the console's 480 lines, and the width is the aspect times the lines (853.3 rounds to 854; 480 x 7/3 is exactly 1120).
- That widened frame is then **resampled by the render scale setting** (100% is the 480 lines, 225% is 1080) and **stretched to the window**. The aspect setting picks the shape, the render scale how much the frame is over or undersampled.
- A title that reads a 4:3 screen size, viewport or projection aspect from its own data must be given the widened size (854 x 480, 1120 x 480) so its 3D projection, culling and 2D layout agree with the picture. A 4:3 field of view that is only stretched out to 16:9 or 21:9 is wrong: it distorts the world.
- The vertical field of view stays; the horizontal one grows with the aspect (`tan(fov / 2) * width / height`). Do not scale the vertical FOV to fake it.
- Per game, in `OnInit` (read the setting before the title boots, needs a restart): set `app::g_aspect` (and `app::g_wide_2d` for wider than 16:9), then widen the title's own width, aspect value or screen rect. `app::g_widen_3d` is the fallback for a title whose 3D cannot be changed in its code; it does not move the title's CPU culling, so objects pop in at the edges.

## Crimson Skies (XDK 5659): where it is 4:3

Found in `default.xbe` by static reading. Addresses are guest VAs.

- The display object is the global pointer at `0x3219CC`. Its screen size is `+0x19178` (width) and `+0x1917C` (height), set to `0x280` x `0x1E0` (640 x 480) when the display is made (`0x130C09`), and the screen rect `+0x19164..+0x19170` (left, top, right, bottom) is set to `0, 0, width, height` at `0x130C1F`. The `__DisplaySurface__` target is made from the size (`0x454F1`).
- The viewport (`0x2B520`, calls `D3DDevice_SetViewport` at `0x203280`) comes from that rect. Cameras copy it into `+0x34..+0x40` of the camera object when they are made (constructor `0x18500`).
- The camera object (vtable `0x28EC6C`): `+0x44` is the **vertical field of view in radians**, 60 degrees by default (`[0x28EC74]`; the camera setup at `0x10AE48` reads `NormalViewFov` in degrees, default 60, and multiplies by degrees to radians `[0x28EC70]`); `+0x48` is `1.0`; `+0x4C` and `+0x50` are the near and far clip.
- The culling frustum at `0x187B83` is `tan(fov / 2)` times the aspect, the aspect being `(right - left) / (bottom - top)` of the camera's rect (`+0x3C - +0x34` over `+0x40 - +0x38`). `0x10AEB0` also divides the viewport width by its height, and above 1.5 (`[0x296CA0]`) scales the FOV by 0.7 (a split screen view).
- There is no direct call to `D3DDevice_SetTransform`: the 3D is drawn with vertex shaders and its matrices are built by the game's own code and uploaded as constants, so the projection has to be found there, not through the D3D8 transform.
- So widening is: make the display's size 854 x 480 (16:9) or 1120 x 480 (21:9) in the `[[hook]]` at `0x130C13` (`WidenScreen`, before the rect is made from the size), so the camera aspect, the culling, the viewport and the `__DisplaySurface__` follow. Done in `src/game/hooks.cpp`; the 3D looks right.
- The 0.7 field of view factor for a viewport wider than 3:2 (`0x10AEBC`, `0x1101EC`) was meant for split screen halves; at 854 x 480 a full screen view is wider than 3:2, so two `[[hook]]`s jump over it for a view as wide as the screen.
- The 2D (HUD and menus) is laid out in absolute 640 wide coordinates and only a few full width quads read the screen width (`0x71E00`, `0x72496`), so on the wider frame it sat at the left. `app::g_hud_width = 640` (set in `OnInit`) has the renderer move the screen sized target's pretransformed 2D across by `(width - 640) / 2` (`hud[3]` in the vertex shader), except draws that span the whole width, depth tested ones and ones that read the target.

## `app::g_hud_width`

For a title that widens its own screen but lays out 2D for the narrower one (the case above). It is not the centred 4:3 / 16:9 squeeze of `g_hud_4x3` and `g_wide_2d`: nothing is scaled, so the 2D keeps its proportions and sits in the middle of the frame, with the sides left for the 3D. It replaces that squeeze while set. D3D12 backend only.

`D3DDevice_SetViewport` (`xdk/d3d8.cpp`) also widens with it: a viewport at 0,0 as wide as `g_hud_width` and as high as the target, on a wider target, takes the whole target. Crimson's menu backgrounds (the burlap and card art of the title and main menu) are 3D scenes drawn with such a 640 x 480 viewport and sat in the left 640 of the frame (the viewport is also the scissor).

Still open for Crimson: the intro movies. The movie is drawn from a texture the size of the display (`__DisplaySurface__`, 1120 x 480) that the movie player fills with the 640 x 480 picture at the left, through a quad 640 wide, so the picture is squeezed and left aligned.
