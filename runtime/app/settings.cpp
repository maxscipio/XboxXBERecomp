// the settings file beside the exe
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <fstream>
#include <mutex>
#include <sstream>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "audio/audio.h"
#include "core/log.h"
#include "gpu/backend.h"

namespace app {

namespace {

const char* kModes[] = {"fullscreen", "borderless", "windowed"};
// by Renderer
const char* kRenderers[] = {"d3d11", "d3d12", "vulkan"};

// settings files before the renderer key had direct3d = 11 or 12
Renderer ParseRenderer(const toml::table& t, Renderer fallback) {
    std::string name = t["renderer"].value_or(std::string());
    for (uint32_t i = 0; i < std::size(kRenderers); i++) {
        if (name == kRenderers[i]) return Renderer(i);
    }
    if (auto old = t["direct3d"].value<int64_t>()) return *old == 11 ? Renderer::D3D11 : Renderer::D3D12;
    return fallback;
}

std::filesystem::path File() { return ExeDir() / kGame.settings; }

}  // namespace

// Wine and Proton run Vulkan natively and Direct3D through a translation layer
Renderer DefaultRenderer() {
    if (GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version")) return Renderer::Vulkan;
    return gpu::D3D12Supported() ? Renderer::D3D12 : Renderer::D3D11;
}

Settings& Get() {
    static Settings s;
    return s;
}

void Load() {
    Settings& s = Get();
    toml::table t;
    try {
        t = toml::parse_file(File().string());
    } catch (...) {
        return;
    }
    std::string mode = t["display_mode"].value_or(std::string(kModes[uint32_t(s.display_mode)]));
    for (uint32_t i = 0; i < 3; i++)
        if (mode == kModes[i]) s.display_mode = DisplayMode(i);
    s.width = t["width"].value_or(s.width);
    s.height = t["height"].value_or(s.height);
    s.render_scale = t["render_scale"].value_or(s.render_scale);
    s.fps_cap = t["fps_cap"].value_or(s.fps_cap);
    s.vsync = t["vsync"].value_or(s.vsync);
    s.aniso = t["anisotropic_filtering"].value_or(s.aniso);
    s.shader_cache = t["shader_cache"].value_or(s.shader_cache);
    s.precompile_shaders = t["precompile_shaders"].value_or(s.precompile_shaders);
    s.renderer = ParseRenderer(t, s.renderer);
    s.custom_textures = t["custom_textures"].value_or(s.custom_textures);
    s.dump_textures = t["dump_textures"].value_or(s.dump_textures);
    s.texture_dump_format = std::min(t["texture_dump_format"].value_or(s.texture_dump_format), 1u);
    std::string aspect = t["aspect"].value_or(std::string(kAspects[std::min(s.aspect, kAspectCount - 1)]));
    for (uint32_t i = 0; i < kAspectCount; i++)
        if (aspect == kAspects[i]) s.aspect = i;
    std::string msaa = t["msaa"].value_or(std::string(kMsaa[std::min(s.msaa, kMsaaCount - 1)]));
    for (uint32_t i = 0; i < kMsaaCount; i++)
        if (msaa == kMsaa[i]) s.msaa = i;
    s.fxaa = t["fxaa"].value_or(s.fxaa);
    s.smaa = t["smaa"].value_or(s.smaa);
    s.upscale_videos = t["upscale_videos"].value_or(s.upscale_videos);
    s.scale_filter = std::min<uint32_t>(t["scale_filter"].value_or(s.scale_filter), 1);
    s.alpha_coverage = t["alpha_coverage"].value_or(s.alpha_coverage);
    s.low_latency = t["low_latency"].value_or(s.low_latency);
    s.sharpen = std::min<uint32_t>(t["sharpen"].value_or(s.sharpen), 100);
    s.console_look = t["console_look"].value_or(s.console_look);
    s.crt = t["crt"].value_or(s.crt);
    s.crt_scanlines = std::min<uint32_t>(t["crt_scanlines"].value_or(s.crt_scanlines), 100);
    s.crt_softness = std::min<uint32_t>(t["crt_softness"].value_or(s.crt_softness), 100);
    s.crt_mask = std::min<uint32_t>(t["crt_mask"].value_or(s.crt_mask), 100);
    s.crt_curve = std::min<uint32_t>(t["crt_curve"].value_or(s.crt_curve), 100);
    s.join_ip = t["join_ip"].value_or(s.join_ip);
    s.audio_output = std::min(t["audio_output"].value_or(s.audio_output), audio::kOutputMono);
    for (int i = 0; i < 2; i++) {
        const std::string side = i ? "right_stick_" : "left_stick_";
        s.stick_deadzone[i] = std::min<uint32_t>(t[side + "deadzone"].value_or(s.stick_deadzone[i]), 50);
        s.stick_sensitivity[i] = std::clamp<uint32_t>(t[side + "sensitivity"].value_or(s.stick_sensitivity[i]), 25, 300);
    }
    s.mouse_look = t["mouse_look"].value_or(s.mouse_look);
    s.mouse_sensitivity = std::clamp<uint32_t>(t["mouse_sensitivity"].value_or(s.mouse_sensitivity), 10, 1000);
    s.mouse_invert_y = t["mouse_invert_y"].value_or(s.mouse_invert_y);
    for (const Option& o : kGame.options) {
        if (o.flag) *o.flag = t[o.key].value_or(*o.flag);
        else *o.value = t[o.key].value_or(*o.value);
    }
    if (kGame.load) kGame.load(&t);
    audio::SetOutputMode(s.audio_output);
}

namespace {

toml::table Table() {
    const Settings& s = Get();
    toml::table t{{"display_mode", kModes[uint32_t(s.display_mode)]},
                  {"width", int64_t(s.width)},
                  {"height", int64_t(s.height)},
                  {"render_scale", int64_t(s.render_scale)},
                  {"fps_cap", int64_t(s.fps_cap)},
                  {"vsync", s.vsync},
                  {"anisotropic_filtering", int64_t(s.aniso)},
                  {"shader_cache", s.shader_cache},
                  {"precompile_shaders", s.precompile_shaders},
                  {"renderer", kRenderers[uint32_t(s.renderer)]},
                  {"custom_textures", s.custom_textures},
                  {"dump_textures", s.dump_textures},
                  {"texture_dump_format", int64_t(s.texture_dump_format)},
                  {"aspect", kAspects[std::min(s.aspect, kAspectCount - 1)]},
                  {"msaa", kMsaa[std::min(s.msaa, kMsaaCount - 1)]},
                  {"fxaa", s.fxaa},
                  {"smaa", s.smaa},
                  {"upscale_videos", s.upscale_videos},
                  {"scale_filter", int64_t(s.scale_filter)},
                  {"alpha_coverage", s.alpha_coverage},
                  {"low_latency", s.low_latency},
                  {"sharpen", int64_t(s.sharpen)},
                  {"console_look", s.console_look},
                  {"crt", s.crt},
                  {"crt_scanlines", int64_t(s.crt_scanlines)},
                  {"crt_softness", int64_t(s.crt_softness)},
                  {"crt_mask", int64_t(s.crt_mask)},
                  {"crt_curve", int64_t(s.crt_curve)},
                  {"join_ip", s.join_ip},
                  {"audio_output", int64_t(s.audio_output)},
                  {"left_stick_deadzone", int64_t(s.stick_deadzone[0])},
                  {"right_stick_deadzone", int64_t(s.stick_deadzone[1])},
                  {"left_stick_sensitivity", int64_t(s.stick_sensitivity[0])},
                  {"right_stick_sensitivity", int64_t(s.stick_sensitivity[1])}};
    if (kGame.mouse_look) {
        t.insert("mouse_look", s.mouse_look);
        t.insert("mouse_sensitivity", int64_t(s.mouse_sensitivity));
        t.insert("mouse_invert_y", s.mouse_invert_y);
    }
    for (const Option& o : kGame.options) {
        if (o.flag) t.insert(o.key, *o.flag);
        else t.insert(o.key, int64_t(*o.value));
    }
    if (kGame.save) kGame.save(&t);
    return t;
}

}  // namespace

// written beside the real file and renamed over it, so a crash mid save keeps the old settings
void Save() {
    std::filesystem::path tmp = File();
    tmp += ".tmp";
    std::ofstream f(tmp);
    f << Table() << "\n";
    f.close();
    if (f) MoveFileExW(tmp.c_str(), File().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
}

void LogSettings() {
    std::ostringstream text;
    text << Table();
    std::istringstream lines(text.str());
    LOGR("Settings:");
    for (std::string line; std::getline(lines, line);)
        if (!line.empty()) LOGR("  %s", line.c_str());
}

Mode Desktop() {
    HMONITOR mon = MonitorFromWindow(static_cast<HWND>(Window()), MONITOR_DEFAULTTOPRIMARY);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (GetMonitorInfoW(mon, &mi) && EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &dm))
        return {dm.dmPelsWidth, dm.dmPelsHeight};
    return {uint32_t(GetSystemMetrics(SM_CXSCREEN)), uint32_t(GetSystemMetrics(SM_CYSCREEN))};
}

Mode Output() {
    const Settings& s = Get();
    if (s.width && s.height) return {s.width, s.height};
    return Desktop();
}

// Output for every frame: the desktop mode lookup reads the registry, so it runs again only when the resolution
// setting or the window's monitor changes
Mode CachedOutput() {
    struct Key {
        uint32_t width;
        uint32_t height;
        HMONITOR monitor;
        bool operator==(const Key&) const = default;
    };
    static std::mutex lock;
    static Key key{};
    static Mode mode{};
    const Settings& s = Get();
    Key now{s.width, s.height, MonitorFromWindow(static_cast<HWND>(Window()), MONITOR_DEFAULTTOPRIMARY)};
    std::lock_guard<std::mutex> guard(lock);
    if (!(now == key) || !mode.height) {
        key = now;
        mode = Output();
    }
    return mode;
}

// asked per frame and per HUD quad: CachedOutput costs a monitor lookup, the registry only on a change
bool Widescreen() {
    if (float a = g_aspect; a > 0) return a >= 1.5f;
    const Settings& s = Get();
    if (s.console_look) return false;
    if (s.aspect) return s.aspect >= 2;
    Mode m = CachedOutput();
    return m.width * 2 >= m.height * 3;  // auto: 3:2 or wider
}

float Aspect() {
    if (float a = g_aspect; a > 0) return a;
    if (Get().console_look) return 4.0f / 3.0f;
    if (Get().aspect == 4) return 21.0f / 9.0f;
    if (Get().aspect == 3) {
        Mode m = CachedOutput();
        return m.height ? std::max(16.0f / 9.0f, float(m.width) / float(m.height)) : 16.0f / 9.0f;
    }
    return Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;
}

bool FillsScreen() {
    if (Get().console_look) return false;
    if (g_aspect.load() > 0) return g_wide_2d.load();
    return Get().aspect >= 3;
}

// Render scale is a percent of the console's own resolution, whatever the screen: 100% is the guest's height (480 lines
// for most titles: 640 x 480 at 4:3, 854 x 480 at 16:9, 1120 x 480 at 21:9), 225% is 1080 lines. It sets how much the
// frame is oversampled or downsampled on its way to the screen.
float RenderScale(uint32_t) {
    if (g_native_render || Get().console_look) return 1.0f;
    return std::max(Get().render_scale / 100.0f, 0.1f);
}

}  // namespace app
