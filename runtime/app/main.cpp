// the host: window, message loop, crash dumps; the game is described by app::kGame
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#include <intrin.h>
#include <timeapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cwchar>
#include <thread>
#include <vector>

#include <imgui.h>
#include <backends/imgui_impl_win32.h>

#include "app/app.h"
#include "core/input.h"
#include "core/diag.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "image_symbols.h"
#include "kernel/kernel.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);
void DumpAudio();  // xdk/dsound.cpp

namespace app {

namespace {

HWND g_hwnd = nullptr;
constexpr UINT kApplyDisplay = WM_APP + 1, kOpenWindow = WM_APP + 2;
bool g_mode_changed = false;
bool g_apply_posted = false;  // a display apply is waiting in the queue or running

// the newest few dumps stay: a player never clears the folder
void PruneCrashDumps(const std::filesystem::path& dir) {
    constexpr size_t kKeep = 10;
    std::vector<std::filesystem::path> dumps;
    std::error_code ec;
    for (auto& e : std::filesystem::directory_iterator(dir, ec))
        if (e.path().extension() == L".dmp") dumps.push_back(e.path());
    std::sort(dumps.begin(), dumps.end());  // the names carry the time: oldest first
    for (size_t i = 0; i + kKeep < dumps.size(); i++) std::filesystem::remove(dumps[i], ec);
}

// once, and not under a debugger: otherwise the window just vanishes and the player has no idea what to send
void TellPlayerAboutCrash() {
    static std::atomic<bool> told{false};
    if (IsDebuggerPresent() || told.exchange(true)) return;
    std::wstring text = L"The game stopped because of an error.\n\nTo report it, send logs\\" +
                        std::filesystem::path(logx::Path()).filename().wstring() +
                        L" and the newest file in CrashDumps, both in the game's folder.";
    MessageBoxW(nullptr, text.c_str(), kGame.short_title, MB_ICONERROR | MB_TOPMOST | MB_SETFOREGROUND);
}

// crash dump in CrashDumps beside the exe
LONG WINAPI WriteCrashDump(EXCEPTION_POINTERS* e) {
    // the dump holds no guest memory: the guest registers and return addresses go to the log
    if (kernel::Thread* t = kernel::Current(); e && t && t->ctx) {
        auto* r = e->ExceptionRecord;
        LOGE("exception %08lX at %p on guest thread %X", r->ExceptionCode, r->ExceptionAddress, t->id);
        if (r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r->NumberParameters >= 2) {
            uint64_t va = r->ExceptionInformation[1], g = uint64_t(reinterpret_cast<uintptr_t>(kernel::g_base));
            LOGE("  %s %llX, guest %08llX", r->ExceptionInformation[0] ? "write" : "read", (unsigned long long)va,
                 (unsigned long long)(va - g));
        }
        kernel::LogGuestStack(*t->ctx, 256);
    }
    auto dir = ExeDir() / "CrashDumps";
    CreateDirectoryW(dir.c_str(), nullptr);
    SYSTEMTIME t;
    GetLocalTime(&t);
    wchar_t name[64];
    swprintf(name, 64, L"%ls.%04u.%02u.%02u_%02u.%02u.%02u.dmp", kGame.name, t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute,
             t.wSecond);
    HANDLE f = CreateFileW((dir / name).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        MINIDUMP_EXCEPTION_INFORMATION info{GetCurrentThreadId(), e, FALSE};
        MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), f,
                          MINIDUMP_TYPE(MiniDumpWithDataSegs | MiniDumpWithHandleData | MiniDumpWithThreadInfo |
                                        MiniDumpWithUnloadedModules | MiniDumpWithIndirectlyReferencedMemory),
                          e ? &info : nullptr, nullptr, nullptr);
        CloseHandle(f);
        PruneCrashDumps(dir);
    }
    logx::Flush();
    TellPlayerAboutCrash();
    return EXCEPTION_CONTINUE_SEARCH;
}

void DumpThreads() {
    gpu::g_capture = true;
    DumpAudio();
    kernel::DumpFiles();
    for (auto& t : kernel::Threads())
        if (t->ctx) {
            LOGR("thread %X", t->id);
            kernel::LogGuestStack(*t->ctx, 32);
        }
}

// XBE_AUTODUMP=<seconds>: the F3 report at that time and 20 s later, for a hang nobody was there to press F3 in
void StartAutoDump() {
    const char* v = std::getenv("XBE_AUTODUMP");
    int seconds = v ? std::atoi(v) : 0;
    if (seconds <= 0) return;
    std::thread([seconds] {
        for (int i = 0; i < 2; i++) {
            std::this_thread::sleep_for(std::chrono::seconds(i ? 20 : seconds));
            DumpThreads();
            logx::Flush();
        }
    }).detach();
}

// window thread only
void ApplyNow() {
    const Settings& s = Get();
    HMONITOR mon = MonitorFromWindow(g_hwnd, MONITOR_DEFAULTTOPRIMARY);
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    GetMonitorInfoW(mon, &mi);
    if (g_mode_changed) {
        ChangeDisplaySettingsExW(mi.szDevice, nullptr, nullptr, 0, nullptr);
        g_mode_changed = false;
    }
    Mode out = Output();
    LONG_PTR visible = IsWindowVisible(g_hwnd) ? WS_VISIBLE : 0;  // a window held back for a splash or handover stays so
    DEVMODEW desktop{};
    desktop.dmSize = sizeof(desktop);
    EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &desktop);
    // the desktop's own size is no mode change: switching to it anyway blanks the screen for nothing
    if (s.display_mode == DisplayMode::Fullscreen && s.width && s.height &&
        (s.width != desktop.dmPelsWidth || s.height != desktop.dmPelsHeight)) {
        DEVMODEW dm{};
        dm.dmSize = sizeof(dm);
        dm.dmPelsWidth = s.width;
        dm.dmPelsHeight = s.height;
        dm.dmFields = DM_PELSWIDTH | DM_PELSHEIGHT;
        g_mode_changed = ChangeDisplaySettingsExW(mi.szDevice, &dm, nullptr, CDS_FULLSCREEN, nullptr) == DISP_CHANGE_SUCCESSFUL;
        GetMonitorInfoW(mon, &mi);
    }
    if (s.display_mode == DisplayMode::Windowed) {
        RECT r{0, 0, LONG(out.width), LONG(out.height)};
        AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
        int w = r.right - r.left, h = r.bottom - r.top;
        const RECT& a = mi.rcWork;
        SetWindowLongPtrW(g_hwnd, GWL_STYLE, WS_OVERLAPPEDWINDOW | visible);
        SetWindowPos(g_hwnd, HWND_NOTOPMOST, a.left + (a.right - a.left - w) / 2, a.top + (a.bottom - a.top - h) / 2, w, h,
                     SWP_FRAMECHANGED);
    } else {
        const RECT& m = mi.rcMonitor;
        SetWindowLongPtrW(g_hwnd, GWL_STYLE, WS_POPUP | visible);
        SetWindowPos(g_hwnd, HWND_NOTOPMOST, m.left, m.top, m.right - m.left, m.bottom - m.top, SWP_FRAMECHANGED);
    }
}

// mouse look (Settings::mouse_look): the cursor hidden and held in the window while the mouse plays the right stick
void HoldCursor(HWND hwnd) {
    static bool held = false;
    bool want = input::MouseLooking();
    if (want) {
        RECT r;
        GetClientRect(hwnd, &r);
        MapWindowPoints(hwnd, nullptr, reinterpret_cast<POINT*>(&r), 2);
        ClipCursor(&r);
    } else if (held) {
        ClipCursor(nullptr);
    }
    held = want;
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    // mouse look: raw movement, the cursor kept hidden in the window
    if (msg == WM_INPUT && kGame.mouse_look) {
        RAWINPUT ri;
        UINT size = sizeof(ri);
        if (GetRawInputData(reinterpret_cast<HRAWINPUT>(lp), RID_INPUT, &ri, &size, sizeof(RAWINPUTHEADER)) != UINT(-1) &&
            ri.header.dwType == RIM_TYPEMOUSE && !(ri.data.mouse.usFlags & MOUSE_MOVE_ABSOLUTE) && input::MouseLooking())
            input::MouseMoved(ri.data.mouse.lLastX, ri.data.mouse.lLastY);
        HoldCursor(hwnd);
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
    if (msg == WM_SETCURSOR && kGame.mouse_look && LOWORD(lp) == HTCLIENT) {
        HoldCursor(hwnd);
        if (input::MouseLooking()) {
            SetCursor(nullptr);
            return TRUE;
        }
    }
    {
        std::lock_guard lock(UiLock());
        if (ImGui::GetCurrentContext() && ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) return 1;
    }
    if (intptr_t result = 0; kGame.message && kGame.message(hwnd, msg, wp, lp, &result)) return result;
    // Alt+Enter: a window against the full screen mode last used (borderless when the game started in a window), saved
    // as the settings window's display mode is, and applied now
    if (msg == WM_SYSKEYDOWN && wp == VK_RETURN && (lp & (1 << 29))) {
        if (!(lp & (1 << 30))) {
            static DisplayMode full = DisplayMode::Borderless;
            {
                std::lock_guard lock(UiLock());
                Settings& s = Get();
                if (s.display_mode != DisplayMode::Windowed) full = s.display_mode;
                s.display_mode = s.display_mode == DisplayMode::Windowed ? full : DisplayMode::Windowed;
                Save();
            }
            LOGR("Alt+Enter: %s", Get().display_mode == DisplayMode::Windowed    ? "window"
                                  : Get().display_mode == DisplayMode::Borderless ? "borderless window"
                                                                                  : "full screen");
            ApplyNow();
        }
        return 0;
    }
    if (msg == WM_SYSCHAR && wp == '\r') return 0;  // no beep for Alt+Enter
    switch (msg) {
        case WM_KEYDOWN:
            if (wp == VK_F1 && !(lp & (1 << 30)) && kGame.settings_window) ToggleOverlay();
            if (wp == VK_F3) DumpThreads();
            if (wp == kGame.screenshot_key && kGame.screenshot_key && !(lp & (1 << 30))) RequestScreenshot();
            if (wp == VK_F2 && !(lp & (1 << 30))) {
                // info logging and the perf lines, on for the part of a run that is looked at
                bool on = !logx::All();
                if (on) LOGR("log: F2, info and perf lines on");
                logx::SetAll(on);
                diag::PerfFlag() = on;
                if (!on) LOGR("log: F2, info and perf lines off");
            }
            if (wp == VK_ESCAPE && !OverlayOpen()) PostMessageW(hwnd, WM_CLOSE, 0, 0);
            return 0;
        case WM_ACTIVATE:
            if (LOWORD(wp) == WA_INACTIVE) {
                // a changed display mode steps aside for the desktop, minimized, and comes back on return; not while
                // handing over to the next instance, which runs in the same mode
                if (g_mode_changed && !kernel::g_relaunching) {
                    MONITORINFOEXW mi{};
                    mi.cbSize = sizeof(mi);
                    GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), &mi);
                    ChangeDisplaySettingsExW(mi.szDevice, nullptr, nullptr, 0, nullptr);
                    g_mode_changed = false;
                    ShowWindow(hwnd, SW_MINIMIZE);
                }
            } else if (Get().display_mode == DisplayMode::Fullscreen && Get().width && Get().height && !g_mode_changed &&
                       IsWindowVisible(hwnd) && !g_apply_posted) {
                // once: restoring the window activates it again from inside the apply, and a second apply switched
                // the mode back and forth, after which presents were not taken for a while (the game stood still
                // until the next alt-tab)
                g_apply_posted = true;
                PostMessageW(hwnd, kApplyDisplay, 0, 0);
            }
            break;
        case kApplyDisplay:
            if (IsIconic(hwnd)) ShowWindow(hwnd, SW_RESTORE);
            ApplyNow();
            g_apply_posted = false;
            return 0;
        case kOpenWindow:
            CloseSplash();
            if (wp) ApplyNow();
            ShowWindow(hwnd, SW_SHOW);
            SetForegroundWindow(hwnd);
            return 0;
        case WM_CLOSE:
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

}  // namespace

std::filesystem::path ExeDir() {
    wchar_t p[MAX_PATH];
    GetModuleFileNameW(nullptr, p, MAX_PATH);
    return std::filesystem::path(p).parent_path();
}

int Instance() {
    static const int n = [] {
        const wchar_t* p = std::wcsstr(GetCommandLineW(), L"--instance");
        return p ? std::max(0, std::min(8, _wtoi(p + 10))) : 0;
    }();
    return n;
}

void* Window() { return g_hwnd; }

std::recursive_mutex& UiLock() {
    static std::recursive_mutex m;
    return m;
}

void ApplyDisplay() { PostMessageW(g_hwnd, kApplyDisplay, 0, 0); }
void OpenGameWindow(bool apply) { SendMessageW(g_hwnd, kOpenWindow, apply, 0); }

// the game window's monitor's refresh rate, read again each second (a mode change, a move to another monitor); 0
// when unreadable
uint32_t RefreshRate() {
    static uint32_t rate = 0;
    static ULONGLONG next = 0;
    if (ULONGLONG now = GetTickCount64(); now >= next) {
        next = now + 1000;
        MONITORINFOEXW mi{};
        mi.cbSize = sizeof(mi);
        DEVMODEW mode{};
        mode.dmSize = sizeof(mode);
        rate = GetMonitorInfoW(MonitorFromWindow(g_hwnd, MONITOR_DEFAULTTOPRIMARY), &mi) &&
                       EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &mode) && mode.dmDisplayFrequency > 1
                   ? mode.dmDisplayFrequency
                   : 0;
    }
    return rate;
}

namespace {
std::atomic<uint32_t> g_engine_fps{0};
}  // namespace

void SetEngineFps(uint32_t fps) { g_engine_fps = fps; }

void Pace(uint32_t interval) {
    using clock = std::chrono::steady_clock;
    static clock::time_point next = clock::now();
    uint32_t cap = g_step_rate ? g_step_rate.load() : Get().fps_cap;
    if (cap == kFpsCapRefresh) {
        // a few frames under the refresh rate keeps a variable-refresh display inside its range
        constexpr uint32_t kRefreshMargin = 3;
        cap = RefreshRate();
        if (cap > 2 * kRefreshMargin) cap -= kRefreshMargin;
    }
    // the cap is the user's: 0 leaves the frame rate unlimited, otherwise the console's rate holds it back
    if (cap) {
        uint32_t console = g_engine_fps ? g_engine_fps.load() : 60 / std::clamp<uint32_t>(interval, 1, 4);
        cap = std::min(cap, console);
    }
    auto now = clock::now();
    if (!cap) {
        next = now;
        return;
    }
    auto period = std::chrono::nanoseconds(1000000000ull / cap);
    next += period;
    if (next < now - period) next = now;
    while (clock::now() + std::chrono::milliseconds(2) < next) Sleep(1);
    while (clock::now() < next) std::this_thread::yield();
}

}  // namespace app

namespace {

// relaunched: the previous instance's window (kernel::Relaunch), so this one opens on the same monitor
RECT StartRect() {
    RECT r{0, 0, 1280, 720};
    RECT from{};
    const wchar_t* p = std::wcsstr(GetCommandLineW(), L" --window ");
    if (p && swscanf(p + 10, L"%ld,%ld,%ld,%ld", &from.left, &from.top, &from.right, &from.bottom) == 4) r = from;
    return r;
}

}  // namespace

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int) {
    // the exe and the game code it builds target x86-64-v2: an older processor would stop at the first SSE4.2 or
    // POPCNT instruction without a word
    if (int r[4] = {}; __cpuid(r, 1), !(r[2] & (1 << 20)) || !(r[2] & (1 << 23))) {
        MessageBoxW(nullptr, L"This game needs a processor with SSE4.2 and POPCNT: Intel from 2008 or AMD from 2011 on.",
                    app::kGame.short_title, MB_ICONERROR);
        return 1;
    }
    SetUnhandledExceptionFilter(app::WriteCrashDump);
    std::signal(SIGABRT, [](int) { app::WriteCrashDump(nullptr); });
    timeBeginPeriod(1);
    // debugging aid: the console has one CPU, titles lean on it for ordering between threads
    if (const char* one = std::getenv("XBE_ONE_CORE"); one && *one == '1') {
        DWORD_PTR proc = 0, sys = 0;
        if (GetProcessAffinityMask(GetCurrentProcess(), &proc, &sys) && proc)
            SetProcessAffinityMask(GetCurrentProcess(), proc & (~proc + 1));
    }
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    // one log a session: a relaunch into another image carries on its predecessor's
    bool relaunched = std::wcsstr(GetCommandLineW(), L"--relaunched") != nullptr;
    std::string log = app::kGame.log;
    if (app::Instance() > 1) log += "-" + std::to_string(app::Instance());
    logx::Init((app::ExeDir() / "logs").string(), log, relaunched);
    app::Load();
    app::StartAutoDump();
    if (app::kGame.init) app::kGame.init();
    if (relaunched && !logx::kVerbose) LOGR("Relaunched: %s", IMAGE_XBE);
    else app::LogSystem();

    app::GameFiles game;
    if (!app::FindGame(game)) return 1;
    if (!app::PrepareGameCode(game)) return 1;

    bool splash = app::OpenSplash(), handover = app::StartHandover();

    WNDCLASSEXW wc{sizeof(wc)};
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = app::WndProc;
    wc.hInstance = inst;
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    wc.hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
    wc.lpszClassName = app::kGame.name;
    RegisterClassExW(&wc);
    RECT start = StartRect();
    app::g_hwnd = CreateWindowExW(0, wc.lpszClassName, app::kGame.title, WS_POPUP, start.left, start.top,
                                  start.right - start.left, start.bottom - start.top, nullptr, nullptr, inst, nullptr);
    // mouse look: the mouse's raw movement (WM_INPUT), not the cursor's, which stops at the screen's edge
    if (app::kGame.mouse_look) {
        RAWINPUTDEVICE rid{0x01, 0x02, 0, app::g_hwnd};  // generic desktop, mouse
        if (!RegisterRawInputDevices(&rid, 1, sizeof(rid))) LOGW("input: raw mouse input not registered (%lu)", GetLastError());
    }
    // behind a splash the window stays hidden until the game's first frame; handed over, it is set up hidden
    if (handover) {
        app::ApplyNow();
    } else if (!splash) {
        app::ApplyNow();
        ShowWindow(app::g_hwnd, SW_SHOW);
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    ImGui_ImplWin32_Init(app::g_hwnd);
    app::OverlayInit();

    input::Init();
    app::SetTitleIcon(app::g_hwnd, game.xbe);
    if (app::kGame.window) app::kGame.window(app::g_hwnd);
    std::wstring hdd = app::Instance() > 1 ? L"hdd" + std::to_wstring(app::Instance()) : L"hdd";
    std::filesystem::path hdd_dir = app::kGame.hard_disk ? app::kGame.hard_disk(hdd) : app::ExeDir() / hdd;
    if (app::Instance())
        SetWindowTextW(app::g_hwnd, (std::wstring(app::kGame.title) + L" [" + std::to_wstring(app::Instance()) + L"]").c_str());
    if (!kernel::Boot(std::move(game.xbe), IMAGE_XBE, game.dir.string(), hdd_dir.string())) {
        MessageBoxW(app::g_hwnd, L"The game failed to start, see the log in the logs folder.", app::kGame.short_title,
                    MB_ICONERROR);
        return 1;
    }

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    if (app::g_mode_changed) ChangeDisplaySettingsW(nullptr, 0);
    logx::Flush();
    kernel::Shutdown(0);
}
