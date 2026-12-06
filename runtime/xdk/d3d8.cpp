// Direct3D 8 (XDK 4831, 5659 and 5849) entry points the title calls, implemented on the host renderer.
// Resource creation, locking and the XG helpers stay recompiled: they only manage memory.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cwchar>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "app/app.h"
#include "core/diag.h"
#include "gpu/backend.h"
#include "gpu/shaders.h"
#include "gpu/simple_dirty.h"
#include "gpu/texture.h"
#include "gpu/vertex.h"
#include "xdk/d3d8.h"
#include "xdk/hle.h"
#include "xdk/layout.h"
#include "xdk/state_numbering.h"

using namespace kernel;

namespace dispatch
{
    bool InCode(uint32_t va); // cpu/dispatch.cpp
}

// configs written before the SDK knew the name
#ifndef SYM_D3DDevice_BeginPush
#define SYM_D3DDevice_BeginPush FFFFFE00
#define HAS_D3DDevice_BeginPush 0
#endif
#ifndef SYM_D3DDevice_EndPush
#define SYM_D3DDevice_EndPush FFFFFE01
#define HAS_D3DDevice_EndPush 0
#endif
#ifndef HAS_D3D_FvfShader
#define SYM_D3D_FvfShader 0
#define HAS_D3D_FvfShader 0
#endif
#ifndef HAS_D3D_InternalAddRef
#define SYM_D3D_InternalAddRef 0
#define HAS_D3D_InternalAddRef 0
#endif
#ifndef HAS_D3D_InternalRelease
#define SYM_D3D_InternalRelease 0
#define HAS_D3D_InternalRelease 0
#endif
#ifndef HAS_D3D_InitDefaultState
#define SYM_D3D_InitDefaultState 0
#define HAS_D3D_InitDefaultState 0
#endif
#ifndef SYM_D3DDevice_SetPalette
#define SYM_D3DDevice_SetPalette FFFFFE02
#define HAS_D3DDevice_SetPalette 0
#endif
#ifndef SYM_D3DDevice_UpdateOverlay
#define SYM_D3DDevice_UpdateOverlay FFFFFE0B
#define HAS_D3DDevice_UpdateOverlay 0
#endif
#ifndef SYM_D3DDevice_GetVertexShaderFunction
#define SYM_D3DDevice_GetVertexShaderFunction FFFFFE03
#define HAS_D3DDevice_GetVertexShaderFunction 0
#endif
#ifndef SYM_D3DDevice_GetTile
#define SYM_D3DDevice_GetTile FFFFFE04
#define HAS_D3DDevice_GetTile 0
#endif
#ifndef SYM_D3DDevice_SetRenderTargetFast
#define SYM_D3DDevice_SetRenderTargetFast FFFFFE05
#define HAS_D3DDevice_SetRenderTargetFast 0
#endif
#ifndef SYM_D3DDevice_LoadVertexShaderProgram
#define SYM_D3DDevice_LoadVertexShaderProgram FFFFFE06
#define HAS_D3DDevice_LoadVertexShaderProgram 0
#endif
#ifndef SYM_D3DDevice_GetRasterStatus
#define SYM_D3DDevice_GetRasterStatus FFFFFE07
#define HAS_D3DDevice_GetRasterStatus 0
#endif
#ifndef SYM_D3DDevice_Reset
#define SYM_D3DDevice_Reset FFFFFE08
#define HAS_D3DDevice_Reset 0
#endif
#ifndef SYM_D3DDevice_RunPushBuffer
#define SYM_D3DDevice_RunPushBuffer FFFFFE09
#define HAS_D3DDevice_RunPushBuffer 0
#endif
#ifndef SYM_D3D_BlockOnNonSurfaceResource
#define SYM_D3D_BlockOnNonSurfaceResource FFFFFE0A
#define HAS_D3D_BlockOnNonSurfaceResource 0
#endif
#ifndef SYM_D3DDevice_SetBackBufferScale
#define SYM_D3DDevice_SetBackBufferScale FFFFFE0C
#define HAS_D3DDevice_SetBackBufferScale 0
#endif
#ifndef SYM_D3DDevice_DrawIndexedVerticesUP
#define SYM_D3DDevice_DrawIndexedVerticesUP FFFFFE0D
#define HAS_D3DDevice_DrawIndexedVerticesUP 0
#endif
#ifndef SYM_D3DDevice_Present
#define SYM_D3DDevice_Present FFFFFE0E
#define HAS_D3DDevice_Present 0
#endif
#ifndef SYM_D3DDevice_GetBackBuffer
#define SYM_D3DDevice_GetBackBuffer FFFFFE0F
#define HAS_D3DDevice_GetBackBuffer 0
#endif
#ifndef SYM_D3DDevice_GetDepthStencilSurface
#define SYM_D3DDevice_GetDepthStencilSurface FFFFFE10
#define HAS_D3DDevice_GetDepthStencilSurface 0
#endif
#ifndef SYM_D3DDevice_SetVertexShaderConstant
#define SYM_D3DDevice_SetVertexShaderConstant FFFFFE11
#define HAS_D3DDevice_SetVertexShaderConstant 0
#endif
#ifndef SYM_D3DDevice_SetVertexShaderInput
#define SYM_D3DDevice_SetVertexShaderInput FFFFFE12
#define HAS_D3DDevice_SetVertexShaderInput 0
#endif
#ifndef SYM_D3DDevice_SetVertexShaderInputDirect
#define SYM_D3DDevice_SetVertexShaderInputDirect FFFFFE13
#define HAS_D3DDevice_SetVertexShaderInputDirect 0
#endif
#ifndef SYM_D3DDevice_SelectVertexShaderDirect
#define SYM_D3DDevice_SelectVertexShaderDirect FFFFFE14
#define HAS_D3DDevice_SelectVertexShaderDirect 0
#endif

namespace d3d
{

    namespace
    {

        // D3D globals of this build
        constexpr hle::Va kDevice = SYM(D3D_Device); // the static CDevice, g_pDevice points at it
        constexpr hle::Va kDevicePtr = SYM(D3D_pDevice);
        constexpr hle::Va kIndexData = SYM(D3D_IndexData); // index data base the inline draws read
        constexpr hle::Va kDirtyFlags = SYM(D3D_DirtyFlags);
        constexpr hle::Va kTextureState = SYM(D3D_DeferredTextureState); // [4][32]
        constexpr hle::Va kRenderState = SYM(D3D_RenderState);           // [166]
        constexpr hle::Va kStreams = SYM(D3D_Streams);                   // [16] stride, offset, buffer
        constexpr hle::Va kSimpleEncode = SYM(D3D_SimpleRenderStateEncode);

        // CDevice fields mirrored so the recompiled getters and resource code see what the XDK would
        constexpr uint32_t kDevPush = XDK_CDevice_Push, kDevThreshold = XDK_CDevice_PushThreshold,
                           kDevBaseVertex = XDK_CDevice_BaseVertex, kDevIndexBuffer = XDK_CDevice_IndexBuffer,
                           kDevTextures = XDK_CDevice_Textures, kDevRenderTarget = XDK_CDevice_RenderTarget,
                           kDevDepth = XDK_CDevice_Depth, kDevSwapCount = XDK_CDevice_SwapCount,
                           kDevBackBuffer = XDK_CDevice_BackBuffer, kDevFrontBuffer = XDK_CDevice_FrontBuffer,
                           kDevZScale = XDK_CDevice_ZScale, kDevSuperX = XDK_CDevice_SuperSampleX,
                           kDevSuperY = XDK_CDevice_SuperSampleY, kDevTransforms = XDK_CDevice_Transforms,
                           kDevPalettes = XDK_CDevice_Palettes;
        constexpr uint32_t kStageStates = XDK_TextureState_Stage, kStreamSize = XDK_Stream_Size;

        gpu::State g_state;
        std::unique_ptr<gpu::Backend> g_backend;

        // XDK 4361 numbers its render states differently from the 5849 table gpu/state.h indexes: the deferred block starts at 82
        // and 4 states the 5849 build has between color vertex and the material sources, and 4 more between the sources and
        // ambient, are not there; the complex block starts at 117 where 5849 starts at 136. The library's own defaults give the
        // anchors: fog end and density 1.0 at 85 and 86, the material sources 2, 1, 0, 0 at 96 to 99, point size 1.0 at 106,
        // point size max 64.0 at 113, fill modes at 120 and 121.
        constexpr bool kXdk4361States = XDK_RenderState_Numbering == 4361;
        constexpr uint32_t kNoState = 0xFFFFFFFFu;
        // The other generations (3948, 4039) come from the layout's StateNumbering, through xdk/state_numbering.h's tables.
        constexpr auto &kNumbering = xdk::states::kNumbering;
        constexpr uint32_t kDeferredFirstGuest = kXdk4361States ? 82 : kNumbering.deferred_first;
        constexpr uint32_t kComplexFirstGuest = kXdk4361States ? 117 : kNumbering.rs[gpu::kRsComplexFirst];

        // the guest table slot of a host state, kNoState when this build has none
        constexpr uint32_t GuestSlot(uint32_t host)
        {
            if (!kXdk4361States)
                return host < gpu::kRsMax ? kNumbering.rs[host] : kNoState;
            if (host >= 92 && host <= 105)
                return host - 10; // fog to color vertex
            if (host >= 110 && host <= 113)
                return host - 14; // material sources
            if (host == 115)
                return 105; // ambient
            if (host >= 116 && host <= 123)
                return host - 10; // points
            if (host >= 136 && host <= 164)
                return host - 19; // pixel shader texture modes to rop z read
            return kNoState;
        }

        // the host state of a guest table slot, kNoState when the host keeps none
        constexpr uint32_t HostState(uint32_t guest)
        {
            if (!kXdk4361States)
                return xdk::states::RsFromTitle(guest);
            if (guest >= 82 && guest <= 95)
                return guest + 10;
            if (guest >= 96 && guest <= 99)
                return guest + 14;
            if (guest == 105)
                return 115;
            if (guest >= 106 && guest <= 113)
                return guest + 10;
            if (guest >= 117 && guest <= 145)
                return guest + 19;
            return kNoState;
        }
        std::recursive_mutex g_lock;

        // every write to g_state.simple goes through here or marks it; a value it already holds is not marked, so the
        // backend does not compare its piece again
        void SetSimple(uint32_t method, uint32_t v)
        {
            uint32_t &slot = g_state.simple[method >> 2];
            if (slot == v)
                return;
            slot = v;
            gpu::MarkSimple(method >> 2);
        }

        std::unordered_map<uint32_t, std::shared_ptr<gpu::VertexShader>> g_vs;
        std::unordered_map<uint32_t, std::shared_ptr<gpu::PixelShader>> g_ps;
        std::array<uint32_t, 3> g_buffers{}; // front, back surfaces
        uint32_t g_buffer_count = 2;
        uint32_t g_interval = 1; // vertical blanks a frame stays up: 1 for ONE (and IMMEDIATE), 2 for TWO, 3 for THREE
        uint32_t g_depth = 0;
        // the console's frame buffers are the multisample factor times the asked size, and after SetBackBufferScale it draws
        // to only their top-left part; CopyRects blits those pixels as they lie
        uint32_t g_ms_x = 1, g_ms_y = 1;
        float g_bb_x = 1, g_bb_y = 1;
        uint32_t g_scratch_push = 0, g_scratch_size = 0;
        uint32_t g_walk = 0; // first scratch command not read yet

        uint32_t Dev(uint32_t off) { return R32(kDevice + off); }
        void SetDev(uint32_t off, uint32_t v) { W32(kDevice + off, v); }

        // The device's own references: a count in bits 19 to 22 of the resource's first dword. A surface's first one
        // also holds its parent. The library's functions do it when the image has them, inlined ones are done here.
        void AddRef(X86Context &ctx, uint32_t res)
        {
            if (!res)
                return;
            if (HAS(D3D_InternalAddRef))
            {
                GUEST_CALL(D3D_InternalAddRef, ctx, {res});
                return;
            }
            uint32_t common = R32(res);
            if (!(common & 0x780000) && (common & 0x70000) == 0x50000)
                if (uint32_t parent = R32(res + 0x14))
                    W32(parent, R32(parent) + 0x80000);
            W32(res, R32(res) + 0x80000);
        }
        void Release(X86Context &ctx, uint32_t res)
        {
            if (!res)
                return;
            if (HAS(D3D_InternalRelease))
            {
                GUEST_CALL(D3D_InternalRelease, ctx, {res});
                return;
            }
            // the library frees a resource nothing holds any more; without its function the memory stays
            auto drop = [](uint32_t r)
            {
                W32(r, R32(r) - 0x80000);
                if (!(R32(r) & 0x78FFFF))
                    LOG_FIRST(8, "d3d: resource %08X is not freed, the image has no D3D_InternalRelease", r);
            };
            uint32_t common = R32(res);
            if ((common & 0x780000) == 0x80000 && (common & 0x70000) == 0x50000)
                if (uint32_t parent = R32(res + 0x14))
                    drop(parent);
            drop(res);
        }

        void Walk(uint32_t end);

        // Hardware commands a caller still pushes go to a scratch buffer, rewound at every request once Walk has read it
        uint32_t ScratchPush(uint32_t bytes = 0)
        {
            Walk(Dev(kDevPush));
            uint32_t need = std::max<uint32_t>(0x10000, (bytes + 0x1FFF) & ~0xFFFu);
            if (need > g_scratch_size)
            {
                if (g_scratch_push)
                    mem::FreeContiguous(g_scratch_push);
                g_scratch_push = mem::AllocContiguous(need, 0, 0xFFFFFFFF, 0x1000);
                g_scratch_size = need;
            }
            SetDev(kDevPush, g_scratch_push);
            SetDev(kDevThreshold, g_scratch_push + g_scratch_size - 0x1000);
            g_walk = g_scratch_push;
            return g_scratch_push;
        }

        gpu::Surface SurfaceOf(uint32_t header)
        {
            gpu::Surface s;
            s.header = header;
            if (header)
            {
                s.data = R32(header + 4);
                s.format = R32(header + 12);
                s.size = R32(header + 16);
            }
            return s;
        }

        // hdr: a surface object to fill in rather than a new one (the title's own, or one inside the device); keep: the memory
        // it already holds is reused when large enough (the title may find that memory again another way)
        uint32_t NewSurface(uint32_t w, uint32_t h, uint32_t fmt, uint32_t bpp, uint32_t hdr = 0, bool keep = false)
        {
            uint32_t pitch = (w * bpp + 63) & ~63u;
            uint32_t phys = 0;
            if (keep && hdr && R32(hdr + 4) && R32(hdr + 16))
            {
                uint32_t size = R32(hdr + 16), had = ((size >> 24) + 1) * 64 * (((size >> 12) & 0xFFF) + 1);
                if (had >= pitch * h)
                    phys = R32(hdr + 4) & 0x0FFFFFFF;
            }
            if (!phys)
                phys = mem::PhysicalFromVirtual(mem::AllocContiguous(pitch * h, 0, 0xFFFFFFFF, 0x1000));
            if (!hdr)
                hdr = mem::AllocSystem(24);
            W32(hdr + 0, 0x000D0001); // surface, one reference, one internal reference held by the device
            W32(hdr + 4, phys);
            W32(hdr + 8, 0);
            W32(hdr + 12, 0x00010021 | (fmt << 8)); // dma A, 2D, one level
            W32(hdr + 16, (w - 1) | (h - 1) << 12 | (pitch / 64 - 1) << 24);
            W32(hdr + 20, 0);
            return hdr;
        }

        // The render states as the hardware last got them. The library pushes a state at a draw only when it changed since
        // the draw before (its lazy flush), so a recording buffer holds just those and the rest comes from the device when it
        // runs: titles record a model once and set its fog and lights before every RunPushBuffer (Otogi's sky and fog).
        constexpr uint32_t kRecordingFlag = 4; // device flags bit 2, set by BeginPushBuffer
        decltype(gpu::State::rs) g_flushed_rs{};
        bool g_rec_open = false; // a recording has put its first entry: the targets it began with

        // The host render states SyncDeferred reads from the title's table and where, worked out at compile time so a draw
        // does no numbering lookups.
        struct SyncedStates
        {
            std::array<uint16_t, gpu::kRsMax> host{};
            std::array<uint32_t, gpu::kRsMax> offset{}; // bytes into D3D_RenderState
            uint32_t count = 0;
        };
        constexpr SyncedStates MakeSyncedStates()
        {
            SyncedStates m;
            auto add = [&](uint32_t host)
            {
                if (uint32_t slot = GuestSlot(host); slot != kNoState)
                {
                    m.host[m.count] = uint16_t(host);
                    m.offset[m.count++] = slot * 4;
                }
            };
            for (uint32_t host = gpu::kRsDeferredFirst; host < gpu::kRsComplexFirst; host++)
                add(host);
            // XDK 5659 inlines SetRenderState(D3DRS_TEXTUREFACTOR, val) directly into D3D_RenderState
            add(gpu::kRsTextureFactor);
            return m;
        }
        constexpr SyncedStates kSyncedStates = MakeSyncedStates();

        // bytes of each texture stage state from the start of its stage in D3D_DeferredTextureState
        constexpr std::array<uint32_t, gpu::kTssBumpEnvMat00> MakeStageOffsets()
        {
            std::array<uint32_t, gpu::kTssBumpEnvMat00> o{};
            for (uint32_t i = 0; i < o.size(); i++)
                o[i] = kNumbering.tss[i] * 4;
            return o;
        }
        constexpr auto kStageOffsets = MakeStageOffsets();

        void SyncDeferred()
        {
            const uint8_t *rs = static_cast<const uint8_t *>(HostPtr(kRenderState));
            for (uint32_t i = 0; i < kSyncedStates.count; i++)
                std::memcpy(&g_state.rs[kSyncedStates.host[i]], rs + kSyncedStates.offset[i], 4);
            const uint8_t *tss = static_cast<const uint8_t *>(HostPtr(kTextureState));
            for (uint32_t s = 0; s < 4; s++, tss += kStageStates * 4)
                for (uint32_t i = 0; i < kStageOffsets.size(); i++)
                    std::memcpy(&g_state.tss[s][i], tss + kStageOffsets[i], 4);
            if (!(Dev(XDK_CDevice_Flags) & kRecordingFlag))
                g_flushed_rs = g_state.rs;
        }

        // old

        // void SyncDeferred() {
        //  deferred states live in the title's memory, the inline SetRenderState and SetTextureStageState write them
        //    for (uint32_t host = gpu::kRsDeferredFirst; host < gpu::kRsComplexFirst; host++)
        //        if (uint32_t slot = GuestSlot(host); slot != kNoState) g_state.rs[host] = R32(kRenderState + slot * 4);
        //    for (int s = 0; s < 4; s++)
        //        for (uint32_t i = 0; i < gpu::kTssBumpEnvMat00; i++)
        //            g_state.tss[s][i] = R32(kTextureState + (s * kStageStates + kNumbering.tss[i]) * 4);
        //    if (!(Dev(XDK_CDevice_Flags) & kRecordingFlag)) g_flushed_rs = g_state.rs;
        //}

        float ZScale(const gpu::Surface &zs)
        {
            uint32_t f = zs.header ? (zs.format >> 8) & 0xFF : 0x2E;
            return f == 0x2C || f == 0x30 ? 65535.0f : 16777215.0f;
        }

        bool g_own_constants = false; // D3DSCM_NORESERVEDCONSTANTS: c-38 and c-37 are the title's

        // c-38 and c-37 hold the viewport scale and offset, as D3D_GetViewportOffsetAndScale computes them
        void UpdateViewportConstants()
        {
            auto &v = g_state.viewport;
            g_state.zscale = ZScale(g_state.zs);
            float hw = v.w * 0.5f, hh = v.h * 0.5f;
            if (!g_own_constants)
            {
                g_state.vsc[58] = {hw, -hh, (v.max_z - v.min_z) * g_state.zscale, 0};
                g_state.vsc[59] = {v.x + g_state.ss_offset_x + hw, v.y + g_state.ss_offset_y + hh, v.min_z * g_state.zscale, 0};
            }
            // the viewport as the library's SetViewport stores it, for inlined readers
            if (XDK_CDevice_Viewport != xdk::kUnknown)
            {
                uint32_t p = kDevice + XDK_CDevice_Viewport;
                W32(p, v.x);
                W32(p + 4, v.y);
                W32(p + 8, v.w);
                W32(p + 12, v.h);
                std::memcpy(HostPtr(p + 16), &v.min_z, 4);
                std::memcpy(HostPtr(p + 20), &v.max_z, 4);
            }
        }

        // The guest's render state table ends where D3D_Streams begins; states past that point are kept only on the host
        constexpr uint32_t kRenderStateSlots = XDK_StateNumbering == 5659 ? (kStreams - kRenderState) / 4 : kNumbering.count;

        void SetComplex(uint32_t rs, uint32_t v)
        {
            g_state.rs[rs] = v;
            uint32_t slot = GuestSlot(rs);
            if (slot < kRenderStateSlots)
                W32(kRenderState + slot * 4, v); // titles read their states back from the library's table
        }

        // a texture stage state as the library stores it, in the title's numbering
        void StoreTss(uint32_t stage, uint32_t tss, uint32_t v)
        {
            g_state.tss[stage][tss] = v;
            W32(kTextureState + (stage * kStageStates + kNumbering.tss[tss]) * 4, v);
        }

        // The library's default render and texture stage states; its pushes land in the scratch buffer
        void ApplyDefaultStates(X86Context &ctx)
        {
            if (HAS(D3D_InitDefaultState))
                GUEST_CALL(D3D_InitDefaultState, ctx, {});
            else
                LOG_FIRST(1, "d3d: the image has no D3D_InitDefaultState, default states were not applied");
        }

        // a surface object the title made and put in D3DPRESENT_PARAMETERS (BufferSurfaces, DepthStencilSurface), else 0
        uint32_t GivenSurface(uint32_t at)
        {
            uint32_t s = R32(at);
            return s && mem::IsCommitted(s) && mem::IsCommitted(s + 23) && (R32(s) >> 16 & 7) == 5 ? s : 0;
        }

        // The frame buffers a D3DPRESENT_PARAMETERS asks for become the device's targets, the viewport covers them. The
        // renderer is made at the first ones' size. Surface objects the title made itself (BufferSurfaces, back buffer
        // first, and DepthStencilSurface) become the buffers, in this size and format.
        void SetFrameBuffers(const char *caller, uint32_t pp)
        {
            uint32_t w = R32(pp), h = R32(pp + 4), fmt = R32(pp + 8), count = std::max<uint32_t>(R32(pp + 12), 1);
            uint32_t auto_depth = R32(pp + 0x20), depth_fmt = R32(pp + 0x24), interval = R32(pp + 0x30);
            if (!w)
                w = 640;
            if (!h)
                h = 480;
            g_interval = (interval & 7) == 4 ? 3 : std::clamp<uint32_t>(interval & 7, 1, 2);
            // where the library's own CreateDevice keeps the interval (3948)
            if (XDK_CDevice_PresentInterval != xdk::kUnknown)
                SetDev(XDK_CDevice_PresentInterval, interval);
            uint32_t ms = R32(pp + 0x10); // D3DMULTISAMPLE_TYPE: samples across in bits 4-7, down in bits 0-3
            g_ms_x = std::max<uint32_t>(ms >> 4 & 0xF, 1);
            g_ms_y = std::max<uint32_t>(ms & 0xF, 1);
            // older XDKs' parameters end before these fields (3948's after the presentation interval): what follows there is
            // the caller's stack
            uint32_t given[3] = {}, given_depth = 0;
            if (XDK_PresentParams_BufferSurfaces != xdk::kUnknown)
            {
                for (uint32_t i = 0; i < 3; i++)
                    given[i] = GivenSurface(pp + XDK_PresentParams_BufferSurfaces + i * 4);
                given_depth = GivenSurface(pp + XDK_PresentParams_BufferSurfaces + 12);
            }
            if (given_depth && !auto_depth)
                depth_fmt = R32(given_depth + 12) >> 8 & 0xFF;
            LOGI("d3d: %s %ux%u format %X buffers %u depth %u format %X interval %X flags %X", caller, w, h, fmt, count,
                 auto_depth, depth_fmt, interval, R32(pp + 0x28));
            uint32_t color_fmt = gpu::LinearColorFormat(fmt);
            uint32_t zf = auto_depth || given_depth ? gpu::LinearDepthFormat(depth_fmt) : 0;
            // surfaces of the same shape are kept: a title wraps their memory in textures of its own across a Reset
            static std::array<uint32_t, 7> made{};
            std::array<uint32_t, 7> asked{w, h, color_fmt, std::min<uint32_t>(count + 1, 3), zf, given[0], given_depth};
            if (asked != made)
            {
                made = asked;
                g_buffer_count = asked[3];
                // in the device (3948) the back buffer is slot 0 and the front slot 1, as its GetBackBuffer counts them;
                // BufferSurfaces count the same way
                constexpr uint32_t kSlot[3] = {1, 0, 2};
                for (uint32_t i = 0; i < g_buffer_count; i++)
                {
                    uint32_t hdr = given[kSlot[i]]                              ? given[kSlot[i]]
                                   : XDK_CDevice_FrameSurfaces == xdk::kUnknown ? 0
                                                                                : kDevice + XDK_CDevice_FrameSurfaces + kSlot[i] * 24;
                    g_buffers[i] = NewSurface(w, h, color_fmt, 4, hdr, given[kSlot[i]] != 0);
                }
                g_depth = 0;
                if (zf)
                {
                    uint32_t hdr = given_depth                                     ? given_depth
                                   : XDK_CDevice_AutoDepthSurface == xdk::kUnknown ? 0
                                                                                   : kDevice + XDK_CDevice_AutoDepthSurface;
                    g_depth = NewSurface(w, h, zf, zf == 0x30 || zf == 0x31 ? 2 : 4, hdr, given_depth != 0); // 0x30 LIN_D16, 0x31 LIN_F16
                }
            }
            if (!g_backend)
            {
                app::Renderer renderer = gpu::Renderer(app::Get().renderer);
                // the threaded backend keeps the size for a renderer swapped in later
                g_backend = gpu::CreateThreadedBackend(gpu::CreateRenderer(renderer), renderer);
                if (!g_backend->Init(w, h))
                {
                    LOGE("d3d: renderer init failed");
                    wchar_t text[160];
                    swprintf(text, std::size(text),
                             L"%hs could not be started. Make sure your graphics card supports it and its driver is up to "
                             L"date.",
                             app::RendererName(renderer));
                    // no owner window: this runs on the title's thread and the window may already be fullscreen over the box
                    MessageBoxW(nullptr, text, app::kGame.short_title, MB_ICONERROR | MB_TOPMOST);
                    kernel::Shutdown(1);
                }
            }
            g_state.viewport = {0, 0, w, h, 0.0f, 1.0f};
            SetDev(kDevRenderTarget, g_buffers[1]);
            SetDev(kDevDepth, g_depth);
            if (XDK_CDevice_FrameSurfaces == xdk::kUnknown)
            {
                SetDev(kDevBackBuffer, g_buffers[1]);
                SetDev(kDevFrontBuffer, g_buffers[1]);
            }
            float one = 1.0f, zs = g_depth && (R32(g_depth + 12) >> 8 & 0xFF) == 0x30 ? 65535.0f : 16777215.0f;
            std::memcpy(HostPtr(kDevice + kDevSuperX), &one, 4);
            std::memcpy(HostPtr(kDevice + kDevSuperY), &one, 4);
            std::memcpy(HostPtr(kDevice + kDevZScale), &zs, 4);
            // fields the library's init sets that inlined library code and the default states read
            if (XDK_CDevice_AutoDepth != xdk::kUnknown)
                SetDev(XDK_CDevice_AutoDepth, g_depth);
            if (XDK_CDevice_BackBufferScale != xdk::kUnknown)
            {
                std::memcpy(HostPtr(kDevice + XDK_CDevice_BackBufferScale), &one, 4);
                std::memcpy(HostPtr(kDevice + XDK_CDevice_BackBufferScale + 4), &one, 4);
            }
            g_state.rt = SurfaceOf(g_buffers[1]);
            g_state.zs = SurfaceOf(g_depth);
            UpdateViewportConstants();
        }

        // The guest kicks the push buffer by setting bit 16 at pusher+0x100410 and spins until the GPU clears it. The
        // device init that points CDevice+0x2268 at the pusher is replaced by the HLE, so the host supplies the block.
        constexpr uint32_t kDevPusher = 0x2268, kDevPusherCtrl = 0x2264, kPusherKickWait = 0x100410, kPusherKickBit = 0x10000;

        void PusherAck(uint32_t block)
        {
            volatile uint32_t *wait = static_cast<volatile uint32_t *>(HostPtr(block + kPusherKickWait));
            for (;;)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                if (*wait & kPusherKickBit)
                    *wait &= ~kPusherKickBit;
            }
        }

        constexpr bool kVBlank = XDK_CDevice_VBlankCount != xdk::kUnknown && XDK_CDevice_VBlankEvent != xdk::kUnknown &&
                                 XDK_CDevice_VBlankCallback != xdk::kUnknown;

        // what the library's vertical blank interrupt leaves for the title: count, event, callback
        void VerticalBlank(X86Context &ctx)
        {
            using clock = std::chrono::steady_clock;
            uint32_t info = mem::AllocSystem(12), shown = 0;
            auto next = clock::now();
            for (;;)
            {
                next = std::max(next + std::chrono::microseconds(16667), clock::now());
                std::this_thread::sleep_until(next);
                uint32_t count = Dev(XDK_CDevice_VBlankCount) + 1, swaps = Dev(kDevSwapCount);
                SetDev(XDK_CDevice_VBlankCount, count);
                ObjectRef event = FromPointer(kDevice + XDK_CDevice_VBlankEvent);
                SetEvent(*event);
                if (uint32_t callback = Dev(XDK_CDevice_VBlankCallback); callback && XDK_VBlankCallback_Count)
                {
                    CallGuest(ctx, callback, {count}); // the blank count itself, not a D3DVBLANKDATA
                }
                else if (callback)
                {
                    // blank count, swaps shown, 1 when this blank showed one
                    W32(info, count);
                    W32(info + 4, swaps);
                    W32(info + 8, swaps != shown);
                    CallGuest(ctx, callback, {info});
                }
                shown = swaps;
                // the title clears the event in its own memory before a wait, which the host object does not see
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                ResetEvent(*event);
            }
        }

    } // namespace

    gpu::State &State() { return g_state; }
    std::recursive_mutex &Lock() { return g_lock; }

} // namespace d3d

using namespace d3d;

// device

HLE_STDCALL(Direct3D_CreateDevice, 6)
{
    XDK_REQUIRE("d3d", XDK_DATA(D3D_Device), XDK_DATA(D3D_pDevice), XDK_DATA(D3D_DirtyFlags),
                XDK_DATA(D3D_DeferredTextureState), XDK_DATA(D3D_RenderState), XDK_DATA(D3D_Streams),
                XDK_DATA(D3D_SimpleRenderStateEncode));
    XDK_REQUIRE("d3d", XDK_KEY(CDevice_Push), XDK_KEY(CDevice_PushThreshold), XDK_KEY(CDevice_BaseVertex),
                XDK_KEY(CDevice_ZScale), XDK_KEY(CDevice_SuperSampleX),
                XDK_KEY(CDevice_SuperSampleY), XDK_KEY(CDevice_Transforms), XDK_KEY(CDevice_Textures),
                XDK_KEY(CDevice_RenderTarget), XDK_KEY(CDevice_Depth), XDK_KEY(CDevice_SwapCount), XDK_KEY(CDevice_Size),
                XDK_KEY(DirtyFlags_Texture), XDK_KEY(TextureState_Stage), XDK_KEY(Stream_Size),
                XDK_KEY(Stream_Stride), XDK_KEY(Stream_Buffer));
    if (XDK_CDevice_FrameSurfaces == xdk::kUnknown)
        XDK_REQUIRE("d3d", XDK_KEY(CDevice_BackBuffer), XDK_KEY(CDevice_FrontBuffer));
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    // 3948 keeps the frame buffer objects in the device: kept across the clear, so the same parameters reuse them
    uint8_t frame_surfaces[3 * 24], auto_depth_surface[24];
    bool inline_surfaces = XDK_CDevice_FrameSurfaces != xdk::kUnknown && g_buffers[1];
    if (inline_surfaces)
    {
        std::memcpy(frame_surfaces, HostPtr(kDevice + XDK_CDevice_FrameSurfaces), sizeof frame_surfaces);
        if (XDK_CDevice_AutoDepthSurface != xdk::kUnknown)
            std::memcpy(auto_depth_surface, HostPtr(kDevice + XDK_CDevice_AutoDepthSurface), sizeof auto_depth_surface);
    }
    std::memset(HostPtr(kDevice), 0, XDK_CDevice_Size);
    if (inline_surfaces)
    {
        std::memcpy(HostPtr(kDevice + XDK_CDevice_FrameSurfaces), frame_surfaces, sizeof frame_surfaces);
        if (XDK_CDevice_AutoDepthSurface != xdk::kUnknown)
            std::memcpy(HostPtr(kDevice + XDK_CDevice_AutoDepthSurface), auto_depth_surface, sizeof auto_depth_surface);
    }
    W32(kDevicePtr, kDevice);
    const uint32_t pusher = mem::AllocSystem(kPusherKickWait + 4);
    SetDev(kDevPusher, pusher);
    SetDev(kDevPusherCtrl, mem::AllocSystem(0x100));
    std::thread(PusherAck, pusher).detach();
    ScratchPush();
    g_state = gpu::State{};
    gpu::MarkAllSimple();
    gpu::g_simple_tracked = true;
    SetFrameBuffers("CreateDevice", a[4]);
    // the default planes, as GetDepthClipPlanes reports them to a title that derives its own from them
    if (XDK_CDevice_VertexProgramPlanes != xdk::kUnknown)
    {
        float far_z = 16777215.0f;
        uint32_t bits;
        std::memcpy(&bits, &far_z, 4);
        SetDev(XDK_CDevice_VertexProgramPlanes, 0);
        SetDev(XDK_CDevice_VertexProgramPlanes + 4, bits);
    }
    // 60 Hz, widescreen
    if (XDK_CDevice_DisplayFlags != xdk::kUnknown)
        SetDev(XDK_CDevice_DisplayFlags, 0x400000 | (app::Widescreen() ? 0x10000 : 0));
    // the miniport's hardware init leaves an identity ramp in slot 0, which GetGammaRamp reads until one is set
    if (XDK_CDevice_GammaRamps != xdk::kUnknown)
    {
        uint8_t *ramp = static_cast<uint8_t *>(HostPtr(kDevice + XDK_CDevice_GammaRamps)); // red, green, blue
        for (uint32_t i = 0; i < 256; i++)
            ramp[i] = ramp[256 + i] = ramp[512 + i] = uint8_t(i);
    }
    if (HAS(D3D_FvfShader) && XDK_CDevice_VertexShader != xdk::kUnknown)
        SetDev(XDK_CDevice_VertexShader, SYM(D3D_FvfShader));
    if (kVBlank)
    {
        // notification event, signalled
        SetDev(XDK_CDevice_VBlankEvent, 0x00040000);
        SetDev(XDK_CDevice_VBlankEvent + 4, 1);
        static bool started = false;
        if (!started)
            StartHostThread("vertical blank", VerticalBlank);
        started = true;
    }
    ApplyDefaultStates(ctx);
    if (a[5])
        W32(a[5], kDevice);
    return 0;
}

HLE_STDCALL(D3DDevice_Release, 0) { return 1; }

// synchronisation, the renderer never runs behind

namespace
{
    // bytes a linear pixel container spans in guest memory, from its Size dword (pitch / 64 - 1 in bits 24..31, height - 1
    // in 12..23, as PersistDisplay reads it); 0 for a swizzled one, whose Size is 0 and whose span is unknown here
    uint32_t SurfaceBytes(uint32_t res)
    {
        uint32_t size = R32(res + 0x10);
        if (!size)
            return 0;
        return ((size >> 24 & 0xFF) + 1) * 64 * ((size >> 12 & 0xFFF) + 1);
    }
} // namespace

HLE_STDCALL(D3D_BlockOnResource, 1)
{
    uint32_t res = a[0];
    if (res && g_backend)
    {
        std::lock_guard<std::recursive_mutex> lock(g_lock);
        uint32_t type = R32(res) & 0x70000; // 0x40000 texture, 0x50000 surface
        if (type == 0x40000 || type == 0x50000)
        {
            uint32_t data = mem::VirtualFromPhysical(R32(res + 4));
            // perf diagnostic: who blocks on which surface, once each
            static std::unordered_set<uint32_t> seen;
            if (diag::Perf() && seen.insert(data).second)
            {
                uint32_t code[4] = {}, n = 0;
                for (uint32_t i = 0; i < 32 && n < 4; i++)
                {
                    uint32_t v = R32(ctx.esp + i * 4);
                    if (dispatch::InCode(v))
                        code[n++] = v;
                }
                LOGI("d3d: BlockOnResource on surface %08X, stack %08X %08X %08X %08X", data, code[0], code[1], code[2], code[3]);
            }
            g_backend->Sync(data, SurfaceBytes(res));
        }
        // the GPU may still be reading it too: draws recorded with this resource must finish before the title writes it
        g_backend->WaitResource(res);
    }
    gpu::MarkDirty(res);
    return 0;
}
// lock(resource, face, level, locked, rect, flags): D3DLOCK_NOOVERWRITE skips the block above, yet a
// title may read what the GPU drew
#if HAS_Lock2DSurface
HLE_WRAP(Lock2DSurface, 6)
{
    uint32_t res = a[0];
    if (!(a[5] & 0x20) && res && g_backend)
    { // a CPU write must wait for draws still sampling the texture
        std::lock_guard<std::recursive_mutex> lock(g_lock);
        g_backend->WaitResource(res);
        gpu::MarkDirty(res);
    }
    if ((a[5] & 0x20) && res && g_backend)
    { // D3DLOCK_NOOVERWRITE
        std::lock_guard<std::recursive_mutex> lock(g_lock);
        g_backend->SyncLate(mem::VirtualFromPhysical(R32(res + 4)), SurfaceBytes(res));
    }
}
#endif
HLE_STDCALL(D3DResource_BlockUntilNotBusy, 1)
{
    if (a[0] && g_backend)
    {
        std::lock_guard<std::recursive_mutex> lock(g_lock);
        g_backend->WaitResource(a[0]);
    }
    gpu::MarkDirty(a[0]);
    return 0;
}
// (resource): Lock2 of a vertex buffer or palette. The library waits on GPU time stamps, which the host does not keep
// (BlockOnTime returns at once), so a title refilling a buffer would overwrite draws not yet taken.
HLE_STDCALL(D3D_BlockOnNonSurfaceResource, 1)
{
    if (a[0] && g_backend)
    {
        std::lock_guard<std::recursive_mutex> lock(g_lock);
        g_backend->WaitResource(a[0]);
    }
    gpu::MarkDirty(a[0]);
    return 0;
}
HLE_STDCALL(D3DResource_IsBusy, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t res = a[0];
    if (!res)
        return 0;
    // set on the device, a surface also through its texture
    uint32_t common = R32(res), parent = (common & 0x70000) == 0x50000 ? R32(res + 0x14) : 0;
    if ((common & 0x780000) || (parent && (R32(parent) & 0x780000)))
        return 1; // internal reference count
    if (!g_backend)
        return 0;
    if (g_backend->Busy(res))
        return 1;
    // Once IsBusy says no, a title may read what the GPU drew straight from memory, without a lock (Forza Motorsport
    // measures its exposure from a render target it locked once, when it made it). So a texture or surface the GPU
    // wrote stays busy while a copy of it is on its way to guest memory, as it would on the console until the GPU got
    // there; the first ask starts the copy, and the title never waits on it.
    uint32_t type = common & 0x70000; // 0x40000 texture, 0x50000 surface
    if ((type == 0x40000 || type == 0x50000) && g_backend->Fetching(mem::VirtualFromPhysical(R32(res + 4))))
        return 1;
    return 0;
}
HLE_STDCALL(D3D_BlockOnTime, 2) { return 0; }
HLE_STDCALL(D3DDevice_BlockOnFence, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (g_backend)
        g_backend->WaitFence(a[0]);
    return 0;
}
HLE_STDCALL(D3DDevice_InsertFence, 0)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    return g_backend ? g_backend->Fence() : 0;
}
HLE_STDCALL(D3DDevice_IsFencePending, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    return g_backend && g_backend->FencePending(a[0]) ? 1 : 0;
}
HLE_STDCALL(D3D_SetFence, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    return g_backend ? g_backend->Fence() : 0;
}
HLE_STDCALL(D3D_KickOffAndWaitForIdle, 0)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (g_backend)
        g_backend->Flush();
    return 0;
}
HLE_FASTCALL(CDevice_KickOff, 0) { return 0; }

HLE_STDCALL(D3DDevice_MakeSpace, 0)
{
    LOG_FIRST(16, "d3d: MakeSpace from %08X (push %08X, limit %08X, flags %X), some caller still pushes hardware commands",
              R32(ctx.esp), Dev(kDevPush), Dev(kDevThreshold), Dev(XDK_CDevice_Flags));
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    return ScratchPush();
}
HLE_STDCALL(D3D_MakeRequestedSpace, 2)
{
    LOG_FIRST(16, "d3d: MakeRequestedSpace from %08X", R32(ctx.esp));
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    return ScratchPush();
}

// Returns at the next blank of a frame clock of app::g_vblank_rate (60 Hz by default, the same clock GetRasterStatus
// uses). A fixed 16 ms sleep on top of the frame's work made a title that blocks once per frame run at about 51 fps.
HLE_STDCALL(D3DDevice_BlockUntilVerticalBlank, 0)
{
    LOG_FIRST(8, "d3d: BlockUntilVerticalBlank from %08X", R32(ctx.esp));
    int64_t frame = 1000000 / std::clamp<uint32_t>(app::g_vblank_rate, 1, 1000);
    auto now = std::chrono::steady_clock::now();
    int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count();
    std::this_thread::sleep_until(now + std::chrono::microseconds(frame - us % frame));
    return 0;
}
// (status): D3DRASTER_STATUS {InVBlank, ScanLine} on a frame clock of app::g_vblank_rate. The library reads the GPU's
// scanline, which counts the front buffer's lines, then the blank: 45 lines per 480 shown, as on NTSC.
HLE_STDCALL(D3DDevice_GetRasterStatus, 1)
{
    constexpr uint32_t kBlankLines = 45;
    int64_t frame_us = 1000000 / std::clamp<uint32_t>(app::g_vblank_rate, 1, 1000);
    constexpr uint32_t kShownLines = 480;
    uint32_t shown = g_buffers[0] ? (R32(g_buffers[0] + 0x10) >> 12 & 0xFFF) + 1 : kShownLines;
    uint32_t lines = shown + shown * kBlankLines / kShownLines;
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    int64_t into_frame = std::chrono::duration_cast<std::chrono::microseconds>(now).count() % frame_us;
    uint32_t line = uint32_t(into_frame * lines / frame_us);
    W32(a[0], line >= shown);
    W32(a[0] + 4, line < shown ? line : 0);
    return 0;
}
HLE_STDCALL(D3DDevice_SetFlickerFilter, 1) { return 0; }
HLE_STDCALL(D3DDevice_SetSoftDisplayFilter, 1) { return 0; }
// (x, y): the console draws to a scaled-down part of the back buffer and enlarges it on display; the host draws
// every frame at its own render scale, and only a copy out of the back buffer places it as the console would
HLE_STDCALL(D3DDevice_SetBackBufferScale, 2)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    g_bb_x = ArgF(a, 0);
    g_bb_y = ArgF(a, 1);
    return 0;
}
// The video overlay, shown over the frame at present: titles play movies on it (Forza Motorsport's Bink videos)
static gpu::Overlay g_overlay;

static void SendOverlay()
{
    if (g_backend)
        g_backend->SetOverlay(g_overlay);
}

HLE_STDCALL(D3DDevice_EnableOverlay, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    g_overlay.enabled = a[0] != 0;
    if (!g_overlay.enabled)
        g_overlay.surface = {};
    SendOverlay();
    return 0;
}
// (surface, source RECT, destination RECT, enable color key, color key); a null rect is the whole surface or frame
HLE_STDCALL(D3DDevice_UpdateOverlay, 5)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    g_overlay.enabled = true;
    g_overlay.surface = SurfaceOf(a[0]);
    for (int i = 0; i < 4; i++)
    {
        g_overlay.src[i] = a[1] ? int32_t(R32(a[1] + i * 4)) : 0;
        g_overlay.dst[i] = a[2] ? int32_t(R32(a[2] + i * 4)) : 0;
    }
    g_overlay.color_key = a[3] != 0;
    g_overlay.key = a[4];
    SendOverlay();
    return 0;
}
// the front buffer, read back at the guest size, is kept for the next instance after a quick reboot, which may
// fade from it at its first frames
HLE_STDCALL(D3DDevice_PersistDisplay, 0)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t front = g_buffers[0], size = R32(front + 0x10);
    uint32_t pitch = ((size >> 24 & 0xFF) + 1) * 64, height = (size >> 12 & 0xFFF) + 1, bytes = pitch * height;
    uint32_t data = mem::VirtualFromPhysical(R32(front + 4));
    if (g_backend)
        g_backend->Sync(data, bytes);
    kernel::SavePersistedDisplay(R32(front), R32(front + 0xC), size, HostPtr(data), bytes);
    LOGI("d3d: PersistDisplay, %u bytes", bytes);
    return 0;
}
HLE_STDCALL(D3DDevice_FlushVertexCache, 0) { return 0; }

// The library keeps the ramp in one of two device slots for GetGammaRamp: both get it, whichever one its index names
HLE_STDCALL(D3DDevice_SetGammaRamp, 2)
{
    uint8_t ramp[768];
    std::memcpy(ramp, HostPtr(a[1]), 768);
    if (XDK_CDevice_GammaRamps != xdk::kUnknown)
        for (uint32_t slot = 0; slot < 2; slot++)
            std::memcpy(HostPtr(kDevice + XDK_CDevice_GammaRamps + slot * sizeof(ramp)), ramp, sizeof(ramp));
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (g_backend)
        g_backend->SetGamma(ramp);
    return 0;
}

// targets and presentation

namespace
{
    // the device's targets become rt and zs, the references move from the old ones
    void ApplyRenderTarget(X86Context &ctx, uint32_t rt, uint32_t zs)
    {
        AddRef(ctx, rt);
        uint32_t old_rt = Dev(kDevRenderTarget);
        uint32_t old_zs = Dev(kDevDepth);
        SetDev(kDevRenderTarget, rt);
        SetDev(kDevDepth, zs);
        AddRef(ctx, zs);
        Release(ctx, old_rt);
        Release(ctx, old_zs);
        g_state.rt = SurfaceOf(rt);
        g_state.zs = SurfaceOf(zs);
    }

    // a push buffer that records keeps this call and makes it again, in order with its draws, when it runs
    bool RecordOp(std::function<void()> op);

    // SetRenderTarget resets the viewport to the whole target
    void ResetViewport()
    {
        uint32_t w, h;
        gpu::SurfaceSize(g_state.rt, w, h);
        g_state.viewport = {0, 0, w, h, 0.0f, 1.0f};
        UpdateViewportConstants();
    }
} // namespace

HLE_STDCALL(D3DDevice_SetRenderTarget, 2)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t rt = a[0] ? a[0] : Dev(kDevRenderTarget);
    uint32_t zs = a[1];
    ApplyRenderTarget(ctx, rt, zs);
    ResetViewport();
    LOG_FIRST(60, "d3d: SetRenderTarget(%08X data %08X, %08X) recording %d, called from %08X", rt, R32(rt + 4), zs,
              (Dev(XDK_CDevice_Flags) & kRecordingFlag) != 0, R32(ctx.esp));
    // the surfaces as they are now: the swap before the buffer runs rotates the frame buffers' memory
    RecordOp([rts = SurfaceOf(rt), zss = SurfaceOf(zs)]
             {
        g_state.rt = rts;
        g_state.zs = zss;
        ResetViewport(); });
    return 0;
}

// (rt, zs, flags): the surfaces alone, the viewport stays as it was
HLE_STDCALL(D3DDevice_SetRenderTargetFast, 3)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t rt = a[0], zs = a[1];
    ApplyRenderTarget(ctx, rt, zs);
    RecordOp([rts = SurfaceOf(rt), zss = SurfaceOf(zs)]
             {
        g_state.rt = rts;
        g_state.zs = zss; });
    return 0;
}

HLE_STDCALL(D3DDevice_GetBackBuffer2, 1)
{
    int32_t i = int32_t(a[0]);
    uint32_t s = i < 0 ? g_buffers[0] : g_buffers[std::min<uint32_t>(uint32_t(i) + 1, g_buffer_count - 1)];
    W32(s, R32(s) + 1);
    return s;
}

// 3948's forms hand the surface out through a pointer and return an HRESULT
HLE_STDCALL(D3DDevice_GetBackBuffer, 3)
{
    int32_t i = int32_t(a[0]);
    uint32_t s = i < 0 ? g_buffers[0] : g_buffers[std::min<uint32_t>(uint32_t(i) + 1, g_buffer_count - 1)];
    W32(s, R32(s) + 1);
    if (a[2])
        W32(a[2], s);
    return 0;
}
HLE_STDCALL(D3DDevice_GetDepthStencilSurface, 1)
{
    uint32_t s = Dev(kDevDepth);
    if (a[0])
        W32(a[0], s);
    if (!s)
        return 0x88760866u; // D3DERR_NOTFOUND
    W32(s, R32(s) + 1);
    return 0;
}

HLE_STDCALL(D3DDevice_GetRenderTarget2, 0)
{
    uint32_t s = Dev(kDevRenderTarget);
    if (s)
        W32(s, R32(s) + 1);
    return s;
}

HLE_STDCALL(D3DDevice_GetDepthStencilSurface2, 0)
{
    uint32_t s = Dev(kDevDepth);
    if (s)
        W32(s, R32(s) + 1);
    return s;
}

namespace
{
    std::atomic<uint32_t> g_presents{0};

    // D3DSWAPDATA {Swap, SwapVBlank, MissedVBlanks, TimeUntilSwapVBlank, TimeBetweenSwapVBlanks} for the title's swap
    // callback. A time-step engine reads SwapVBlank to learn how many blanks a frame took; without the call its step
    // stays at its floor and the game runs slow whenever it is not showing a frame every blank.
    void CallSwapCallback(X86Context &ctx, uint32_t swaps)
    {
        if (XDK_CDevice_SwapCallback == xdk::kUnknown || XDK_CDevice_VBlankCount == xdk::kUnknown)
            return;
        uint32_t callback = Dev(XDK_CDevice_SwapCallback);
        if (!callback)
            return;
        static uint32_t data = mem::AllocSystem(20);
        static uint32_t last = 0;
        uint32_t blank = Dev(XDK_CDevice_VBlankCount);
        uint32_t missed = last && blank > last + 1 ? blank - last - 1 : 0;
        last = blank;
        W32(data, swaps);
        W32(data + 4, blank);
        W32(data + 8, missed);
        W32(data + 12, 0);
        W32(data + 16, 0);
        CallGuest(ctx, callback, {data});
    }
} // namespace

namespace
{
    // The surface to show for this swap: the back buffer, unless the CPU wrote a different frame buffer since the last swap
    // (and the back buffer not after it). A title that decodes video into a fixed address (Bink in Demon Stone) writes the
    // buffer that is the back buffer on one swap and the front one on the next, as the buffers' memory rotates; showing
    // only the back buffer then alternates the picture with an empty one.
    uint32_t ShownBuffer()
    {
        static uint64_t s_seen = 0;
        uint32_t pick = g_buffers[1];
        uint64_t pick_epoch = gpu::DirtyEpoch(mem::VirtualFromPhysical(R32(pick + 4)));
        uint64_t newest = pick_epoch;
        for (uint32_t i = 0; i < g_buffer_count; i++)
        {
            uint64_t e = gpu::DirtyEpoch(mem::VirtualFromPhysical(R32(g_buffers[i] + 4)));
            if (e > newest)
                newest = e;
            if (e > s_seen && e > pick_epoch)
            {
                pick = g_buffers[i];
                pick_epoch = e;
            }
        }
        s_seen = newest;
        return pick;
    }

    uint32_t SwapFrame(X86Context &ctx)
    {
        // handed over from the previous instance: the window opens on the second frame, the first picture with
        // anything drawn over it right after
        if (app::HandingOver() && g_presents >= 2)
        {
            {
                std::lock_guard<std::recursive_mutex> lock(g_lock);
                if (g_backend)
                    g_backend->Flush();
            }
            app::FinishHandover();
        }
        std::lock_guard<std::recursive_mutex> lock(g_lock);
        // a title's start screen of the host (GameInfo::hold): the frame shown so far stays up under its ui
        while (app::kGame.hold && app::kGame.hold())
        {
            if (g_backend)
                g_backend->Present(SurfaceOf(g_buffers[1]), true);
            app::Pace();
        }
        g_presents++;
        // the kept display is shown until the title presents its own
        kernel::SetSavedDataAddress(0);
        // the ramp an inlined SetGammaRamp left for the vertical blank that shows this swap
        if (g_backend && XDK_CDevice_GammaPending != xdk::kUnknown && XDK_CDevice_GammaRamps != xdk::kUnknown)
        {
            uint32_t i = Dev(kDevSwapCount) & 1;
            if (Dev(XDK_CDevice_GammaPending + i * 4) == 1)
            {
                SetDev(XDK_CDevice_GammaPending + i * 4, 0);
                g_backend->SetGamma(static_cast<const uint8_t *>(HostPtr(kDevice + XDK_CDevice_GammaRamps + i * 0x300)));
            }
        }
        Walk(Dev(kDevPush)); // reports asked for at the end of the frame
        // a title shown at fewer frames than it steps (g_show_every > 1) shows one swap in that many
        static uint32_t s_swaps = 0;
        uint32_t every = app::g_show_every;
        bool show = every <= 1 || s_swaps++ % every == 0;
        if (g_backend)
            g_backend->Present(SurfaceOf(ShownBuffer()), show);
        app::Pace(g_interval);
        if (app::kGame.swap_frame_buffer_roles)
        {
            // the surfaces and their memory stay together: the front one becomes the back one, and the swap leaves the
            // target on the new back buffer
            std::rotate(g_buffers.begin(), g_buffers.begin() + g_buffer_count - 1, g_buffers.begin() + g_buffer_count);
            SetDev(kDevRenderTarget, g_buffers[1]);
        }
        else
        {
            // like the XDK, the surfaces stay put and their memory rotates: titles keep back buffer pointers and copy its data
            uint32_t last = g_buffers[g_buffer_count - 1], data = R32(last + 4), lk = R32(last + 8);
            for (uint32_t i = g_buffer_count - 1; i > 0; i--)
            {
                W32(g_buffers[i] + 4, R32(g_buffers[i - 1] + 4));
                W32(g_buffers[i] + 8, R32(g_buffers[i - 1] + 8));
            }
            W32(g_buffers[0] + 4, data);
            W32(g_buffers[0] + 8, lk);
        }
        g_state.rt = SurfaceOf(Dev(kDevRenderTarget));
        g_rec_open = false;
        uint32_t n = Dev(kDevSwapCount) + 1;
        SetDev(kDevSwapCount, n);
        CallSwapCallback(ctx, n);
        return n;
    }
} // namespace

HLE_STDCALL(D3DDevice_Swap, 1) { return SwapFrame(ctx); }

// 3948: Present(source rect, dest rect, window, dirty region) is the swap, the rects unused on the console
HLE_STDCALL(D3DDevice_Present, 4)
{
    SwapFrame(ctx);
    return 0;
}

namespace
{
    bool RecordClear(uint32_t count, const void *rects, uint32_t flags, uint32_t color, float z, uint32_t stencil);
}

HLE_STDCALL(D3DDevice_Clear, 6)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    const uint8_t *rects = a[0] && a[1] ? static_cast<const uint8_t *>(HostPtr(a[1])) : nullptr;
    if (RecordClear(a[0], rects, a[2], a[3], ArgF(a, 4), a[5]))
        return 0;
    if (g_backend)
        g_backend->Clear(g_state, a[0], rects, a[2], a[3], ArgF(a, 4), a[5]);
    return 0;
}

// (pp): the frame buffers pp asks for, the targets on them and cleared, as the library's Reset leaves the device.
// The device's references move back to the frame buffers first, so kept ones hold theirs as CreateDevice made them.
HLE_STDCALL(D3DDevice_Reset, 1)
{
    constexpr uint32_t kClearTargetAndZ = 3;
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    ApplyRenderTarget(ctx, g_buffers[1], g_depth);
    SetFrameBuffers("Reset", a[0]);
    if (g_backend)
        g_backend->Clear(g_state, 0, nullptr, kClearTargetAndZ, 0, 1.0f, 0);
    return 0;
}

HLE_STDCALL(D3DDevice_CopyRects, 5)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    bool frame = std::find(g_buffers.begin(), g_buffers.end(), a[0]) != g_buffers.end();
    float kx = frame ? g_ms_x * g_bb_x : 1, ky = frame ? g_ms_y * g_bb_y : 1;
    uint32_t src = a[0], count = a[1], rects = a[2], dst = a[3], points = a[4];
    auto copy = [=]
    {
        if (g_backend)
            g_backend->Copy(SurfaceOf(src), SurfaceOf(dst), rects, count, points, kx, ky);
    };
    // the rectangles are in the title's memory, which changes before the buffer runs
    if (!rects && !points && RecordOp(copy))
        return 0;
    copy();
    return 0;
}

HLE_STDCALL(D3DDevice_SetViewport, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t v = a[0];
    // null keeps the stored viewport, as the library does
    if (v)
    {
        g_state.viewport = {R32(v), R32(v + 4), R32(v + 8), R32(v + 12), GF(v + 16), GF(v + 20)};
        // app::g_hud_width: a viewport over the whole of the width the title lays out for, on a wider target, takes the
        // whole target
        uint32_t w, h;
        gpu::SurfaceSize(g_state.rt, w, h);
        auto &vp = g_state.viewport;
        if (app::g_hud_width && !vp.x && !vp.y && vp.w == app::g_hud_width && vp.h == h && w > vp.w)
            vp.w = w;
    }
    g_state.scissor_count = 0;
    UpdateViewportConstants();
    auto vp = g_state.viewport;
    RecordOp([v, vp]
             {
        if (v) g_state.viewport = vp;
        g_state.scissor_count = 0;
        UpdateViewportConstants(); });
    return 0;
}

HLE_STDCALL(D3DDevice_SetScissors, 3)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    g_state.scissor_count = std::min<uint32_t>(a[0], 8);
    for (uint32_t i = 0; i < g_state.scissor_count * 4; i++)
        g_state.scissors[i] = R32(a[2] + i * 4);
    auto count = g_state.scissor_count;
    auto scissors = g_state.scissors;
    RecordOp([count, scissors]
             {
        g_state.scissor_count = count;
        g_state.scissors = scissors; });
    return 0;
}

HLE_STDCALL(D3DDevice_SetScreenSpaceOffset, 2)
{
    g_state.ss_offset_x = ArgF(a, 0);
    g_state.ss_offset_y = ArgF(a, 1);
    UpdateViewportConstants();
    float x = g_state.ss_offset_x, y = g_state.ss_offset_y;
    RecordOp([x, y]
             {
        g_state.ss_offset_x = x;
        g_state.ss_offset_y = y;
        UpdateViewportConstants(); });
    return 0;
}

// render states

// While a push buffer records, the library writes a simple state into it as a method and the device keeps its own, so the
// state applies where the buffer runs, between its draws (the colour write mask of a bloom pass, blends, alpha tests).
static void SetSimpleOrRecord(uint32_t method, uint32_t value)
{
    constexpr uint32_t kRecordingFlag = 4;
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (Dev(XDK_CDevice_Flags) & kRecordingFlag)
    {
        uint32_t p = Dev(kDevPush);
        W32(p, 1 << 18 | method);
        W32(p + 4, value);
        SetDev(kDevPush, p + 8);
        return;
    }
    SetSimple(method, value);
}

HLE_FASTCALL(D3DDevice_SetRenderState_Simple, 0)
{
    uint32_t method = a[0] & 0x1FFC, value = a[1];
    SetSimpleOrRecord(method, value);
    return 0;
}

HLE_STDCALL(D3DDevice_SetRenderStateNotInline, 2)
{
    uint32_t rs = a[0], v = a[1];
    if (rs < kDeferredFirstGuest)
    {
        uint32_t method = R32(kSimpleEncode + rs * 4) & 0x1FFC;
        SetSimpleOrRecord(method, v);
        W32(kRenderState + rs * 4, v); // titles read their states back from the library's table
    }
    else if (uint32_t host = HostState(rs); host < gpu::kRsMax)
    {
        SetComplex(host, v);
    }
    else if (rs < kRenderStateSlots)
    {
        W32(kRenderState + rs * 4, v);
    }
    return 0;
}

#define COMPLEX_STATE(name, rs)                     \
    HLE_STDCALL(D3DDevice_SetRenderState_##name, 1) \
    {                                               \
        SetComplex(rs, a[0]);                       \
        return 0;                                   \
    }
COMPLEX_STATE(PSTextureModes, gpu::kRsPsTextureModes)
COMPLEX_STATE(VertexBlend, gpu::kRsVertexBlend)
COMPLEX_STATE(FogColor, gpu::kRsFogColor)
COMPLEX_STATE(FillMode, gpu::kRsFillMode)
COMPLEX_STATE(BackFillMode, gpu::kRsBackFillMode)
// XDK 4361 builds the back polygon mode from this state and has no colour switch behind it, so the host keeps its
// two-sided colour path off and only the library's table sees the value
HLE_STDCALL(D3DDevice_SetRenderState_TwoSidedLighting, 1)
{
    if (kXdk4361States)
    {
        W32(kRenderState + GuestSlot(gpu::kRsTwoSidedLighting) * 4, a[0]);
    }
    else
    {
        SetComplex(gpu::kRsTwoSidedLighting, a[0]);
    }
    return 0;
}
COMPLEX_STATE(NormalizeNormals, gpu::kRsNormalizeNormals)
COMPLEX_STATE(ZEnable, gpu::kRsZEnable)
COMPLEX_STATE(StencilEnable, gpu::kRsStencilEnable)
COMPLEX_STATE(StencilFail, gpu::kRsStencilFail)
COMPLEX_STATE(FrontFace, gpu::kRsFrontFace)
COMPLEX_STATE(CullMode, gpu::kRsCullMode)
COMPLEX_STATE(TextureFactor, gpu::kRsTextureFactor)
COMPLEX_STATE(LogicOp, gpu::kRsLogicOp)
COMPLEX_STATE(EdgeAntiAlias, gpu::kRsEdgeAntiAlias)
COMPLEX_STATE(MultiSampleAntiAlias, gpu::kRsMultiSampleAntiAlias)
COMPLEX_STATE(MultiSampleMask, gpu::kRsMultiSampleMask)
COMPLEX_STATE(MultiSampleMode, gpu::kRsMultiSampleMode)
COMPLEX_STATE(MultiSampleRenderTargetMode, gpu::kRsMultiSampleRenderTargetMode)
COMPLEX_STATE(ShadowFunc, gpu::kRsShadowFunc)
COMPLEX_STATE(LineWidth, gpu::kRsLineWidth)
COMPLEX_STATE(SampleAlpha, gpu::kRsSampleAlpha)
COMPLEX_STATE(Dxt1NoiseEnable, gpu::kRsDxt1NoiseEnable)
COMPLEX_STATE(YuvEnable, gpu::kRsYuvEnable)
COMPLEX_STATE(OcclusionCullEnable, gpu::kRsOcclusionCullEnable)
COMPLEX_STATE(StencilCullEnable, gpu::kRsStencilCullEnable)
COMPLEX_STATE(RopZCmpAlwaysRead, gpu::kRsRopZCmpAlwaysRead)
COMPLEX_STATE(RopZRead, gpu::kRsRopZRead)
COMPLEX_STATE(DoNotCullUncompressed, gpu::kRsDoNotCullUncompressed)

HLE_STDCALL(D3DDevice_SetTextureState_TexCoordIndex, 2)
{
    StoreTss(a[0] & 3, gpu::kTssTexCoordIndex, a[1]);
    return 0;
}
HLE_STDCALL(D3DDevice_SetTextureState_BumpEnv, 3)
{
    uint32_t t = xdk::states::TssFromTitle(a[1]);
    if (t >= gpu::kTssBumpEnvMat00 && t <= gpu::kTssBumpEnvLOffset)
        g_state.tss[a[0] & 3][t] = a[2];
    return 0;
}
HLE_STDCALL(D3DDevice_SetTextureState_BorderColor, 2)
{
    g_state.tss[a[0] & 3][gpu::kTssBorderColor] = a[1];
    return 0;
}
HLE_STDCALL(D3DDevice_SetTextureState_ColorKeyColor, 2)
{
    g_state.tss[a[0] & 3][gpu::kTssColorKeyColor] = a[1];
    return 0;
}
HLE_STDCALL(D3DDevice_SetTextureStageStateNotInline, 3)
{
    uint32_t stage = a[0] & 3, type = xdk::states::TssFromTitle(a[1]), v = a[2];
    if (type != xdk::states::kNone)
        StoreTss(stage, type, v);
    return 0;
}

// the XDK's transform types: view 0, projection 1, texture 2-5, world 6-9; the renderer keeps Direct3D 8's numbers
// (view 2, projection 3, texture 16, world 256). The device copy is what GetTransform reads.
HLE_STDCALL(D3DDevice_SetTransform, 2)
{
    uint32_t t = a[0];
    if (t >= 10)
        return 0;
    std::memcpy(HostPtr(kDevice + kDevTransforms + t * 64), HostPtr(a[1]), 64);
    uint32_t pc = t < 2 ? t + 2 : t < 6 ? t + 14
                                        : t + 250;
    std::memcpy(g_state.transforms[pc].data(), HostPtr(a[1]), 64);
    return 0;
}

HLE_STDCALL(D3DDevice_SetMaterial, 1)
{
    std::memcpy(g_state.material.data(), HostPtr(a[0]), 17 * 4);
    return 0;
}

// the XDK keeps its own light lists, the renderer gets a copy
HLE_WRAP(D3DDevice_SetLight, 2)
{
    uint32_t i = a[0], l = a[1];
    if (i < 8 && l)
    {
        std::lock_guard<std::recursive_mutex> lock(g_lock);
        std::memcpy(g_state.lights[i].data(), HostPtr(l), 26 * 4);
    }
}
HLE_WRAP(D3DDevice_LightEnable, 2)
{
    uint32_t i = a[0], on = a[1];
    if (i < 8)
    {
        std::lock_guard<std::recursive_mutex> lock(g_lock);
        g_state.light_enable = on ? g_state.light_enable | 1u << i : g_state.light_enable & ~(1u << i);
    }
}

// resources in use

HLE_STDCALL(D3DDevice_SetTexture, 2)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t stage = a[0] & 3, tex = a[1];
    uint32_t old = Dev(kDevTextures + stage * 4);
    // bound again: the AddRef and Release would cancel out
    bool same = tex == old;
    if (!same)
        AddRef(ctx, tex);
    SetDev(kDevTextures + stage * 4, tex);
    if (!same)
        Release(ctx, old);
    g_state.textures[stage] = tex;
    if (tex && ((tex & 3) || ((R32(tex) >> 16) & 7) < 4))
        LOG_FIRST(64, "d3d: SetTexture(%u, %08X) is no texture header (first words %08X %08X), called from %08X", stage, tex, R32(tex),
                  R32(tex + 4), R32(ctx.esp));
    W32(kDirtyFlags, R32(kDirtyFlags) | XDK_DirtyFlags_Texture);
    return 0;
}

// SetPalette(stage, palette): the colours a P8 texture of the stage looks up
HLE_STDCALL(D3DDevice_SetPalette, 2)
{
    XDK_REQUIRE("d3d", XDK_KEY(CDevice_Palettes));
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t stage = a[0] & 3, pal = a[1];
    uint32_t old = Dev(kDevPalettes + stage * 4);
    AddRef(ctx, pal);
    SetDev(kDevPalettes + stage * 4, pal);
    Release(ctx, old);
    g_state.palettes[stage] = pal;
    return 0;
}

// SwitchTexture(method, data, format), fastcall: a swizzled texture of the bound one's shape replaces it. It is
// bound through a header of the stage's own holding the bound texture's fields with the new data and format.
HLE_FASTCALL(D3DDevice_SwitchTexture, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    static uint32_t headers[4];
    // texture methods from 0x1B00, 0x40 per stage
    uint32_t stage = (((a[0] & 0x1FFC) - 0x1B00) >> 6) & 3, cur = g_state.textures[stage];
    uint32_t &h = headers[stage];
    if (!h)
        h = mem::AllocSystem(20);
    if (cur && cur != h)
        std::memcpy(HostPtr(h), HostPtr(cur), 20);
    W32(h + 4, a[1]);
    W32(h + 12, a[2]);
    g_state.textures[stage] = h;
    return 0;
}

HLE_STDCALL(D3DDevice_SetStreamSource, 3)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t n = a[0] & 15, vb = a[1], stride = a[2];
    uint32_t old = R32(kStreams + n * kStreamSize + XDK_Stream_Buffer);
    bool same = vb == old;
    if (!same)
        AddRef(ctx, vb);
    W32(kStreams + n * kStreamSize + XDK_Stream_Stride, stride);
    W32(kStreams + n * kStreamSize + XDK_Stream_Buffer, vb);
    if (!same)
        Release(ctx, old);
    g_state.streams[n] = {vb, stride};
    return 0;
}

// Burnout never calls SetIndices and its XBE has no code that reads the IB slot, so these keys are
// only checked here, not at device creation.
HLE_STDCALL(D3DDevice_SetIndices, 2)
{
    XDK_REQUIRE("d3d", XDK_DATA(D3D_IndexData), XDK_KEY(CDevice_IndexBuffer));
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t ib = a[0];
    uint32_t old = Dev(kDevIndexBuffer);
    bool same = ib == old;
    if (!same)
        AddRef(ctx, ib);
    W32(kIndexData, ib ? R32(ib + 4) : 0);
    SetDev(kDevIndexBuffer, ib);
    SetDev(kDevBaseVertex, a[1]);
    if (!same)
        Release(ctx, old);
    g_state.index_buffer = ib;
    g_state.index_data = ib ? R32(ib + 4) : 0;
    g_state.base_vertex = a[1];
    return 0;
}

// shaders

HLE_STDCALL(D3DDevice_CreateVertexShader, 4)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t decl = a[0], func = a[1], out = a[2];
    auto vs = std::make_shared<gpu::VertexShader>();
    if (decl)
    {
        for (uint32_t i = 0; i < 1024; i++)
        {
            uint32_t t = R32(decl + i * 4);
            vs->decl.push_back(t);
            if (t == 0xFFFFFFFF)
                break;
        }
    }
    if (func)
    {
        uint32_t hdr = R32(func);
        vs->program_type = hdr & 0xFFFF;
        uint32_t n = hdr >> 16;
        for (uint32_t i = 0; i < n * 4; i++)
            vs->program.push_back(R32(func + 4 + i * 4));
    }
    gpu::ParseDeclaration(*vs);
    uint32_t rec = mem::AllocSystem(16, 16);
    vs->handle = rec | 1;
    g_vs[vs->handle] = vs;
    // the inlined GetVertexShaderSize reads the instruction count here, games chain load slots with it
    W32(rec + 8, uint32_t(vs->program.size() / 4));
    W32(out, vs->handle);
    LOG_FIRST(64, "d3d: vertex shader %08X, %zu decl tokens, %zu instructions, type %X", vs->handle, vs->decl.size(),
              vs->program.size() / 4, vs->program_type);
    return 0;
}

HLE_STDCALL(D3DDevice_DeleteVertexShader, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    auto it = g_vs.find(a[0]);
    if (it != g_vs.end())
    {
        mem::FreeSystem(a[0] & ~1u);
        g_vs.erase(it);
    }
    return 0;
}

// (handle, data, size in and out): the program as it was given, the size alone without data or room
HLE_STDCALL(D3DDevice_GetVertexShaderFunction, 3)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    auto it = g_vs.find(a[0]);
    uint32_t words = it == g_vs.end() ? 0 : uint32_t(it->second->program.size());
    uint32_t need = words ? 4 + words * 4 : 0, room = R32(a[2]);
    W32(a[2], need);
    if (need > room)
        return a[1] ? 0x88760867 : 0; // D3DERR_MOREDATA
    if (!a[1] || !need)
        return 0;
    W32(a[1], it->second->program_type | words / 4 << 16);
    for (uint32_t i = 0; i < words; i++)
        W32(a[1] + 4 + i * 4, it->second->program[i]);
    return 0;
}

HLE_STDCALL(D3DDevice_SetVertexShader, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t h = a[0];
    g_state.vs_handle = h;
    g_state.vs = nullptr;
    if (h & 1)
    {
        auto it = g_vs.find(h);
        if (it != g_vs.end())
        {
            g_state.vs = it->second;
            // constants declared with the shader load when it is selected
            for (auto &[reg, v] : it->second->constants)
                if (reg < 192)
                    g_state.vsc[reg] = v;
        }
        else
        {
            LOG_FIRST(8, "d3d: SetVertexShader with unknown handle %08X", h);
        }
    }
    return 0;
}

// While a push buffer records (BeginPushBuffer sets bit 2 of the device flags) the library writes the constant load and
// the data into the buffer, and a title's fixups patch those words later; the constants are not set until it runs.
bool RecordConstants(uint32_t reg, uint32_t src, uint32_t dwords)
{
    constexpr uint32_t kConstantLoad = 0x1EA4, kConstantData = 0x0B80, kMaxRun = 16;
    if (!(Dev(XDK_CDevice_Flags) & kRecordingFlag))
        return false;
    uint32_t p = Dev(kDevPush);
    W32(p, 1 << 18 | kConstantLoad);
    W32(p + 4, reg);
    p += 8;
    for (uint32_t done = 0; done < dwords;)
    {
        uint32_t n = std::min(dwords - done, kMaxRun);
        W32(p, n << 18 | kConstantData);
        for (uint32_t i = 0; i < n; i++)
            W32(p + 4 + i * 4, R32(src + (done + i) * 4));
        p += 4 + n * 4;
        done += n;
    }
    SetDev(kDevPush, p);
    return true;
}

void SetConstants(uint32_t reg, uint32_t src, uint32_t count)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (RecordConstants(reg, src, count * 4))
        return;
    Walk(Dev(kDevPush)); // constants the title pushed itself come first
    for (uint32_t i = 0; i < count && reg + i < 192; i++)
        std::memcpy(g_state.vsc[reg + i].data(), HostPtr(src + i * 16), 16);
}

HLE_FASTCALL(D3DDevice_SetVertexShaderConstant1Fast, 0)
{
    SetConstants(a[0], a[1], 1);
    return 0;
}

HLE_FASTCALL(D3DDevice_SetVertexShaderConstant1, 0)
{
    SetConstants(a[0], a[1], 1);
    return 0;
}

HLE_FASTCALL(D3DDevice_SetVertexShaderConstant4, 0)
{
    SetConstants(a[0], a[1], 4);
    return 0;
}

HLE_FASTCALL(D3DDevice_SetVertexShaderConstantNotInlineFast, 1)
{
    SetConstants(a[0], a[1], a[2] / 4);
    return 0;
}

// 3948: SetVertexShaderConstant(register -96 to 95, data, count of vectors); the hardware slot is register + 96
HLE_STDCALL(D3DDevice_SetVertexShaderConstant, 3)
{
    SetConstants(a[0] + 96, a[1], std::min<uint32_t>(a[2], 192)); // a wild count would loop for minutes
    return 0;
}

// Vertex program memory: Load writes instructions at a slot, Select runs the program that starts at one
namespace
{
    constexpr uint32_t kProgramSlots = 136;
    constexpr uint32_t kInstructionDwords = 4;
    constexpr uint32_t kLastInstruction = 1; // bit 0 of an instruction's fourth dword
    constexpr uint32_t kVertexProgramType = 0x2078;
    constexpr uint32_t kInputRegisters = 16;

    // guest vertex shader object, the record a handle points at
    constexpr uint32_t kShaderInputs = 0x14; // 16 inputs of {stream, offset, D3DVSDT type, unused}
    constexpr uint32_t kShaderInputBytes = 16;
    constexpr uint32_t kTypeNone = 0x02; // D3DVSDT_NONE

    std::array<uint32_t, kProgramSlots * kInstructionDwords> g_program_memory{};
    std::map<uint64_t, std::shared_ptr<gpu::VertexShader>> g_selected; // kept alive, the render thread keys by pointer

    // bytes of one D3DVSDT element: kind in the low nibble, count in the next
    uint32_t ElementBytes(uint32_t type)
    {
        uint32_t kind = type & 15;
        uint32_t count = (type >> 4) & 15;
        if (kind == 0 || kind == 6)
            return 4; // D3DCOLOR, packed 11:11:10
        if (kind == 1 || kind == 5)
            return 2 * count; // shorts
        if (kind == 4)
            return count; // bytes
        return 4 * count; // floats
    }

    void StoreProgram(uint32_t slot, const std::vector<uint32_t> &words)
    {
        if (slot >= kProgramSlots)
            return;
        size_t room = g_program_memory.size() - slot * kInstructionDwords;
        std::copy_n(words.begin(), std::min(words.size(), room), g_program_memory.begin() + slot * kInstructionDwords);
    }

    // a {type | count << 16, instructions} function's instructions
    std::vector<uint32_t> FunctionWords(uint32_t function)
    {
        uint32_t count = R32(function) >> 16;
        std::vector<uint32_t> words(count * kInstructionDwords);
        for (uint32_t i = 0; i < words.size(); i++)
            words[i] = R32(function + 4 + i * 4);
        return words;
    }

    // the instructions from slot to the last one
    std::vector<uint32_t> ProgramAt(uint32_t slot)
    {
        std::vector<uint32_t> program;
        for (; slot < kProgramSlots; slot++)
        {
            const uint32_t *insn = &g_program_memory[slot * kInstructionDwords];
            program.insert(program.end(), insn, insn + kInstructionDwords);
            if (insn[3] & kLastInstruction)
                break;
        }
        return program;
    }

    // a guest made shader's inputs, as its object holds them
    void ApplyGuestInputs(uint32_t handle, gpu::VertexShader &vs)
    {
        uint32_t inputs = (handle & ~1u) + kShaderInputs;
        for (uint32_t reg = 0; reg < kInputRegisters; reg++)
        {
            uint32_t entry = inputs + reg * kShaderInputBytes;
            uint32_t stream = R32(entry);
            uint32_t offset = R32(entry + 4);
            uint32_t type = R32(entry + 8);
            if (type == kTypeNone || stream >= vs.stream_stride.size())
                continue;
            vs.inputs[reg] = {int(stream), offset, type};
            uint32_t end = offset + ElementBytes(type);
            vs.stream_stride[stream] = std::max(vs.stream_stride[stream], end);
        }
    }

    // the vertex inputs a selected program reads: a host made shader's, else the guest object's
    void ApplyShaderInputs(uint32_t handle, gpu::VertexShader &vs)
    {
        auto it = g_vs.find(handle);
        if (it == g_vs.end())
        {
            ApplyGuestInputs(handle, vs);
            return;
        }
        vs.inputs = it->second->inputs;
        vs.stream_stride = it->second->stream_stride;
    }

    // one shader object per program and input layout
    std::shared_ptr<gpu::VertexShader> Intern(gpu::VertexShader &&vs)
    {
        uint64_t key = gpu::Hash(vs.program.data(), vs.program.size() * 4);
        key = gpu::Hash(vs.inputs.data(), sizeof(vs.inputs), key);
        key = gpu::Hash(vs.stream_stride.data(), sizeof(vs.stream_stride), key);
        auto &kept = g_selected[key];
        if (!kept)
            kept = std::make_shared<gpu::VertexShader>(std::move(vs));
        return kept;
    }

    // handle 0 keeps the bound shader's inputs
    std::shared_ptr<gpu::VertexShader> SelectedShader(uint32_t handle, uint32_t slot)
    {
        gpu::VertexShader vs;
        vs.program = ProgramAt(slot);
        vs.program_type = kVertexProgramType;
        if (handle)
        {
            ApplyShaderInputs(handle, vs);
        }
        else
        {
            vs.inputs = g_state.vs->inputs;
            vs.stream_stride = g_state.vs->stream_stride;
        }
        return Intern(std::move(vs));
    }

    // 3948 takes the inputs and the streams they read at once: SetVertexShaderInput(Direct) puts them over the selected
    // program's, the stream records (buffer, stride, offset) in the title's array
    void SetVertexInput(const std::array<gpu::VertexShader::Input, kInputRegisters> &attrs, uint32_t count, uint32_t streams)
    {
        if (!g_state.vs)
        {
            LOG_FIRST(8, "d3d: SetVertexShaderInput without a selected vertex program");
            return;
        }
        gpu::VertexShader vs = *g_state.vs;
        vs.inputs = {};
        vs.stream_stride.fill(0);
        for (uint32_t r = 0; r < kInputRegisters; r++)
        {
            const auto &in = attrs[r];
            if (in.stream < 0 || !in.type || in.type == kTypeNone || uint32_t(in.stream) >= count || !streams)
                continue;
            uint32_t record = streams + uint32_t(in.stream) * 12;
            g_state.streams[size_t(in.stream)] = {R32(record), R32(record + 4)};
            vs.inputs[r] = {in.stream, in.offset + R32(record + 8), in.type};
            vs.stream_stride[size_t(in.stream)] = std::max(vs.stream_stride[size_t(in.stream)], vs.inputs[r].offset + ElementBytes(in.type));
        }
        g_state.vs = Intern(std::move(vs));
    }

    // 16 inputs of (stream, offset, type) as the title's array holds them
    std::array<gpu::VertexShader::Input, kInputRegisters> DirectInputs(uint32_t p)
    {
        std::array<gpu::VertexShader::Input, kInputRegisters> attrs{};
        for (uint32_t r = 0; r < kInputRegisters; r++)
            attrs[r] = {int(R32(p + r * kShaderInputBytes)), R32(p + r * kShaderInputBytes + 4), R32(p + r * kShaderInputBytes + 8) & 0xFF};
        return attrs;
    }
} // namespace

// (handle, slot): the program a shader was made with, stored at the slot
HLE_STDCALL(D3DDevice_LoadVertexShader, 2)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    auto it = g_vs.find(a[0]);
    if (it == g_vs.end())
    {
        LOG_FIRST(8, "d3d: LoadVertexShader with unknown handle %08X", a[0]);
        return 0;
    }
    StoreProgram(a[1], it->second->program);
    return 0;
}

// (function, slot)
HLE_STDCALL(D3DDevice_LoadVertexShaderProgram, 2)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    StoreProgram(a[1], FunctionWords(a[0]));
    return 0;
}

// (handle, slot): the program at the slot runs with the handle's inputs; handle 0 only moves the start
HLE_STDCALL(D3DDevice_SelectVertexShader, 2)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t handle = a[0];
    bool program_bound = (g_state.vs_handle & 1) && g_state.vs;
    if (!handle && !program_bound)
    {
        LOG_FIRST(8, "d3d: SelectVertexShader at slot %u without a bound vertex shader", a[1]);
        return 0;
    }
    g_state.vs = SelectedShader(handle, a[1]);
    if (handle)
        g_state.vs_handle = handle;
    return 0;
}

// (inputs, slot): 16 inputs of (stream, offset, type) as SetVertexShaderInputDirect takes them, the program at the slot
HLE_STDCALL(D3DDevice_SelectVertexShaderDirect, 2)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    gpu::VertexShader vs;
    vs.program = ProgramAt(a[1]);
    vs.program_type = kVertexProgramType;
    if (a[0])
    {
        vs.inputs = DirectInputs(a[0]);
        for (uint32_t r = 0; r < kInputRegisters; r++)
        {
            auto &in = vs.inputs[r];
            if (!in.type || in.type == kTypeNone || in.stream < 0 || uint32_t(in.stream) >= vs.stream_stride.size())
            {
                in = {};
                continue;
            }
            vs.stream_stride[size_t(in.stream)] = std::max(vs.stream_stride[size_t(in.stream)], in.offset + ElementBytes(in.type));
        }
    }
    g_state.vs = Intern(std::move(vs));
    g_state.vs_handle = (a[0] ? a[0] : 0x10) | 1;
    return 0;
}

// (handle, stream count, streams): the declaration's inputs read from the streams the title lists
HLE_STDCALL(D3DDevice_SetVertexShaderInput, 3)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    auto it = g_vs.find(a[0]);
    if (it == g_vs.end() || !it->second)
    {
        LOG_FIRST(8, "d3d: SetVertexShaderInput with unknown handle %08X", a[0]);
        return 0;
    }
    SetVertexInput(it->second->inputs, a[1], a[2]);
    return 0;
}

// (inputs, stream count, streams): the same with the inputs given directly
HLE_STDCALL(D3DDevice_SetVertexShaderInputDirect, 3)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (a[0])
        SetVertexInput(DirectInputs(a[0]), a[1], a[2]);
    return 0;
}
HLE_STDCALL(D3DDevice_SetShaderConstantMode, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    g_own_constants = a[0] & 0x10; // D3DSCM_NORESERVEDCONSTANTS
    UpdateViewportConstants();
    return 0;
}

HLE_STDCALL(D3DDevice_CreatePixelShader, 2)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    auto ps = std::make_shared<gpu::PixelShader>();
    std::memcpy(ps->def, HostPtr(a[0]), sizeof(ps->def));
    uint32_t rec = mem::AllocSystem(16, 16);
    ps->handle = rec;
    g_ps[rec] = ps;
    W32(a[1], rec);
    return 0;
}

HLE_STDCALL(D3DDevice_DeletePixelShader, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (g_ps.erase(a[0]))
        mem::FreeSystem(a[0]);
    return 0;
}

HLE_STDCALL(D3DDevice_SetPixelShader, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    g_state.ps = nullptr;
    if (!a[0])
        return 0;
    auto it = g_ps.find(a[0]);
    if (it != g_ps.end())
    {
        g_state.ps = it->second;
    }
    else if (XDK_PixelShader_Definition != xdk::kUnknown)
    {
        // made by library code the title inlined: the object points at its definition, handles are reused
        static std::unordered_map<uint32_t, std::shared_ptr<gpu::PixelShader>> made;
        const void *def = HostPtr(R32(a[0] + XDK_PixelShader_Definition));
        auto &ps = made[a[0]];
        if (!ps || std::memcmp(ps->def, def, sizeof(ps->def)))
        {
            ps = std::make_shared<gpu::PixelShader>();
            ps->handle = a[0];
            std::memcpy(ps->def, def, sizeof(ps->def));
        }
        g_state.ps = ps;
    }
    else
    {
        LOG_FIRST(8, "d3d: SetPixelShader with unknown handle %08X", a[0]);
        return 0;
    }
    // the definition loads the combiner state like the XDK pushes it
    const uint32_t *d = g_state.ps->def;
    for (int i = 0; i < 8; i++)
    {
        SetSimple(gpu::kMPsAlphaInputs + i * 4, d[0 + i]);
        SetSimple(gpu::kMPsConstant0 + i * 4, d[10 + i]);
        SetSimple(gpu::kMPsConstant1 + i * 4, d[18 + i]);
        SetSimple(gpu::kMPsAlphaOutputs + i * 4, d[26 + i]);
        SetSimple(gpu::kMPsRgbInputs + i * 4, d[34 + i]);
        SetSimple(gpu::kMPsRgbOutputs + i * 4, d[45 + i]);
    }
    SetSimple(gpu::kMPsFinalAbcd, d[8]);
    SetSimple(gpu::kMPsFinalEfgh, d[9]);
    SetSimple(gpu::kMPsCompareMode, d[42]);
    SetSimple(gpu::kMPsFinalConstant0, d[43]);
    SetSimple(gpu::kMPsFinalConstant1, d[44]);
    SetSimple(gpu::kMPsCombinerCount, d[53]);
    SetSimple(gpu::kMPsDotMapping, d[55]);
    SetSimple(gpu::kMPsInputTexture, d[56]);
    SetComplex(gpu::kRsPsTextureModes, d[54]);
    return 0;
}

HLE_STDCALL(D3DDevice_SetPixelShaderConstant, 3)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t reg = a[0], src = a[1], n = a[2];
    for (uint32_t i = 0; i < n && reg + i < 16; i++)
        std::memcpy(g_state.psc[reg + i].data(), HostPtr(src + i * 16), 16);
    // ApplyPixelConstants writes only the combiner constant registers: mark those that changed
    constexpr uint32_t kConstantRegs = 8 + 8 + 2;
    std::array<uint32_t, kConstantRegs> before;
    auto constant_reg = [](uint32_t i) -> uint32_t
    {
        return i < 8 ? (gpu::kMPsConstant0 >> 2) + i : i < 16 ? (gpu::kMPsConstant1 >> 2) + i - 8
                                                              : (i == 16 ? gpu::kMPsFinalConstant0 : gpu::kMPsFinalConstant1) >> 2;
    };
    for (uint32_t i = 0; i < kConstantRegs; i++)
        before[i] = g_state.simple[constant_reg(i)];
    gpu::ApplyPixelConstants(g_state, reg, n);
    for (uint32_t i = 0; i < kConstantRegs; i++)
        if (g_state.simple[constant_reg(i)] != before[i])
            gpu::MarkSimple(constant_reg(i));
    return 0;
}

// drawing

// A draw made while a push buffer records is not drawn: the library would write it into the buffer, with the vertex
// arrays and index elements it reads. Here the draw and the bindings it reads are kept, and a no-operation method with
// a marker and the draw's number goes into the buffer, where RunCommands finds it and draws it from the bindings it had.
namespace
{
    constexpr uint32_t kNopMethod = 0x0100, kDrawMarker = 0x4F544744;

    // the register combiner state in g_state.simple: SetPixelShader loads it from the definition and
    // SetPixelShaderConstant writes the constants into it
    constexpr size_t kCombinerRegCount = 56;
    template <class F>
    void ForEachCombinerReg(F &&f)
    {
        for (uint32_t i = 0; i < 8; i++)
            for (uint32_t base : {gpu::kMPsAlphaInputs, gpu::kMPsConstant0, gpu::kMPsConstant1, gpu::kMPsAlphaOutputs, gpu::kMPsRgbInputs, gpu::kMPsRgbOutputs})
                f((base >> 2) + i);
        for (uint32_t m : {gpu::kMPsFinalAbcd, gpu::kMPsFinalEfgh, gpu::kMPsCompareMode, gpu::kMPsFinalConstant0, gpu::kMPsFinalConstant1,
                           gpu::kMPsCombinerCount, gpu::kMPsDotMapping, gpu::kMPsInputTexture})
            f(m >> 2);
    }

    struct RecordedDraw
    {
        uint32_t prim, start, count;
        std::vector<uint8_t> indices;
        std::array<gpu::State::Stream, 16> streams;
        uint32_t vs_handle, index_buffer, index_data, base_vertex;
        std::shared_ptr<gpu::VertexShader> vs;
        std::shared_ptr<gpu::PixelShader> ps;
        // the states the library writes into a recording buffer, which here reach g_state as they are set
        decltype(gpu::State::tss) tss;
        std::vector<std::pair<uint32_t, uint32_t>> rs; // render states changed since the draw before, as the library pushes
        decltype(gpu::State::textures) textures;
        decltype(gpu::State::palettes) palettes;
        decltype(gpu::State::material) material;
        decltype(gpu::State::lights) lights;
        uint32_t light_enable;
        // an UP draw: the library would write its vertices into the buffer, here they are kept with the draw
        std::vector<uint8_t> up_vertices;
        uint32_t up_stride = 0;
        // a Clear is kept the same way, the title issues it in order with the draws of the buffer
        bool clear = false;
        uint32_t clear_flags = 0, clear_color = 0, clear_stencil = 0, clear_count = 0;
        float clear_z = 0;
        std::vector<uint8_t> clear_rects;
        // any other call that changes where or how the buffer's draws land: the targets, viewport, copies
        std::function<void()> op;
        decltype(gpu::State::psc) psc;
        // the combiner state of the draw's pixel shader and constants, which the run would otherwise get from whatever
        // shader the title set last
        std::array<uint32_t, kCombinerRegCount> combiner{};
        decltype(gpu::State::vattr) vattr;
        uint16_t vattr_set = 0;
        // the bound headers' words (resource type, data, lock, format, size): a title may build one in a stack variable it
        // reuses before the buffer runs
        std::array<std::array<uint32_t, 5>, 4> texture_words{};
    };
    std::vector<RecordedDraw> g_recorded_draws;
    std::vector<uint32_t> g_free_draws; // slots of the draws of recordings a buffer has since replaced
    // the draws each push buffer held when it last ran, by the address of its commands
    std::map<uint32_t, std::vector<uint32_t>> g_buffer_draws;
    uint32_t UpVertices(const void *src, uint32_t bytes);
    // the render states the recorded draws of the running buffer pushed so far, over the device's
    std::vector<std::pair<uint32_t, uint32_t>> g_run_rs;

    // puts the recorded draw into the buffer being written, as a marker with its number
    void PushRecordedEntry(RecordedDraw &&d)
    {
        uint32_t id;
        if (!g_free_draws.empty())
        {
            id = g_free_draws.back();
            g_free_draws.pop_back();
            g_recorded_draws[id] = std::move(d);
        }
        else
        {
            id = uint32_t(g_recorded_draws.size());
            g_recorded_draws.push_back(std::move(d));
        }
        uint32_t p = Dev(kDevPush);
        W32(p, 2 << 18 | kNopMethod);
        W32(p + 4, kDrawMarker);
        W32(p + 8, id);
        SetDev(kDevPush, p + 12);
    }

    // the first entry of a recording is the targets it began with, which the buffer's draws made before any
    // SetRenderTarget of their own use when it runs
    void PushRecorded(RecordedDraw &&d)
    {
        if (!g_rec_open && !app::kGame.swap_frame_buffer_roles)
        {
            g_rec_open = true;
            LOG_FIRST(40, "d3d: recording begins with target %08X (header %08X), buffers %08X %08X data %08X %08X", g_state.rt.data,
                      g_state.rt.header, g_buffers[0], g_buffers[1], R32(g_buffers[0] + 4), R32(g_buffers[1] + 4));
            RecordedDraw start{};
            start.op = [rts = g_state.rt, zss = g_state.zs]
            {
                g_state.rt = rts;
                g_state.zs = zss;
            };
            PushRecordedEntry(std::move(start));
        }
        PushRecordedEntry(std::move(d));
    }

    // up: the vertices of an UP draw, up_stride bytes each, as many as the draw reads
    bool RecordDraw(X86Context &ctx, uint32_t prim, uint32_t start, uint32_t count, const uint8_t *indices,
                    const void *up = nullptr, uint32_t up_stride = 0)
    {
        if (!(Dev(XDK_CDevice_Flags) & kRecordingFlag))
            return false;
        SyncDeferred(); // the inline states are in the title's memory, which changes before the buffer runs
        RecordedDraw d{prim, start, count, {}, g_state.streams, g_state.vs_handle, g_state.index_buffer, g_state.index_data, g_state.base_vertex, g_state.vs, g_state.ps, g_state.tss, {}, g_state.textures, g_state.palettes, g_state.material, g_state.lights, g_state.light_enable};
        for (uint32_t i = 0; i < g_state.rs.size(); i++)
            if (g_state.rs[i] != g_flushed_rs[i])
                d.rs.emplace_back(i, g_state.rs[i]);
        g_flushed_rs = g_state.rs;
        d.psc = g_state.psc;
        {
            size_t n = 0;
            ForEachCombinerReg([&](uint32_t r)
                               { d.combiner[n++] = g_state.simple[r]; });
        }
        d.vattr = g_state.vattr;
        d.vattr_set = g_state.vattr_set;
        for (uint32_t i = 0; i < d.textures.size() && i < 4; i++)
            if (uint32_t t = d.textures[i])
                for (uint32_t w = 0; w < 5; w++)
                    d.texture_words[i][w] = R32(t + w * 4);
        for (auto &w : d.texture_words)
            for (uint32_t b = 0; b < 2; b++)
                if (w[1] && w[1] == R32(g_buffers[b] + 4))
                    LOG_FIRST(40, "d3d: draw samples the memory of frame buffer %u (%08X), target %08X", b, w[1], g_state.rt.data);
        if (indices)
            d.indices.assign(indices, indices + count * 2);
        if (up)
        {
            auto *idx = reinterpret_cast<const uint16_t *>(indices);
            uint32_t used = idx ? *std::max_element(idx, idx + count) + 1u : count;
            d.up_vertices.assign(static_cast<const uint8_t *>(up), static_cast<const uint8_t *>(up) + used * up_stride);
            d.up_stride = up_stride;
            d.streams[0] = {};
        }
        for (auto &s : d.streams)
            if (s.vb)
                AddRef(ctx, s.vb);
        for (uint32_t t : d.textures)
            if (t)
                AddRef(ctx, t);
        if (d.index_buffer)
            AddRef(ctx, d.index_buffer);
        LOG_FIRST(8, "d3d: recorded draw of prim %u, %u vertices%s%s", prim, count, indices ? " indexed" : "", up ? " UP" : "");
        PushRecorded(std::move(d));
        return true;
    }

    bool g_replayed_op = false; // the run changed the targets or viewport, which go back as they were when it ends

    bool RecordOp(std::function<void()> op)
    {
        if (!(Dev(XDK_CDevice_Flags) & kRecordingFlag))
            return false;
        RecordedDraw d{};
        d.op = std::move(op);
        LOG_FIRST(8, "d3d: recorded a target, viewport or copy call");
        PushRecorded(std::move(d));
        return true;
    }

    bool RecordClear(uint32_t count, const void *rects, uint32_t flags, uint32_t color, float z, uint32_t stencil)
    {
        if (!(Dev(XDK_CDevice_Flags) & kRecordingFlag))
            return false;
        RecordedDraw d{};
        d.clear = true;
        d.clear_count = count;
        d.clear_flags = flags;
        d.clear_color = color;
        d.clear_z = z;
        d.clear_stencil = stencil;
        if (count && rects)
            d.clear_rects.assign(static_cast<const uint8_t *>(rects), static_cast<const uint8_t *>(rects) + count * 16);
        LOG_FIRST(8, "d3d: recorded clear, flags %X", flags);
        PushRecorded(std::move(d));
        return true;
    }

    // A header that changed between the recording and the run gets a copy of its recorded words, one per distinct set
    uint32_t ShadowHeader(const std::array<uint32_t, 5> &words)
    {
        static std::map<std::array<uint32_t, 5>, uint32_t> shadows;
        std::array<uint32_t, 5> key = words;
        key[0] &= 0x70000;
        uint32_t &h = shadows[key];
        if (!h)
        {
            h = mem::AllocSystem(24);
            W32(h, key[0] | 1);
            for (uint32_t w = 1; w < 5; w++)
                W32(h + w * 4, words[w]);
            W32(h + 20, 0);
        }
        return h;
    }

    void ReplayDraw(uint32_t id)
    {
        if (id >= g_recorded_draws.size() || !g_backend)
            return;
        const RecordedDraw &d = g_recorded_draws[id];
        if (d.op)
        {
            g_replayed_op = true;
            d.op();
            return;
        }
        if (d.clear)
        {
            g_backend->Clear(g_state, d.clear_count, d.clear_rects.empty() ? nullptr : d.clear_rects.data(), d.clear_flags,
                             d.clear_color, d.clear_z, d.clear_stencil);
            return;
        }
        SyncDeferred(); // the states the title set for this run
        g_run_rs.insert(g_run_rs.end(), d.rs.begin(), d.rs.end());
        // The draw's recorded states go over g_state for the call and come back after, instead of a copy of all of g_state
        // (its transforms alone are 32 KB). The backend reads the state before Draw returns.
        gpu::State &s = g_state;
        const auto saved_streams = s.streams;
        const auto saved_vs = s.vs;
        const auto saved_ps = s.ps;
        const auto saved_vs_handle = s.vs_handle;
        const auto saved_index_buffer = s.index_buffer, saved_index_data = s.index_data, saved_base_vertex = s.base_vertex;
        const auto saved_tss = s.tss;
        const auto saved_rs = s.rs;
        const auto saved_textures = s.textures;
        const auto saved_palettes = s.palettes;
        const auto saved_material = s.material;
        const auto saved_lights = s.lights;
        const auto saved_light_enable = s.light_enable;
        const auto saved_psc = s.psc;
        const auto saved_vattr = s.vattr;
        const auto saved_vattr_set = s.vattr_set;
        std::array<uint32_t, kCombinerRegCount> saved_combiner;

        s.streams = d.streams;
        s.vs = d.vs;
        s.ps = d.ps;
        s.vs_handle = d.vs_handle;
        s.index_buffer = d.index_buffer;
        s.index_data = d.index_data;
        s.base_vertex = d.base_vertex;
        s.tss = d.tss;
        for (auto [r, v] : g_run_rs)
            s.rs[r] = v;
        s.textures = d.textures;
        for (uint32_t i = 0; i < s.textures.size() && i < 4; i++)
        {
            uint32_t t = s.textures[i];
            if (!t)
                continue;
            bool changed = (R32(t) & 0x70000) != (d.texture_words[i][0] & 0x70000);
            for (uint32_t w = 1; w < 5 && !changed; w++)
                changed = R32(t + w * 4) != d.texture_words[i][w];
            if (changed)
            {
                LOG_FIRST(16, "d3d: texture header %08X changed before its draw ran, using a copy", t);
                s.textures[i] = ShadowHeader(d.texture_words[i]);
            }
        }
        s.palettes = d.palettes;
        s.material = d.material;
        s.lights = d.lights;
        s.light_enable = d.light_enable;
        s.psc = d.psc;
        {
            // the combiner registers are the only part of simple that differs: mark just those, here and on the way back
            size_t n = 0;
            ForEachCombinerReg(
                [&](uint32_t r)
                {
                    saved_combiner[n] = s.simple[r];
                    if (s.simple[r] != d.combiner[n])
                    {
                        s.simple[r] = d.combiner[n];
                        gpu::MarkSimple(r);
                    }
                    n++;
                });
        }
        s.vattr = d.vattr;
        s.vattr_set = d.vattr_set;
        if (!d.up_vertices.empty())
            s.streams[0] = {UpVertices(d.up_vertices.data(), uint32_t(d.up_vertices.size())), d.up_stride};
        g_backend->Draw(s, d.prim, d.start, d.count, d.indices.empty() ? nullptr : d.indices.data());

        s.streams = saved_streams;
        s.vs = saved_vs;
        s.ps = saved_ps;
        s.vs_handle = saved_vs_handle;
        s.index_buffer = saved_index_buffer;
        s.index_data = saved_index_data;
        s.base_vertex = saved_base_vertex;
        s.tss = saved_tss;
        s.rs = saved_rs;
        s.textures = saved_textures;
        s.palettes = saved_palettes;
        s.material = saved_material;
        s.lights = saved_lights;
        s.light_enable = saved_light_enable;
        s.psc = saved_psc;
        s.vattr = saved_vattr;
        s.vattr_set = saved_vattr_set;
        {
            size_t n = 0;
            ForEachCombinerReg(
                [&](uint32_t r)
                {
                    if (s.simple[r] != saved_combiner[n])
                    {
                        s.simple[r] = saved_combiner[n];
                        gpu::MarkSimple(r);
                    }
                    n++;
                });
        }
    }
} // namespace

HLE_STDCALL(D3DDevice_DrawVertices, 3)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (RecordDraw(ctx, a[0], a[1], a[2], nullptr))
        return 0;
    Walk(Dev(kDevPush)); // a visibility test begun since the last draw counts this one
    SyncDeferred();
    if (g_backend)
        g_backend->Draw(g_state, a[0], a[1], a[2], nullptr);
    return 0;
}

HLE_STDCALL(D3DDevice_DrawIndexedVertices, 3)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    const uint8_t *indices = a[2] ? static_cast<const uint8_t *>(HostPtr(a[2])) : nullptr;
    if (RecordDraw(ctx, a[0], 0, a[1], indices))
        return 0;
    Walk(Dev(kDevPush));
    SyncDeferred();
    if (g_backend)
        g_backend->Draw(g_state, a[0], 0, a[1], indices);
    return 0;
}

// DrawVerticesUP(prim, count, vertices, stride): the vertices are copied to a ring the render thread reads, stream 0
// points there through a vertex buffer header for the draw. A half of the ring is written again once the draws
// that read it are done.
namespace
{
    constexpr uint32_t kUpRing = 4u << 20, kUpHalf = kUpRing / 2;
    uint32_t g_up_ring = 0, g_up_pos = 0, g_up_header = 0, g_up_fence[2] = {};

    uint32_t UpVertices(const void *src, uint32_t bytes)
    {
        if (!g_up_ring)
        {
            g_up_ring = mem::AllocContiguous(kUpRing, 0, 0xFFFFFFFF, 0x1000);
            g_up_header = mem::AllocSystem(20);
            std::memset(HostPtr(g_up_header), 0, 20);
            W32(g_up_header, 1); // a vertex buffer, one reference
        }
        bytes = std::min(bytes, kUpHalf);
        uint32_t room = (bytes + 63) & ~63u;
        uint32_t pos = g_up_pos + room > kUpRing ? 0 : g_up_pos;
        uint32_t from = g_up_pos ? (g_up_pos - 1) / kUpHalf : 1, to = (pos + room - 1) / kUpHalf;
        if (to != from)
        {
            g_up_fence[from] = g_backend->Fence();
            g_backend->WaitFence(g_up_fence[to]);
        }
        std::memcpy(HostPtr(g_up_ring + pos), src, bytes);
        g_up_pos = pos + room;
        W32(g_up_header + 4, mem::PhysicalFromVirtual(g_up_ring + pos));
        return g_up_header;
    }

    void DrawUp(uint32_t prim, uint32_t count, const void *vertices, uint32_t stride, const uint16_t *indices = nullptr)
    {
        if (!g_backend || !count || !stride)
            return;
        SyncDeferred();
        // indexed: count is of indices, the ring takes the vertices up to the highest one
        uint32_t used = indices ? *std::max_element(indices, indices + count) + 1u : count;
        auto stream = g_state.streams[0];
        g_state.streams[0] = {UpVertices(vertices, used * stride), stride};
        g_backend->Draw(g_state, prim, 0, count, reinterpret_cast<const uint8_t *>(indices));
        g_state.streams[0] = stream;
    }

    // bytes per vertex of the bound format: stream 0 of the FVF or of the shader's declaration
    uint32_t VertexBytes()
    {
        if (g_state.vs_handle & 1)
            return g_state.vs ? g_state.vs->stream_stride[0] : 0;
        gpu::VertexShader fvf;
        gpu::FvfInputs(g_state.vs_handle, fvf);
        return fvf.stream_stride[0];
    }

    uint32_t g_push_begin = 0;
} // namespace

// Begin/End immediate mode. Titles inline Begin and the vertex data calls, so their commands are read from the scratch buffer.
namespace d3d
{
    namespace
    {
        uint32_t g_im_prim = 0, g_im_mask = 0; // open primitive, slots it wrote
        float g_im_attr[64];                   // 16 slots of x y z w
        std::vector<float> g_im_vertices;      // every slot per vertex

        // visibility tests: depth passing pixels are counted while enabled, a report gets the count since the clear,
        // at a physical address in the first 16 MB
        void ApplyVisibilityMethod(uint32_t m, uint32_t v)
        {
            constexpr uint32_t kReportAddressMask = 0xFFFFFF;
            if (m == gpu::kMCountEnable)
                SetSimple(gpu::kMCountEnable, v);
            if (!g_backend)
                return;
            if (m == gpu::kMClearReport)
                g_backend->ClearReport();
            if (m == gpu::kMGetReport)
                g_backend->GetReport(mem::VirtualFromPhysical(v & kReportAddressMask));
        }

        // draws the open primitive: the slots it wrote are FLOAT4 inputs of the bound program, or of the fixed pipeline
        void EndPrimitive()
        {
            struct Made
            {
                std::shared_ptr<gpu::VertexShader> from, vs;
            };
            // the render thread tells shaders apart by pointer: one object per program and slot set, the program kept alive
            static std::map<std::pair<gpu::VertexShader *, uint32_t>, Made> made;
            static std::vector<float> packed;
            uint32_t prim = g_im_prim, count = uint32_t(g_im_vertices.size() / 64), handle = g_state.vs_handle;
            g_im_prim = 0;
            if (!prim || !count)
                return;
            if (!(handle & 1) && (handle & 0xE) == 4)
                LOG_FIRST(1, "d3d: pretransformed immediate mode vertices are not supported");
            auto bound = g_state.vs, from = handle & 1 ? bound : nullptr;
            Made &m = made[{from.get(), g_im_mask}];
            if (!m.vs)
            {
                m.from = from;
                m.vs = std::make_shared<gpu::VertexShader>();
                if (from)
                {
                    m.vs->program = from->program;
                    m.vs->program_type = from->program_type;
                }
                for (uint32_t s = 0; s < 16; s++)
                    if (g_im_mask >> s & 1)
                    {
                        m.vs->inputs[s] = {0, m.vs->stream_stride[0], 0x42};
                        m.vs->stream_stride[0] += 16;
                    }
            }
            packed.clear();
            for (uint32_t v = 0; v < count; v++)
                for (uint32_t s = 0; s < 16; s++)
                    if (g_im_mask >> s & 1)
                        packed.insert(packed.end(), &g_im_vertices[v * 64 + s * 4], &g_im_vertices[v * 64 + s * 4] + 4);
            g_state.vs = m.vs;
            g_state.vs_handle = handle | 1;
            DrawUp(prim, count, packed.data(), m.vs->stream_stride[0]);
            g_state.vs = bound;
            g_state.vs_handle = handle;
        }

        // a begin/end or vertex data method opens, feeds or draws the immediate primitive; false for any other method
        bool ApplyImmediate(uint32_t m, uint32_t v)
        {
            float f;
            float *a = g_im_attr;
            bool last = true; // the slot's last component
            std::memcpy(&f, &v, 4);
            if (m == 0x17FC)
            { // begin/end, 0 ends
                if (v)
                {
                    g_im_prim = v;
                    g_im_mask = 0;
                    g_im_vertices.clear();
                }
                else
                {
                    EndPrimitive();
                }
                return true;
            }
            else if (m >= 0x1880 && m < 0x1900)
            { // 2 floats, z = 0 and w = 1
                a += (m - 0x1880) / 8 * 4;
                last = (m - 0x1880) / 4 & 1;
                a[last] = f;
                a[2] = 0;
                a[3] = 1;
            }
            else if (m >= 0x1940 && m < 0x1980)
            { // 4 bytes
                a += (m - 0x1940) / 4 * 4;
                for (int c = 0; c < 4; c++)
                    a[c] = (v >> c * 8 & 0xFF) / 255.0f;
            }
            else if (m >= 0x1A00 && m < 0x1B00)
            { // 4 floats
                a += (m - 0x1A00) / 16 * 4;
                last = ((m - 0x1A00) / 4 & 3) == 3;
                a[(m - 0x1A00) / 4 & 3] = f;
            }
            else if (m >= 0x1500 && m < 0x150C)
            { // position, 3 floats and w = 1
                last = m == 0x1508;
                a[(m - 0x1500) / 4] = f;
                a[3] = 1;
            }
            else if (m >= 0x1518 && m < 0x1528)
            { // position, 4 floats
                last = m == 0x1524;
                a[(m - 0x1518) / 4] = f;
            }
            else
            {
                return false;
            }
            {
                size_t slot = size_t(a - g_im_attr) / 4;
                std::memcpy(g_state.vattr[slot].data(), a, 16);
                g_state.vattr_set |= uint16_t(1u << slot);
            }
            if (!g_im_prim)
                return true;
            g_im_mask |= 1u << (a - g_im_attr) / 4;
            if (a == g_im_attr && last)
                g_im_vertices.insert(g_im_vertices.end(), g_im_attr, g_im_attr + 64);
            return true;
        }

        // Vertex constants a title pushes itself (007 does a skinned mesh's ambient and material colour so): a load
        // register, then four dwords per register from it on
        constexpr uint32_t kConstantLoad = 0x1EA4;
        constexpr uint32_t kConstantData = 0x0B80;
        constexpr uint32_t kConstantDataEnd = 0x0C00;
        constexpr uint32_t kConstantRegisters = 192;
        uint32_t g_constant_register = 0;
        uint32_t g_constant_component = 0;

        // a constant load or data method updates the vertex constants; false for any other method
        bool ApplyConstant(uint32_t m, uint32_t v)
        {
            if (m == kConstantLoad)
            {
                g_constant_register = v;
                g_constant_component = 0;
                return true;
            }
            if (m < kConstantData || m >= kConstantDataEnd)
                return false;
            if (g_constant_register < kConstantRegisters)
            {
#ifdef XBE_D3D8_TRACE_PUSH
                if (g_constant_register == 158)
                {
                    static int n = 0;
                    if (n++ < 80)
                        LOGR("apply c158[%u] = %08X (%g)", g_constant_component, v, *reinterpret_cast<float *>(&v));
                }
#endif
                std::memcpy(&g_state.vsc[g_constant_register][g_constant_component], &v, 4);
            }
            if (++g_constant_component == 4)
            {
                g_constant_component = 0;
                g_constant_register++;
            }
            return true;
        }

        // reads the commands pushed since the last call: vertex data between a begin and an end is drawn, visibility tests
        // are run, constants are stored, the rest is skipped
        void Walk(uint32_t end)
        {
            if (!g_walk || end < g_walk || end > g_scratch_push + g_scratch_size)
                return;
            for (uint32_t p = g_walk; p + 4 <= end;)
            {
                // count in bits 18 to 28, bit 30 keeps the method for every value
                uint32_t head = R32(p), method = head & 0x1FFC, n = (head >> 18) & 0x7FF;
                p += 4;
                if ((head & 0xA0030003) || n * 4 > end - p)
                    break; // anything but a method header
                for (uint32_t i = 0; i < n; i++, p += 4)
                {
                    uint32_t m = head & 0x40000000 ? method : method + i * 4;
                    uint32_t v = R32(p);
                    ApplyVisibilityMethod(m, v);
                    if (!ApplyConstant(m, v) && !ApplyImmediate(m, v) && m != 0x1818 && m >> 2 < g_state.simple.size())
                    {
                        SetSimple(m, v);
                    }
                }
            }
            g_walk = end;
        }
    } // namespace
} // namespace d3d

HLE_STDCALL(D3DDevice_DrawVerticesUP, 4)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (RecordDraw(ctx, a[0], 0, a[1], nullptr, HostPtr(a[2]), a[3]))
        return 0;
    Walk(Dev(kDevPush));
    DrawUp(a[0], a[1], HostPtr(a[2]), a[3]);
    return 0;
}
// (prim, index count, 16 bit indices, vertices, stride)
HLE_STDCALL(D3DDevice_DrawIndexedVerticesUP, 5)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    if (!a[2] || !a[3])
        return 0;
    if (RecordDraw(ctx, a[0], 0, a[1], static_cast<const uint8_t *>(HostPtr(a[2])), HostPtr(a[3]), a[4]))
        return 0;
    Walk(Dev(kDevPush));
    DrawUp(a[0], a[1], HostPtr(a[3]), a[4], static_cast<const uint16_t *>(HostPtr(a[2])));
    return 0;
}

// BeginPush(dwords) hands out room for raw hardware commands, EndPush(end) runs what the title wrote there:
// a primitive between two begin/end writes with its vertices inline or as vertex data, other methods as simple states.
HLE_STDCALL(D3DDevice_BeginPush, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    g_push_begin = ScratchPush(a[0] * 4);
    return g_push_begin;
}

// a primitive whose vertices came as an inline array, in the bound vertex format
static void DrawInline(uint32_t prim, const std::vector<uint32_t> &vertices)
{
    if (vertices.empty())
        return;
    uint32_t stride = VertexBytes();
    uint32_t bytes = uint32_t(vertices.size()) * 4;
    if (stride && bytes % stride == 0)
        DrawUp(prim, bytes / stride, vertices.data(), stride);
    else
        LOG_FIRST(8, "d3d: EndPush primitive %u dropped, %u bytes of vertices of %u", prim, bytes, stride);
}

static void RunCommands(uint32_t begin, uint32_t end)
{
    constexpr uint32_t kBeginEnd = 0x17FC, kInlineArray = 0x1818;
    // vertex array offsets and formats, then index elements and draw arrays up to the inline array
    constexpr uint32_t kArrayOffsets = 0x1720, kArrayFormatsEnd = 0x17A0, kArrayDraws = 0x1800;
    static std::vector<uint32_t> vertices;
    std::vector<uint32_t> found; // the recorded draws this run replays
    uint32_t prim = 0;
    bool marked = false;
    g_run_rs.clear();
    g_replayed_op = false;
    const auto saved_rt = g_state.rt, saved_zs = g_state.zs; // what the buffer's own target and viewport calls change
    const auto saved_viewport = g_state.viewport;
    const auto saved_scissor_count = g_state.scissor_count;
    const auto saved_scissors = g_state.scissors;
    const auto saved_ss = std::make_pair(g_state.ss_offset_x, g_state.ss_offset_y);
    const auto saved_c58 = g_state.vsc[58], saved_c59 = g_state.vsc[59];
    const float saved_zscale = g_state.zscale;
    for (uint32_t p = begin; begin && p + 4 <= end;)
    {
        // count in bits 18 to 28, bit 30 keeps the method for every value
        uint32_t head = R32(p), method = head & 0x1FFC, n = (head >> 18) & 0x7FF;
        p += 4;
        if ((head & 0xA0030003) || n * 4 > end - p)
        { // anything but a method header
            LOG_FIRST(8, "d3d: pushed commands stop at %08X, %u bytes before the end", head, end - p);
            break;
        }
        for (uint32_t i = 0; i < n; i++, p += 4)
        {
            uint32_t m = head & 0x40000000 ? method : method + i * 4, v = R32(p);
            ApplyVisibilityMethod(m, v);
            if (marked)
            {
                marked = false;
                found.push_back(v);
                ReplayDraw(v);
            }
            else if (head == (2u << 18 | kNopMethod) && i == 0 && v == kDrawMarker)
            {
                marked = true;
            }
            else if (m == kInlineArray)
            {
                if (prim)
                    vertices.push_back(v);
            }
            else if (m == kBeginEnd)
            {
                if (!v && prim)
                    DrawInline(prim, vertices);
                prim = v;
                vertices.clear();
                ApplyImmediate(m, v);
            }
            else if ((m >= kArrayOffsets && m < kArrayFormatsEnd) || (m >= kArrayDraws && m < kInlineArray))
            {
#ifdef XBE_D3D8_TRACE_PUSH
                static int nv = 0;
                if (nv++ < 20)
                    LOGR("pushed commands draw from vertex arrays (method %04X)", m);
#endif
            }
            else if (!ApplyConstant(m, v) && !ApplyImmediate(m, v) && m >> 2 < g_state.simple.size())
            {
                SetSimple(m, v);
            }
        }
    }
    if (g_replayed_op)
    {
        g_state.rt = saved_rt;
        g_state.zs = saved_zs;
        g_state.viewport = saved_viewport;
        g_state.scissor_count = saved_scissor_count;
        g_state.scissors = saved_scissors;
        g_state.ss_offset_x = saved_ss.first;
        g_state.ss_offset_y = saved_ss.second;
        g_state.vsc[58] = saved_c58;
        g_state.vsc[59] = saved_c59;
        g_state.zscale = saved_zscale;
        g_replayed_op = false;
    }
    // a buffer that is recorded again holds new draws: the ones its last recording made are free for the next
    if (begin && (!found.empty() || g_buffer_draws.count(begin)))
    {
        auto &last = g_buffer_draws[begin];
        for (uint32_t id : last)
            if (id < g_recorded_draws.size() && std::find(found.begin(), found.end(), id) == found.end())
            {
                g_recorded_draws[id] = RecordedDraw{};
                g_free_draws.push_back(id);
            }
        last = std::move(found);
    }
}

HLE_STDCALL(D3DDevice_EndPush, 1)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    RunCommands(g_push_begin, a[0]);
    g_push_begin = 0;
    ScratchPush();
    return a[0];
}

// (push buffer, fixup): its commands run as EndPush runs a title's, after the ones pushed before it. D3DPushBuffer is
// Common, Data, Lock, Size; the library runs Size less its last dword. D3DFixup is Common, Data, Lock, Run, Next: from Data
// plus Run come records of byte count, offset into the push buffer and that many bytes, ended by a count of -1, which the
// library patches into a copy of the commands. Here they go into the buffer for the run and the original comes back after.
HLE_STDCALL(D3DDevice_RunPushBuffer, 2)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t data = R32(a[0] + 4), size = R32(a[0] + 12);
    LOG_FIRST(8, "d3d: RunPushBuffer %08X, %u bytes, first command %08X", data, size, size ? R32(data) : 0);
    Walk(Dev(kDevPush));
    g_rec_open = false;
    std::vector<std::pair<uint32_t, uint32_t>> saved;
    if (a[1] && size >= 4)
    {
        for (uint32_t rec = R32(a[1] + 4) + R32(a[1] + 12);;)
        {
            uint32_t bytes = R32(rec), offset = R32(rec + 4);
            if (bytes == 0xFFFFFFFF)
                break;
            if (bytes % 4 || offset % 4 || offset + bytes > size)
            {
                LOG_FIRST(8, "d3d: RunPushBuffer fixup record of %u bytes at %X is outside the %u bytes", bytes, offset, size);
                break;
            }
            for (uint32_t i = 0; i < bytes; i += 4)
            {
                saved.emplace_back(data + offset + i, R32(data + offset + i));
                W32(data + offset + i, R32(rec + 8 + i));
            }
            rec += 8 + bytes;
        }
    }
    if (size >= 4)
        RunCommands(data, data + size - 4);
    for (auto it = saved.rbegin(); it != saved.rend(); ++it)
        W32(it->first, it->second);
    return 0;
}

// The guest's push-segment slow path (0x12D7C0) reads per-device segment tables this host never builds.
// Its job is to flush what was written so far and start a fresh segment, which ScratchPush already does.
HLE_STDCALL(D3D_PushSegment, 2)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    return ScratchPush(a[1]);
}

// frame buffer compression tiles are the console's memory controller's business
// (index, tile): there is no tiled memory here, but the record is kept where the library keeps it: titles read it
// back with GetTile (007: Everything or Nothing finds its depth buffer's memory so, for its weapon carousel)
HLE_STDCALL(D3DDevice_SetTile, 2)
{
    constexpr uint32_t kTileBytes = 24, kTiles = 8;
    if (XDK_CDevice_Tiles != xdk::kUnknown && a[0] < kTiles)
        for (uint32_t i = 0; i < kTileBytes; i += 4)
            W32(kDevice + XDK_CDevice_Tiles + a[0] * kTileBytes + i, a[1] ? R32(a[1] + i) : 0);
    return 0;
}

// D3DTILE: flags, memory, size, pitch, z start tag, z offset
constexpr uint32_t kTileMemory = 4;
constexpr uint32_t kTileSize = 8;
constexpr uint32_t kTilePitch = 12;
constexpr uint32_t kTileBytes = 24;
// tiles the library's CreateDevice sets
constexpr uint32_t kBackBufferTile = 0;
constexpr uint32_t kDepthTile = 1;
// surface header fields
constexpr uint32_t kSurfaceData = 4;
constexpr uint32_t kSurfaceSize = 16;

// (index, tile): the frame buffer memory a title wraps in its own textures, as 007 does for a depth texture
HLE_STDCALL(D3DDevice_GetTile, 2)
{
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    uint32_t tile = a[1];
    std::memset(HostPtr(tile), 0, kTileBytes);
    uint32_t surface = 0;
    if (a[0] == kBackBufferTile)
        surface = g_buffers[1];
    if (a[0] == kDepthTile)
        surface = g_depth;
    if (!surface)
        return 0;
    uint32_t size = R32(surface + kSurfaceSize);
    uint32_t pitch = ((size >> 24 & 0xFF) + 1) * 64;
    uint32_t height = (size >> 12 & 0xFFF) + 1;
    W32(tile + kTileMemory, mem::VirtualFromPhysical(R32(surface + kSurfaceData)));
    W32(tile + kTileSize, pitch * height);
    W32(tile + kTilePitch, pitch);
    return 0;
}

// the library's Begin pushes the start of the primitive, here it is opened
HLE_STDCALL(D3DDevice_Begin, 1)
{
    XDK_REQUIRE("d3d", XDK_KEY(CDevice_Flags));
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    Walk(Dev(kDevPush));
    g_im_prim = a[0];
    g_im_mask = 0;
    g_im_vertices.clear();
    SetDev(XDK_CDevice_Flags, Dev(XDK_CDevice_Flags) | 0x800);
    return 0;
}
// the library's End pushes the end of the primitive, here it is drawn
HLE_STDCALL(D3DDevice_End, 0)
{
    XDK_REQUIRE("d3d", XDK_KEY(CDevice_Flags));
    std::lock_guard<std::recursive_mutex> lock(g_lock);
    Walk(Dev(kDevPush));
    EndPrimitive();
    SetDev(XDK_CDevice_Flags, Dev(XDK_CDevice_Flags) & ~0x1800u);
    return 0;
}
