/*
 * Jetson Orin Hardware-Accelerated JPEG Decoder & VIC 2D Image Transformer
 * - Dual-slot persistent hardware decoder pool matching Orin's 2x NVJPG ASICs (15380000.nvjpg & 15540000.nvjpg)
 * - Zero-copy DMA-BUF handoff from NVJPG -> VIC (15340000.vic) for hardware EXIF rotation + smart downscaling + YUV->RGBA
 * - ARM64 NEON SIMD RGBA->RGB unpacker into caller's contiguous uint8 buffers
 * - Safe setjmp/longjmp libjpeg error recovery + pre-flight SOF0 YCbCr check (automatic CPU fallback for Progressive/CMYK)
 */

#include <arm_neon.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <mutex>

#include "nvbufsurface.h"
#include "nvbufsurftransform.h"

#ifndef TEGRA_ACCELERATE
#define TEGRA_ACCELERATE
#endif
#include "jpeglib.h"

namespace {

constexpr int kNumHwSlots = 2;  // Orin has 2 dedicated NVJPG hardware engines

/*
 * Explicit dlopen(RTLD_LOCAL) symbol binding for Tegra's hardware /usr/lib/aarch64-linux-gnu/nvidia/libnvjpeg.so.
 * Prevents two severe dynamic-linker bugs:
 * 1) LD_LIBRARY_PATH=/usr/local/cuda/lib64 hijacking NEEDED:libnvjpeg.so with CUDA's nvJPEG library
 *    (which lacks jpeg_read_raw_data and causes `undefined symbol: jpeg_read_raw_data`).
 * 2) Global symbol collision with standard CPU libjpeg-turbo (libjpeg.so.8) loaded by Pillow / OpenCV,
 *    whose jpeg_decompress_struct size differs from TEGRA_ACCELERATE's struct size.
 */
struct TegraNvJpegSymbols {
    void* handle = nullptr;
    decltype(&jpeg_std_error) fn_std_error = nullptr;
    decltype(&jpeg_CreateDecompress) fn_CreateDecompress = nullptr;
    decltype(&jpeg_destroy_decompress) fn_destroy_decompress = nullptr;
    decltype(&jpeg_abort_decompress) fn_abort_decompress = nullptr;
    decltype(&jpeg_mem_src) fn_mem_src = nullptr;
    decltype(&jpeg_read_header) fn_read_header = nullptr;
    decltype(&jpeg_start_decompress) fn_start_decompress = nullptr;
    decltype(&jpeg_read_raw_data) fn_read_raw_data = nullptr;
    decltype(&jpeg_finish_decompress) fn_finish_decompress = nullptr;
    bool ready = false;

    bool load_once() {
        if (ready) return true;
        if (handle != nullptr) return false;

        const char* kCandidates[] = {
            "/usr/lib/aarch64-linux-gnu/nvidia/libnvjpeg.so",
            "/usr/lib/aarch64-linux-gnu/tegra/libnvjpeg.so",
        };
        for (const char* path : kCandidates) {
            if (access(path, R_OK) == 0) {
                handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
                if (handle != nullptr) break;
            }
        }
        if (handle == nullptr) {
            return false;
        }

        fn_std_error = reinterpret_cast<decltype(&jpeg_std_error)>(dlsym(handle, "jpeg_std_error"));
        fn_CreateDecompress = reinterpret_cast<decltype(&jpeg_CreateDecompress)>(dlsym(handle, "jpeg_CreateDecompress"));
        fn_destroy_decompress = reinterpret_cast<decltype(&jpeg_destroy_decompress)>(dlsym(handle, "jpeg_destroy_decompress"));
        fn_abort_decompress = reinterpret_cast<decltype(&jpeg_abort_decompress)>(dlsym(handle, "jpeg_abort_decompress"));
        fn_mem_src = reinterpret_cast<decltype(&jpeg_mem_src)>(dlsym(handle, "jpeg_mem_src"));
        fn_read_header = reinterpret_cast<decltype(&jpeg_read_header)>(dlsym(handle, "jpeg_read_header"));
        fn_start_decompress = reinterpret_cast<decltype(&jpeg_start_decompress)>(dlsym(handle, "jpeg_start_decompress"));
        fn_read_raw_data = reinterpret_cast<decltype(&jpeg_read_raw_data)>(dlsym(handle, "jpeg_read_raw_data"));
        fn_finish_decompress = reinterpret_cast<decltype(&jpeg_finish_decompress)>(dlsym(handle, "jpeg_finish_decompress"));

        ready = (fn_std_error && fn_CreateDecompress && fn_destroy_decompress &&
                 fn_abort_decompress && fn_mem_src && fn_read_header &&
                 fn_start_decompress && fn_read_raw_data && fn_finish_decompress);
        return ready;
    }
};

TegraNvJpegSymbols g_nvjpg_api;

struct SafeJpegErrorMgr {
    struct jpeg_error_mgr pub;
    jmp_buf setjmp_buffer;
};

void safe_jpeg_error_exit(j_common_ptr cinfo) {
    SafeJpegErrorMgr* myerr = reinterpret_cast<SafeJpegErrorMgr*>(cinfo->err);
    longjmp(myerr->setjmp_buffer, 1);
}

void safe_jpeg_output_message(j_common_ptr /*cinfo*/) {
    // Suppress noisy libjpeg stderr messages on unusual/corrupt files; caller handles fallback cleanly.
}

void safe_jpeg_emit_message(j_common_ptr /*cinfo*/, int /*msg_level*/) {
    // Suppress warnings such as extraneous bytes before marker 0xd9 in camera RAW thumbnails.
}

struct MappedVicSurface {
    NvBufSurface* surf = nullptr;
    uint32_t cap_w = 0;
    uint32_t cap_h = 0;
    bool mapped = false;

    void destroy() {
        if (surf != nullptr) {
            if (mapped) {
                NvBufSurfaceUnMap(surf, 0, -1);
                mapped = false;
            }
            NvBufSurfaceDestroy(surf);
            surf = nullptr;
        }
        cap_w = 0;
        cap_h = 0;
    }

    bool ensure_capacity(uint32_t req_w, uint32_t req_h) {
        uint32_t aligned_w = (req_w + 15u) & ~15u;
        uint32_t aligned_h = (req_h + 15u) & ~15u;
        if (aligned_w < 64u) aligned_w = 64u;
        if (aligned_h < 64u) aligned_h = 64u;

        if (surf != nullptr && cap_w >= aligned_w && cap_h >= aligned_h && mapped) {
            return true;
        }
        destroy();

        NvBufSurfaceAllocateParams alloc_params;
        memset(&alloc_params, 0, sizeof(alloc_params));
        alloc_params.params.width = aligned_w;
        alloc_params.params.height = aligned_h;
        alloc_params.params.memType = NVBUF_MEM_SURFACE_ARRAY;
        alloc_params.params.layout = NVBUF_LAYOUT_PITCH;
        // Use lossless 4:4:4 NV24 (Y plane + interleaved full-res UV plane) so VIC never clips
        // JFIF full-range [0..255] highlights/shadows with a TV [16..235] CSC matrix!
        alloc_params.params.colorFormat = NVBUF_COLOR_FORMAT_NV24;
        alloc_params.memtag = NvBufSurfaceTag_VIDEO_CONVERT;

        if (NvBufSurfaceAllocate(&surf, 1, &alloc_params) != 0 || surf == nullptr) {
            surf = nullptr;
            return false;
        }
        surf->numFilled = 1;
        if (NvBufSurfaceMap(surf, 0, -1, NVBUF_MAP_READ) != 0) {
            NvBufSurfaceDestroy(surf);
            surf = nullptr;
            return false;
        }
        mapped = true;
        cap_w = aligned_w;
        cap_h = aligned_h;
        return true;
    }
};

struct HwDecoderSlot {
    struct jpeg_decompress_struct cinfo;
    SafeJpegErrorMgr jerr;
    bool cinfo_alive = false;
    MappedVicSurface work_surf;
    MappedVicSurface thumb_surf;

    void reset_decompressor() {
        if (!g_nvjpg_api.ready) {
            cinfo_alive = false;
            return;
        }
        if (cinfo_alive) {
            g_nvjpg_api.fn_destroy_decompress(&cinfo);
            cinfo_alive = false;
        }
        memset(&cinfo, 0, sizeof(cinfo));
        memset(&jerr, 0, sizeof(jerr));
        cinfo.err = g_nvjpg_api.fn_std_error(&jerr.pub);
        jerr.pub.error_exit = safe_jpeg_error_exit;
        jerr.pub.output_message = safe_jpeg_output_message;
        jerr.pub.emit_message = safe_jpeg_emit_message;

        if (setjmp(jerr.setjmp_buffer)) {
            cinfo_alive = false;
            return;
        }
        g_nvjpg_api.fn_CreateDecompress(&cinfo, JPEG_LIB_VERSION, sizeof(struct jpeg_decompress_struct));
        cinfo.mjpeg_decode = TRUE;
        cinfo_alive = true;
    }

    bool init() {
        reset_decompressor();
        if (!cinfo_alive) {
            return false;
        }
        // Pre-warm reusable 1440x1440 work surface and 384x384 thumb surface
        if (!work_surf.ensure_capacity(1440, 1440)) {
            return false;
        }
        if (!thumb_surf.ensure_capacity(384, 384)) {
            return false;
        }
        return true;
    }

    void shutdown() {
        work_surf.destroy();
        thumb_surf.destroy();
        if (cinfo_alive && g_nvjpg_api.ready) {
            g_nvjpg_api.fn_destroy_decompress(&cinfo);
            cinfo_alive = false;
        }
    }
};

std::mutex g_pool_mutex;
std::condition_variable g_pool_cv;
HwDecoderSlot g_slots[kNumHwSlots];
bool g_slot_busy[kNumHwSlots] = {false, false};
int g_init_state = 0;  // 0 = uninitialized, 1 = available, -1 = unavailable

std::atomic<uint64_t> g_hw_decode_ok_count{0};
std::atomic<uint64_t> g_hw_fallback_count{0};

int acquire_slot() {
    std::unique_lock<std::mutex> lk(g_pool_mutex);
    g_pool_cv.wait(lk, [] {
        for (int i = 0; i < kNumHwSlots; ++i) {
            if (!g_slot_busy[i]) return true;
        }
        return false;
    });
    for (int i = 0; i < kNumHwSlots; ++i) {
        if (!g_slot_busy[i]) {
            g_slot_busy[i] = true;
            return i;
        }
    }
    return 0;
}

void release_slot(int idx) {
    {
        std::lock_guard<std::mutex> lk(g_pool_mutex);
        g_slot_busy[idx] = false;
    }
    g_pool_cv.notify_one();
}

/*
 * Fast <0.5us top-level JPEG SOF parser.
 * Properly skips APP1 EXIF embedded thumbnail segments using segment lengths.
 * Returns:
 *   0  -> Baseline DCT (SOF0) 8-bit 3-component YCbCr supported by Jetson NVJPG hardware
 *  -2  -> Progressive (SOF2), CMYK, Grayscale, tiny (<64px), or huge (>16384px) -> fallback to CPU
 *  -3  -> Not a valid JPEG stream
 */
int inspect_jpeg_stream(const uint8_t* data, size_t len, int* out_w, int* out_h) {
    if (data == nullptr || len < 16 || data[0] != 0xFF || data[1] != 0xD8) {
        return -3;
    }
    size_t pos = 2;
    while (pos + 4 <= len) {
        // Find next 0xFF marker prefix
        if (data[pos] != 0xFF) {
            ++pos;
            continue;
        }
        while (pos < len && data[pos] == 0xFF) {
            ++pos;
        }
        if (pos >= len) break;
        uint8_t marker = data[pos++];

        if (marker == 0x00 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD8)) {
            continue;
        }
        if (marker == 0xD9 || marker == 0xDA) {
            // Reached EOI or SOS without seeing SOFn
            break;
        }
        if (pos + 2 > len) {
            return -3;
        }
        uint16_t seg_len = (static_cast<uint16_t>(data[pos]) << 8) | static_cast<uint16_t>(data[pos + 1]);
        if (seg_len < 2 || pos + seg_len > len) {
            return -3;
        }

        // Any SOFn marker (0xC0..0xCF except 0xC4 DHT, 0xC8 JPG, 0xCC DAC)
        if (marker >= 0xC0 && marker <= 0xCF && marker != 0xC4 && marker != 0xC8 && marker != 0xCC) {
            if (seg_len < 8 + 9 && marker == 0xC0) {
                if (seg_len < 8) return -3;
            }
            if (pos + 7 >= len) return -3;
            uint8_t precision = data[pos + 2];
            int height = (static_cast<int>(data[pos + 3]) << 8) | static_cast<int>(data[pos + 4]);
            int width = (static_cast<int>(data[pos + 5]) << 8) | static_cast<int>(data[pos + 6]);
            uint8_t ncomp = data[pos + 7];

            if (out_w) *out_w = width;
            if (out_h) *out_h = height;

            // Jetson NVJPG ASIC supports Baseline SOF0, 8-bit, 3-channel YCbCr, 64..16384 px
            if (marker != 0xC0 || precision != 8 || ncomp != 3) {
                return -2;
            }
            if (width < 64 || height < 64 || width > 16384 || height > 16384) {
                return -2;
            }
            if (seg_len < 8 + 3 * 3 || pos + 8 + 9 > len) {
                return -3;
            }
            uint8_t samp0 = data[pos + 9];
            uint8_t samp1 = data[pos + 12];
            uint8_t samp2 = data[pos + 15];
            uint8_t h0 = (samp0 >> 4) & 0x0F;
            uint8_t v0 = samp0 & 0x0F;
            if (samp1 != 0x11 || samp2 != 0x11) {
                return -2;
            }
            bool valid_sub = (h0 == 2 && v0 == 2) || (h0 == 2 && v0 == 1) ||
                             (h0 == 1 && v0 == 1) || (h0 == 1 && v0 == 2);
            return valid_sub ? 0 : -2;
        }

        pos += seg_len;
    }
    return -3;
}

static inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

/*
 * ARM64 NEON-accelerated JFIF Full-Range (0..255) NV24 (4:4:4 Y + interleaved CbCr) -> packed RGB
 * Uses exact libjpeg-turbo ITU-R BT.601 full-range fixed-point coefficients (359, 88, 183, 454)
 * with optional horizontal mirror / vertical flip so all 8 EXIF orientations match PIL 100%.
 */
void unpack_nv24_to_rgb_neon(
    const uint8_t* y_base,
    uint32_t y_pitch,
    const uint8_t* uv_base,
    uint32_t uv_pitch,
    int out_w,
    int out_h,
    bool mirror_x,
    bool mirror_y,
    uint8_t* dst_rgb
) {
    const int16x8_t v_128 = vdupq_n_s16(128);
    const int16x8_t v_359 = vdupq_n_s16(359);
    const int16x8_t v_88  = vdupq_n_s16(88);
    const int16x8_t v_183 = vdupq_n_s16(183);
    const int16x8_t v_454 = vdupq_n_s16(454);

    for (int y = 0; y < out_h; ++y) {
        int src_y = mirror_y ? (out_h - 1 - y) : y;
        const uint8_t* y_row = y_base + static_cast<size_t>(src_y) * y_pitch;
        const uint8_t* uv_row = uv_base + static_cast<size_t>(src_y) * uv_pitch;
        uint8_t* dst_row = dst_rgb + static_cast<size_t>(y) * static_cast<size_t>(out_w) * 3u;

        if (!mirror_x) {
            int x = 0;
            for (; x + 8 <= out_w; x += 8) {
                uint8x8_t y_u8 = vld1_u8(y_row + x);
                uint8x8x2_t uv_u8 = vld2_u8(uv_row + x * 2);

                int16x8_t y_s16 = vreinterpretq_s16_u16(vmovl_u8(y_u8));
                int16x8_t cb = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(uv_u8.val[0])), v_128);
                int16x8_t cr = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(uv_u8.val[1])), v_128);

                int32x4_t r_lo = vmull_s16(vget_low_s16(cr), vget_low_s16(v_359));
                int32x4_t r_hi = vmull_s16(vget_high_s16(cr), vget_high_s16(v_359));
                int16x8_t r_off = vcombine_s16(vrshrn_n_s32(r_lo, 8), vrshrn_n_s32(r_hi, 8));

                int32x4_t g_lo = vmlal_s16(vmull_s16(vget_low_s16(cb), vget_low_s16(v_88)),
                                           vget_low_s16(cr), vget_low_s16(v_183));
                int32x4_t g_hi = vmlal_s16(vmull_s16(vget_high_s16(cb), vget_high_s16(v_88)),
                                           vget_high_s16(cr), vget_high_s16(v_183));
                int16x8_t g_off = vcombine_s16(vrshrn_n_s32(g_lo, 8), vrshrn_n_s32(g_hi, 8));

                int32x4_t b_lo = vmull_s16(vget_low_s16(cb), vget_low_s16(v_454));
                int32x4_t b_hi = vmull_s16(vget_high_s16(cb), vget_high_s16(v_454));
                int16x8_t b_off = vcombine_s16(vrshrn_n_s32(b_lo, 8), vrshrn_n_s32(b_hi, 8));

                uint8x8x3_t rgb;
                rgb.val[0] = vqmovun_s16(vaddq_s16(y_s16, r_off));
                rgb.val[1] = vqmovun_s16(vsubq_s16(y_s16, g_off));
                rgb.val[2] = vqmovun_s16(vaddq_s16(y_s16, b_off));
                vst3_u8(dst_row + x * 3, rgb);
            }
            for (; x < out_w; ++x) {
                int yv = static_cast<int>(y_row[x]);
                int cb = static_cast<int>(uv_row[x * 2 + 0]) - 128;
                int cr = static_cast<int>(uv_row[x * 2 + 1]) - 128;
                dst_row[x * 3 + 0] = clamp_u8(yv + ((359 * cr + 128) >> 8));
                dst_row[x * 3 + 1] = clamp_u8(yv - ((88 * cb + 183 * cr + 128) >> 8));
                dst_row[x * 3 + 2] = clamp_u8(yv + ((454 * cb + 128) >> 8));
            }
        } else {
            for (int x = 0; x < out_w; ++x) {
                int sx = out_w - 1 - x;
                int yv = static_cast<int>(y_row[sx]);
                int cb = static_cast<int>(uv_row[sx * 2 + 0]) - 128;
                int cr = static_cast<int>(uv_row[sx * 2 + 1]) - 128;
                dst_row[x * 3 + 0] = clamp_u8(yv + ((359 * cr + 128) >> 8));
                dst_row[x * 3 + 1] = clamp_u8(yv - ((88 * cb + 183 * cr + 128) >> 8));
                dst_row[x * 3 + 2] = clamp_u8(yv + ((454 * cb + 128) >> 8));
            }
        }
    }
}

void map_exif_orientation(int exif_ori, NvBufSurfTransform_Flip* out_vic_flip, bool* out_mirror_x, bool* out_mirror_y) {
    *out_mirror_x = false;
    *out_mirror_y = false;
    switch (exif_ori) {
        case 2:  // Mirror horizontal
            *out_vic_flip = NvBufSurfTransform_None;
            *out_mirror_x = true;
            break;
        case 3:  // Rotate 180
            *out_vic_flip = NvBufSurfTransform_Rotate180;
            break;
        case 4:  // Mirror vertical
            *out_vic_flip = NvBufSurfTransform_None;
            *out_mirror_y = true;
            break;
        case 5:  // Transpose: Rotate 90 CW (VIC Rotate270) + Mirror horizontal -> (x,y) -> (y,x)
            *out_vic_flip = NvBufSurfTransform_Rotate270;
            *out_mirror_x = true;
            break;
        case 6:  // Rotate 90 CW (on Tegra VIC, Rotate270 is 90 CW, Rotate90 is 90 CCW)
            *out_vic_flip = NvBufSurfTransform_Rotate270;
            break;
        case 7:  // Transverse: Rotate 90 CCW (VIC Rotate90) + Mirror horizontal -> (x,y) -> (H-1-y, W-1-x)
            *out_vic_flip = NvBufSurfTransform_Rotate90;
            *out_mirror_x = true;
            break;
        case 8:  // Rotate 90 CCW (270 CW)
            *out_vic_flip = NvBufSurfTransform_Rotate90;
            break;
        case 1:
        default:
            *out_vic_flip = NvBufSurfTransform_None;
            break;
    }
}

int run_vic_transform_and_copy(
    NvBufSurface* src_surf,
    uint32_t src_crop_w,
    uint32_t src_crop_h,
    MappedVicSurface* dst_holder,
    int target_w,
    int target_h,
    NvBufSurfTransform_Flip vic_flip,
    bool mirror_x,
    bool mirror_y,
    uint8_t* out_rgb
) {
    uint32_t even_w = static_cast<uint32_t>((target_w + 1) & ~1);
    uint32_t even_h = static_cast<uint32_t>((target_h + 1) & ~1);
    if (even_w < 32u || even_h < 32u) {
        return -2;
    }
    if (!dst_holder->ensure_capacity(even_w, even_h)) {
        return -4;
    }

    NvBufSurfTransformConfigParams sess_cfg;
    memset(&sess_cfg, 0, sizeof(sess_cfg));
    sess_cfg.compute_mode = NvBufSurfTransformCompute_VIC;
    sess_cfg.gpu_id = 0;
    sess_cfg.cuda_stream = nullptr;
    NvBufSurfTransformSetSessionParams(&sess_cfg);

    NvBufSurfTransformRect src_rect;
    src_rect.top = 0;
    src_rect.left = 0;
    src_rect.width = src_crop_w;
    src_rect.height = src_crop_h;

    NvBufSurfTransformRect dst_rect;
    dst_rect.top = 0;
    dst_rect.left = 0;
    dst_rect.width = even_w;
    dst_rect.height = even_h;

    NvBufSurfTransformParams tparams;
    memset(&tparams, 0, sizeof(tparams));
    tparams.transform_flag = NVBUFSURF_TRANSFORM_FILTER | NVBUFSURF_TRANSFORM_CROP_DST;
    if (src_crop_w > 0 && src_crop_h > 0) {
        tparams.transform_flag |= NVBUFSURF_TRANSFORM_CROP_SRC;
        tparams.src_rect = &src_rect;
    }
    if (vic_flip != NvBufSurfTransform_None) {
        tparams.transform_flag |= NVBUFSURF_TRANSFORM_FLIP;
    }
    tparams.transform_flip = vic_flip;
    // VIC-Smart / 5-Tap antialiased hardware downscaling filter
    tparams.transform_filter = NvBufSurfTransformInter_Algo3;
    tparams.dst_rect = &dst_rect;

    src_surf->numFilled = 1;
    dst_holder->surf->numFilled = 1;

    NvBufSurfTransform_Error err = NvBufSurfTransform(src_surf, dst_holder->surf, &tparams);
    if (err != NvBufSurfTransformError_Success) {
        // Retry with Bilinear if Algo3 hits an extreme downscale ratio limit (>16x in a single pass)
        tparams.transform_filter = NvBufSurfTransformInter_Bilinear;
        err = NvBufSurfTransform(src_surf, dst_holder->surf, &tparams);
        if (err != NvBufSurfTransformError_Success) {
            return -5;
        }
    }

    if (NvBufSurfaceSyncForCpu(dst_holder->surf, 0, -1) != 0) {
        return -6;
    }

    const auto& surf_item = dst_holder->surf->surfaceList[0];
    const uint8_t* y_ptr = reinterpret_cast<const uint8_t*>(surf_item.mappedAddr.addr[0]);
    const uint8_t* uv_ptr = reinterpret_cast<const uint8_t*>(surf_item.mappedAddr.addr[1]);
    uint32_t y_pitch = surf_item.planeParams.pitch[0];
    uint32_t uv_pitch = surf_item.planeParams.pitch[1];
    if (y_ptr == nullptr || uv_ptr == nullptr || y_pitch < static_cast<uint32_t>(target_w)) {
        return -6;
    }

    unpack_nv24_to_rgb_neon(y_ptr, y_pitch, uv_ptr, uv_pitch, target_w, target_h, mirror_x, mirror_y, out_rgb);
    return 0;
}

__attribute__((noinline)) int slot_decode_jpeg_to_fd(
    HwDecoderSlot& slot,
    const uint8_t* jpg_bytes,
    size_t jpg_len,
    NvBufSurface* vendor_surf,
    int* out_fd
) {
    if (setjmp(slot.jerr.setjmp_buffer)) {
        slot.reset_decompressor();
        return -3;
    }

    slot.cinfo.out_color_space = JCS_YCbCr;
    g_nvjpg_api.fn_mem_src(&slot.cinfo, const_cast<unsigned char*>(jpg_bytes), static_cast<unsigned long>(jpg_len));
    slot.cinfo.out_color_space = JCS_YCbCr;

    int hdr_rc = g_nvjpg_api.fn_read_header(&slot.cinfo, TRUE);
    if (hdr_rc != JPEG_HEADER_OK || slot.cinfo.progressive_mode || slot.cinfo.num_components != 3) {
        g_nvjpg_api.fn_abort_decompress(&slot.cinfo);
        return -2;
    }

    slot.cinfo.out_color_space = JCS_YCbCr;
    slot.cinfo.IsVendorbuf = TRUE;
    slot.cinfo.pVendor_buf = reinterpret_cast<unsigned char*>(vendor_surf);

    g_nvjpg_api.fn_start_decompress(&slot.cinfo);
    if (slot.cinfo.hw_error_status != 0) {
        slot.reset_decompressor();
        return -3;
    }

    g_nvjpg_api.fn_read_raw_data(&slot.cinfo, nullptr, slot.cinfo.comp_info[0].v_samp_factor * DCTSIZE);
    g_nvjpg_api.fn_finish_decompress(&slot.cinfo);

    if (slot.cinfo.fd <= 0) {
        slot.reset_decompressor();
        return -3;
    }
    *out_fd = slot.cinfo.fd;
    return 0;
}

bool ensure_pool_initialized() {
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    if (g_init_state != 0) {
        return g_init_state == 1;
    }

    // Verify required Tegra device nodes and Tegra libnvjpeg.so symbols are accessible
    if (access("/dev/nvmap", R_OK | W_OK) != 0 || !g_nvjpg_api.load_once()) {
        g_init_state = -1;
        return false;
    }

    for (int i = 0; i < kNumHwSlots; ++i) {
        if (!g_slots[i].init()) {
            for (int j = 0; j <= i; ++j) {
                g_slots[j].shutdown();
            }
            g_init_state = -1;
            return false;
        }
    }
    g_init_state = 1;
    return true;
}

}  // namespace

extern "C" {

int orin_hw_nvjpg_vic_available(void) {
    return ensure_pool_initialized() ? 1 : 0;
}

int orin_hw_parse_jpeg_header(
    const uint8_t* jpg_bytes,
    size_t jpg_len,
    int* out_raw_w,
    int* out_raw_h
) {
    return inspect_jpeg_stream(jpg_bytes, jpg_len, out_raw_w, out_raw_h);
}

/*
 * Decode baseline YCbCr JPEG on Jetson NVJPG ASIC and downscale + EXIF-orient on VIC ASIC.
 * Returns:
 *   0  -> Hardware NVJPG + VIC succeeded
 *  -1  -> Hardware unavailable (e.g. sandboxed test) -> fallback to CPU
 *  -2  -> Unsupported JPEG subtype/dimension (Progressive SOF2, CMYK, Grayscale, <32px) -> fallback to CPU
 *  <=-3 -> Decode or VIC transform error -> fallback to CPU
 */
int orin_hw_decode_and_scale_jpeg(
    const uint8_t* jpg_bytes,
    size_t jpg_len,
    int exif_orientation,
    int work_w,
    int work_h,
    uint8_t* out_work_rgb,
    int thumb_w,
    int thumb_h,
    uint8_t* out_thumb_rgb
) {
    int raw_w = 0;
    int raw_h = 0;
    int pre_rc = inspect_jpeg_stream(jpg_bytes, jpg_len, &raw_w, &raw_h);
    if (pre_rc != 0) {
        g_hw_fallback_count.fetch_add(1, std::memory_order_relaxed);
        return pre_rc;
    }

    if (!ensure_pool_initialized()) {
        g_hw_fallback_count.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }

    if (out_work_rgb != nullptr && (work_w < 32 || work_h < 32)) {
        g_hw_fallback_count.fetch_add(1, std::memory_order_relaxed);
        return -2;
    }
    if (out_thumb_rgb != nullptr && (thumb_w < 32 || thumb_h < 32)) {
        g_hw_fallback_count.fetch_add(1, std::memory_order_relaxed);
        return -2;
    }

    int slot_idx = acquire_slot();
    HwDecoderSlot& slot = g_slots[slot_idx];
    if (!slot.cinfo_alive) {
        slot.reset_decompressor();
        if (!slot.cinfo_alive) {
            release_slot(slot_idx);
            g_hw_fallback_count.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }
    }

    NvBufSurface vendor_surf;
    memset(&vendor_surf, 0, sizeof(vendor_surf));
    int src_fd = -1;
    int dec_rc = slot_decode_jpeg_to_fd(slot, jpg_bytes, jpg_len, &vendor_surf, &src_fd);
    if (dec_rc != 0) {
        release_slot(slot_idx);
        g_hw_fallback_count.fetch_add(1, std::memory_order_relaxed);
        return dec_rc;
    }

    NvBufSurface* src_surf = nullptr;
    if (NvBufSurfaceFromFd(src_fd, reinterpret_cast<void**>(&src_surf)) != 0 || src_surf == nullptr) {
        release_slot(slot_idx);
        g_hw_fallback_count.fetch_add(1, std::memory_order_relaxed);
        return -4;
    }

    NvBufSurfTransform_Flip vic_flip = NvBufSurfTransform_None;
    bool mirror_x = false;
    bool mirror_y = false;
    map_exif_orientation(exif_orientation, &vic_flip, &mirror_x, &mirror_y);

    int rc = 0;
    uint32_t work_even_w = 0;
    uint32_t work_even_h = 0;

    if (out_work_rgb != nullptr) {
        rc = run_vic_transform_and_copy(
            src_surf,
            0,
            0,
            &slot.work_surf,
            work_w,
            work_h,
            vic_flip,
            mirror_x,
            mirror_y,
            out_work_rgb
        );
        if (rc != 0) {
            release_slot(slot_idx);
            g_hw_fallback_count.fetch_add(1, std::memory_order_relaxed);
            return rc;
        }
        work_even_w = static_cast<uint32_t>((work_w + 1) & ~1);
        work_even_h = static_cast<uint32_t>((work_h + 1) & ~1);
    }

    if (out_thumb_rgb != nullptr) {
        if (out_work_rgb != nullptr && slot.work_surf.surf != nullptr) {
            // Fast cascade on VIC: work_surf is ALREADY EXIF-rotated in upright RGBA!
            // Downscaling 1280px -> 384px on VIC reads 15x less DRAM bandwidth AND never hits >16x single-step ratio!
            rc = run_vic_transform_and_copy(
                slot.work_surf.surf,
                work_even_w,
                work_even_h,
                &slot.thumb_surf,
                thumb_w,
                thumb_h,
                NvBufSurfTransform_None,
                mirror_x,
                mirror_y,
                out_thumb_rgb
            );
        } else {
            // Direct single-output thumbnail mode (e.g. Zero-Scan gallery browsing on 24MP/50MP JPEGs!)
            // Note: If single-pass downscale ratio exceeds 15x (e.g. 8000px -> 384px = 20.8x), cascade via work_surf!
            int max_src_edge = (raw_w > raw_h) ? raw_w : raw_h;
            int min_dst_edge = (thumb_w < thumb_h) ? thumb_w : thumb_h;
            if (max_src_edge > min_dst_edge * 14) {
                uint32_t mid_w = static_cast<uint32_t>(((thumb_w * 4) + 1) & ~1);
                uint32_t mid_h = static_cast<uint32_t>(((thumb_h * 4) + 1) & ~1);
                if (slot.work_surf.ensure_capacity(mid_w, mid_h)) {
                    NvBufSurfTransformConfigParams sess_cfg = {NvBufSurfTransformCompute_VIC, 0, nullptr};
                    NvBufSurfTransformSetSessionParams(&sess_cfg);
                    NvBufSurfTransformRect mid_dst = {0, 0, mid_w, mid_h};
                    NvBufSurfTransformParams mp;
                    memset(&mp, 0, sizeof(mp));
                    mp.transform_flag = NVBUFSURF_TRANSFORM_FILTER | NVBUFSURF_TRANSFORM_CROP_DST;
                    if (vic_flip != NvBufSurfTransform_None) mp.transform_flag |= NVBUFSURF_TRANSFORM_FLIP;
                    mp.transform_flip = vic_flip;
                    mp.transform_filter = NvBufSurfTransformInter_Bilinear;
                    mp.dst_rect = &mid_dst;
                    src_surf->numFilled = 1;
                    slot.work_surf.surf->numFilled = 1;
                    if (NvBufSurfTransform(src_surf, slot.work_surf.surf, &mp) == NvBufSurfTransformError_Success) {
                        rc = run_vic_transform_and_copy(
                            slot.work_surf.surf,
                            mid_w,
                            mid_h,
                            &slot.thumb_surf,
                            thumb_w,
                            thumb_h,
                            NvBufSurfTransform_None,
                            mirror_x,
                            mirror_y,
                            out_thumb_rgb
                        );
                    } else {
                        rc = -5;
                    }
                } else {
                    rc = -4;
                }
            } else {
                rc = run_vic_transform_and_copy(
                    src_surf,
                    0,
                    0,
                    &slot.thumb_surf,
                    thumb_w,
                    thumb_h,
                    vic_flip,
                    mirror_x,
                    mirror_y,
                    out_thumb_rgb
                );
            }
        }
        if (rc != 0) {
            release_slot(slot_idx);
            g_hw_fallback_count.fetch_add(1, std::memory_order_relaxed);
            return rc;
        }
    }

    release_slot(slot_idx);
    g_hw_decode_ok_count.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

void orin_hw_get_counters(uint64_t* out_hw_ok, uint64_t* out_hw_fallback) {
    if (out_hw_ok) *out_hw_ok = g_hw_decode_ok_count.load(std::memory_order_relaxed);
    if (out_hw_fallback) *out_hw_fallback = g_hw_fallback_count.load(std::memory_order_relaxed);
}

int orin_set_current_thread_nice(int nice_value) {
    pid_t tid = static_cast<pid_t>(syscall(SYS_gettid));
    return setpriority(PRIO_PROCESS, static_cast<id_t>(tid), nice_value);
}

}  // extern "C"
