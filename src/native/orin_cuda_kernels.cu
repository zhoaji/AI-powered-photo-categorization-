/*
 * Jetson Orin CUDA GPU Antialiased Multi-ROI Crop, Letterbox Resize & Normalization Kernels
 * - Uploads 1280px uint8 HWC working image ONCE to pooled GPU memory per photo
 * - Generates normalized FP16 or FP32 NCHW tensors directly inside TensorRT's device input buffer
 *   for SigLIP 2 (multi-crop 384x384), SCRFD-10G (640x640 letterbox), and PP-OCRv4 DBNet (640x640 BGR letterbox)
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <string.h>

#include <atomic>
#include <mutex>

namespace {

constexpr int kMaxKernelBatch = 16;

struct BatchCropParams {
    float crops[kMaxKernelBatch][4];     // [x1, y1, x2, y2] in source image
    int dst_rects[kMaxKernelBatch][4];   // [dx, dy, dw, dh] active area inside destination (dst_w, dst_h)
};

std::mutex g_cuda_stage_mutex;
uint8_t* g_dev_src_rgb = nullptr;
size_t g_dev_src_capacity = 0;
int g_cur_src_w = 0;
int g_cur_src_h = 0;
int g_cuda_avail_state = 0;  // 0 = unknown, 1 = available, -1 = unavailable

std::atomic<uint64_t> g_cuda_preproc_calls{0};

__device__ __forceinline__ void sample_bilinear_rgb(
    const uint8_t* __restrict__ src,
    int src_w,
    int src_h,
    float sx,
    float sy,
    float& r,
    float& g,
    float& b
) {
    sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(src_w - 1));
    sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(src_h - 1));

    int x0 = static_cast<int>(floorf(sx));
    int y0 = static_cast<int>(floorf(sy));
    int x1 = (x0 + 1 < src_w) ? (x0 + 1) : x0;
    int y1 = (y0 + 1 < src_h) ? (y0 + 1) : y0;

    float fx = sx - static_cast<float>(x0);
    float fy = sy - static_cast<float>(y0);
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    const uint8_t* p00 = src + (static_cast<size_t>(y0) * src_w + x0) * 3u;
    const uint8_t* p10 = src + (static_cast<size_t>(y0) * src_w + x1) * 3u;
    const uint8_t* p01 = src + (static_cast<size_t>(y1) * src_w + x0) * 3u;
    const uint8_t* p11 = src + (static_cast<size_t>(y1) * src_w + x1) * 3u;

    r = w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0];
    g = w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1];
    b = w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2];
}

template <typename OutT>
__global__ void crop_resize_norm_kernel(
    const uint8_t* __restrict__ src_rgb,
    int src_w,
    int src_h,
    int batch_count,
    BatchCropParams params,
    int dst_w,
    int dst_h,
    uint8_t pad_u8,
    int swap_rb,
    float inv_scale,
    float mean0,
    float mean1,
    float mean2,
    float inv_std0,
    float inv_std1,
    float inv_std2,
    OutT* __restrict__ dst_nchw
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    int oy = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;

    if (ox >= dst_w || oy >= dst_h || b >= batch_count) {
        return;
    }

    int dx = params.dst_rects[b][0];
    int dy = params.dst_rects[b][1];
    int dw = params.dst_rects[b][2];
    int dh = params.dst_rects[b][3];

    float r_val, g_val, b_val;
    if (ox < dx || ox >= dx + dw || oy < dy || oy >= dy + dh || dw <= 0 || dh <= 0) {
        float pv = static_cast<float>(pad_u8);
        r_val = pv;
        g_val = pv;
        b_val = pv;
    } else {
        float cx1 = params.crops[b][0];
        float cy1 = params.crops[b][1];
        float cx2 = params.crops[b][2];
        float cy2 = params.crops[b][3];
        float cw = fmaxf(1.0f, cx2 - cx1);
        float ch = fmaxf(1.0f, cy2 - cy1);

        float scale_x = cw / static_cast<float>(dw);
        float scale_y = ch / static_cast<float>(dh);
        float local_x = static_cast<float>(ox - dx);
        float local_y = static_cast<float>(oy - dy);

        // Use 2x2 antialiased supersampled bilinear filter when downscaling (>1.35x) to preserve fine UI text & edges
        if (scale_x > 1.35f || scale_y > 1.35f) {
            float r_acc = 0.0f, g_acc = 0.0f, b_acc = 0.0f;
            const float offsets[2] = {0.25f, 0.75f};
            #pragma unroll
            for (int sy_i = 0; sy_i < 2; ++sy_i) {
                float sy = cy1 + (local_y + offsets[sy_i]) * scale_y - 0.5f;
                #pragma unroll
                for (int sx_i = 0; sx_i < 2; ++sx_i) {
                    float sx = cx1 + (local_x + offsets[sx_i]) * scale_x - 0.5f;
                    float tr, tg, tb;
                    sample_bilinear_rgb(src_rgb, src_w, src_h, sx, sy, tr, tg, tb);
                    r_acc += tr;
                    g_acc += tg;
                    b_acc += tb;
                }
            }
            r_val = r_acc * 0.25f;
            g_val = g_acc * 0.25f;
            b_val = b_acc * 0.25f;
        } else {
            float sx = cx1 + (local_x + 0.5f) * scale_x - 0.5f;
            float sy = cy1 + (local_y + 0.5f) * scale_y - 0.5f;
            sample_bilinear_rgb(src_rgb, src_w, src_h, sx, sy, r_val, g_val, b_val);
        }
    }

    float c0 = swap_rb ? b_val : r_val;
    float c1 = g_val;
    float c2 = swap_rb ? r_val : b_val;

    float n0 = (c0 * inv_scale - mean0) * inv_std0;
    float n1 = (c1 * inv_scale - mean1) * inv_std1;
    float n2 = (c2 * inv_scale - mean2) * inv_std2;

    size_t plane_elems = static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
    size_t base_idx = static_cast<size_t>(b) * 3u * plane_elems + static_cast<size_t>(oy) * dst_w + ox;

    if constexpr (sizeof(OutT) == 2) {
        dst_nchw[base_idx] = __float2half(n0);
        dst_nchw[base_idx + plane_elems] = __float2half(n1);
        dst_nchw[base_idx + 2u * plane_elems] = __float2half(n2);
    } else {
        dst_nchw[base_idx] = static_cast<OutT>(n0);
        dst_nchw[base_idx + plane_elems] = static_cast<OutT>(n1);
        dst_nchw[base_idx + 2u * plane_elems] = static_cast<OutT>(n2);
    }
}

}  // namespace

extern "C" {

int orin_cuda_preprocess_available(void) {
    std::lock_guard<std::mutex> lk(g_cuda_stage_mutex);
    if (g_cuda_avail_state != 0) {
        return g_cuda_avail_state == 1 ? 1 : 0;
    }
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        cudaGetLastError();
        g_cuda_avail_state = -1;
        return 0;
    }
    g_cuda_avail_state = 1;
    return 1;
}

int orin_cuda_upload_rgb(
    const uint8_t* host_rgb,
    int src_w,
    int src_h,
    void* cuda_stream
) {
    if (host_rgb == nullptr || src_w <= 0 || src_h <= 0) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_cuda_stage_mutex);
    size_t nbytes = static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3u;
    if (g_dev_src_rgb == nullptr || g_dev_src_capacity < nbytes) {
        if (g_dev_src_rgb != nullptr) {
            cudaFree(g_dev_src_rgb);
            g_dev_src_rgb = nullptr;
            g_dev_src_capacity = 0;
        }
        size_t alloc_bytes = (nbytes < 6u * 1024u * 1024u) ? (6u * 1024u * 1024u) : (nbytes + 1024u * 1024u);
        if (cudaMalloc(reinterpret_cast<void**>(&g_dev_src_rgb), alloc_bytes) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
        g_dev_src_capacity = alloc_bytes;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    cudaError_t err = cudaMemcpyAsync(g_dev_src_rgb, host_rgb, nbytes, cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return -3;
    }
    g_cur_src_w = src_w;
    g_cur_src_h = src_h;
    return 0;
}

int orin_cuda_crop_resize_norm_to_device(
    int batch_size,
    const float* host_crops_xyxy,
    const int* host_dst_rects_xywh,
    int dst_w,
    int dst_h,
    uint8_t pad_u8,
    int swap_rb,
    float inv_scale,
    float mean0,
    float mean1,
    float mean2,
    float inv_std0,
    float inv_std1,
    float inv_std2,
    void* dst_device_ptr,
    int out_is_fp16,
    void* cuda_stream
) {
    if (batch_size <= 0 || dst_w <= 0 || dst_h <= 0 || dst_device_ptr == nullptr) {
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_cuda_stage_mutex);
    if (g_dev_src_rgb == nullptr || g_cur_src_w <= 0 || g_cur_src_h <= 0) {
        return -2;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    size_t elem_size = out_is_fp16 ? sizeof(__half) : sizeof(float);
    size_t item_bytes = 3u * static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * elem_size;

    for (int offset = 0; offset < batch_size; offset += kMaxKernelBatch) {
        int chunk = (batch_size - offset < kMaxKernelBatch) ? (batch_size - offset) : kMaxKernelBatch;
        BatchCropParams params;
        memset(&params, 0, sizeof(params));
        for (int i = 0; i < chunk; ++i) {
            int idx = offset + i;
            params.crops[i][0] = host_crops_xyxy[idx * 4 + 0];
            params.crops[i][1] = host_crops_xyxy[idx * 4 + 1];
            params.crops[i][2] = host_crops_xyxy[idx * 4 + 2];
            params.crops[i][3] = host_crops_xyxy[idx * 4 + 3];

            params.dst_rects[i][0] = host_dst_rects_xywh[idx * 4 + 0];
            params.dst_rects[i][1] = host_dst_rects_xywh[idx * 4 + 1];
            params.dst_rects[i][2] = host_dst_rects_xywh[idx * 4 + 2];
            params.dst_rects[i][3] = host_dst_rects_xywh[idx * 4 + 3];
        }

        uint8_t* chunk_dst = reinterpret_cast<uint8_t*>(dst_device_ptr) + static_cast<size_t>(offset) * item_bytes;
        dim3 block(16, 16, 1);
        dim3 grid((dst_w + block.x - 1) / block.x, (dst_h + block.y - 1) / block.y, chunk);

        if (out_is_fp16) {
            crop_resize_norm_kernel<__half><<<grid, block, 0, stream>>>(
                g_dev_src_rgb,
                g_cur_src_w,
                g_cur_src_h,
                chunk,
                params,
                dst_w,
                dst_h,
                pad_u8,
                swap_rb,
                inv_scale,
                mean0,
                mean1,
                mean2,
                inv_std0,
                inv_std1,
                inv_std2,
                reinterpret_cast<__half*>(chunk_dst)
            );
        } else {
            crop_resize_norm_kernel<float><<<grid, block, 0, stream>>>(
                g_dev_src_rgb,
                g_cur_src_w,
                g_cur_src_h,
                chunk,
                params,
                dst_w,
                dst_h,
                pad_u8,
                swap_rb,
                inv_scale,
                mean0,
                mean1,
                mean2,
                inv_std0,
                inv_std1,
                inv_std2,
                reinterpret_cast<float*>(chunk_dst)
            );
        }

        cudaError_t kerr = cudaGetLastError();
        if (kerr != cudaSuccess) {
            return -4;
        }
    }

    g_cuda_preproc_calls.fetch_add(1, std::memory_order_relaxed);
    return 0;
}

uint64_t orin_cuda_get_preproc_count(void) {
    return g_cuda_preproc_calls.load(std::memory_order_relaxed);
}

}  // extern "C"
