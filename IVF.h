// IVF_SIMD_OPTIMIZED_H
#ifndef IVF_SIMD_OPTIMIZED_H
#define IVF_SIMD_OPTIMIZED_H

#include <vector>
#include <queue>
#include <algorithm>
#include <arm_neon.h>
#include <omp.h>
#include <cstdint>
#include <random>
#include <cstring>
#include <cmath>

inline float l2_sq_neon(const float* a, const float* b, size_t d) {
    float32x4_t sum = vdupq_n_f32(0.0f);

    size_t i = 0;

    for (; i + 15 < d; i += 16) {
        float32x4_t a0 = vld1q_f32(a + i);
        float32x4_t b0 = vld1q_f32(b + i);

        float32x4_t a1 = vld1q_f32(a + i + 4);
        float32x4_t b1 = vld1q_f32(b + i + 4);

        float32x4_t a2 = vld1q_f32(a + i + 8);
        float32x4_t b2 = vld1q_f32(b + i + 8);

        float32x4_t a3 = vld1q_f32(a + i + 12);
        float32x4_t b3 = vld1q_f32(b + i + 12);

        float32x4_t d0 = vsubq_f32(a0, b0);
        float32x4_t d1 = vsubq_f32(a1, b1);
        float32x4_t d2 = vsubq_f32(a2, b2);
        float32x4_t d3 = vsubq_f32(a3, b3);

        sum = vmlaq_f32(sum, d0, d0);
        sum = vmlaq_f32(sum, d1, d1);
        sum = vmlaq_f32(sum, d2, d2);
        sum = vmlaq_f32(sum, d3, d3);
    }

    for (; i + 3 < d; i += 4) {
        float32x4_t diff =
            vsubq_f32(vld1q_f32(a + i),
                      vld1q_f32(b + i));

        sum = vmlaq_f32(sum, diff, diff);
    }

    float res = vaddvq_f32(sum);

    for (; i < d; ++i) {
        float diff = a[i] - b[i];
        res += diff * diff;
    }

    return res;
}

void kmeans_pp_ivf(
    const float* data,
    size_t n,
    size_t d,
    size_t k,
    float* centroids,
    std::vector<size_t>& assignment)
{
    static thread_local std::random_device rd;
    static thread_local std::mt19937 gen(rd());

    assignment.resize(n);

    std::uniform_int_distribution<size_t> dis_idx(0, n - 1);

    size_t first = dis_idx(gen);

    memcpy(centroids,
           data + first * d,
           sizeof(float) * d);

    std::vector<float> dist_sq(n);

    #pragma omp parallel for
    for (size_t i = 0; i < n; ++i) {
        dist_sq[i] =
            l2_sq_neon(data + i * d,
                       centroids,
                       d);
    }

    for (size_t c = 1; c < k; ++c) {

        double sum = 0.0;

        for (size_t i = 0; i < n; ++i)
            sum += dist_sq[i];

        std::uniform_real_distribution<double>
            dis_real(0.0, sum);

        double r = dis_real(gen);

        double cur = 0.0;

        size_t sel = 0;

        for (size_t i = 0; i < n; ++i) {
            cur += dist_sq[i];

            if (cur >= r) {
                sel = i;
                break;
            }
        }

        memcpy(centroids + c * d,
               data + sel * d,
               sizeof(float) * d);

        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {

            float nd =
                l2_sq_neon(data + i * d,
                           centroids + c * d,
                           d);

            if (nd < dist_sq[i])
                dist_sq[i] = nd;
        }
    }

    std::vector<float> new_c(k * d);

    std::vector<size_t> cnt(k);

    for (int iter = 0; iter < 50; ++iter) {

        std::fill(new_c.begin(), new_c.end(), 0.f);
        std::fill(cnt.begin(), cnt.end(), 0);

        #pragma omp parallel
        {
            std::vector<float> local_c(k * d, 0.f);
            std::vector<size_t> local_cnt(k, 0);

            #pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {

                float best_d = 1e30f;
                size_t best_c = 0;

                for (size_t c = 0; c < k; ++c) {

                    float d2 =
                        l2_sq_neon(data + i * d,
                                   centroids + c * d,
                                   d);

                    if (d2 < best_d) {
                        best_d = d2;
                        best_c = c;
                    }
                }

                assignment[i] = best_c;

                local_cnt[best_c]++;

                float* dst = &local_c[best_c * d];
                const float* src = data + i * d;

                for (size_t j = 0; j < d; ++j)
                    dst[j] += src[j];
            }

            #pragma omp critical
            {
                for (size_t c = 0; c < k; ++c) {

                    cnt[c] += local_cnt[c];

                    float* gdst = &new_c[c * d];
                    float* lsrc = &local_c[c * d];

                    for (size_t j = 0; j < d; ++j)
                        gdst[j] += lsrc[j];
                }
            }
        }

        float max_diff = 0.f;

        for (size_t c = 0; c < k; ++c) {

            if (cnt[c] == 0) {

                size_t ri = dis_idx(gen);

                memcpy(centroids + c * d,
                       data + ri * d,
                       sizeof(float) * d);

                continue;
            }

            float inv = 1.f / cnt[c];

            for (size_t j = 0; j < d; ++j) {

                float nv = new_c[c * d + j] * inv;

                float diff =
                    fabs(centroids[c * d + j] - nv);

                if (diff > max_diff)
                    max_diff = diff;

                centroids[c * d + j] = nv;
            }
        }

        if (max_diff < 1e-4f)
            break;
    }
}

struct IVFIndex {

    size_t n;
    size_t d;
    size_t nlist;

    std::vector<float> centroids;

    std::vector<size_t> offsets;

    std::vector<uint32_t> ids;

    std::vector<float> reordered;

    IVFIndex(
        const float* base,
        size_t n,
        size_t d,
        size_t nlist = 256)
        :
        n(n),
        d(d),
        nlist(nlist)
    {
        centroids.resize(nlist * d);

        std::vector<size_t> assignment;

        kmeans_pp_ivf(
            base,
            n,
            d,
            nlist,
            centroids.data(),
            assignment);

        std::vector<size_t> cnt(nlist, 0);

        for (size_t i = 0; i < n; ++i)
            cnt[assignment[i]]++;

        offsets.resize(nlist + 1);

        offsets[0] = 0;

        for (size_t i = 0; i < nlist; ++i)
            offsets[i + 1] =
                offsets[i] + cnt[i];

        ids.resize(n);

        reordered.resize(n * d);

        std::vector<size_t> cur = offsets;

        for (size_t i = 0; i < n; ++i) {

            size_t cid = assignment[i];

            size_t pos = cur[cid]++;

            ids[pos] = i;

            memcpy(
                reordered.data() + pos * d,
                base + i * d,
                sizeof(float) * d);
        }
    }
};

inline std::priority_queue<std::pair<float,int>>
ivf_search(
    const float* query,
    size_t d,
    size_t k,
    const IVFIndex& ivf,
    size_t nprobe = 12,
    size_t num_threads = 8)
{
    using E = std::pair<float,int>;

    std::vector<std::pair<float,size_t>>
        coarse(ivf.nlist);

    #pragma omp parallel for
    for (size_t c = 0; c < ivf.nlist; ++c) {

        coarse[c] = {
            l2_sq_neon(
                query,
                ivf.centroids.data() + c * d,
                d),
            c
        };
    }

    std::nth_element(
        coarse.begin(),
        coarse.begin() + nprobe,
        coarse.end());

    std::sort(
        coarse.begin(),
        coarse.begin() + nprobe);

    std::vector<size_t> clusters(nprobe);

    for (size_t i = 0; i < nprobe; ++i)
        clusters[i] = coarse[i].second;

    size_t nw = std::min(
        num_threads,
        (size_t)omp_get_max_threads());

    std::vector<std::priority_queue<E>> heaps(nw);

    #pragma omp parallel num_threads(nw)
    {
        int tid = omp_get_thread_num();

        auto& heap = heaps[tid];

        #pragma omp for schedule(static)
        for (size_t ci = 0; ci < nprobe; ++ci) {

            size_t c = clusters[ci];

            size_t begin = ivf.offsets[c];
            size_t end   = ivf.offsets[c + 1];

            for (size_t p = begin; p < end; ++p) {

                if (p + 16 < end) {
                    __builtin_prefetch(
                        ivf.reordered.data()
                        + (p + 16) * d,
                        0,
                        1);
                }

                float dist =
                    l2_sq_neon(
                        query,
                        ivf.reordered.data()
                        + p * d,
                        d);

                int id = ivf.ids[p];

                if (heap.size() < k) {
                    heap.push({dist, id});
                }
                else if (dist < heap.top().first) {
                    heap.pop();
                    heap.push({dist, id});
                }
            }
        }
    }

    std::priority_queue<E> global;

    for (auto& heap : heaps) {

        while (!heap.empty()) {

            auto cur = heap.top();
            heap.pop();

            if (global.size() < k) {
                global.push(cur);
            }
            else if (cur.first < global.top().first) {
                global.pop();
                global.push(cur);
            }
        }
    }

    return global;
}

#endif