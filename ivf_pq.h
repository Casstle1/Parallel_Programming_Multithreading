#ifndef IVF_PQ_H
#define IVF_PQ_H

#include <vector>
#include <queue>
#include <algorithm>
#include <arm_neon.h>
#include <omp.h>
#include <cstdint>
#include <random>
#include <cstring>
#include <cmath>
#include "IVF.h"
inline void kmeans_pp(const float* data, size_t n, size_t d, size_t k,
                      float* centroids, std::vector<size_t>& assignment) {
    static thread_local std::random_device rd;
    static thread_local std::mt19937 gen(rd());
    assignment.resize(n);
    std::uniform_int_distribution<size_t> dis_idx(0, n - 1);
    size_t first = dis_idx(gen);
    std::copy(data + first * d, data + first * d + d, centroids);

    std::vector<float> dist_sq(n);
    for (size_t i = 0; i < n; ++i)
        dist_sq[i] = l2_sq_neon(data + i * d, centroids, d);

    for (size_t c = 1; c < k; ++c) {
        float sum = 0;
        for (size_t i = 0; i < n; ++i) sum += dist_sq[i];
        std::uniform_real_distribution<float> dis_real(0.0f, sum);
        float r = dis_real(gen), cum = 0;
        size_t sel = 0;
        for (size_t i = 0; i < n; ++i) { cum += dist_sq[i]; if (cum >= r) { sel = i; break; } }
        std::copy(data + sel * d, data + sel * d + d, centroids + c * d);
        for (size_t i = 0; i < n; ++i) {
            float nd = l2_sq_neon(data + i * d, centroids + c * d, d);
            if (nd < dist_sq[i]) dist_sq[i] = nd;
        }
    }

    std::vector<float> new_c(k * d, 0);
    std::vector<size_t> cnt(k, 0);
    for (int iter = 0; iter < 100; ++iter) {
        std::fill(cnt.begin(), cnt.end(), 0);
        std::fill(new_c.begin(), new_c.end(), 0);
        for (size_t i = 0; i < n; ++i) {
            float best_d = 1e30f; size_t best_c = 0;
            for (size_t c = 0; c < k; ++c) {
                float d2 = l2_sq_neon(data + i * d, centroids + c * d, d);
                if (d2 < best_d) { best_d = d2; best_c = c; }
            }
            assignment[i] = best_c; cnt[best_c]++;
            for (size_t j = 0; j < d; ++j) new_c[best_c * d + j] += data[i * d + j];
        }
        float max_d = 0;
        for (size_t c = 0; c < k; ++c) {
            if (cnt[c] == 0) {
                size_t ri = dis_idx(gen);
                for (size_t j = 0; j < d; ++j) {
                    float df = fabs(centroids[c * d + j] - data[ri * d + j]);
                    if (df > max_d) max_d = df;
                    centroids[c * d + j] = data[ri * d + j];
                }
            } else {
                float inv = 1.0f / cnt[c];
                for (size_t j = 0; j < d; ++j) {
                    float nv = new_c[c * d + j] * inv;
                    float df = fabs(centroids[c * d + j] - nv);
                    if (df > max_d) max_d = df;
                    centroids[c * d + j] = nv;
                }
            }
        }
        if (max_d < 1e-5f) break;
    }
}

struct IVFPQIndex {
    size_t n, d, M, sub_d, nlist;
    std::vector<float> centroids;
    std::vector<std::vector<uint32_t>> lists;
    std::vector<float> codebook;  
    std::vector<uint8_t> codes;    

    IVFPQIndex(const float* base, size_t n, size_t d, size_t nlist = 100,
               size_t M = 8)
        : n(n), d(d), M(M), sub_d(d / M), nlist(nlist)
    {
        centroids.resize(nlist * d);
        lists.resize(nlist);
        std::vector<size_t> assignment(n);
        kmeans_pp(base, n, d, nlist, centroids.data(), assignment);
        for (size_t i = 0; i < n; ++i)
            lists[assignment[i]].push_back(static_cast<uint32_t>(i));

        codebook.resize(M * 256 * sub_d);
        codes.resize(n * M);
        size_t step = (n > 256) ? n / 256 : 1;
        for (size_t m = 0; m < M; ++m) {
            for (size_t k = 0; k < 256; ++k) {
                size_t idx = (k * step) % n;
                std::copy(base + idx * d + m * sub_d,
                          base + idx * d + (m + 1) * sub_d,
                          &codebook[(m * 256 + k) * sub_d]);
            }
        }
        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            for (size_t m = 0; m < M; ++m) {
                float min_d = 1e30f;
                uint8_t best_k = 0;
                const float* sv = base + i * d + m * sub_d;
                for (size_t k = 0; k < 256; ++k) {
                    const float* ct = &codebook[(m * 256 + k) * sub_d];
                    float d2 = 0;
                    for (size_t sd = 0; sd < sub_d; ++sd) {
                        float diff = sv[sd] - ct[sd];
                        d2 += diff * diff;
                    }
                    if (d2 < min_d) { min_d = d2; best_k = k; }
                }
                codes[i * M + m] = best_k;
            }
        }
    }
};
inline std::priority_queue<std::pair<float, int>> ivf_pq_search(
    const float* base, const float* query,
    size_t n, size_t d, size_t k,
    const IVFPQIndex& idx,
    size_t nprobe = 10,
    size_t coarse_top_p = 400,
    int num_threads = 8)
{
    const size_t M = idx.M, sub_d = idx.sub_d;

    std::vector<std::pair<float, size_t>> scores(idx.nlist);
    for (size_t c = 0; c < idx.nlist; ++c)
        scores[c] = {l2_sq_neon(query, &idx.centroids[c * d], d), c};
    std::partial_sort(scores.begin(), scores.begin() + nprobe, scores.end());

    // 收集候选向量 ID
    std::vector<uint32_t> cands;
    for (size_t i = 0; i < nprobe; ++i)
        cands.insert(cands.end(), idx.lists[scores[i].second].begin(),
                     idx.lists[scores[i].second].end());

    alignas(16) float lut[8][256];  // M <= 8
    for (size_t m = 0; m < M; ++m) {
        const float* q_sub = query + m * sub_d;
        for (size_t k_idx = 0; k_idx < 256; ++k_idx) {
            const float* ct = &idx.codebook[(m * 256 + k_idx) * sub_d];
            float32x4_t sum_v = vdupq_n_f32(0.0f);
            for (size_t sd = 0; sd < sub_d; sd += 4) {
                float32x4_t qv = vld1q_f32(q_sub + sd);
                float32x4_t cv = vld1q_f32(ct + sd);
                float32x4_t diff = vsubq_f32(qv, cv);
                sum_v = vmlaq_f32(sum_v, diff, diff);
            }
            lut[m][k_idx] = vaddvq_f32(sum_v);
        }
    }

    typedef std::pair<float, uint32_t> Cand;
    std::vector<Cand> global_cands;
    global_cands.reserve(coarse_top_p * num_threads);

    #pragma omp parallel num_threads(num_threads)
    {
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> local_q;
        #pragma omp for schedule(dynamic, 64) nowait
        for (size_t i = 0; i < cands.size(); ++i) {
            uint32_t id = cands[i];
            float approx_d = 0;
            const uint8_t* c = &idx.codes[id * M];
            for (size_t m = 0; m < M; ++m)
                approx_d += lut[m][c[m]];

            if (local_q.size() < coarse_top_p)
                local_q.push({approx_d, id});
            else if (approx_d < local_q.top().first) {
                local_q.pop();
                local_q.push({approx_d, id});
            }
        }

        #pragma omp critical
        {
            while (!local_q.empty()) {
                global_cands.push_back(local_q.top());
                local_q.pop();
            }
        }
    }

    std::priority_queue<std::pair<float, int>> final_q;
    for (const auto& cand : global_cands) {
        uint32_t id = cand.second;
        float exact_d = l2_sq_neon(query, base + id * d, d);

        if (final_q.size() < k)
            final_q.push({exact_d, static_cast<int>(id)});
        else if (exact_d < final_q.top().first) {
            final_q.pop();
            final_q.push({exact_d, static_cast<int>(id)});
        }
    }
    return final_q;
}
#endif
