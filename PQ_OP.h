// pq_simd.h
#ifndef PQ_SIMD_H
#define PQ_SIMD_H

#include <vector>
#include <queue>
#include <arm_neon.h>
#include <omp.h>

// PQ 索引结构（保持与原始代码类似）
struct PQIndex {
    size_t n, d, M, sub_d;
    std::vector<float> codebook;
    std::vector<uint8_t> codes;

    PQIndex(const float* base, size_t n, size_t d) : n(n), d(d) {
        M = 8;
        sub_d = d / M;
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
                float max_ip = -1e30f;
                uint8_t best_k = 0;
                const float* sub_vec = base + i * d + m * sub_d;
                for (size_t k = 0; k < 256; ++k) {
                    const float* centroid = &codebook[(m * 256 + k) * sub_d];
                    float ip = 0.0f;
                    for (size_t sd = 0; sd < sub_d; ++sd)
                        ip += sub_vec[sd] * centroid[sd];
                    if (ip > max_ip) {
                        max_ip = ip;
                        best_k = static_cast<uint8_t>(k);
                    }
                }
                codes[i * M + m] = best_k;
            }
        }
    }
};
inline std::priority_queue<std::pair<float, int>> pq_search(
    const float* base,
    const float* query,
    size_t n, size_t d, size_t k,
    const PQIndex& index,
    size_t coarse_top_p = 600,
    int num_threads=8)
{
    const size_t M = index.M;
    const size_t sub_d = index.sub_d;
    alignas(16) float lut[M][256];
    for (size_t m = 0; m < M; ++m) {
        const float* q_sub = query + m * sub_d;
        for (size_t k_idx = 0; k_idx < 256; ++k_idx) {
            const float* center = &index.codebook[(m * 256 + k_idx) * sub_d];
            float32x4_t sum_v = vdupq_n_f32(0.0f);
            for (size_t sd = 0; sd < sub_d; sd += 4) {
                float32x4_t qv = vld1q_f32(q_sub + sd);
                float32x4_t cv = vld1q_f32(center + sd);
                sum_v = vmlaq_f32(sum_v, qv, cv);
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
        #pragma omp for schedule(static) nowait
        for (size_t i = 0; i < n; ++i) {
            float approx_ip = 0.0f;
            const uint8_t* c = &index.codes[i * M];
            for (size_t m = 0; m < M; ++m)
                approx_ip += lut[m][c[m]];

            if (local_q.size() < coarse_top_p) {
                local_q.push({approx_ip, static_cast<uint32_t>(i)});
            } else if (approx_ip > local_q.top().first) {
                local_q.pop();
                local_q.push({approx_ip, static_cast<uint32_t>(i)});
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
        uint32_t idx = cand.second;
        const float* vec = base + idx * d;
        float32x4_t sum_v = vdupq_n_f32(0.0f);
        for (size_t j = 0; j < d; j += 4) {
            float32x4_t qv = vld1q_f32(query + j);
            float32x4_t bv = vld1q_f32(vec + j);
            sum_v = vmlaq_f32(sum_v, qv, bv);
        }
        float ip = vaddvq_f32(sum_v);  
        float dist = 1.0f - ip;

        if (final_q.size() < k) {
            final_q.push({dist, static_cast<int>(idx)});
        } else if (dist < final_q.top().first) {
            final_q.pop();
            final_q.push({dist, static_cast<int>(idx)});
        }
    }
    return final_q;
}
#endif