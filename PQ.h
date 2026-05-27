/*#ifndef PQ_H
#define PQ_H

#include <vector>
#include <queue>
#include <arm_neon.h>
#include <algorithm>
#include <cstdint>
#include <omp.h>
#include "simd_neon.h"
struct PQIndex {
    size_t n, d, M, sub_d;
    std::vector<float> codebook; // [M][256][sub_d]
    std::vector<uint8_t> codes;  // [n][M]

    PQIndex(float* base, size_t n, size_t d) : n(n), d(d) {
        M = 8; // 划分为8个子空间
        sub_d = d / M;
        codebook.resize(M * 256 * sub_d);
        codes.resize(n * M);

        size_t step = n / 256;
        for (size_t m = 0; m < M; ++m) {
            for (size_t k = 0; k < 256; ++k) {
                float* src = base + (k * step) * d + m * sub_d;
                std::copy(src, src + sub_d, &codebook[(m * 256 + k) * sub_d]);
            }
        }

        #pragma omp parallel for
        for (size_t i = 0; i < n; ++i) {
            for (size_t m = 0; m < M; ++m) {
                float max_ip = -1e30;
                uint8_t best_k = 0;
                float* sub_vec = base + i * d + m * sub_d;
                for (size_t k = 0; k < 256; ++k) {
                    float current_ip = 0;
                    float* centroid = &codebook[(m * 256 + k) * sub_d];
                    for (size_t sd = 0; sd < sub_d; ++sd) {
                        current_ip += sub_vec[sd] * centroid[sd];
                    }
                    if (current_ip > max_ip) { max_ip = current_ip; best_k = k; }
                }
                codes[i * M + m] = best_k;
            }
        }
    }
};

inline std::priority_queue<std::pair<float, int>> pq_search(
    float* base, float* query, size_t n, size_t d, size_t k) 
{
    static PQIndex index(base, n, d);
    const size_t M = 8;
    const size_t sub_d = d / M;
    const size_t p = 600; // 调大候选集以对冲PQ误差

    alignas(16) float lut[M][256];
    for (size_t m = 0; m < M; ++m) {
        float* q_sub = query + m * sub_d;
        for (size_t k_idx = 0; k_idx < 256; ++k_idx) {
            float* center = &index.codebook[(m * 256 + k_idx) * sub_d];
            float32x4_t sum_v = vdupq_n_f32(0.0f);
            for (size_t sd = 0; sd < sub_d; sd += 4) {
                sum_v = vmlaq_f32(sum_v, vld1q_f32(q_sub + sd), vld1q_f32(center + sd));
            }
            lut[m][k_idx] = vaddvq_f32(sum_v);
        }
    }

    typedef std::pair<float, uint32_t> Candidate;
    std::vector<Candidate> global_cands;
    global_cands.reserve(p * omp_get_max_threads());

    #pragma omp parallel
    {
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> local_q;
        #pragma omp for nowait
        for (size_t i = 0; i < n; ++i) {
            float approx_ip = 0;
            uint8_t* c = &index.codes[i * M];
            for (size_t m = 0; m < M; ++m) {
                approx_ip += lut[m][c[m]];
            }

            if (local_q.size() < p) {
                local_q.push({approx_ip, (uint32_t)i});
            } else if (approx_ip > local_q.top().first) {
                local_q.pop();
                local_q.push({approx_ip, (uint32_t)i});
            }
        }
        #pragma omp critical
        {
            while(!local_q.empty()) {
                global_cands.push_back(local_q.top());
                local_q.pop();
            }
        }
    }

    std::priority_queue<std::pair<float, int>> final_q;
    for (auto& cand : global_cands) {
        uint32_t idx = cand.second;
        float32x4_t sum_v = vdupq_n_f32(0.0f);
        for(size_t j=0; j<d; j+=4) {
            sum_v = vmlaq_f32(sum_v, vld1q_f32(query+j), vld1q_f32(base + idx*d + j));
        }
        float dist = 1.0f - vaddvq_f32(sum_v);

        if (final_q.size() < k) {
            final_q.push({dist, (int)idx});
        } else if (dist < final_q.top().first) {
            final_q.pop();
            final_q.push({dist, (int)idx});
        }
    }
    return final_q;
}

#endif