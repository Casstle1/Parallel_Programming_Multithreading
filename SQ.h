#ifndef SQ_H
#define SQ_H

#include <vector>
#include <queue>
#include <arm_neon.h>
#include <algorithm>
#include <cstdint>
#include <omp.h>
#include "simd_neon.h"
struct SQIndex {
    std::vector<uint8_t> q_data;
    float min_val, diff;
    size_t n, d;

    SQIndex(float* base, size_t n, size_t d) : n(n), d(d) {
        q_data.resize(n * d);
        float max_v = base[0], min_v = base[0];
        for (size_t i = 0; i < n * d; ++i) {
            if (base[i] > max_v) max_v = base[i];
            if (base[i] < min_v) min_v = base[i];
        }
        min_val = min_v;
        diff = (max_v - min_v) / 255.0f;
        #pragma omp parallel for
        for (size_t i = 0; i < n * d; ++i) {
            q_data[i] = (uint8_t)((base[i] - min_val) / diff);
        }
    }
};

// 极致优化的粗排计算：只做 q * b
inline float fast_dot_neon(const float* query, const uint8_t* base_row, size_t d) {
    float32x4_t sum_vec = vdupq_n_f32(0.0f);
    for (size_t i = 0; i < d; i += 8) {
        uint8x8_t b_u8 = vld1_u8(base_row + i);
        uint16x8_t b_u16 = vmovl_u8(b_u8);
        float32x4_t b_lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(b_u16)));
        float32x4_t b_hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(b_u16)));

        sum_vec = vmlaq_f32(sum_vec, vld1q_f32(query + i), b_lo);
        sum_vec = vmlaq_f32(sum_vec, vld1q_f32(query + i + 4), b_hi);
    }
    return vaddvq_f32(sum_vec);
}

inline std::priority_queue<std::pair<float, int>> sq_search(
    float* base, float* query, size_t n, size_t d, size_t k) 
{
    static SQIndex index(base, n, d);
    const size_t p = 400; // 候选集大小

    // 预计算 Query 相关的常量
    float query_sum = 0;
    for(size_t i=0; i<d; ++i) query_sum += query[i];
    float query_offset = query_sum * index.min_val;

    // 使用 OpenMP 并行扫描
    // 每个线程维护自己的局部 top-p，最后合并，减少竞争
    typedef std::pair<float, uint32_t> Candidate;
    std::vector<Candidate> global_candidates;

    #pragma omp parallel
    {
        std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> local_q;
        #pragma omp for nowait
        for (size_t i = 0; i < n; ++i) {
            // 计算变换后的 IP
            float dot = fast_dot_neon(query, &index.q_data[i * d], d);
            float approx_ip = dot * index.diff + query_offset;

            if (local_q.size() < p) {
                local_q.push({approx_ip, (uint32_t)i});
            } else if (approx_ip > local_q.top().first) {
                local_q.pop();
                local_q.push({approx_ip, (uint32_t)i});
            }
        }

        #pragma omp critical
        {
            while(!local_q.empty()){
                global_candidates.push_back(local_q.top());
                local_q.pop();
            }
        }
    }

    // 精排阶段：只对 global_candidates 里的点进行精排
    std::priority_queue<std::pair<float, int>> final_q;
    for (auto& cand : global_candidates) {
        uint32_t idx = cand.second;
        // 这里可以直接调用你的原始 SIMD 计算
        float32x4_t sum_v = vdupq_n_f32(0.0f);
        for(size_t j=0; j<d; j+=4) {
            sum_v = vmlaq_f32(sum_v, vld1q_f32(query+j), vld1q_f32(base + idx*d + j));
        }
        float exact_ip = vaddvq_f32(sum_v);
        float dist = 1.0f - exact_ip;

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