#ifndef HNSW_PARALLEL_H
#define HNSW_PARALLEL_H

#include <omp.h>
#include <vector>
#include <queue>
#include <algorithm>
#include "hnswlib/hnswlib/hnswlib.h"

inline std::vector<std::priority_queue<std::pair<float, int>>>
hnsw_batch_search(hnswlib::HierarchicalNSW<float>& index,
                  const float* queries, size_t num_queries,
                  size_t dim, size_t k, int num_threads)
{
    std::vector<std::priority_queue<std::pair<float, int>>> results(num_queries);

    #pragma omp parallel for schedule(dynamic) num_threads(num_threads)
    for (size_t i = 0; i < num_queries; ++i) {
        auto res = index.searchKnn(queries + i * dim, k);
        std::priority_queue<std::pair<float, int>> q;
        while (!res.empty()) {
            auto t = res.top(); res.pop();
            q.push({t.first, static_cast<int>(t.second)});
        }
        results[i] = std::move(q);
    }
    return results;
}
struct IVFHNSWIndex {
    size_t nlist;
    std::vector<float> centroids;                       // [nlist][dim]

    // 每个线程一个独立 HNSW 索引
    std::vector<hnswlib::HierarchicalNSW<float>*> sub_indexes;
    std::vector<std::vector<uint32_t>> id_maps;          // 子索引 local_id → 全局 id
    hnswlib::InnerProductSpace* space;
    size_t dim;

    IVFHNSWIndex(const float* base, size_t n, size_t d, size_t nlist,
                 int M = 8, int efc = 100)
        : nlist(nlist), dim(d)
    {
        space = new hnswlib::InnerProductSpace(d);
        centroids.resize(nlist * d);

        // K-Means++ 聚类
        {
            static thread_local std::mt19937 gen(47);
            std::uniform_int_distribution<size_t> dis(0, n - 1);
            size_t first = dis(gen);
            std::copy(base + first * d, base + first * d + d, centroids.data());

            std::vector<float> min_d2(n, 1e30f);
            for (size_t i = 0; i < n; ++i) {
                float d2 = 0;
                for (size_t j = 0; j < d; ++j) {
                    float df = base[i * d + j] - centroids[j]; d2 += df * df;
                }
                min_d2[i] = d2;
            }
            for (size_t c = 1; c < nlist; ++c) {
                float sum = 0;
                for (size_t i = 0; i < n; ++i) sum += min_d2[i];
                std::uniform_real_distribution<float> dr(0, sum);
                float r = dr(gen), cum = 0; size_t sel = 0;
                for (size_t i = 0; i < n; ++i) { cum += min_d2[i]; if (cum >= r) { sel = i; break; } }
                std::copy(base + sel * d, base + sel * d + d, centroids.data() + c * d);
                for (size_t i = 0; i < n; ++i) {
                    float nd = 0;
                    for (size_t j = 0; j < d; ++j) {
                        float df = base[i * d + j] - centroids[c * d + j]; nd += df * df;
                    }
                    if (nd < min_d2[i]) min_d2[i] = nd;
                }
            }
        }

        // 分配向量到各簇
        std::vector<std::vector<uint32_t>> clusters(nlist);
        for (size_t i = 0; i < n; ++i) {
            float best_d = 1e30f; size_t best_c = 0;
            for (size_t c = 0; c < nlist; ++c) {
                float d2 = 0;
                for (size_t j = 0; j < d; ++j) {
                    float df = base[i * d + j] - centroids[c * d + j]; d2 += df * df;
                }
                if (d2 < best_d) { best_d = d2; best_c = c; }
            }
            clusters[best_c].push_back(static_cast<uint32_t>(i));
        }

        // 每个簇构建独立 HNSW 索引
        sub_indexes.resize(nlist, nullptr);
        id_maps.resize(nlist);
        #pragma omp parallel for
        for (size_t c = 0; c < nlist; ++c) {
            if (clusters[c].empty()) continue;
            auto* idx = new hnswlib::HierarchicalNSW<float>(
                space, clusters[c].size(), M, efc);
            id_maps[c] = clusters[c];

            // 构建扁平数据数组
            std::vector<float> cluster_data(clusters[c].size() * d);
            for (size_t i = 0; i < clusters[c].size(); ++i) {
                uint32_t gid = clusters[c][i];
                std::copy(base + gid * d, base + gid * d + d,
                          cluster_data.data() + i * d);
            }
            idx->addPoint(cluster_data.data(), 0);
            for (size_t i = 1; i < clusters[c].size(); ++i)
                idx->addPoint(cluster_data.data() + i * d, i);

            sub_indexes[c] = idx;
        }
    }

    ~IVFHNSWIndex() {
        for (auto* idx : sub_indexes) delete idx;
        delete space;
    }
};

// IVF+HNSW 单 query 搜索（intra-query 并行）
inline std::priority_queue<std::pair<float, int>>
ivf_hnsw_search(const float* base, const float* query,
                size_t n, size_t d, size_t k,
                const IVFHNSWIndex& idx,
                size_t nprobe = 3, int num_threads = 4)
{
    // 1. 选最近的 nprobe 个簇
    std::vector<std::pair<float, size_t>> scores(idx.nlist);
    for (size_t c = 0; c < idx.nlist; ++c) {
        float d2 = 0;
        for (size_t j = 0; j < d; ++j) {
            float df = query[j] - idx.centroids[c * d + j]; d2 += df * df;
        }
        scores[c] = {d2, c};
    }
    std::partial_sort(scores.begin(), scores.begin() + nprobe, scores.end());

    // 2. 多线程并行搜索选中簇的 HNSW 子索引
    using Elem = std::pair<float, int>;
    std::vector<Elem> all_results;
    all_results.reserve(k * nprobe);

    #pragma omp parallel for num_threads(num_threads)
    for (size_t i = 0; i < nprobe; ++i) {
        size_t cid = scores[i].second;
        if (idx.sub_indexes[cid] == nullptr) continue;

        auto res = idx.sub_indexes[cid]->searchKnn(query, k);
        std::vector<Elem> local;
        while (!res.empty()) {
            auto t = res.top(); res.pop();
            int global_id = static_cast<int>(idx.id_maps[cid][t.second]);
            local.push_back({t.first, global_id});
        }

        #pragma omp critical
        all_results.insert(all_results.end(), local.begin(), local.end());
    }

    // 3. 全局 top-k
    std::sort(all_results.begin(), all_results.end());
    std::priority_queue<Elem> final_q;
    for (size_t i = 0; i < all_results.size() && i < k; ++i)
        final_q.push(all_results[i]);
    return final_q;
}

// ============================================================
// 模式 3：单 query 直接搜索（无并行，用于 baseline 对比）
// ============================================================
inline std::priority_queue<std::pair<float, int>>
hnsw_single_search(hnswlib::HierarchicalNSW<float>& index,
                   const float* query, size_t k)
{
    auto res = index.searchKnn(query, k);
    std::priority_queue<std::pair<float, int>> q;
    while (!res.empty()) {
        auto t = res.top(); res.pop();
        q.push({t.first, static_cast<int>(t.second)});
    }
    return q;
}

#endif
