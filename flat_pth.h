#include<arm_neon.h>
#include<cstdint>
#include<cstddef>
#include<cassert>
#include <pthread.h>
#include <algorithm>
#include "simd_neon.h"
struct ThreadArg {
    int tid;
    size_t start, end;
    const float* base;
    const float* query;
    size_t vecdim, k;
    std::vector<std::pair<float, uint32_t>> local_results;
};

void* thread_search(void* arg) {
    ThreadArg* targ = static_cast<ThreadArg*>(arg);
    std::priority_queue<std::pair<float, uint32_t>,
        std::vector<std::pair<float, uint32_t>>,
        std::greater<std::pair<float, uint32_t>>> local_q;

    for (size_t i = targ->start; i < targ->end; ++i) {
        float ip = InnerProductSIMDNeon(
            targ->base + i * targ->vecdim, targ->query, targ->vecdim);
        if (local_q.size() < targ->k)
            local_q.push({ip, static_cast<uint32_t>(i)});
        else if (ip > local_q.top().first) {
            local_q.pop();
            local_q.push({ip, static_cast<uint32_t>(i)});
        }
    }
    while (!local_q.empty()) {
        targ->local_results.push_back(local_q.top());
        local_q.pop();
    }
    return nullptr;
}
std::priority_queue<std::pair<float, uint32_t>> flatsimd_search_pthread(
      float* base, float* query, size_t base_number, size_t vecdim,
      size_t k, int num_threads)
  {
      using Elem = std::pair<float, uint32_t>;
      std::vector<ThreadArg> args(num_threads);
      std::vector<pthread_t> threads(num_threads);

      size_t chunk = base_number / num_threads;
      for (int t = 0; t < num_threads; ++t) {
          args[t].tid = t;
          args[t].start = t * chunk;
          args[t].end = (t == num_threads - 1) ? base_number : (t + 1) * chunk;
          args[t].base = base;
          args[t].query = query;
          args[t].vecdim = vecdim;
          args[t].k = k;
          pthread_create(&threads[t], nullptr, thread_search, &args[t]);
      }
      for (int t = 0; t < num_threads; ++t)
          pthread_join(threads[t], nullptr);

      std::priority_queue<Elem, std::vector<Elem>, std::greater<Elem>> global;
      for (int t = 0; t < num_threads; ++t) {
          for (auto& item : args[t].local_results) {
              global.push(item);
              if (global.size() > k) global.pop();
          }
      }

      std::priority_queue<Elem> result;
      while (!global.empty()) {
          result.push(global.top());
          global.pop();
      }
      return result;
  }