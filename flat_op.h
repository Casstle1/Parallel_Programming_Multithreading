#include<arm_neon.h>
#include<cstdint>
#include<cstddef>
#include<cassert>
#include "simd_neon.h"
std::priority_queue<std::pair<float, uint32_t>,
 std::vector<std::pair<float, uint32_t> >, 
 std::greater<std::pair<float, uint32_t> > > heap;
float InnerProductSIMDNeon(const float* a, const float* b, size_t n)//a,b为输入向量，n为向量长度
{
    assert(n%8 == 0); // 向量长度必须是8的倍数
    simd8float32 sum(0.0f);
    for(int i = 0; i < n; i += 8) {
        simd8float32 va(a + i);
        simd8float32 vb(b + i);
        sum = sum + (va * vb);
    }
    // 将sum中的元素相加得到最终结果
    float tmp[8];
    sum.storeu(tmp);
    float dis=tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
    return dis;
}
std::priority_queue<std::pair<float, uint32_t>> flatsimd_search_op(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k,int num_threads)
{   
    using Elem=std::pair<float, uint32_t>;
    std::vector<std::priority_queue<Elem, std::vector<Elem>, std::greater<Elem> > > local_tops(num_threads);
    #pragma omp parallel num_threads(num_threads)
    {
        int tid=omp_get_thread_num();
        auto& local_q=local_tops[tid];
        size_t start=(base_number/num_threads)*tid;
        size_t end=(tid==num_threads-1)?base_number:start+(base_number/num_threads);
         for (size_t i = start; i < end; ++i) {
            float ip = InnerProductSIMDNeon(base + i * vecdim, query, vecdim);
            if (local_q.size() < k)
                local_q.push({ip, static_cast<uint32_t>(i)});
            else if (ip > local_q.top().first) {
                local_q.pop();
                local_q.push({ip, static_cast<uint32_t>(i)});
            }
}
    }
    std::priority_queue<Elem, std::vector<Elem>, std::greater<Elem>> global;
    for (auto &heap : local_tops) {
        while (!heap.empty()) {
            global.push(heap.top());
            heap.pop();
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