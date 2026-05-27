#include<arm_neon.h>
#include<cstdint>
#include<cstddef>
#include<cassert>
#include "simd_neon.h"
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
    return 1-dis;
}
inline std::priority_queue<std::pair<float, uint32_t>> flatsimd_search(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k)
{
    std::priority_queue<std::pair<float, uint32_t>> q;  // 大顶堆
    for (size_t i = 0; i < base_number; ++i) {
        float ip = InnerProductSIMDNeon(base + i * vecdim, query, vecdim);
        if (q.size() < k) {
            q.push({ip, static_cast<uint32_t>(i)});
        } else {
            if (ip < q.top().first) {
                q.push({ip, static_cast<uint32_t>(i)});
                q.pop();
            }
        }
    }
    return q;
}