#ifndef SIMD_NEON_H
#define SIMD_NEON_H
#include <arm_neon.h>
struct simd8float32 {
    float32x4x2_t data;
    simd8float32() = default;
    explicit simd8float32(const float* x)
        : data{vld1q_f32(x), vld1q_f32(x + 4)} {}
    simd8float32 operator*(const simd8float32& other) const;
    simd8float32 operator+(const simd8float32& other) const;
    void storeu(float* dst) const;
    explicit simd8float32(float scalar) {
        data.val[0] = vdupq_n_f32(scalar);
        data.val[1] = vdupq_n_f32(scalar);
    }
};//32*4*2=256位，每个float32占4字节，8个float32占32字节，即256位
simd8float32 simd8float32::operator*(const simd8float32& other) const {
    simd8float32 result;
    result.data.val[0] = vmulq_f32(this->data.val[0], other.data.val[0]);
    result.data.val[1] = vmulq_f32(this->data.val[1], other.data.val[1]);
    return result;
}
simd8float32 simd8float32::operator+(const simd8float32& other) const {
    simd8float32 result;
    result.data.val[0] = vaddq_f32(this->data.val[0], other.data.val[0]);
    result.data.val[1] = vaddq_f32(this->data.val[1], other.data.val[1]);
    return result;
}
void simd8float32::storeu(float* dst) const {
    vst1q_f32(dst, data.val[0]);
    vst1q_f32(dst + 4, data.val[1]);
}
#endif // SIMD_NEON_H