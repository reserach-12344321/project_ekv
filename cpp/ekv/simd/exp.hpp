#pragma once
// Vectorized exponential using GCC/Clang vector extensions.
//
// Why not libm: the transistor model is two exponentials per device and the
// scalar libm call dominates the right-hand side. Auto-vectorizing libm's exp
// needs -ffast-math (which also removes the NaN/inf checks the integrator
// relies on) and ties results to the glibc version of each machine. This
// routine is plain C++: the compiler emits AVX2/FMA (or NEON, or scalar code)
// from the vector types, and results are bit-identical everywhere.
//
// Algorithm: x = k ln2 + r with |r| <= ln2/2 (Cody-Waite split of ln2),
// exp(r) by a Taylor polynomial evaluated with Horner (degree 12 for double,
// 7 for float), times 2^k built from the exponent bits. Inputs beyond the
// representable range give +inf or 0; NaN propagates.
//
// Accuracy: about 2 ulp (checked in cpp/tests/test_simd_exp.cpp).

#include <cstdint>
#include <cstring>
#include <limits>

namespace ekv::simd {

// Lane counts for 256-bit vectors. Wider hardware is handled by the compiler
// unrolling; narrower hardware by splitting the vector.
template <class T>
struct Width;
template <>
struct Width<double> {
  static constexpr int value = 4;
};
template <>
struct Width<float> {
  static constexpr int value = 8;
};

// vector_size on a dependent type is ignored by GCC, hence the specializations.
template <class T>
struct VecOf;
template <>
struct VecOf<double> {
  typedef double type __attribute__((vector_size(32)));
};
template <>
struct VecOf<float> {
  typedef float type __attribute__((vector_size(32)));
};
template <class T>
using Vec = typename VecOf<T>::type;
typedef std::int64_t VecI64 __attribute__((vector_size(32)));
typedef std::int32_t VecI32 __attribute__((vector_size(32)));

template <class T>
struct ExpConstants;

template <>
struct ExpConstants<double> {
  using V = Vec<double>;
  using I = VecI64;
  static constexpr double log2e = 1.4426950408889634;
  static constexpr double ln2_hi = 6.93147180369123816490e-01;  // 0x3FE62E42FEE00000
  static constexpr double ln2_lo = 1.90821492927058770002e-10;
  static constexpr double magic = 6755399441055744.0;  // 1.5 * 2^52: rounds to nearest integer
  static constexpr double overflow = 709.782712893384;
  static constexpr double underflow = -745.1332191019412;
  static constexpr int bias = 1023;
  static constexpr int mantissa_bits = 52;
  static inline V poly(V r) {
    // Taylor coefficients 1/n!, n = 12 .. 0, Horner
    V p = V{} + 2.08767569878680989792e-09;
    p = p * r + 2.50521083854417187751e-08;
    p = p * r + 2.75573192239858906526e-07;
    p = p * r + 2.75573192239858906526e-06;
    p = p * r + 2.48015873015873015873e-05;
    p = p * r + 1.98412698412698412698e-04;
    p = p * r + 1.38888888888888888889e-03;
    p = p * r + 8.33333333333333333333e-03;
    p = p * r + 4.16666666666666666667e-02;
    p = p * r + 1.66666666666666666667e-01;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    return p;
  }
};

template <>
struct ExpConstants<float> {
  using V = Vec<float>;
  using I = VecI32;
  static constexpr float log2e = 1.44269504f;
  static constexpr float ln2_hi = 0.693145751953125f;  // exact in float
  static constexpr float ln2_lo = 1.428606765330187e-06f;
  static constexpr float magic = 12582912.0f;  // 1.5 * 2^23
  static constexpr float overflow = 88.72283f;
  static constexpr float underflow = -103.972084f;
  static constexpr int bias = 127;
  static constexpr int mantissa_bits = 23;
  static inline V poly(V r) {
    V p = V{} + 1.9841269841e-04f;  // 1/7!
    p = p * r + 1.3888888889e-03f;
    p = p * r + 8.3333333333e-03f;
    p = p * r + 4.1666666667e-02f;
    p = p * r + 1.6666666667e-01f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    return p;
  }
};

template <class T>
inline Vec<T> exp(Vec<T> x) {
  using C = ExpConstants<T>;
  using V = Vec<T>;
  using I = typename C::I;
  // clamp for the core computation; special cases are patched afterwards
  const V lo = V{} + T(C::underflow), hi = V{} + T(C::overflow);
  V xc = x;
  xc = (xc < lo) ? lo : xc;  // vector ?: is element-wise in GCC/Clang
  xc = (xc > hi) ? hi : xc;
  V kf = (xc * T(C::log2e) + T(C::magic)) - T(C::magic);
  V r = xc - kf * T(C::ln2_hi);
  r = r - kf * T(C::ln2_lo);
  V p = C::poly(r);
  I k = __builtin_convertvector(kf, I);
  I bits = (k + C::bias) << C::mantissa_bits;
  V scale;
  std::memcpy(&scale, &bits, sizeof(V));
  V result = p * scale;
  // patch: overflow -> +inf, underflow -> 0, NaN -> NaN
  const V inf = V{} + std::numeric_limits<T>::infinity();
  result = (x > hi) ? inf : result;
  result = (x < lo) ? V{} : result;
  result = (x != x) ? x : result;
  return result;
}

// exp of a contiguous array whose length is a multiple of Width<T>::value.
template <class T>
inline void exp_array(const T* x, T* out, std::size_t n) {
  constexpr int W = Width<T>::value;
  for (std::size_t i = 0; i < n; i += W) {
    Vec<T> v;
    std::memcpy(&v, x + i, sizeof(v));
    v = exp<T>(v);
    std::memcpy(out + i, &v, sizeof(v));
  }
}

}  // namespace ekv::simd
