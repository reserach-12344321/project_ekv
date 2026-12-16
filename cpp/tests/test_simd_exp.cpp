#include "doctest.h"

#include <cmath>
#include <limits>
#include <random>
#include <vector>

#include "ekv/simd/exp.hpp"

template <class T>
static double max_ulp_error(double lo, double hi, int n, unsigned seed) {
  constexpr int W = ekv::simd::Width<T>::value;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> dist(lo, hi);
  std::vector<T> x(std::size_t(n) * W), y(std::size_t(n) * W);
  for (auto& v : x) v = T(dist(rng));
  ekv::simd::exp_array<T>(x.data(), y.data(), x.size());
  double worst = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double ref = std::exp(double(x[i]));
    const double ulp = std::nextafter(T(ref), std::numeric_limits<T>::infinity()) - T(ref);
    worst = std::max(worst, std::abs(double(y[i]) - ref) / ulp);
  }
  return worst;
}

TEST_CASE("simd exp accuracy, double") {
  CHECK(max_ulp_error<double>(-20, 20, 20000, 1) < 3.0);
  CHECK(max_ulp_error<double>(-700, 700, 20000, 2) < 3.0);
  CHECK(max_ulp_error<double>(-1e-3, 1e-3, 5000, 3) < 3.0);
}

TEST_CASE("simd exp accuracy, float") {
  CHECK(max_ulp_error<float>(-20, 20, 20000, 4) < 3.0);
  CHECK(max_ulp_error<float>(-85, 85, 20000, 5) < 3.0);
}

TEST_CASE("simd exp special values") {
  using V = ekv::simd::Vec<double>;
  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  V x = {0.0, 1000.0, -1000.0, nan};
  V y = ekv::simd::exp<double>(x);
  CHECK(y[0] == 1.0);
  CHECK(y[1] == inf);
  CHECK(y[2] == 0.0);
  CHECK(std::isnan(y[3]));
  V z = {inf, -inf, 709.0, -708.0};
  V w = ekv::simd::exp<double>(z);
  CHECK(w[0] == inf);
  CHECK(w[1] == 0.0);
  CHECK(std::abs(w[2] / std::exp(709.0) - 1) < 1e-14);
  CHECK(std::abs(w[3] / std::exp(-708.0) - 1) < 1e-14);
  using VF = ekv::simd::Vec<float>;
  VF xf = {0.f, 1000.f, -1000.f, std::numeric_limits<float>::quiet_NaN(), 88.f, -87.f, 1.f, -1.f};
  VF yf = ekv::simd::exp<float>(xf);
  CHECK(yf[0] == 1.f);
  CHECK(yf[1] == std::numeric_limits<float>::infinity());
  CHECK(yf[2] == 0.f);
  CHECK(std::isnan(yf[3]));
  CHECK(std::abs(yf[4] / std::exp(88.f) - 1) < 1e-6f);
  CHECK(std::abs(yf[6] / std::exp(1.f) - 1) < 1e-6f);
}
