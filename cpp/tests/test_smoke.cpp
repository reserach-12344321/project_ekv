#include "doctest.h"

#include <Eigen/Dense>

#include "ekv/version.hpp"

TEST_CASE("vendored Eigen solves a small SPD system") {
  Eigen::Matrix3d c;
  c << 2, -1, 0, -1, 2, -1, 0, -1, 2;
  Eigen::Vector3d q(1, 0, 0);
  Eigen::Vector3d v = c.llt().solve(q);
  CHECK((c * v - q).norm() < 1e-14);
}

TEST_CASE("version string is set") { CHECK(std::string(ekv::version) == "0.1.0"); }
