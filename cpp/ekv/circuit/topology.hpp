#pragma once
// Flat circuit topology: node counts and integer index arrays. Node indices
// refer to the concatenated (free, regulated) ordering.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace ekv::circuit {

struct Topology {
  std::int32_t n_free = 0;
  std::int32_t n_reg = 0;
  std::vector<std::int32_t> terminals;  // n_transistors * 4: source, drain, gate, body
  std::vector<std::int8_t> polarity;    // n_transistors: +1 NMOS, -1 PMOS
  std::vector<std::int32_t> cap_nodes;  // n_capacitors * 2

  std::size_t n_nodes() const { return std::size_t(n_free) + std::size_t(n_reg); }
  std::size_t n_transistors() const { return terminals.size() / 4; }
  std::size_t n_capacitors() const { return cap_nodes.size() / 2; }

  // Throws std::invalid_argument on inconsistent data.
  void validate() const {
    if (n_free < 0 || n_reg < 0) throw std::invalid_argument("negative node count");
    if (terminals.size() % 4 != 0) throw std::invalid_argument("terminals must have 4 entries per transistor");
    if (polarity.size() != n_transistors()) throw std::invalid_argument("polarity length mismatch");
    if (cap_nodes.size() % 2 != 0) throw std::invalid_argument("cap_nodes must have 2 entries per capacitor");
    const std::int64_t n = std::int64_t(n_nodes());
    for (std::size_t i = 0; i < terminals.size(); ++i) {
      if (terminals[i] < 0 || terminals[i] >= n) throw std::invalid_argument("terminal index out of range");
    }
    for (std::size_t t = 0; t < n_transistors(); ++t) {
      if (terminals[4 * t] == terminals[4 * t + 1]) throw std::invalid_argument("transistor with source == drain");
      if (polarity[t] != 1 && polarity[t] != -1) throw std::invalid_argument("polarity must be +1 or -1");
    }
    for (std::size_t i = 0; i < cap_nodes.size(); ++i) {
      if (cap_nodes[i] < 0 || cap_nodes[i] >= n) throw std::invalid_argument("capacitor node index out of range");
    }
    for (std::size_t k = 0; k < n_capacitors(); ++k) {
      if (cap_nodes[2 * k] == cap_nodes[2 * k + 1]) throw std::invalid_argument("capacitor joining a node to itself");
    }
  }
};

}  // namespace ekv::circuit
