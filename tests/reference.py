"""Pure-NumPy reference implementation of the circuit equations.

Written directly from the model equations with explicit loops. It shares no
code with the compiled core and is deliberately slow; it exists so that the
core and the vectorized Python helpers can be checked against something simple
enough to verify by eye.

All functions take plain arrays that describe one circuit and one simulation:

- `terminals`: int array (T, 4) with the (source, drain, gate, body) indices of
  each transistor into the concatenated node ordering (free nodes first, then
  regulated nodes).
- `polarity`: int array (T,), +1 for NMOS and -1 for PMOS.
- `scale`, `n`: float arrays (T,).
- `cap_nodes`: int array (K, 2) node indices of each capacitor.
- `capacitance`: float array (K,).
- `n_free`, `n_reg`: the number of free and regulated nodes.
"""

from __future__ import annotations

import math

import numpy as np


def capacitance_matrix(cap_nodes, capacitance, n_nodes):
    """Full (n_nodes, n_nodes) Laplacian capacitance matrix."""
    c = np.zeros((n_nodes, n_nodes))
    for (a, b), cap in zip(cap_nodes, capacitance):
        c[a, b] -= cap
        c[b, a] -= cap
        c[a, a] += cap
        c[b, b] += cap
    return c


def free_blocks(cap_nodes, capacitance, n_free, n_reg):
    """(C_ff, C_fr) blocks of the capacitance matrix."""
    c = capacitance_matrix(cap_nodes, capacitance, n_free + n_reg)
    return c[:n_free, :n_free], c[:n_free, n_free:]


def drain_current(polarity, scale, n, v_s, v_d, v_g, v_b):
    """Current one transistor delivers into its drain node (minus the drain-to-source current)."""
    gate_term = math.exp(polarity * (v_g - v_b) / n)
    return polarity * scale * gate_term * (math.exp(polarity * (v_b - v_d)) - math.exp(polarity * (v_b - v_s)))


def transistor_currents(terminals, polarity, scale, n, voltages):
    """Drain current of every transistor for a full node-voltage vector."""
    out = np.zeros(len(terminals))
    for t in range(len(terminals)):
        s_i, d_i, g_i, b_i = terminals[t]
        out[t] = drain_current(polarity[t], scale[t], n[t],
                               voltages[s_i], voltages[d_i], voltages[g_i], voltages[b_i])
    return out


def node_currents(terminals, currents, n_nodes):
    """Net current into every node (free and regulated) from the transistors."""
    out = np.zeros(n_nodes)
    for t in range(len(terminals)):
        s_i, d_i = terminals[t][0], terminals[t][1]
        out[d_i] += currents[t]
        out[s_i] -= currents[t]
    return out


def charges_to_voltages(cap_nodes, capacitance, n_free, n_reg, q, v_reg):
    """Free-node voltages from free-node charges and regulated voltages."""
    c_ff, c_fr = free_blocks(cap_nodes, capacitance, n_free, n_reg)
    return np.linalg.solve(c_ff, q - c_fr @ v_reg)


def voltages_to_charges(cap_nodes, capacitance, n_free, n_reg, v_free, v_reg):
    """Free-node charges from free and regulated voltages."""
    c_ff, c_fr = free_blocks(cap_nodes, capacitance, n_free, n_reg)
    return c_ff @ v_free + c_fr @ v_reg


def rhs(terminals, polarity, scale, n, cap_nodes, capacitance, n_free, n_reg, q, v_reg):
    """dq/dt for the free nodes: transistor currents at V(q)."""
    v_free = charges_to_voltages(cap_nodes, capacitance, n_free, n_reg, q, v_reg)
    voltages = np.concatenate([v_free, v_reg])
    currents = transistor_currents(terminals, polarity, scale, n, voltages)
    return node_currents(terminals, currents, n_free + n_reg)[:n_free]


def regulated_plate_charges(cap_nodes, capacitance, n_free, n_reg, v_free, v_reg):
    """Charge on the plates attached to each regulated node: sum over its
    capacitors of c (V_r - V_other)."""
    voltages = np.concatenate([v_free, v_reg])
    out = np.zeros(n_reg)
    for (a, b), cap in zip(cap_nodes, capacitance):
        if a >= n_free:
            out[a - n_free] += cap * (voltages[a] - voltages[b])
        if b >= n_free:
            out[b - n_free] += cap * (voltages[b] - voltages[a])
    return out


def transistor_dissipation(terminals, polarity, scale, n, voltages):
    """Power absorbed by all transistors: sum of I_d (V_s - V_d). Never negative."""
    currents = transistor_currents(terminals, polarity, scale, n, voltages)
    total = 0.0
    for t in range(len(terminals)):
        s_i, d_i = terminals[t][0], terminals[t][1]
        total += currents[t] * (voltages[s_i] - voltages[d_i])
    return total


def stored_energy(cap_nodes, capacitance, voltages):
    """Energy in all capacitors: sum of c (V_a - V_b)^2 / 2."""
    total = 0.0
    for (a, b), cap in zip(cap_nodes, capacitance):
        total += 0.5 * cap * (voltages[a] - voltages[b]) ** 2
    return total
