# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""RC25 to RC33: mechanical engineering problems (bearings, gearboxes, trusses, topology)."""

import numpy as np

from ..core import load_data, matlab_round, no_constraints, register  # noqa: F401


def _lookup(table, values, label):
    """Return table[k - 1] for the 1-based indices k = round(values), as MATLAB indexing does."""
    index = matlab_round(values)
    if not np.all((index >= 1) & (index <= table.size)):
        raise ValueError(f"{label} must round to an integer from 1 to {table.size}")
    return table[index.astype(np.intp) - 1]


@register(25)
def _rc25(x):
    """Hydrostatic thrust bearing design: bearing radius R, recess radius R0, oil viscosity mu,
    flow rate Q; minimize the power loss (divided by 12 in the official code)."""
    radius, recess, viscosity, flow = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    oil_weight_density = 0.0307
    specific_heat = 0.5
    viscosity_exponent = -3.55
    viscosity_constant = 10.04
    required_load = 101000.0
    max_pressure = 1000.0
    max_temperature_rise = 50.0
    min_film_thickness = 0.001
    gravity = 386.4
    speed_rpm = 750.0

    p = ((np.log10(np.log10(8.122 * 1e6 * viscosity + 0.8)) - viscosity_constant)
         / viscosity_exponent)
    temperature_rise = 2 * (10**p - 560)
    friction_loss = 9336 * flow * oil_weight_density * specific_heat * temperature_rise
    film = ((2 * np.pi * speed_rpm / 60) ** 2 * 2 * np.pi * viscosity / friction_loss
            * (radius**4 / 4 - recess**4 / 4) - 1e-5)
    log_ratio = np.log(radius / recess)
    inlet_pressure = (6 * viscosity * flow / (np.pi * film**3)) * log_ratio
    area_term = radius**2 - recess**2
    load = np.pi * inlet_pressure / 2 * area_term / (log_ratio - 1e-5)

    f = (flow * inlet_pressure / 0.7 + friction_loss) / 12
    g = np.column_stack([
        required_load - load,
        inlet_pressure - max_pressure,
        temperature_rise - max_temperature_rise,
        min_film_thickness - film,
        recess - radius,
        (oil_weight_density / (gravity * inlet_pressure)
         * (flow / (2 * np.pi * radius * film)) - 0.001),
        load / (np.pi * area_term + 1e-5) - 5000,
    ])
    return f, g, no_constraints(x.shape[0])


_GEAR_WIDTHS = np.array([3.175, 5.715, 8.255, 12.7])
_GEAR_POSITIONS = np.array([12.7, 25.4, 38.1, 50.8, 63.5, 76.2, 88.9, 101.6, 114.3])


def _width_selector(first_factor, width, selected, sign):
    """first_factor * (b - w) over the three widths w other than ``selected``, times sign;
    the product vanishes unless the blank thickness b equals the selected width."""
    value = first_factor
    for w in _GEAR_WIDTHS:
        if w != selected:
            value = value * (width - w)
    return value * sign


@register(26)
def _rc26(x):
    """Four-stage gearbox design: numbers of pinion and gear teeth Np1, Ng1, ..., Np4, Ng4,
    blank thickness indices b1 to b4 and position indices xp1, xg1..xg4, yp1, yg1..yg4;
    minimize the gearbox weight."""
    n = x.shape[0]
    x = matlab_round(x)
    pinion = x[:, [0, 2, 4, 6]]
    gear = x[:, [1, 3, 5, 7]]
    width = _lookup(_GEAR_WIDTHS, x[:, 8:12], "RC26 x9 to x12")
    positions = _lookup(_GEAR_POSITIONS, x[:, 12:22], "RC26 x13 to x22")
    xp1, xg = positions[:, 0], positions[:, 1:5]
    yp1, yg = positions[:, 5], positions[:, 6:10]

    min_contact_ratio = 1.4
    min_pitch_diameter = 25.4
    pressure_angle = 20 * np.pi / 180
    power = 55.9
    geometry_factor = 0.2
    mounting_factor = 1.6
    overload_factor = 1.5
    max_length = 127.0
    contact_strength = 3290.0
    bending_strength = 2090.0
    input_speed = 5000.0
    min_output_speed = 245.0
    max_output_speed = 255.0
    elastic_coefficient = 464.0

    # Center distance of each stage, measured from pinion 1 as in the official code.
    center = np.sqrt((xg - xp1[:, None]) ** 2 + (yg - yp1[:, None]) ** 2)
    teeth_sum = pinion + gear

    terms = width * center**2 * (pinion**2 + gear**2) / teeth_sum**2
    f = np.pi / 1000 * (terms[:, 0] + terms[:, 1] + terms[:, 2] + terms[:, 3])

    np1, np2, np3 = pinion[:, 0], pinion[:, 1], pinion[:, 2]
    ng1, ng2, ng3 = gear[:, 0], gear[:, 1], gear[:, 2]
    torque = np.column_stack([
        np.full(n, 366000 / (np.pi * input_speed)),
        366000 * ng1 / (np.pi * input_speed * np1),
        366000 * ng1 * ng2 / (np.pi * input_speed * np1 * np2),
        366000 * ng1 * ng2 * ng3 / (np.pi * input_speed * np1 * np2 * np3),
    ])
    pitch_term = torque + 2 * center * pinion / teeth_sum
    bending_limit = (bending_strength * geometry_factor
                     / (0.0167 * power * overload_factor * mounting_factor))
    contact_limit = ((contact_strength / elastic_coefficient) ** 2
                     * (np.sin(pressure_angle) * np.cos(pressure_angle))
                     / (0.0334 * power * overload_factor * mounting_factor))
    bending = pitch_term * (teeth_sum**2 / (4 * width * center**2 * pinion)) - bending_limit
    contact = (pitch_term * (teeth_sum**3 / (4 * width * center**2 * gear * pinion**2))
               - contact_limit)

    sin2_quarter = np.sin(pressure_angle) ** 2 / 4
    contact_ratio = (min_contact_ratio * np.pi * np.cos(pressure_angle)
                     - pinion * np.sqrt(sin2_quarter + 1 / pinion + (1 / pinion) ** 2)
                     - gear * np.sqrt(sin2_quarter + 1 / gear + (1 / gear) ** 2)
                     + np.sin(pressure_angle) * teeth_sum / 2)

    pinion_diameter = min_pitch_diameter - 2 * center * pinion / teeth_sum
    gear_diameter = min_pitch_diameter - 2 * center * gear / teeth_sum

    # Housing limits; the pinion limits of stages 2 to 4 use the gear positions xg2..xg4 and
    # yg2..yg4 of the same stage, as in the official code.
    pinion_x = np.column_stack([xp1, xg[:, 1], xg[:, 2], xg[:, 3]])
    pinion_y = np.column_stack([yp1, yg[:, 1], yg[:, 2], yg[:, 3]])
    pinion_reach = (pinion + 2) * center / teeth_sum
    gear_reach = (gear + 2) * center / teeth_sum

    # Center-distance limits that depend on the blank thickness. In the group with coefficient
    # -0.646 the official code adds Np2 and Np3 (instead of Np3 and Np4) for stages 3 and 4.
    pinion_shifted = np.column_stack([pinion[:, 0], pinion[:, 1], pinion[:, 1], pinion[:, 2]])
    w1, w2, w3, w4 = _GEAR_WIDTHS
    selectors = [
        _width_selector(0.945 * center - pinion - gear, width, w1, -1),
        _width_selector(0.646 * center - pinion - gear, width, w2, +1),
        _width_selector(0.504 * center - pinion - gear, width, w3, -1),
        _width_selector(0.0 * center - pinion - gear, width, w4, +1),
        _width_selector(-1.812 * center + pinion + gear, width, w1, -1),
        _width_selector(-0.945 * center + pinion + gear, width, w2, +1),
        _width_selector(-0.646 * center + pinion_shifted + gear, width, w3, -1),
        _width_selector(-0.504 * center + pinion + gear, width, w4, +1),
    ]

    speed_ratio_product = np1 * np2 * np3 * pinion[:, 3]
    gear_teeth_product = ng1 * ng2 * ng3 * gear[:, 3]
    output_speed = input_speed * speed_ratio_product / gear_teeth_product
    g = np.column_stack([
        bending,
        contact,
        contact_ratio,
        pinion_diameter,
        gear_diameter,
        pinion_x + pinion_reach - max_length,
        -pinion_x + pinion_reach,
        pinion_y + pinion_reach - max_length,
        -pinion_y + pinion_reach,
        xg + gear_reach - max_length,
        -xg + gear_reach,
        yg + gear_reach - max_length,
        -yg + gear_reach,
        *selectors,
        min_output_speed - output_speed,
        -max_output_speed + output_speed,
    ])
    g[np.isinf(g)] = 1e6
    return f, g, no_constraints(n)


_TRUSS_NODES = np.array([
    [18.288, 9.144],
    [18.288, 0.0],
    [9.144, 9.144],
    [9.144, 0.0],
    [0.0, 9.144],
    [0.0, 0.0],
])
_TRUSS_BARS = np.array([[3, 5], [1, 3], [4, 6], [2, 4], [3, 4],
                        [1, 2], [4, 5], [3, 6], [2, 3], [1, 4]]) - 1
_TRUSS_FREE_DOFS = 8  # nodes 1 to 4 move in x and y; nodes 5 and 6 are supports
_TRUSS_YOUNG_MODULUS = 6.98e10  # N/m^2
_TRUSS_DENSITY = 2770.0  # kg/m^3
_TRUSS_ADDED_MASS = 454.0  # kg on every degree of freedom


def _truss_matrices():
    """Bar lengths and the stiffness and mass matrices of each bar per unit cross-section area,
    in the twelve global degrees of freedom of the 10-bar truss."""
    young_modulus = _TRUSS_YOUNG_MODULUS
    density = _TRUSS_DENSITY
    n_dof = 2 * _TRUSS_NODES.shape[0]
    lengths = np.empty(len(_TRUSS_BARS))
    stiffness = np.zeros((len(_TRUSS_BARS), n_dof, n_dof))
    mass = np.zeros((len(_TRUSS_BARS), n_dof, n_dof))
    axial = np.array([[1.0, -1.0], [-1.0, 1.0]])
    consistent = np.array([[2.0, 0.0, 1.0, 0.0],
                           [0.0, 2.0, 0.0, 1.0],
                           [1.0, 0.0, 2.0, 0.0],
                           [0.0, 1.0, 0.0, 2.0]]) / 6
    for k, (start, end) in enumerate(_TRUSS_BARS):
        dx, dy = _TRUSS_NODES[end] - _TRUSS_NODES[start]
        length = np.sqrt(dx**2 + dy**2)
        transform = np.array([[dx / length, dy / length, 0.0, 0.0],
                              [0.0, 0.0, dx / length, dy / length]])
        dofs = np.array([2 * start, 2 * start + 1, 2 * end, 2 * end + 1])
        lengths[k] = length
        bar_stiffness = young_modulus / length * axial
        stiffness[k][np.ix_(dofs, dofs)] = transform.T @ bar_stiffness @ transform
        mass[k][np.ix_(dofs, dofs)] = density * length * consistent
    return lengths, stiffness, mass


_TRUSS_LENGTHS, _TRUSS_STIFFNESS, _TRUSS_MASS = _truss_matrices()


@register(27)
def _rc27(x):
    """10-bar truss with natural-frequency constraints: cross-section areas A1 to A10 in m^2;
    minimize the truss mass subject to lower limits on the first three frequencies."""
    n = x.shape[0]
    frequency_limits = (7.0, 15.0, 20.0)  # Hz

    f = np.zeros(n)
    for k, length in enumerate(_TRUSS_LENGTHS):
        f = f + _TRUSS_DENSITY * length * x[:, k]

    free = slice(0, _TRUSS_FREE_DOFS)
    stiffness = np.zeros((n, _TRUSS_FREE_DOFS, _TRUSS_FREE_DOFS))
    mass = np.zeros((n, _TRUSS_FREE_DOFS, _TRUSS_FREE_DOFS))
    for k in range(len(_TRUSS_BARS)):
        area = x[:, k, None, None]
        stiffness = stiffness + area * _TRUSS_STIFFNESS[k][free, free]
        mass = mass + area * _TRUSS_MASS[k][free, free]
    mass = mass + _TRUSS_ADDED_MASS * np.eye(_TRUSS_FREE_DOFS)

    # Generalized symmetric eigenproblem K v = lambda M v through the Cholesky factor of M.
    factor_inverse = np.linalg.inv(np.linalg.cholesky(mass))
    reduced = factor_inverse @ stiffness @ np.swapaxes(factor_inverse, -1, -2)
    eigenvalues = np.linalg.eigvalsh(reduced)
    frequency = np.sqrt(eigenvalues[:, :3]) / 2 / np.pi
    g = np.column_stack([limit / frequency[:, k] - 1 for k, limit in enumerate(frequency_limits)])
    return f, g, no_constraints(n)


@register(28)
def _rc28(x):
    """Rolling element bearing: pitch diameter Dm, ball diameter Db, number of balls Z
    (rounded), raceway curvature coefficients fi and fo, KDmin, KDmax, epsilon, e, zeta;
    the objective is the dynamic load capacity, returned without a sign change."""
    pitch, ball, balls = x[:, 0], x[:, 1], matlab_round(x[:, 2])
    inner_curvature, outer_curvature = x[:, 3], x[:, 4]
    kd_min, kd_max, epsilon, e, zeta = x[:, 5], x[:, 6], x[:, 7], x[:, 8], x[:, 9]
    outer_diameter = 160.0
    bore_diameter = 90.0
    bearing_width = 30.0
    ball_limit = 25.4

    # Assembly angle phi_o from the law of cosines in the triangle with sides a, b and c.
    t = outer_diameter - bore_diameter - 2 * ball
    side_a = (outer_diameter - bore_diameter) * 0.5 - 0.75 * t
    side_b = 0.5 * outer_diameter - 0.25 * t - ball
    side_c = 0.5 * bore_diameter + 0.25 * t
    phi_o = 2 * np.pi - 2 * np.arccos((side_a**2 + side_b**2 - side_c**2) / (2 * side_a * side_b))
    gamma = ball / pitch
    curvature_ratio = (inner_curvature * (2 * outer_curvature - 1)
                       / (outer_curvature * (2 * inner_curvature - 1)))
    conformity = 1.04 * ((1 - gamma) / (1 + gamma)) ** 1.72 * curvature_ratio**0.41
    fc = (37.91 * (1 + conformity ** (10 / 3)) ** (-0.3)
          * (gamma**0.3 * (1 - gamma) ** 1.39 / (1 + gamma) ** (1 / 3))
          * (2 * inner_curvature / (2 * inner_curvature - 1)) ** 0.41)

    f = np.where(ball > ball_limit,
                 3.647 * fc * balls ** (2 / 3) * ball**1.4,
                 fc * balls ** (2 / 3) * ball**1.8)
    g = np.column_stack([
        balls - 1 - phi_o / (2 * np.arcsin(ball / pitch)),
        kd_min * (outer_diameter - bore_diameter) - 2 * ball,
        2 * ball - kd_max * (outer_diameter - bore_diameter),
        zeta * bearing_width - ball,
        0.5 * (outer_diameter + bore_diameter) - pitch,
        pitch - (0.5 + e) * (outer_diameter + bore_diameter),
        epsilon * ball - 0.5 * (outer_diameter - pitch - ball),
        0.515 - inner_curvature,
        0.515 - outer_curvature,
    ])
    return f, g, no_constraints(x.shape[0])


@register(29)
def _rc29(x):
    """Gas transmission compressor design: variables x1 to x4, as in the published
    formulation; minimize the cost function subject to one inequality constraint."""
    x1, x2, x3, x4 = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    f = (8.61 * 1e5 * x1**0.5 * x2 * x3 ** (-2 / 3) * x4 ** (-1 / 2) + 3.69 * 1e4 * x3
         + 7.72 * 1e8 * x1 ** (-1) * x2**0.219 - 765.43 * 1e6 * x1 ** (-1))
    g = (x4 * x2 ** (-2) + x2 ** (-2) - 1)[:, None]
    return f, g, no_constraints(x.shape[0])


_WIRE_DIAMETERS = np.array([
    0.009, 0.0095, 0.0104, 0.0118, 0.0128, 0.0132, 0.014, 0.015, 0.0162, 0.0173, 0.018,
    0.020, 0.023, 0.025, 0.028, 0.032, 0.035, 0.041, 0.047, 0.054, 0.063, 0.072, 0.080,
    0.092, 0.0105, 0.120, 0.135, 0.148, 0.162, 0.177, 0.192, 0.207, 0.225, 0.244, 0.263,
    0.283, 0.307, 0.331, 0.362, 0.394, 0.4375, 0.500,
])


@register(30)
def _rc30(x):
    """Tension/compression spring design (case 2): number of coils N (rounded), coil
    diameter D, index of the wire diameter d in the table of 42 sizes; minimize the volume."""
    coils = matlab_round(x[:, 0])
    coil_diameter = x[:, 1]
    wire = _lookup(_WIRE_DIAMETERS, x[:, 2], "RC30 x3")
    max_load = 1000.0
    preload = 300.0
    load_range = max_load - preload
    max_shear = 189000.0
    max_free_length = 14.0
    shear_modulus = 11.5 * 10**6

    f = np.pi**2 * coil_diameter * wire**2 * (coils + 2) / 4
    index = 4 * coil_diameter / wire
    stress_factor = (index - 1) / (index - 4) + 0.615 * wire / coil_diameter
    spring_rate = shear_modulus * wire**4 / (8 * coils * coil_diameter**3)
    free_length = max_load / spring_rate + 1.05 * (coils + 2) * wire
    preload_deflection = preload / spring_rate
    g = np.column_stack([
        8 * max_load * stress_factor * coil_diameter / (np.pi * wire**3) - max_shear,
        free_length - max_free_length,
        0.2 - wire,
        coil_diameter - 3,
        3 - coil_diameter / wire,
        preload_deflection - 6,
        preload_deflection + load_range / spring_rate + 1.05 * (coils + 2) * wire - free_length,
        1.25 - load_range / spring_rate,
    ])
    return f, g, no_constraints(x.shape[0])


@register(31)
def _rc31(x):
    """Gear train design: numbers of teeth x1 to x4 (not rounded by the official code);
    minimize the squared deviation of the gear ratio from 1/6.931. The official code returns
    one zero inequality and one zero equality constraint."""
    target_ratio = 1 / 6.931
    f = (target_ratio - (x[:, 0] * x[:, 1]) / (x[:, 2] * x[:, 3])) ** 2
    zeros = np.zeros((x.shape[0], 1))
    return f, zeros, zeros.copy()


@register(32)
def _rc32(x):
    """Himmelblau's nonlinear constrained problem: variables x1 to x5; minimize the quadratic
    objective subject to two-sided limits on G1, G2 and G3."""
    x1, x2, x3, x4, x5 = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4]
    f = 5.3578547 * x3**2 + 0.8356891 * x1 * x5 + 37.293239 * x1 - 40792.141
    g1 = 85.334407 + 0.0056858 * x2 * x5 + 0.0006262 * x1 * x4 - 0.0022053 * x3 * x5
    g2 = 80.51249 + 0.0071317 * x2 * x5 + 0.0029955 * x1 * x2 + 0.0021813 * x3**2
    g3 = 9.300961 + 0.0047026 * x3 * x5 + 0.0012547 * x1 * x3 + 0.0019085 * x3 * x4
    g = np.column_stack([g1 - 92, -g1, g2 - 110, -g2 + 90, g3 - 25, -g3 + 20])
    return f, g, no_constraints(x.shape[0])


_TOPOLOGY_NELX = 3
_TOPOLOGY_NELY = 10
_TOPOLOGY_PENALTY = 3.0
_TOPOLOGY_FILTER_RADIUS = 1.5
_TOPOLOGY_LOAD = -10000.0


def _topology_element_stiffness():
    """Stiffness matrix of a bilinear square plane-stress element (E = 2.06e8, nu = 0.3)."""
    young_modulus = 206000000.0
    poisson = 0.3
    k = np.array([1 / 2 - poisson / 6, 1 / 8 + poisson / 8, -1 / 4 - poisson / 12,
                  -1 / 8 + 3 * poisson / 8, -1 / 4 + poisson / 12, -1 / 8 - poisson / 8,
                  poisson / 6, 1 / 8 - 3 * poisson / 8])
    pattern = np.array([[0, 1, 2, 3, 4, 5, 6, 7],
                        [1, 0, 7, 6, 5, 4, 3, 2],
                        [2, 7, 0, 5, 6, 3, 4, 1],
                        [3, 6, 5, 0, 7, 2, 1, 4],
                        [4, 5, 6, 7, 0, 1, 2, 3],
                        [5, 4, 3, 2, 1, 0, 7, 6],
                        [6, 3, 4, 1, 2, 7, 0, 5],
                        [7, 2, 1, 4, 3, 6, 5, 0]])
    return young_modulus / (1 - poisson**2) * k[pattern]


def _topology_element_dofs():
    """Global degrees of freedom (0-based) of each element, indexed by elx * nely + ely."""
    dofs = np.empty((_TOPOLOGY_NELX * _TOPOLOGY_NELY, 8), dtype=np.intp)
    for elx in range(1, _TOPOLOGY_NELX + 1):
        for ely in range(1, _TOPOLOGY_NELY + 1):
            n1 = (_TOPOLOGY_NELY + 1) * (elx - 1) + ely
            n2 = (_TOPOLOGY_NELY + 1) * elx + ely
            one_based = [2 * n1 - 1, 2 * n1, 2 * n2 - 1, 2 * n2,
                         2 * n2 + 1, 2 * n2 + 2, 2 * n1 + 1, 2 * n1 + 2]
            dofs[(elx - 1) * _TOPOLOGY_NELY + ely - 1] = np.array(one_based) - 1
    return dofs


def _topology_filter():
    """Neighbors and weights max(0, rmin - distance) of the sensitivity filter, per element."""
    reach = int(np.floor(_TOPOLOGY_FILTER_RADIUS))
    neighbors = []
    for i in range(_TOPOLOGY_NELX):
        for j in range(_TOPOLOGY_NELY):
            entries = []
            for k in range(max(i - reach, 0), min(i + reach, _TOPOLOGY_NELX - 1) + 1):
                for m in range(max(j - reach, 0), min(j + reach, _TOPOLOGY_NELY - 1) + 1):
                    distance = np.sqrt((i - k) ** 2 + (j - m) ** 2)
                    weight = max(0.0, _TOPOLOGY_FILTER_RADIUS - distance)
                    entries.append((k * _TOPOLOGY_NELY + m, weight))
            neighbors.append(entries)
    return neighbors


_TOPOLOGY_KE = _topology_element_stiffness()
_TOPOLOGY_DOFS = _topology_element_dofs()
_TOPOLOGY_NEIGHBORS = _topology_filter()


@register(33)
def _rc33(x):
    """Topology optimization of a cantilever of 3 by 10 square elements (power-law density
    penalty 3): element densities x1 to x30, column by column; minimize the compliance.
    The 30 constraints are the filtered compliance sensitivities of the official code."""
    n = x.shape[0]
    n_elements = _TOPOLOGY_NELX * _TOPOLOGY_NELY
    n_dof = 2 * (_TOPOLOGY_NELX + 1) * (_TOPOLOGY_NELY + 1)
    n_fixed = 2 * (_TOPOLOGY_NELY + 1)  # first column of nodes clamped
    stiffness_scale = x**_TOPOLOGY_PENALTY

    stiffness = np.zeros((n, n_dof, n_dof))
    for e in range(n_elements):
        dofs = _TOPOLOGY_DOFS[e]
        block = stiffness_scale[:, e, None, None] * _TOPOLOGY_KE
        stiffness[:, dofs[:, None], dofs[None, :]] += block

    load = np.zeros((n, n_dof - n_fixed, 1))
    load[:, -1, 0] = _TOPOLOGY_LOAD  # vertical load on the last node (corner of the free edge)
    displacement = np.zeros((n, n_dof))
    displacement[:, n_fixed:] = np.linalg.solve(stiffness[:, n_fixed:, n_fixed:], load)[:, :, 0]

    # Element strain energies, accumulated row by row of the mesh as in the official code.
    compliance = np.zeros(n)
    sensitivity = np.empty((n, n_elements))
    for ely in range(_TOPOLOGY_NELY):
        for elx in range(_TOPOLOGY_NELX):
            e = elx * _TOPOLOGY_NELY + ely
            ue = displacement[:, _TOPOLOGY_DOFS[e]]
            energy = np.sum((ue @ _TOPOLOGY_KE) * ue, axis=1)
            compliance = compliance + stiffness_scale[:, e] * energy
            sensitivity[:, e] = -_TOPOLOGY_PENALTY * x[:, e] ** (_TOPOLOGY_PENALTY - 1) * energy

    filtered = np.empty((n, n_elements))
    for e, entries in enumerate(_TOPOLOGY_NEIGHBORS):
        total_weight = 0.0
        value = np.zeros(n)
        for neighbor, weight in entries:
            total_weight += weight
            value = value + weight * x[:, neighbor] * sensitivity[:, neighbor]
        filtered[:, e] = value / (x[:, e] * total_weight)
    return compliance, filtered, no_constraints(n)
