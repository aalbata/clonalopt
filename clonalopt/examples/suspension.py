# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Ali Al Bataineh
"""Design of a vehicle suspension by simulation: a problem whose evaluation takes most of the time.

From the main folder of the repository:

    python -m clonalopt --problems clonalopt/examples/suspension.py      problem in the browser page
    python clonalopt/examples/suspension.py                              one run, with the time it used

A quarter-car model has a body mass on a spring and a damper, and a wheel mass on the tyre. The car
drives over a smooth bump. The design variables are the spring stiffness and the damping in
compression and in rebound. The objective is the root mean square of the body acceleration, a
measure of ride comfort. The constraints limit the suspension travel, keep the tyre loaded, which
means that the wheel does not lose contact with the road, and require that the body has settled at
the end of the simulation. All data are assumed values of the size used for passenger cars.

The equations of motion are integrated with the classical Runge-Kutta method. The number of time
steps sets how long one simulation takes. The result of a run reports the time spent in the
simulations (``evaluation_seconds``) and the total time (``seconds``), so that the time of the search
method can be read as the difference. When the integration diverges, because the steps are too long
for stiff springs and strong dampers, the function returns ``nan``, which clonalopt counts as a
failed evaluation.
"""

import math

from clonalopt import FunctionProblem, optimize

BODY_MASS, WHEEL_MASS = 300.0, 50.0             # kg
TYRE_STIFFNESS = 200e3                          # N/m
BUMP_HEIGHT, BUMP_TIME = 0.05, 0.40             # m, s
DURATION = 2.0                                  # s
GRAVITY = 9.81                                  # m/s^2
MAX_TRAVEL, MAX_FINAL_MOVEMENT = 0.04, 0.002    # m
DIVERGED = 10.0                                 # m or m/s, far outside any real movement


def road(t):
    """Height of the road: a bump with zero slope at both ends."""
    return 0.5 * BUMP_HEIGHT * (1.0 - math.cos(2.0 * math.pi * t / BUMP_TIME)) if t < BUMP_TIME else 0.0


def simulate(stiffness, compression, rebound, steps):
    """States (body position, wheel position, body velocity, wheel velocity) relative to rest at the
    ``steps`` + 1 times, and the body acceleration."""
    def rate(t, zb, zw, vb, vw):
        speed = vb - vw                         # negative while the suspension is compressed
        force = -stiffness * (zb - zw) - (rebound if speed > 0.0 else compression) * speed
        tyre = TYRE_STIFFNESS * (road(t) - zw)
        return vb, vw, force / BODY_MASS, (tyre - force) / WHEEL_MASS

    h = DURATION / steps
    y = (0.0, 0.0, 0.0, 0.0)
    states, acceleration = [y], [rate(0.0, *y)[2]]
    for i in range(steps):
        t = i * h
        k1 = rate(t, *y)
        k2 = rate(t + h / 2, *[a + h / 2 * k for a, k in zip(y, k1)])
        k3 = rate(t + h / 2, *[a + h / 2 * k for a, k in zip(y, k2)])
        k4 = rate(t + h, *[a + h * k for a, k in zip(y, k3)])
        y = tuple(a + h / 6 * (p + 2 * q + 2 * r + s) for a, p, q, r, s in zip(y, k1, k2, k3, k4))
        states.append(y)
        acceleration.append(rate(t + h, *y)[2])
    return states, acceleration


def make_problem(steps=1000):
    def suspension(x):
        stiffness, compression, rebound = (1000.0 * float(v) for v in x)
        states, acceleration = simulate(stiffness, compression, rebound, steps)
        if any(not abs(v) < DIVERGED for v in states[-1]):
            return math.nan, [math.nan] * 3
        times = [i * DURATION / steps for i in range(steps + 1)]
        comfort = math.sqrt(sum(a * a for a in acceleration) / len(acceleration))
        travel = max(abs(s[0] - s[1]) for s in states)
        load = min(TYRE_STIFFNESS * (road(t) - s[1]) for t, s in zip(times, states)) + (BODY_MASS + WHEEL_MASS) * GRAVITY
        settled = max(abs(s[0]) for s in states[-max(1, steps // 20):])
        return comfort, [travel / MAX_TRAVEL - 1.0, -load / 1000.0, settled / MAX_FINAL_MOVEMENT - 1.0]

    return FunctionProblem(
        name="Vehicle suspension (simulation)",
        variables=[("spring stiffness", 5.0, 50.0, "kN/m"), ("compression damping", 0.1, 5.0, "kN s/m"),
                   ("rebound damping", 0.1, 5.0, "kN s/m")],
        function=suspension,
        description=f"Minimize the body acceleration of a quarter car on a bump, simulated with {steps:,} time steps.",
        notes=("The data are assumed values, not measurements of a vehicle.",),
    )


PROBLEMS = [make_problem()]


if __name__ == "__main__":
    result = optimize(PROBLEMS[0], budget=2000, seed=1)
    print(f"status: {result.status}, body acceleration: {result.f:.4f} m/s^2")
    print("design:", ", ".join(f"{name} = {value:.3f}" for name, value in zip(result.variable_names, result.x)))
    print(f"time: {result.seconds:.1f} s, of which {result.evaluation_seconds:.1f} s in {result.evaluations:,} simulations")
