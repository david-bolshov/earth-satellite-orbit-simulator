from vpython import *
import numpy as np

# ── Physical constants ──────────────────────────────────────────────────────
G       = 6.674e-11     # gravitational constant (N·m²/kg²)
M       = 5.972e24      # mass of Earth (kg)
R_earth = 6.371e6       # radius of Earth (m)

# ── Gravitational acceleration ──────────────────────────────────────────────
def gravitational_acceleration(pos):
    r = np.linalg.norm(pos)
    return -(G * M / r**3) * pos

# ── VPython scene setup ─────────────────────────────────────────────────────
scene = canvas(
    title      = 'Earth-Satellite Orbit Simulator',
    width      = 900,
    height     = 600,
    background = color.black
)

# ── Earth ───────────────────────────────────────────────────────────────────
earth = sphere(
    pos     = vector(0, 0, 0),
    radius  = R_earth,
    texture = textures.earth
)

# ── Initial conditions ──────────────────────────────────────────────────────
# Circular orbit speed at this radius: sqrt(G*M/r) ≈ 7673 m/s
# Setting v > v_circular at the starting point → satellite overshoots → ellipse
# The starting point becomes the perigee (closest approach).
# Try 7673 to restore the circle, or 9500+ to approach escape velocity.
pos = np.array([6.771e6, 0.0, 0.0])   # perigee on the x-axis (m)
vel = np.array([0.0, 8500.0, 0.0])    # faster than circular speed → elliptical orbit (m/s)

# ── Satellite ───────────────────────────────────────────────────────────────
satellite = sphere(
    pos        = vector(pos[0], pos[1], pos[2]),
    radius     = R_earth * 0.05,
    color      = color.yellow,
    make_trail = True,
    trail_color = color.cyan
)

# ── Simulation parameters ───────────────────────────────────────────────────
dt   = 30    # timestep: 30 seconds
step = 0     # counts how many timesteps have passed

# ── Main simulation loop ────────────────────────────────────────────────────
while True:
    rate(50)                                      # max 50 steps per second

    acc = gravitational_acceleration(pos)          # compute gravitational acceleration
    vel = vel + acc * dt                           # Euler-Cromer: update velocity first
    pos = pos + vel * dt                           # then update position with new velocity

    satellite.pos = vector(pos[0], pos[1], pos[2]) # move the satellite dot on screen

    # ── Phase 6: energy verification ────────────────────────────────────────
    step += 1
    if step % 100 == 0:                            # print every 100 steps (every 3000 s)
        r       = np.linalg.norm(pos)              # distance from Earth center (m)
        v       = np.linalg.norm(vel)              # speed (magnitude of velocity vector) (m/s)
        KE      = 0.5 * v**2                       # specific kinetic energy (J/kg)
        PE      = -(G * M) / r                     # specific potential energy (J/kg)
        energy  = KE + PE                          # total specific energy (J/kg)
        print(f"step={step:6d}  r={r/1e6:.3f} Mm  v={v:.1f} m/s  "
              f"KE={KE/1e6:.3f}  PE={PE/1e6:.3f}  E={energy/1e6:.3f} MJ/kg")
