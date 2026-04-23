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
pos = np.array([6.771e6, 0.0, 0.0])   # satellite starts on x-axis (m)
vel = np.array([0.0, 7673.0, 0.0])    # velocity along y-axis → circular orbit (m/s)

# ── Satellite ───────────────────────────────────────────────────────────────
satellite = sphere(
    pos        = vector(pos[0], pos[1], pos[2]),
    radius     = R_earth * 0.05,
    color      = color.yellow,
    make_trail = True,
    trail_color = color.cyan
)

# ── Simulation parameters ───────────────────────────────────────────────────
dt = 1.0    # timestep: 1 second

# ── Main simulation loop ────────────────────────────────────────────────────
while True:
    rate(1000)                                     # max 1000 steps per second

    acc = gravitational_acceleration(pos)          # compute gravitational acceleration
    vel = vel + acc * dt                           # Euler-Cromer: update velocity first
    pos = pos + vel * dt                           # then update position with new velocity

    satellite.pos = vector(pos[0], pos[1], pos[2]) # move the satellite dot on screen
