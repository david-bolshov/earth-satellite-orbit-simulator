from vpython import *
import numpy as np

# ── Physical constants ──────────────────────────────────────────────────────
G       = 6.674e-11     # gravitational constant (N·m²/kg²)
M       = 5.972e24      # mass of Earth (kg)
R_earth = 6.371e6       # radius of Earth (m)

# ── Arrow visibility toggles ────────────────────────────────────────────────
SHOW_VEL_ARROW = True   # set False to hide velocity arrow
SHOW_ACC_ARROW = True   # set False to hide acceleration arrow

# ── Arrow scale factors (visual only, no effect on physics) ─────────────────
# Each factor stretches the arrow so it is roughly R_earth long at
# typical orbital values. Change these if arrows look too big or small.
VEL_SCALE = 1000        # m/s  → meters  (8000 m/s × 1000 = 8e6 m ≈ 1.3 R_earth)
ACC_SCALE = 5e5         # m/s² → meters  (8 m/s² × 5e5  = 4e6 m ≈ 0.6 R_earth)


# ── Physics functions ───────────────────────────────────────────────────────

def gravitational_acceleration(pos):
    """Return the gravitational acceleration vector at position pos."""
    r = np.linalg.norm(pos)
    return -(G * M / r**3) * pos


def euler_cromer(pos, vel, acc, dt):
    """Advance one timestep using Euler-Cromer integration.

    Velocity is updated first (using current acceleration), then position
    is updated using the new velocity. This order makes the method
    symplectic — it conserves energy on average over a full orbit.
    """
    new_vel = vel + acc * dt
    new_pos = pos + new_vel * dt
    return new_pos, new_vel


def specific_energy(pos, vel):
    """Return (KE, PE, total) specific mechanical energy in J/kg."""
    r  = np.linalg.norm(pos)
    v  = np.linalg.norm(vel)
    KE = 0.5 * v**2
    PE = -(G * M) / r
    return KE, PE, KE + PE


# ── Conversion helper ───────────────────────────────────────────────────────

def to_vec(arr):
    """Convert a 3-element NumPy array to a VPython vector."""
    return vector(arr[0], arr[1], arr[2])


# ── Scene setup ─────────────────────────────────────────────────────────────

def setup_scene():
    """Create the VPython canvas and Earth sphere."""
    canvas(
        title      = 'Earth-Satellite Orbit Simulator',
        width      = 900,
        height     = 600,
        background = color.black
    )
    sphere(
        pos     = vector(0, 0, 0),
        radius  = R_earth,
        texture = textures.earth
    )


def create_satellite(initial_pos):
    """Create the satellite sphere at initial_pos. Return the sphere object."""
    return sphere(
        pos         = to_vec(initial_pos),
        radius      = R_earth * 0.05,
        color       = color.yellow,
        make_trail  = True,
        trail_color = color.cyan
    )


# ── Arrow creation ──────────────────────────────────────────────────────────

def create_arrows(initial_pos, initial_vel, initial_acc):
    """Create velocity and acceleration arrow objects. Return (vel_arrow, acc_arrow).

    axis sets both direction and length of a VPython arrow.
    We scale the physics vectors so the arrows are visually readable.
    """
    vel_arrow = arrow(
        pos        = to_vec(initial_pos),
        axis       = to_vec(initial_vel * VEL_SCALE),
        color      = color.green,
        shaftwidth = R_earth * 0.03,
        visible    = SHOW_VEL_ARROW
    )
    acc_arrow = arrow(
        pos        = to_vec(initial_pos),
        axis       = to_vec(initial_acc * ACC_SCALE),
        color      = color.red,
        shaftwidth = R_earth * 0.03,
        visible    = SHOW_ACC_ARROW
    )
    return vel_arrow, acc_arrow


# ── Arrow update ────────────────────────────────────────────────────────────

def update_arrows(vel_arrow, acc_arrow, pos, vel, acc):
    """Move and redraw both arrows to match the satellite's current state.

    Every timestep:
    - pos  → tail of both arrows moves with the satellite
    - vel  → green arrow points in the direction of travel, length ∝ speed
    - acc  → red arrow points toward Earth, length ∝ gravitational strength
    """
    vel_arrow.pos  = to_vec(pos)
    vel_arrow.axis = to_vec(vel * VEL_SCALE)

    acc_arrow.pos  = to_vec(pos)
    acc_arrow.axis = to_vec(acc * ACC_SCALE)


# ── Diagnostics ─────────────────────────────────────────────────────────────

def log_state(step, pos, vel):
    """Print one line of orbital diagnostics to the console."""
    r         = np.linalg.norm(pos)
    v         = np.linalg.norm(vel)
    KE, PE, E = specific_energy(pos, vel)
    print(f"step={step:6d}  r={r/1e6:.3f} Mm  v={v:.1f} m/s  "
          f"KE={KE/1e6:.3f}  PE={PE/1e6:.3f}  E={E/1e6:.3f} MJ/kg")


# ── Initial conditions ──────────────────────────────────────────────────────
# Circular speed at this radius: sqrt(G*M/r) ≈ 7673 m/s
# v > v_circular at perigee → elliptical orbit.
# Try 7673 for a circle, or 9500+ to approach escape velocity.
pos = np.array([6.771e6, 0.0, 0.0])   # perigee on the x-axis (m)
vel = np.array([0.0, 8500.0, 0.0])    # faster than circular speed → ellipse (m/s)

# ── Simulation parameters ───────────────────────────────────────────────────
dt   = 30    # timestep (seconds)
step = 0

# ── Build the scene ─────────────────────────────────────────────────────────
setup_scene()
satellite            = create_satellite(pos)
acc                  = gravitational_acceleration(pos)
vel_arrow, acc_arrow = create_arrows(pos, vel, acc)

# ── Main simulation loop ────────────────────────────────────────────────────
while True:
    rate(50)

    acc      = gravitational_acceleration(pos)
    pos, vel = euler_cromer(pos, vel, acc, dt)

    satellite.pos = to_vec(pos)
    update_arrows(vel_arrow, acc_arrow, pos, vel, acc)

    step += 1
    if step % 100 == 0:
        log_state(step, pos, vel)
