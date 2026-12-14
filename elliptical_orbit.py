from vpython import *
import numpy as np

# ── Physical constants ──────────────────────────────────────────────────────
G       = 6.674e-11     # gravitational constant (N·m²/kg²)
M       = 5.972e24      # mass of Earth (kg)
R_earth = 6.371e6       # radius of Earth (m)

# ── Display toggles ─────────────────────────────────────────────────────────
SHOW_VEL_ARROW    = True    # green arrow: velocity direction and magnitude
SHOW_ACC_ARROW    = True    # red arrow:   acceleration direction and magnitude
SHOW_ENERGY_GRAPH = True    # live KE / PE / total energy plot

# ── Arrow scale factors (visual only, no effect on physics) ─────────────────
VEL_SCALE = 1000            # m/s  → meters  (8000 m/s × 1000 ≈ 1.3 R_earth)
ACC_SCALE = 5e5             # m/s² → meters  (8 m/s² × 5e5  ≈ 0.6 R_earth)


# ── Physics functions ───────────────────────────────────────────────────────

def gravitational_acceleration(pos):
    """Return the gravitational acceleration vector at position pos."""
    r = np.linalg.norm(pos)
    return -(G * M / r**3) * pos


def euler_cromer(pos, vel, acc, dt):
    """Advance one timestep using Euler-Cromer integration.

    Velocity updated first, then position uses the new velocity.
    This order (symplectic) conserves energy on average over a full orbit.
    This method is symplectic; it does not conserve energy exactly.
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
        align      = 'left',
        background = color.black
    )
    sphere(
        pos     = vector(0, 0, 0),
        radius  = R_earth,
        texture = textures.earth
    )


def create_satellite(initial_pos):
    """Create the satellite sphere. Return the sphere object."""
    return sphere(
        pos         = to_vec(initial_pos),
        radius      = R_earth * 0.05,
        color       = color.yellow,
        make_trail  = True,
        trail_color = color.cyan
    )


# ── Arrow creation and update ───────────────────────────────────────────────

def create_arrows(initial_pos, initial_vel, initial_acc):
    """Create velocity (green) and acceleration (red) arrows. Return both."""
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


def update_arrows(vel_arrow, acc_arrow, pos, vel, acc):
    """Move and redraw both arrows to the satellite's current state."""
    vel_arrow.pos  = to_vec(pos)
    vel_arrow.axis = to_vec(vel * VEL_SCALE)
    acc_arrow.pos  = to_vec(pos)
    acc_arrow.axis = to_vec(acc * ACC_SCALE)


# ── Energy graph setup and update ───────────────────────────────────────────

def setup_energy_graph():
    """Create a live energy graph. Return the three curve objects.

    gcurve is a VPython object that accumulates (x, y) points and draws
    them as a line. Each call to .plot(x, y) appends one point.
    """
    g = graph(
        title  = 'Specific Orbital Energy vs Time',
        xtitle = 'Simulated time (hours)',
        ytitle = 'Energy (MJ/kg)',
        width  = 600,
        height = 300,
        align  = 'right'
    )
    ke_curve = gcurve(graph=g, color=color.orange, label='KE')
    pe_curve = gcurve(graph=g, color=color.blue,   label='PE')
    e_curve  = gcurve(graph=g, color=color.white,  label='Total E')
    return ke_curve, pe_curve, e_curve


def update_energy_graph(ke_curve, pe_curve, e_curve, t, pos, vel):
    """Append one point to each energy curve at simulated time t (seconds)."""
    KE, PE, E = specific_energy(pos, vel)
    t_hours   = t / 3600
    ke_curve.plot(t_hours, KE / 1e6)
    pe_curve.plot(t_hours, PE / 1e6)
    e_curve.plot(t_hours,  E  / 1e6)


# ── Diagnostics ─────────────────────────────────────────────────────────────

def log_state(t, pos, vel, E0):
    """Print one diagnostic line including energy drift from initial value.

    drift shows how far the integrator has strayed from true conservation.
    Energy error can oscillate over an orbit; large errors can indicate
    that a smaller time step is needed.
    """
    r         = np.linalg.norm(pos)
    v         = np.linalg.norm(vel)
    _, _, E   = specific_energy(pos, vel)
    drift_pct = abs(E - E0) / abs(E0) * 100 if E0 != 0 else float("nan")
    print(f"t={t/3600:6.2f}h  r={r/1e6:.3f} Mm  v={v:.1f} m/s  "
          f"E={E/1e6:.4f} MJ/kg  drift={drift_pct:.4f}%")


# ── Initial conditions ──────────────────────────────────────────────────────
# Circular speed at this radius: sqrt(G*M/r) ≈ 7672 m/s.
# Escape speed: sqrt(2*G*M/r) ≈ 10850 m/s.
# Tangential speeds between these values produce bound elliptical orbits.
pos = np.array([6.771e6, 0.0, 0.0])   # perigee on the x-axis (m)
vel = np.array([0.0, 8500.0, 0.0])    # faster than circular speed → ellipse (m/s)

# ── Simulation parameters ───────────────────────────────────────────────────
dt   = 30    # timestep (seconds) — try 5 or 60 to compare energy drift
step = 0

# ── Build the scene ─────────────────────────────────────────────────────────
setup_scene()
satellite            = create_satellite(pos)
acc                  = gravitational_acceleration(pos)
vel_arrow, acc_arrow = create_arrows(pos, vel, acc)

# Record initial energy as the reference — drift is measured against this.
_, _, E0 = specific_energy(pos, vel)

if SHOW_ENERGY_GRAPH:
    ke_curve, pe_curve, e_curve = setup_energy_graph()

# ── Main simulation loop ────────────────────────────────────────────────────
while True:
    rate(50)

    acc      = gravitational_acceleration(pos)
    pos, vel = euler_cromer(pos, vel, acc, dt)
    acc = gravitational_acceleration(pos)

    satellite.pos = to_vec(pos)
    update_arrows(vel_arrow, acc_arrow, pos, vel, acc)

    step += 1
    t = step * dt                           # simulated time in seconds

    if SHOW_ENERGY_GRAPH and step % 10 == 0:
        update_energy_graph(ke_curve, pe_curve, e_curve, t, pos, vel)

    if step % 100 == 0:
        log_state(t, pos, vel, E0)
