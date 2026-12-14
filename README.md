# Elliptical Orbit Simulator

An interactive 3D simulation of a satellite orbiting Earth, using Python, NumPy and VPython.

## Features

- Satellite trajectory with velocity and acceleration arrows.
- Live plot of kinetic, potential and total mechanical energy per unit mass.
- Terminal output reporting orbital radius, speed and relative energy error.

## Physical model

Earth is stationary and spherical. The satellite is accelerated by Newtonian gravity, with acceleration directed toward Earth's center and magnitude `G*M/r**2`. The simulation uses Euler-Cromer integration: update the velocity using acceleration, then update the position using the new velocity.

The default initial radius is 6,771 km, initial tangential speed is 8,500 m/s and simulation time step is 30 seconds. All physical calculations use SI units.

## Limitations

Atmospheric drag, other gravitational bodies, Earth's rotation and satellite propulsion are omitted. The displayed satellite radius and arrow lengths are for visualization. Energy is not conserved exactly by the numerical method. No quantitative validation study is included.

## Run locally

Open a terminal in this repository with Python installed.

```powershell
python -m pip install -r requirements.txt
python elliptical_orbit.py
```

VPython opens an interactive visualization in a browser. Stop the program with `Ctrl+C` in the terminal.
