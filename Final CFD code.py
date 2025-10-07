import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm

# ========== Parameters ==========
nx, ny = 201, 101
Lx, Ly = 2.0, 1.0
dx, dy = Lx / (nx - 1), Ly / (ny - 1)
x = np.linspace(0, Lx, nx)
y = np.linspace(0, Ly, ny)
X, Y = np.meshgrid(x, y)

Re = 50
U_inf = 1
nu = U_inf * 0.1 / Re
rho = 0.9


'''
# To compute U_inf and set all other properties to a specific liquid comment our this part and comment the above part
# Compute velocity using Re = U * L / nu
U_inf = Re * nu / L_char
nu = mu / rho                               # Kinematic viscosity in m²/s
'''
print(U_inf)
# ========== Time Step ==========
dt = 0.0001 

# ========== Fields ==========
u = np.ones((ny, nx)) * U_inf
v = np.zeros((ny, nx))
p = np.zeros((ny, nx))
b = np.zeros((ny, nx))

# ========== Obstacle ==========
obs_i = np.logical_and(X >= 0.45, X <= 0.55)
obs_j = np.logical_and(Y >= 0.45, Y <= 0.55)
obstacle = np.logical_and(obs_i, obs_j)  # Shape: (ny, nx), matching u, v, p

def build_up_b(b, u, v, dt, dx, dy, rho):
    b[1:-1,1:-1] = rho * (
        (1/dt) * (
            (u[1:-1,2:] - u[1:-1,0:-2]) / (2*dx) +
            (v[2:,1:-1] - v[0:-2,1:-1]) / (2*dy)
        ) -
        ((u[1:-1,2:] - u[1:-1,0:-2]) / (2*dx))**2 -
        2 * ((u[2:,1:-1] - u[0:-2,1:-1]) / (2*dy) *
             (v[1:-1,2:] - v[1:-1,0:-2]) / (2*dx)) -
        ((v[2:,1:-1] - v[0:-2,1:-1]) / (2*dy))**2
    )
    return b

# ========== Poisson Solver ==========
def pressure_poisson(p, b, nit=50):
    pn = np.empty_like(p)
    for _ in range(nit):
        pn[:] = p
        p[1:-1,1:-1] = (
            (pn[1:-1,2:] + pn[1:-1,:-2]) * dy**2 +
            (pn[2:,1:-1] + pn[:-2,1:-1]) * dx**2 -
            b[1:-1,1:-1] * dx**2 * dy**2 / rho
        ) / (2 * (dx**2 + dy**2))
        
        # BCs
        p[:, -1] = p[:, -2]      # dp/dx = 0 at outflow
        p[:, 0]  = p[:, 1]       # dp/dx = 0 at inflow
        p[0, :]  = p[1, :]       # dp/dy = 0 bottom
        p[-1, :] = p[-2, :]      # dp/dy = 0 top
        p[obstacle] = 0          # inside obstacle
    return p

# ========== Simulation ==========
nt = 1000
for n in range(nt):
    un, vn = u.copy(), v.copy()
    # Build RHS of pressure Poisson
    b = build_up_b(b, u, v, dt, dx, dy, rho)
    p = pressure_poisson(p, b)
    # Velocity update
    u[1:-1,1:-1] = (
        un[1:-1,1:-1] -
        dt * un[1:-1,1:-1] * (un[1:-1,1:-1] - un[1:-1,0:-2]) / dx -
        dt * vn[1:-1,1:-1] * (un[1:-1,1:-1] - un[0:-2,1:-1]) / dy -
        dt / (2*rho*dx) * (p[1:-1,2:] - p[1:-1,0:-2]) +
        nu * dt * (
            (un[1:-1,2:] - 2*un[1:-1,1:-1] + un[1:-1,0:-2]) / dx**2 +
            (un[2:,1:-1] - 2*un[1:-1,1:-1] + un[0:-2,1:-1]) / dy**2
        )
    )

    v[1:-1,1:-1] = (
        vn[1:-1,1:-1] -
        dt * un[1:-1,1:-1] * (vn[1:-1,1:-1] - vn[1:-1,0:-2]) / dx -
        dt * vn[1:-1,1:-1] * (vn[1:-1,1:-1] - vn[0:-2,1:-1]) / dy -
        dt / (2*rho*dy) * (p[2:,1:-1] - p[0:-2,1:-1]) +
        nu * dt * (
            (vn[1:-1,2:] - 2*vn[1:-1,1:-1] + vn[1:-1,0:-2]) / dx**2 +
            (vn[2:,1:-1] - 2*vn[1:-1,1:-1] + vn[0:-2,1:-1]) / dy**2
        )
    )

    # Boundary Conditions
    u[0, :] = 0      # bottom wall
    u[-1, :] = 0     # top wall
    v[0, :] = 0
    v[-1, :] = 0
    u[:, 0] = U_inf  # inlet
    v[:, 0] = 0
    u[:, -1] = u[:, -2]   # outlet
    v[:, -1] = v[:, -2]

    # Apply obstacle condition
    u[obstacle] = 0
    v[obstacle] = 0

# ========== Post-Processing ==========
from matplotlib.patches import Rectangle

# Obstacle dimensions for plotting
obs_x, obs_y = 0.45, 0.45
obs_w, obs_h = 0.1, 0.1

# Pressure field plot
fig1, ax1 = plt.subplots(figsize=(10, 4))
ax1.set_title('Final Pressure Field')
cf = ax1.contourf(X, Y, p, cmap='viridis')
plt.colorbar(cf, ax=ax1, label='Pressure')
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_aspect('equal')

# Add black box for obstacle
obstacle_patch1 = Rectangle((obs_x, obs_y), obs_w, obs_h, color='black')
ax1.add_patch(obstacle_patch1)

plt.tight_layout()

# Velocity streamlines plot
fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.set_title('Final Velocity profile')
speed = np.sqrt(u**2 + v**2)
stream = ax2.streamplot(X, Y, u, v, color=speed, cmap='plasma', density=2)
plt.colorbar(stream.lines, ax=ax2, label='Velocity Magnitude')
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_aspect('equal')

# Add black box for obstacle
obstacle_patch2 = Rectangle((obs_x, obs_y), obs_w, obs_h, color='black')
ax2.add_patch(obstacle_patch2)

plt.tight_layout()
plt.show()