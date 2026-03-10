import argparse
import numpy as np
import os
import abp_engine  # The compiled Cython module
import sys

def get_args():
    parser = argparse.ArgumentParser(description="ABP Simulation with Cython")
    parser.add_argument("--v0", type=float, default=1.0)
    parser.add_argument("--n_a", type=int, default=230)
    parser.add_argument("--n_b", type=int, default=230)
    parser.add_argument("--r_a", type=float, default=0.5)
    parser.add_argument("--r_b", type=float, default=0.4)
    parser.add_argument("--dr", type=float, default=0.01)
    parser.add_argument("--de", type=float, default=0)
    parser.add_argument("--aa", type=float, default=1)
    parser.add_argument("--bb", type=float, default=1)
    parser.add_argument("--ab", type=float, default=1.5)
    parser.add_argument("--ba", type=float, default=1.5)
    parser.add_argument("--int_length", type=float, default=2.5)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--box_x", type=float, default=20.5)
    parser.add_argument("--box_y", type=float, default=20.5)
    parser.add_argument("--walls", type=int, default=0)
    parser.add_argument("--mode", type=int, default=1)
    parser.add_argument("--datetime", type=str, default='1')
    return parser.parse_args()

def update_cell_lists(particles, n_cells_x, n_cells_y, box_size):
    n_p = particles.shape[0]
    head = np.full(n_cells_x * n_cells_y, -1, dtype=np.int32)
    next_p = np.zeros(n_p, dtype=np.int32)
    for i in range(n_p):
        cx = int(particles[i, 0] / (box_size[0] / n_cells_x))
        cy = int(particles[i, 1] / (box_size[1] / n_cells_y))
        cell_idx = cx * n_cells_y + cy
        next_p[i] = head[cell_idx]
        head[cell_idx] = i
    return head, next_p

args = get_args()

# --- Configuration Parameters ---
V0_SYS = args.v0
N_PARTICLES_A = args.n_a
N_PARTICLES_B = args.n_b
PARTICLE_RADIUS_A = args.r_a
PARTICLE_RADIUS_B = args.r_b
N_PARTICLES = N_PARTICLES_A + N_PARTICLES_B
PARTICLE_RADIUS_MEAN = (PARTICLE_RADIUS_A + PARTICLE_RADIUS_B) / 2

SIGMA = 2 * np.array([[PARTICLE_RADIUS_A, PARTICLE_RADIUS_MEAN],
                      [PARTICLE_RADIUS_MEAN, PARTICLE_RADIUS_B]])

DR = args.dr
DE = args.de

# Updated for rectangular box
BOX_SIZE_X = args.box_x
BOX_SIZE_Y = args.box_y
BOX_SIZE = np.array([BOX_SIZE_X, BOX_SIZE_Y])

WALLS = args.walls
EPSILON = np.array([[args.aa, args.ab],
                    [args.ba, args.bb]])

INT_LENGTH = args.int_length
MODE = args.mode
DATETIME = args.datetime

Pe = np.round(V0_SYS*2*PARTICLE_RADIUS_MEAN/DR,2)
phi = np.round(np.pi*(N_PARTICLES_A*PARTICLE_RADIUS_A**2+N_PARTICLES_B*PARTICLE_RADIUS_B**2)/(BOX_SIZE_X*BOX_SIZE_Y),2)
r_fraction = PARTICLE_RADIUS_B/PARTICLE_RADIUS_A

MAX_DIAMETER = INT_LENGTH * np.max(SIGMA)

# Independent cell counts for X and Y
N_CELLS_X = int(np.floor(BOX_SIZE_X / MAX_DIAMETER))
N_CELLS_Y = int(np.floor(BOX_SIZE_Y / MAX_DIAMETER))
CELL_SIZE_X = BOX_SIZE_X / N_CELLS_X
CELL_SIZE_Y = BOX_SIZE_Y / N_CELLS_Y

DT = args.dt
SAVE_INTERVAL = 50
N_STEPS = args.steps

if EPSILON[0,1] == EPSILON[1,0]:
    FILE_NAME = os.path.join("Data","active_ri",f"{DATETIME}_N-{N_PARTICLES_A}-{N_PARTICLES_B}_Pe-{Pe}_phi-{phi}_r-{r_fraction}_Dr-{DR}_De-{DE}_AA-{EPSILON[0,0]}_BB-{EPSILON[1,1]}_AB-{EPSILON[0,1]}_BS-{BOX_SIZE_X}x{BOX_SIZE_Y}_DT-{DT}_NS-{N_STEPS}.npz")
else:
    FILE_NAME = os.path.join("Data","active_nri",f"{DATETIME}_N-{N_PARTICLES_A}-{N_PARTICLES_B}_Pe-{Pe}_phi-{phi}_r-{r_fraction}_Dr-{DR}_De-{DE}_AA-{EPSILON[0,0]}_BB-{EPSILON[1,1]}_AB-{EPSILON[0,1]}_BA-{EPSILON[1,0]}_BS-{BOX_SIZE_X}x{BOX_SIZE_Y}_DT-{DT}_NS-{N_STEPS}.npz")

def initialize_particles(n_particles_A, n_particles_B, box_size):
    np.random.seed(49023)
    all_types = np.concatenate((np.full(n_particles_A, 1.0), np.full(n_particles_B, 2.0)))
    np.random.shuffle(all_types)

    particle_array = np.zeros((N_PARTICLES, 8), dtype=np.float64)
    D = 2 * PARTICLE_RADIUS_A * 1.01
    
    # Grid initialization
    nx = int(np.floor(box_size[0] / D))
    ny = int(np.ceil(N_PARTICLES / nx))
    dx = box_size[0] / nx
    dy = D * np.sqrt(3) / 2
    x_offset = D / 2
    
    # 1. Generate random unit vectors
    temp_angles = 2 * np.pi * np.random.rand(N_PARTICLES)
    v_x = np.cos(temp_angles)
    v_y = np.sin(temp_angles)
    
    # 2. Shift vectors to ensure the sum is zero (Zero Momentum)
    # Calculate the mean velocity (center of mass velocity)
    v_mean_x = np.mean(v_x)
    v_mean_y = np.mean(v_y)
    
    # Subtract the mean from every particle
    v_x -= v_mean_x
    v_y -= v_mean_y
    
    # 3. Re-normalize to ensure every particle has speed 1 (unit vector)
    # After shifting, the lengths are no longer 1. We fix this to keep speeds uniform.
    for i in range(N_PARTICLES):
        mag = np.sqrt(v_x[i]**2 + v_y[i]**2)
        # Calculate the final balanced angle
        particle_array[i, 2] = np.arctan2(v_y[i] / mag, v_x[i] / mag)

    # Position and Type assignment
    cont = 0
    for j in range(ny):
        current_offset = (j % 2) * x_offset
        for i in range(nx):
            if cont < N_PARTICLES:
                particle_array[cont, 0] = dx * (i + 0.5) + current_offset
                particle_array[cont, 1] = dy * (j + 0.5) 
                # Angle (particle_array[cont, 2]) is already set above
                particle_array[cont, 3] = all_types[cont]
                cont += 1
    return particle_array

def update_cell_lists(particles, n_cells_x, n_cells_y, box_size):
    """
    Organizes particles into a Linked-List Cell structure.
    Returns:
        head: Array where head[cell_index] is the index of the first particle in that cell.
        next_p: Array where next_p[particle_index] is the index of the next particle in the same cell.
    """
    n_particles = particles.shape[0]
    # Total number of cells in the grid
    n_total_cells = n_cells_x * n_cells_y
    
    # Initialize head array with -1 (meaning the cell is empty)
    head = np.full(n_total_cells, -1, dtype=np.int32)
    # Initialize next_p array (one slot per particle)
    next_p = np.zeros(n_particles, dtype=np.int32)
    
    for i in range(n_particles):
        # Calculate which cell the particle is in
        cx = int(particles[i, 0] / (box_size[0] / n_cells_x))
        cy = int(particles[i, 1] / (box_size[1] / n_cells_y))
        
        # Safety clip to stay within bounds
        cx = max(0, min(cx, n_cells_x - 1))
        cy = max(0, min(cy, n_cells_y - 1))
        
        # Convert 2D cell coordinates to a 1D index
        cell_idx = cx * n_cells_y + cy
        
        # The Linked-List "Insert" logic:
        # 1. This particle points to whatever was previously at the 'head' of the cell
        next_p[i] = head[cell_idx]
        # 2. This particle becomes the new 'head' of the cell
        head[cell_idx] = i
        
    return head, next_p

if __name__ == "__main__":
    
    # --- Initialization (Reuse your logic from the .py file) ---
    # Note: Use args.n_a, args.v0, etc. instead of sys.argv
    particle_array = initialize_particles(args.n_a, args.n_b, BOX_SIZE) 
    all_states = []
    
    # Pre-calculate constants for the loop
    sq_dt_dr = np.sqrt(2 * args.dr * args.dt)
    sq_dt_de = np.sqrt(2 * args.de * args.dt)

    for step in range(args.steps):
        # 1. Update Cell Lists
        head, next_p = update_cell_lists(particle_array, N_CELLS_X, N_CELLS_Y, BOX_SIZE)
        
        # 2. Compute Forces in Cython (Parallelized)
        forces = abp_engine.calculate_forces_cython(
            particle_array, head, next_p, BOX_SIZE, SIGMA, EPSILON, 
            N_CELLS_X, N_CELLS_Y, MODE, INT_LENGTH
        )
        
        # 3. Integration Step (Euler-Maruyama)
        # Update orientation (theta) with rotational diffusion
        particle_array[:, 2] += sq_dt_dr * np.random.randn(N_PARTICLES)
        
        # Calculate self-propulsion velocity components
        v_prop_x = args.v0 * np.cos(particle_array[:, 2])
        v_prop_y = args.v0 * np.sin(particle_array[:, 2])
        
        # Update positions: r(t+dt) = r(t) + [v_prop + force] * dt + noise
        noise = sq_dt_de * np.random.randn(N_PARTICLES, 2)
        particle_array[:, 0] += (v_prop_x + forces[:, 0]) * args.dt + noise[:, 0]
        particle_array[:, 1] += (v_prop_y + forces[:, 1]) * args.dt + noise[:, 1]
        
        # 4. Apply Periodic Boundary Conditions (PBC)
        particle_array[:, 0] %= BOX_SIZE[0]
        particle_array[:, 1] %= BOX_SIZE[1]
        particle_array[:, 2] %= (2 * np.pi)

        # 5. Saving Logic
        if step % SAVE_INTERVAL == 0:
            all_states.append(particle_array.copy())
            # Progress bar for Slurm .log files
            if step % 500 == 0:
                sys.stdout.write(f"\rProgress: {step/N_STEPS * 100:.2f}%")
                sys.stdout.flush()

    # Save final compressed file
    np.savez_compressed(FILE_NAME, states=np.array(all_states), **vars(args))
    sys.stdout.write(f"\nSimulation complete. Saved to {FILE_NAME}")