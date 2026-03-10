# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True
import numpy as np
cimport numpy as cnp
from libc.math cimport sqrt, cos, sin, floor, pow
from cython.parallel import prange

# Added 'nogil' so this can be called inside parallel loops
cdef inline double c_wca_force(double r, double sigma, double epsilon, double mode, double int_length) nogil:
    cdef double r_cut, inv_r_sigma, inv_r_sigma6, inv_r_sigma12
    if mode == 1.0:
        r_cut = int_length * sigma
        if r < r_cut:
            inv_r_sigma = sigma / r
            inv_r_sigma6 = pow(inv_r_sigma, 6)
            inv_r_sigma12 = inv_r_sigma6 * inv_r_sigma6
            return (48.0 * epsilon / sigma) * (inv_r_sigma12 * inv_r_sigma - 0.5 * inv_r_sigma6 * inv_r_sigma)
    # Add your Mode 2 logic here if needed
    if mode == 2:
        r_cut = 1.122462048 * sigma
        if r < r_cut:
            inv_r_sigma = sigma / r
            inv_r_sigma6 = inv_r_sigma**6
            inv_r_sigma12 = inv_r_sigma6**2
                
            # WCA repulsion (Fixed epsilon = 1.0)
            wca_rep = (48.0 * 1 / sigma) * (inv_r_sigma12 * inv_r_sigma - 0.5 * inv_r_sigma6 * inv_r_sigma)
        f_nr = 0.0
        r_cut = int_length * sigma
            
        if r < r_cut:
                # F = epsilon / r^2
            f_nr = epsilon / (r**2)
        return wca_rep + f_nr
    return 0.0

def calculate_forces_cython(
    double[:, :] particles, 
    int[:] head, 
    int[:] next_p, 
    double[:] box_size,
    double[:, :] sigma_mat, 
    double[:, :] epsilon_mat,
    int n_cells_x, int n_cells_y,
    double mode, double int_length):
    
    cdef int n_particles = particles.shape[0]
    cdef int i, j, cx, cy, nx, ny, dx, dy, target_cell
    
    # 1. DECLARE everything here
    cdef double rx, ry, dist, f_mag, sig, eps
    cdef double[:, :] forces = np.zeros((n_particles, 2))

    # 2. Parallel loop
    for i in prange(n_particles, nogil=True):
        # 3. INITIALIZE variables inside the loop.
        
        cx = <int>(particles[i, 0] / (box_size[0] / n_cells_x))
        cy = <int>(particles[i, 1] / (box_size[1] / n_cells_y))
        
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                nx = (cx + dx + n_cells_x) % n_cells_x
                ny = (cy + dy + n_cells_y) % n_cells_y
                target_cell = nx * n_cells_y + ny
                
                j = head[target_cell]
                while j != -1:
                    if i != j:
                        # Now assign the real values
                        rx = particles[j, 0] - particles[i, 0]
                        ry = particles[j, 1] - particles[i, 1]
                        
                        rx = rx - box_size[0] * floor(rx / box_size[0] + 0.5)
                        ry = ry - box_size[1] * floor(ry / box_size[1] + 0.5)
                        
                        dist = sqrt(rx*rx + ry*ry)
                        
                        if dist > 0 and dist < (int_length * 2.0):
                            sig = sigma_mat[<int>particles[i, 3]-1, <int>particles[j, 3]-1]
                            eps = epsilon_mat[<int>particles[i, 3]-1, <int>particles[j, 3]-1]
                            
                            f_mag = c_wca_force(dist, sig, eps, mode, int_length)
                            
                            forces[i, 0] -= f_mag * (rx / dist)
                            forces[i, 1] -= f_mag * (ry / dist)
                    j = next_p[j]
                    
    return np.asarray(forces)