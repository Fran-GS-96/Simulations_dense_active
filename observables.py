import numpy as np
import sys

# --- Load the simulation data ---
def load_simulation_data(filename):
    try:
        with np.load(filename) as data:
            all_states = data['states']
            V=data['v0']
            r_a=data['r_a']
            r_b=data['r_b']
            # peclet = data['peclet']
            # packing_fraction = data['packing_fraction']
            # r_fraction = data['r_fraction']
            n_A = data['n_a']
            n_B = data['n_b']
            DR = data['dr']
            DE = data['de']
            aa = data['aa']
            bb = data['bb']
            ab = data['ab']
            ba = data['ba']
            epsilon = np.array([[aa,ab],[ba,bb]])
            bx = data['box_x']
            by = data['box_y']
            box_size = np.array([bx,by]) # This is now [Lx, Ly]
            peclet = np.round(V*(r_a+r_b)/DR,2)
            packing_fraction = np.round(np.pi*(n_A*r_a**2+n_B*r_b**2)/(bx*by),2)
            r_fraction = r_b/r_a
            
            all_types = all_states[0, :, 3]
            all_positions = all_states[:, :, 0:2]
            all_orientations = all_states[:, :, 2]
            all_strengths = all_states[:, :, 6]
            all_strengths_orientations = all_states[:, :, 7]
            
            print("Simulation data loaded successfully.")
            return all_positions, all_orientations, all_types, all_strengths, all_strengths_orientations, box_size, V, r_a, r_b, peclet, packing_fraction, r_fraction, n_A, n_B, DR, DE, epsilon
            
    except FileNotFoundError:
        print(f"Error: The file '{filename}' was not found.")
        sys.exit()