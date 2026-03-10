import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import time
from matplotlib.animation import FuncAnimation
plt.rcParams.update({'font.size': 10}) 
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

# --- Visualization Function ---
def create_animation_types(all_positions, all_orientations, all_strengths, all_strengths_orientations, all_types, PARTICLE_RADIUS_A, PARTICLE_RADIUS_B, BOX_SIZE, info_text):
    N_STEPS, N_PARTICLES, _ = all_positions.shape
    
    # Adjust figure size based on box aspect ratio
    Lx, Ly = BOX_SIZE[0], BOX_SIZE[1]
    FIG_HEIGHT = 6
    FIG_WIDTH = FIG_HEIGHT * (Lx / Ly)
    dpi = 200

    print(f"Generating animation for box {Lx}x{Ly}...")

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=dpi)
    overflow_p = 0
    ax.set_xlim(0-Lx*overflow_p, Lx*(1+overflow_p))
    ax.set_ylim(0-Ly*overflow_p, Ly*(1+overflow_p))
    ax.set_aspect('equal')
    aux_over = overflow_p/(1+2*overflow_p)
    ax.axhline(y = 0,xmin=aux_over,xmax=1-aux_over,color = 'black', linewidth = 0.5)
    ax.axhline(y = Ly,xmin=aux_over,xmax=1-aux_over,color = 'black', linewidth = 0.5)
    ax.axvline(x = 0,ymin=aux_over,ymax=1-aux_over,color = 'black', linewidth = 0.5)
    ax.axvline(x = Lx,ymin=aux_over,ymax=1-aux_over,color = 'black', linewidth = 0.5)
    
    # Title logic
    title_prefix = "NRI" if epsilon[0,1] != epsilon[1,0] else "RI"
    title_mode = "Active Brownian" if V != 0 else "Brownian"
    ax.set_title(f'{title_prefix} - {title_mode} Particle Simulation ({N_PARTICLES})')

    # Calculate marker sizes
    # We use the y-axis for the reference scaling
    s_ref = ((ax.get_window_extent().height / (Ly*(1+2*overflow_p)) * 72./fig.dpi) ** 2)
    s_A = s_ref * (PARTICLE_RADIUS_A * 2)**2 
    s_B = s_ref * (PARTICLE_RADIUS_B * 2)**2
    
    marker_sizes = np.where(all_types == 1, s_A, s_B)
    #particle_colors = np.where(all_types == 1, 'dodgerblue', 'orange')

    # --- HIGHLIGHT CENTRAL PARTICLE ---
    # 1. Define the geometric center of the box
    center_coords = np.array([Lx/2, Ly/2])
    
    # 2. Find which particle index is closest to that center at Frame 0
    # all_positions[0] is (N_particles, 2)
    distances = np.linalg.norm(all_positions[0] - center_coords, axis=1)
    central_particle_idx = np.argmin(distances)

    # 3. Create the color array. Use a string type to hold color names.
    # We use blue for Type 1 and orange for Type 2 as defaults.
    particle_colors = np.where(all_types == 1, 'dodgerblue', 'orange').astype('<U12')
    
    # 4. Permanently set the central particle's color to red in this array
    #particle_colors[central_particle_idx] = 'orange'

    sc = ax.scatter(
        all_positions[0, :, 0],
        all_positions[0, :, 1],
        s=marker_sizes,
        c=particle_colors,
        edgecolors='black',
        linewidths=0.5,
        zorder=3
    )

    # Initialize Force/Strength Quiver Plot
    initial_u_v = np.zeros(N_PARTICLES)
    quiver_plot_f = ax.quiver(
        all_positions[0, :, 0], all_positions[0, :, 1],
        initial_u_v, initial_u_v,
        color='black', 
        scale=1, scale_units='xy', 
        pivot='mid', width=0.0035,
        headwidth=3, headlength=5, headaxislength=4, 
        zorder=4 
    )

    ax.tick_params(axis='both', which='both', bottom=False, left=False, labelbottom=False, labelleft=False)
    
    # fig.text(0.05, 0.90, info_text, fontsize=10, verticalalignment='top', transform=fig.transFigure,
    #          bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='black'))
    # fig.text(0.5, 0.83, info_text, fontsize=8, verticalalignment='center',horizontalalignment='center', transform=fig.transFigure,
    #          bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='black'))
    fig.text(0.31, 0.83, info_text, fontsize=8, verticalalignment='center',horizontalalignment='center', transform=fig.transFigure,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='black'))

    def update(frame):
        if (frame % 10 == 0):
            sys.stdout.write(f'\rProgress: {frame / N_STEPS * 100:.1f}%')
            sys.stdout.flush()
        
        positions = all_positions[frame]
        strengths = all_strengths[frame]
        strengths_orientations = all_strengths_orientations[frame]

        sc.set_offsets(positions)
        
        # Update Force Arrows
        # Normalizing relative to PARTICLE_RADIUS_A for visual clarity
        if frame < 5*60:
            max_s = 1000
        else:    
            aux = np.percentile(all_strengths[5*60:],99.5)
            max_s = aux if aux > 0 else 1.0
        f_length_factor = 2 * strengths / max_s 
        u_f = f_length_factor * PARTICLE_RADIUS_A * np.cos(strengths_orientations)
        v_f = f_length_factor * PARTICLE_RADIUS_A * np.sin(strengths_orientations)
        
        quiver_plot_f.set_offsets(positions) 
        quiver_plot_f.set_UVC(u_f, v_f) 
        
        return sc, quiver_plot_f 

    anim = FuncAnimation(fig, update, frames=N_STEPS, blit=True)
    
    try:
        # Use hardware acceleration if available, fallback to standard ffmpeg
        anim.save(video_filename, writer='ffmpeg', fps=60, dpi=dpi,
                  extra_args=['-vcodec', 'h264_amf'])
    except Exception:
        anim.save(video_filename, writer='ffmpeg', fps=60, dpi=dpi)
    
    plt.close(fig)
    print(f"\nAnimation saved to {video_filename}")

if __name__ == "__main__":
    # Parameters from command line
    # V = float(sys.argv[1])
    # N1, N2 = float(sys.argv[2]), float(sys.argv[3])
    # dr, de = float(sys.argv[4]), float(sys.argv[5])
    # AA, BB, AB, BA = map(float, sys.argv[6:10])
    filename = str(sys.argv[1])
    video_filename = filename.replace(".npz",'.mp4')

    # Load data
    res = load_simulation_data(filename)
    all_pos, all_ori, all_types, all_str, all_str_ori, box_size, V, r_a, r_b, peclet, packing_fraction, r_fraction, n_A, n_B, DR, DE, epsilon = res
    # Calculate packing fraction for rectangular box
    # area_particles = (N1 * np.pi * R_A**2 + N2 * np.pi * R_B**2)
    # area_box = B_SIZE[0] * B_SIZE[1]
    # phi = np.round(area_particles / area_box, 2)
    
    info_text = (rf'$Pe = ${peclet}, $\phi =$ {packing_fraction} $r =$ {np.round(r_fraction,2)}, ' + '\n' +
                 rf'$D_r$ = {DR}, $D = ${DE}' + '\n' +
                 rf'$\epsilon_{{BB}}=${epsilon[1,1]}, $\epsilon_{{AB}}=${epsilon[0,1]}, $\epsilon_{{BA}}=${epsilon[1,0]}')
    
    create_animation_types(all_pos, all_ori, all_str, all_str_ori, all_types, r_a, r_b, box_size, info_text)