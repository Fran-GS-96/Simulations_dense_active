#!/bin/bash

# Exit immediately if a command exits with a non-zero status.
set -e

FILE_NAME="$1"

#FILE_NAME="${DATETIME}_${V}-BP_${Nparticles1}-${Nparticles2}_r-${radius1}-${radius2}_D-${de}_DR-${dr}_wcanri_AA-${AA}_BB-${BB}_${AB}-${BA}_walls-${walls}_BOXSIZE-${boxsize_x}x${boxsize_y}.npz"
#VIDEO_NAME="${DATETIME}_${V}-BP_${Nparticles1}-${Nparticles2}_r-${radius1}-${radius2}_D-${de}_DR-${dr}_wcanri_AA-${AA}_BB-${BB}_${AB}-${BA}_walls-${walls}_BOXSIZE-${boxsize_x}x${boxsize_y}.mp4"

# --- Hardware-accelerated video encoding ---
# Uncomment the line corresponding to your GPU to use it for video encoding.
# The default is CPU-based (libx264) and works on all systems.
 #GPU_ENCODER="libx264" # Default CPU-based encoder
# GPU_ENCODER="h264_nvenc" # For NVIDIA GPUs
GPU_ENCODER="h264_amf" # For AMD GPUs
# GPU_ENCODER="h264_qsv" # For Intel GPUs

# --- Activate the specific Python environment ---
#if [ -f "venv_ABP/bin/activate" ]; then
#    source venv_ABP/bin/activate
#elif [ -f "venv_ABP/Scripts/activate" ]; then
source venv_Active-Sims/Scripts/activate
#else
#    echo "Error: Virtual environment not found in 'venv_ABP/bin/' or 'venv_ABP/Scripts/'. Please check the path."
#    exit 1
#fi

# Record the start time
start_time=$(date +%s)

# --- Step 1: Create the animation frames from the saved data ---
echo "####################################################"
echo "Step 1: Generating animation frames from the data file..."
echo "####################################################"
python Create_animation_v5.1.2_.py $FILE_NAME

# --- Step 2: Clean up temporary files ---
echo "####################################################"
echo "Step 2: Deleting temporary animation frames folder..."
echo "####################################################"
rm -rf animation_frames

# Record the end time and calculate the duration
end_time=$(date +%s)
duration=$((end_time - start_time))

echo "---"
echo "Animation pipeline completed successfully!"
echo "Total execution time: ${duration} seconds."
#echo "Video saved as $VIDEO_NAME"
