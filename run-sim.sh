#!/bin/bash
#SBATCH --job-name=ABP_Sim
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%j.log

echo "####################################################"
echo "Running the simulation to generate data..."
echo "####################################################"

start_time=$(date +%s)

DATETIME=$(date +%Y%m%d-%H%M)

source venv_Active-Sims/Scripts/activate

python main_simulation.py \
    --v0 1 \
    --n_a 510 \
    --n_b 510 \
    --r_a 0.5 \
    --r_b 0.4 \
    --dr 0.01 \
    --de 0 \
    --aa 1 \
    --bb 1 \
    --ab 1.5\
    --ba 1.5 \
    --int_length 2.5\
    --dt 0.001 \
    --steps 1000000 \
    --box_x 30.5 \
    --box_y 30.5 \
    --dt 0.001 \
    --walls 0 \
    --mode 1 \
    --datetime $DATETIME 

# Record the end time and calculate the duration
end_time=$(date +%s)
duration=$((end_time - start_time))

echo "---"
echo "Animation pipeline completed successfully!"
echo "Total execution time: ${duration} seconds."
#echo "Video saved as $VIDEO_NAME"
