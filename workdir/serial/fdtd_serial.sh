#!/bin/bash
#SBATCH --job-name="fdtd serial"
#SBATCH --exclusive
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --time=60:00
#SBATCH --output=fdtd_serial_%j.out
#SBATCH --mem=0G
#SBATCH --partition=hmem

# define some variables
PROJECT_DIR="${HOME}/hpc"
EXEC_DIR="${PROJECT_DIR}/bin"
SLURM_SUBMIT_DIR="${PROJECT_DIR}/workdir/vtk"

# move to the directory from which we submitted the job
cd ${SLURM_SUBMIT_DIR}

# run the simulation
srun ${EXEC_DIR}/fdtd 1

