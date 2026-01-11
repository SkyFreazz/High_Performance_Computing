#!/bin/bash -l
#SBATCH --job-name="OpenMP Weak Scaling"
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --partition=hmem

module --force purge
module load releases/2021b
module load Info0939Tools

numCpuCores=$SLURM_CPUS_ON_NODE
startDir=$(pwd)

PROJECT_DIR="${HOME}/hpc"
EXEC_DIR="${PROJECT_DIR}/bin"
SLURM_SUBMIT_DIR="${PROJECT_DIR}/workdir/vtk"

executable="${EXEC_DIR}/fdtd"
problem_id=2

BASE_NX=150
BASE_NY=150
BASE_NZ=150

echo "Weak Scaling Experiment (OpenMP)"
echo "--------------------------------"
echo "Base Problem Size: ${BASE_NX} x ${BASE_NY} x ${BASE_NZ}"

for binding in close spread;
do
  export OMP_PROC_BIND=${binding}
  numThreads=1

  while [[ $numThreads -le $numCpuCores ]];
  do
    export OMP_NUM_THREADS=${numThreads}

    scale_factor=$(echo "sqrt($numThreads)" | bc -l)
    current_nx=$(echo "$BASE_NX * $scale_factor" | bc -l)
    current_ny=$(echo "$BASE_NY * $scale_factor" | bc -l)
    current_nz=$(echo "$BASE_NZ * $scale_factor" | bc -l)
    current_nx=${current_nx%.*}
    current_ny=${current_ny%.*}
    current_nz=${current_nz%.*}
    current_nx=$(( current_nx + (current_nx % 2) ))
    current_ny=$(( current_ny + (current_ny % 2) ))
    current_nz=$(( current_nz + (current_nz % 2) ))

    workDir="weak_openmp_${binding}_${numThreads}"
    output="${numThreads}threads.out"
    mkdir -p ${workDir}

    echo "[$(date +'%H:%M:%S')] Binding=${binding}, Threads=${numThreads}, Grid=${current_nx}x${current_ny}x${current_nz}"

    start_time=$(date +%s.%N)
    cd ${workDir}
    ${executable} ${problem_id} ${current_nx} ${current_ny} ${current_nz} > ${output}
    cd ${startDir}
    end_time=$(date +%s.%N)
    elapsed=$(printf "%.6f" "$(echo "$end_time - $start_time" | bc)")

    echo "[$(date +"%d-%m-%Y %H:%M:%S")] Done in ${elapsed} secs"
    echo
    
    (( numThreads *= 2 ))
  done
done