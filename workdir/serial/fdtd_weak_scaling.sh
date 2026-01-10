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

BASE_NX=5000
BASE_NY=5000

echo "Weak Scaling Experiment (OpenMP)"
echo "--------------------------------"
echo "Base Problem Size: ${BASE_NX} x ${BASE_NY}"

for binding in close spread;
do
  export OMP_PROC_BIND=${binding}
  numThreads=1

  while [[ $numThreads -le $numCpuCores ]];
  do
    export OMP_NUM_THREADS=${numThreads}

    scale_factor=$(echo "sqrt($numThreads)" | bc -l)
    
    float_nx=$(echo "$BASE_NX * $scale_factor" | bc -l)
    float_ny=$(echo "$BASE_NY * $scale_factor" | bc -l)
    
    current_nx=$(printf "%.0f" $float_nx)
    current_ny=$(printf "%.0f" $float_ny)

    workDir="weak_openmp_${binding}_${numThreads}"
    output="${numThreads}threads.out"
    mkdir -p ${workDir}

    echo "[$(date +'%H:%M:%S')] Binding=${binding}, Threads=${numThreads}, Grid=${current_nx}x${current_ny}"

    start_time=$(date +%s.%N)
    cd ${workDir}
    ${executable} ${problem_id} ${current_nx} ${current_ny} > ${output}
    cd ${startDir}
    end_time=$(date +%s.%N)
    elapsed=$(printf "%.6f" "$(echo "$end_time - $start_time" | bc)")

    echo "[$(date +"%d-%m-%Y %H:%M:%S")] Done in ${elapsed} secs"
    echo
    
    (( numThreads *= 2 ))
  done
done