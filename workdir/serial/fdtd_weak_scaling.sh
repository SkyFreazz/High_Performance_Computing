#!/bin/bash -l
#SBATCH --job-name="MPI Weak Scaling"
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --partition=hmem

module --force purge
module load releases/2021b
module load Info0939Tools

PROJECT_DIR="${HOME}/hpc"
EXEC_DIR="${PROJECT_DIR}/bin"
SLURM_SUBMIT_DIR="${PROJECT_DIR}/workdir/vtk"

numCpuCores=$SLURM_CPUS_ON_NODE
startDir=$(pwd)

executable="${EXEC_DIR}/fdtd"
problem_id=2

BASE_NX=200
BASE_NY=200
BASE_NZ=200

echo "Weak Scaling Experiment"
echo "-----------------------"
echo "Base Problem Size: ${BASE_NX} x ${BASE_NY} x ${BASE_NZ}"

export SLURM_DISTRIBUTION=block:block

for binding in close spread;
do
  export OMP_PROC_BIND=${binding}
  numRanks=$SLURM_JOB_NUM_NODES

  while [[ $numRanks -le $((numCpuCores * SLURM_JOB_NUM_NODES)) ]];
  do
    export OMP_NUM_THREADS=1

    
    if [[ ${binding} == "spread" ]]; then
      srunBind=$(seq -s ',' 0 $((numCpuCores / (numRanks / SLURM_JOB_NUM_NODES))) $((numCpuCores - 1)))
    else
      srunBind=$(seq -s ',' 0 $((numRanks / SLURM_JOB_NUM_NODES - 1)))
    fi
    
    scale_factor=$(echo "sqrt($numRanks)" | bc -l)
    current_nx=$(echo "$BASE_NX * $scale_factor" | bc -l)
    current_ny=$(echo "$BASE_NY * $scale_factor" | bc -l)
    current_nz=$(echo "$BASE_NZ * $scale_factor" | bc -l)
    current_nx=${current_nx%.*}
    current_ny=${current_ny%.*}
    current_nz=${current_nz%.*}
    current_nx=$(( current_nx + (current_nx % 2) ))
    current_ny=$(( current_ny + (current_ny % 2) ))
    current_nz=$(( current_nz + (current_nz % 2) ))

    workDir="weak_mpi_${binding}_${SLURM_JOB_NUM_NODES}nodes_${numRanks}"
    output="${numRanks}ranks.out"
    mkdir -p ${workDir}

    echo "[$(date +'%H:%M:%S')] Binding=${binding}, Ranks=${numRanks}, Grid=${current_nx}x${current_ny}x${current_nz}"

    start_time=$(date +%s.%N)
    cd ${workDir}
    srun --nodes=$SLURM_JOB_NUM_NODES \
         --ntasks=${numRanks} \
         --cpu-bind="map_cpu:${srunBind}" \
         ${executable} ${problem_id} ${current_nx} ${current_ny} ${current_nz} > ${output}
         
    cd ${startDir}
    end_time=$(date +%s.%N)
    elapsed=$(printf "%.6f" "$(echo "$end_time - $start_time" | bc)")

    echo "[$(date +"%d-%m-%Y %H:%M:%S")] Done in ${elapsed} secs"
    echo

    (( numRanks *= 2 ))
  done
done

echo "End time:" $(date +"%d-%m-%Y %H:%M:%S")