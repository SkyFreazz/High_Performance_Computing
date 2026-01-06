#!/bin/bash -l
#SBATCH --job-name="MPI scaling"
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --partition=hmem

module  --force purge
module load releases/2021b
module load Info0939Tools

PROJECT_DIR="${HOME}/hpc"
EXEC_DIR="${PROJECT_DIR}/bin"
SLURM_SUBMIT_DIR="${PROJECT_DIR}/workdir/vtk"

numCpuCores=$SLURM_CPUS_ON_NODE
startDir=$(pwd)

executable="${EXEC_DIR}/fdtd"
problem_id=2

echo "Job info"
echo "--------"
echo
echo "    Job ID:" $SLURM_JOB_ID
echo " Node list:" $SLURM_JOB_NODELIST
echo "Start time:" $(date +"%d-%m-%Y %H:%M:%S")
echo

echo "Scaling experiment"
echo "------------------"
echo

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

    workDir="strong_mpi_${binding}_${SLURM_JOB_NUM_NODES}nodes_${numRanks}"
    output="${numRanks}ranks.out"
    mkdir -p ${workDir}

    echo "[$(date +"%d-%m-%Y %H:%M:%S")] Running with binding=${binding}, numranks=${numRanks}, workdir=${workDir}"

    start_time=$(date +%s.%N)
    cd ${workDir}
    srun --nodes=$SLURM_JOB_NUM_NODES     \
         --ntasks=${numRanks}             \
         --cpu-bind="map_cpu:${srunBind}" \
         ${executable} ${problem_id} > ${output}
    cd ${startDir}
    end_time=$(date +%s.%N)
    elapsed=$(printf "%.6f" "$(echo "$end_time - $start_time" | bc)")

    echo "[$(date +"%d-%m-%Y %H:%M:%S")] Done in ${elapsed} secs"
    echo

    (( numRanks *= 2 ))
  done
done

echo "End time:" $(date +"%d-%m-%Y %H:%M:%S")