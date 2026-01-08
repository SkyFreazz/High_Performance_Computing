#!/bin/bash -l
#SBATCH --job-name="OpenMP scaling"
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

for binding in close spread;
do
  export OMP_PROC_BIND=${binding}

  numThreads=1

  while [[ $numThreads -le $numCpuCores ]];
  do
    export OMP_NUM_THREADS=${numThreads}

    workDir="strong_openmp_${binding}_${numThreads}"
    output="${numThreads}threads.out"
    mkdir -p ${workDir}

    echo "[$(date +"%d-%m-%Y %H:%M:%S")] Running with binding=${binding}, numthreads=${numThreads}, workdir=${workDir}"

    start_time=$(date +%s.%N)
    cd ${workDir}
    ${executable} ${problem_id} > ${output}
    cd ${startDir}
    end_time=$(date +%s.%N)
    elapsed=$(printf "%.6f" "$(echo "$end_time - $start_time" | bc)")

    echo "[$(date +"%d-%m-%Y %H:%M:%S")] Done in ${elapsed} secs"
    echo

    (( numThreads *= 2 ))
  done
done

echo "End time:" $(date +"%d-%m-%Y %H:%M:%S")