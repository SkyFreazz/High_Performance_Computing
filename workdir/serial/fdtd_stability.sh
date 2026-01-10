#!/bin/bash -l
#SBATCH --job-name="FDTD_Stability"
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --partition=hmem

module --force purge
module load releases/2021b
module load Info0939Tools

startDir=$(pwd)

PROJECT_DIR="${HOME}/hpc"
EXEC_DIR="${PROJECT_DIR}/bin"
SLURM_SUBMIT_DIR="${PROJECT_DIR}/workdir/vtk"

executable="${EXEC_DIR}/fdtd"
if [ ! -x "${executable}" ]; then
  echo "Executable not found or not executable: ${executable}" >&2
  exit 1
fi

problem_id=1

# iterate using seq so we can handle floating steps reliably
for BASE_DT_FRAC in $(seq -f "%.1f" 0.1 0.1 1.5); do
  safe_frac=${BASE_DT_FRAC//./_}
  workDir="fdtd_stability_${safe_frac}"
  output="${safe_frac}_dt_factor.out"
  mkdir -p "${workDir}"

  start_time=$(date +%s.%N)
  cd "${workDir}"
  "${executable}" "${problem_id}" 200 200 "${BASE_DT_FRAC}" > "${output}"
  cd "${startDir}"
  end_time=$(date +%s.%N)
  elapsed=$(printf "%.6f" "$(echo "$end_time - $start_time" | bc)")

  echo "[$(date +"%d-%m-%Y %H:%M:%S")] Done in ${elapsed} secs"
  echo
done