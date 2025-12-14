#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>

#if defined(_OPENMP)
#include <omp.h>
#define GET_TIME() (omp_get_wtime()) // wall time
#else
#define GET_TIME() ((double)clock() / CLOCKS_PER_SEC) // cpu time
#endif

struct data {
  const char *name;
  int nx, ny;
  double dx, dy;
  float *values;
};

#define GET(data, i, j) ((data)->values[(data)->nx * (j) + (i)])
#define SET(data, i, j, val) ((data)->values[(data)->nx * (j) + (i)] = (val))

__global__ void update_hx_kernel(data* old_hx, data* new_hx, const data* ez, double chy)
{
  int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int g_idx_top = g_idx + ez->nx; // index of the cell above in ez
  int ncells = old_hx->nx * old_hx->ny;
  int j_idx = g_idx / old_hx->nx;
  int i_idx = g_idx % old_hx->nx;

  if (g_idx >= ncells || j_idx >= old_hx->ny || j_idx < 0 || i_idx < 0 || i_idx >= old_hx->nx) return;
  new_hx->values[g_idx] = old_hx->values[g_idx] - chy * (ez->values[g_idx_top] - ez->values[g_idx]);

  old_hx->values[g_idx] = new_hx->values[g_idx];

}

__global__ void update_hy_kernel(data* old_hy, data* new_hy, const data* ez, double chx)
{
  int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int ncells = old_hy->nx * old_hy->ny;
  int j_idx = g_idx / old_hy->nx;
  int i_idx = g_idx % old_hy->nx;
  int ez_idx = ez->nx * j_idx + i_idx; // index of the corresponding ez cell

  if (g_idx >= ncells || j_idx >= old_hy->ny || j_idx < 0 || i_idx < 0 || i_idx >= old_hy->nx) return;
  new_hy->values[g_idx] = old_hy->values[g_idx] + chx * (ez->values[ez_idx + 1] - ez->values[ez_idx]);

  old_hy->values[g_idx] = new_hy->values[g_idx];

}

__global__ void update_ez_kernel(data* old_ez, data* new_ez, const data* hx, const data* hy,
                                 double cex, double cey)
{
  int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int g_idx_down = g_idx - hx->nx; // index of the cell above in ez
  int ncells = old_ez->nx * old_ez->ny;
  int i_idx = g_idx % old_ez->nx;
  int j_idx = g_idx / old_ez->nx;
  int hy_idx = hy->nx * j_idx + i_idx; // index of the corresponding hy cell

  if (g_idx >= ncells || j_idx < 1 || j_idx >= old_ez->ny - 1 || i_idx < 1 || i_idx >= old_ez->nx - 1) return;

  new_ez->values[g_idx] = old_ez->values[g_idx] +
                         cex * (hy->values[hy_idx] - hy->values[hy_idx - 1]) -
                         cey * (hx->values[g_idx] - hx->values[g_idx_down]);

  old_ez->values[g_idx] = new_ez->values[g_idx];

}

__global__ void add_source(data* ez, float val)
{
  int idx = ez->nx * (ez->ny / 2) + (ez->nx / 2);
  ez->values[idx] = val;
}

int init_data(struct data *data_h, struct data **data_d, const char *name, int nx, int ny, double dx,
              double dy, float val)
{
  data_h->name = name;
  data_h->nx = nx;
  data_h->ny = ny;
  data_h->dx = dx;
  data_h->dy = dy;
  data_h->values = (float *)malloc(nx * ny * sizeof(float));
  if(!data_h->values) {
    printf("Error: Could not allocate data\n");
    return 1;
  }
  for(int i = 0; i < nx * ny; i++) data_h->values[i] = val;

  struct data *devmat;
  cudaMalloc(&devmat, sizeof(data));
  float* devdata;
  const size_t num_elems = data_h->nx * data_h->ny;
  cudaMalloc((void**)&devdata, num_elems * sizeof(float));
  cudaMemcpy(devdata, data_h->values, num_elems * sizeof(float), cudaMemcpyHostToDevice);
  struct data temp = *data_h;
  temp.values = devdata;
  cudaMemcpy(devmat, &temp, sizeof(data), cudaMemcpyHostToDevice);
  *data_d = devmat;

  return 0;
}

void free_data(struct data *data) { 
  free(data->values); 
}

void free_data_gpu(struct data *dev_struct){
  if (!dev_struct) return;

  struct data tmp;
  cudaError_t err = cudaMemcpy(&tmp, dev_struct, sizeof(tmp), cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) {
    fprintf(stderr, "free_data_gpu: cudaMemcpy(DeviceToHost) failed: %s\n",
            cudaGetErrorString(err));
    return;
  }

  if (tmp.values) {
    err = cudaFree(tmp.values);
    if (err != cudaSuccess) {
      fprintf(stderr, "free_data_gpu: cudaFree(values) failed: %s\n",
              cudaGetErrorString(err));
      // continue attempting to free the struct anyway
    }
  }

  err = cudaFree(dev_struct);
  if (err != cudaSuccess) {
    fprintf(stderr, "free_data_gpu: cudaFree(dev_struct) failed: %s\n",
            cudaGetErrorString(err));
  }
}

int write_data_vtk(struct data *data, int step, int rank)
{
  char out[512];
  if(strlen(data->name) > 256) {
    printf("Error: data name too long for output VTK file\n");
    return 1;
  }
  sprintf(out, "%s_rank%d_%d.vti", data->name, rank, step);

  FILE *fp = fopen(out, "wb");
  if(!fp) {
    printf("Error: Could not open output VTK file '%s'\n", out);
    return 1;
  }

  uint64_t num_points = data->nx * data->ny;
  uint64_t num_bytes = num_points * sizeof(float);

  fprintf(fp, "<?xml version=\"1.0\"?>\n"
              "<VTKFile"
              " type=\"ImageData\""
              " version=\"1.0\""
              " byte_order=\"LittleEndian\""
              " header_type=\"UInt64\""
              ">\n"
              "  <ImageData"
              " WholeExtent=\"0 %d 0 %d 0 %d\""
              " Spacing=\"%lf %lf %lf\""
              " Origin=\"%lf %lf %lf\""
              ">\n"
              "    <Piece Extent=\"0 %d 0 %d 0 %d\">\n"
              "      <PointData Scalars=\"scalar_data\">\n"
              "        <DataArray"
              " type=\"Float32\""
              " Name=\"%s\""
              " format=\"appended\""
              " offset=\"0\""
              ">\n"
              "        </DataArray>\n"
              "      </PointData>\n"
              "    </Piece>\n"
              "  </ImageData>\n"
              "  <AppendedData encoding=\"raw\">\n_",
          data->nx - 1, data->ny - 1, 0,
          data->dx, data->dy, 0.,
          0., 0., 0.,
          data->nx - 1, data->ny - 1, 0,
          data->name);

  fwrite(&num_bytes, sizeof(uint64_t), 1, fp);
  fwrite(data->values, sizeof(float), num_points, fp);

  fprintf(fp, "  </AppendedData>\n"
              "</VTKFile>\n");

  fclose(fp);

  return 0;
}

int write_manifest_vtk(const char *name, double dt, int nt, int sampling_rate,
                       int numranks)
{
  char out[512];
  if(strlen(name) > 256) {
    printf("Error: name too long for Paraview manifest file\n");
    return 1;
  }
  sprintf(out, "%s.pvd", name);

  FILE *fp = fopen(out, "wb");
  if(!fp) {
    printf("Error: Could not open output VTK manifest file '%s'\n", out);
    return 1;
  }

  fprintf(fp, "<VTKFile"
              " type=\"Collection\""
              " version=\"0.1\""
              " byte_order=\"LittleEndian\">\n"
              "  <Collection>\n");

  for(int n = 0; n < nt; n++) {
    if(sampling_rate && !(n % sampling_rate)) {
      double t = n * dt;
      for(int rank = 0; rank < numranks; rank++) {
        fprintf(fp, "    <DataSet"
                    " timestep=\"%g\""
                    " part=\"%d\""
                    " file='%s_rank%d_%d.vti'/>\n",
                t, rank, name, rank, n);
      }
    }
  }

  fprintf(fp, "  </Collection>\n"
              "</VTKFile>\n");
  fclose(fp);
  return 0;
}

int main(int argc, char **argv)
{
  if(argc != 2) {
    printf("Usage: %s problem_id\n", argv[0]);
    return 1;
  }

  double dx = 1., dy = 1., dt = 1.;
  int nx = 1, ny = 1, nt = 1, sampling_rate = 1;

  double eps = 8.854187817e-12;
  double mu = 1.2566370614359173e-06;

  int problem_id = atoi(argv[1]);
  switch(problem_id) {
  case 1: // small size problem
    dx = dy = (3.e8 / 2.4e9) / 20.; // wavelength / 20
    nx = ny = 100;
    dt = 0.5 / (3.e8 * sqrt(1. / (dx * dx) + 1. / (dy * dy))); // cfl / 2
    nt = 500;
    sampling_rate = 5; // save 1 step out of 5
    break;
  case 2: // larger size problem, usable for initial scaling tests
    dx = dy = (3.e8 / 2.4e9) / 40.; // wavelength / 40
    nx = ny = 5000;
    dt = 0.5 / (3.e8 * sqrt(1. / (dx * dx) + 1. / (dy * dy))); // cfl / 2
    nt = 500;
    sampling_rate = 5; // don't save results
    break;
  default:
    printf("Error: unknown problem id %d\n", problem_id);
    return 1;
  }

  const int ncells = nx * ny;
  const int num_threads = 256;

  const int num_blocks_hx = ((nx * (ny - 1)) + num_threads - 1) / num_threads;
  const int num_blocks_hy = (((nx - 1) * ny) + num_threads - 1) / num_threads;
  const int num_blocks_ez = (ncells + num_threads - 1) / num_threads;

  printf("Solving problem %d:\n", problem_id);
  printf(" - space %gm x %gm (dx=%g, dy=%g; nx=%d, ny=%d)\n",
         dx * nx, dy * ny, dx, dy, nx, ny);
  printf(" - time %gs (dt=%g, nt=%d)\n", dt * nt, dt, nt);

  struct data ez_h, hx_h, hy_h, old_ez_h, old_hx_h, old_hy_h;
  struct data *ez_d, *hx_d, *hy_d, *old_ez_d, *old_hx_d, *old_hy_d;

  if(init_data(&ez_h, &ez_d, "ez", nx, ny, dx, dy, 0.) ||
     init_data(&hx_h, &hx_d, "hx", nx, ny - 1, dx, dy, 0.) ||
     init_data(&hy_h, &hy_d, "hy", nx - 1, ny, dx, dy, 0.) ||
     init_data(&old_ez_h, &old_ez_d, "old_ez", nx, ny, dx, dy, 0.) ||
     init_data(&old_hx_h, &old_hx_d, "old_hx", nx, ny - 1, dx, dy, 0.) ||
     init_data(&old_hy_h, &old_hy_d, "old_hy", nx - 1, ny, dx, dy, 0.)) {
    printf("Error: could not allocate data\n");
    return 1;
  }

  double start = GET_TIME();

  for(int n = 0; n < nt; n++) {
    if(n && (n % (nt / 10)) == 0) {
      double time_sofar = GET_TIME() - start;
      double eta = (nt - n) * time_sofar / n;
      printf("Computing time step %d/%d (ETA: %g seconds)     \r", n, nt, eta);
      fflush(stdout);
    }

    // update hx and hy
    double chy = dt / (dy * mu);
    update_hx_kernel<<<num_blocks_hx, num_threads>>>(old_hx_d, hx_d, ez_d, chy);

    double chx = dt / (dx * mu);
    update_hy_kernel<<<num_blocks_hy, num_threads>>>(old_hy_d, hy_d, ez_d, chx);

    // ensure hx and hy are updated before updating ez
    cudaDeviceSynchronize();

    // update ez
    double cex = dt / (dx * eps), cey = dt / (dy * eps);
    update_ez_kernel<<<num_blocks_ez, num_threads>>>(old_ez_d, ez_d, hx_d, hy_d, cex, cey);

    // impose source
    double t = n * dt;
    switch(problem_id) {
    case 1:
    case 2:
      // sinusoidal excitation at 2.4 GHz in the middle of the domain
      add_source<<<1,1>>>(ez_d, sin(2. * M_PI * 2.4e9 * t));
      add_source<<<1,1>>>(old_ez_d, sin(2. * M_PI * 2.4e9 * t));
      break;
    default:
      printf("Error: unknown source\n");
      break;
    }

    // output step data in VTK format
    if(sampling_rate && !(n % sampling_rate)) {
      struct data devcopy;
      cudaMemcpy(&devcopy, ez_d, sizeof(devcopy), cudaMemcpyDeviceToHost);
      cudaMemcpy(ez_h.values, devcopy.values, (size_t)nx * ny * sizeof(float), cudaMemcpyDeviceToHost);
      write_data_vtk(&ez_h, n, 0);
      // write_data_vtk(&hx, n, 0);
      // write_data_vtk(&hy, n, 0);
    }
  }

  // write VTK manifest, linking to individual step data files
  write_manifest_vtk("ez", dt, nt, sampling_rate, 1);
  // write_manifest_vtk("hx", dt, nt, sampling_rate, 1);
  // write_manifest_vtk("hy", dt, nt, sampling_rate, 1);

  double time = GET_TIME() - start;
  printf("\nDone: %g seconds (%g MUpdates/s)\n", time,
         1.e-6 * (double)nx * (double)ny * (double)nt / time);

  
  free_data(&ez_h);
  free_data(&hx_h);
  free_data(&hy_h);
  free_data(&old_ez_h);
  free_data(&old_hx_h);
  free_data(&old_hy_h);
  free_data_gpu(ez_d);
  free_data_gpu(hx_d);
  free_data_gpu(hy_d);
  free_data_gpu(old_ez_d);
  free_data_gpu(old_hx_d);
  free_data_gpu(old_hy_d);

  return 0;
}