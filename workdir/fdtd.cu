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
  int nx, ny, nz;
  double dx, dy, dz;
  float *values;
};

// Get 3D index (i, j, k) in a 1D tab: k * (nx*ny) + j * nx + i
#define IDX(i, j, k, nx, ny) ((k) * ((nx) * (ny)) + (j) * (nx) + (i))

// Get i, j, k of the 3D array
__device__ void get_ijk(int g_idx, int nx, int ny, int *i, int *j, int *k) {
    int stride_z = nx * ny;
    *k = g_idx / stride_z;
    int rem = g_idx % stride_z;
    *j = rem / nx;
    *i = rem % nx;
}


__global__ void update_hx_kernel(data* hx, const data* ey, const data* ez, double chy, double chz)
{
  int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int ncells = hx->nx * hx->ny * hx->nz;

  int i, j, k;
  get_ijk(g_idx, hx->nx, hx->ny, &i, &j, &k);

  int idx_ez_top = IDX(i, j+1, k, ez->nx, ez->ny);
  int idx_ez_cur = IDX(i, j, k, ez->nx, ez->ny);
  
  int idx_ey_front = IDX(i, j, k+1, ey->nx, ey->ny);
  int idx_ey_cur   = IDX(i, j, k, ey->nx, ey->ny);

  if (g_idx >= ncells || i < 0 || i >= hx->nx || j < 0 || j >= hx->ny || k < 0 || j >= hx->nz) return;
  int newValue = hx->values[g_idx] 
                  - chy * (ez->values[idx_ez_top] - ez->values[idx_ez_cur])
                  + chz * (ey->values[idx_ey_front] - ey->values[idx_ey_cur]);

  hx->values[g_idx] = newValue;

}

__global__ void update_hy_kernel(data* hy, const data* ex, const data* ez, double chx, double chz)
{
  int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int ncells = hy->nx * hy->ny * hy->nz;

  int i, j, k;
  get_ijk(g_idx, hy->nx, hy->ny, &i, &j, &k);

  int idx_ez_right = IDX(i+1, j, k, ez->nx, ez->ny);
  int idx_ez_cur = IDX(i, j, k, ez->nx, ez->ny);
  
  int idx_ex_front = IDX(i, j, k+1, ex->nx, ex->ny);
  int idx_ex_cur   = IDX(i, j, k, ex->nx, ex->ny);

  if (g_idx >= ncells || i < 0 || i >= hy->nx || j < 0  || j >= hy->ny || k < 0 || k >= hy->nz) return;
  int newValue = hy->values[g_idx] 
              + chx * (ez->values[idx_ez_right] - ez->values[idx_ez_cur])
              - chz * (ex->values[idx_ex_front] - ex->values[idx_ex_cur]);

  hy->values[g_idx] = newValue;

}

__global__ void update_hz_kernel(data* hz, const data* ex, const data* ey, double chx, double chy)
{
  int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int ncells = hz->nx * hz->ny * hz->nz;

  int i, j, k;
  get_ijk(g_idx, hz->nx, hz->ny, &i, &j, &k);

  int idx_ex_top = IDX(i, j+1, k, ex->nx, ex->ny);
  int idx_ex_cur = IDX(i, j, k, ex->nx, ex->ny);
  
  int idx_ey_right = IDX(i+1, j, k, ey->nx, ey->ny);
  int idx_ey_cur   = IDX(i, j, k, ey->nx, ey->ny);

  if (g_idx >= ncells || i < 0 || i >= hz->nx || j < 0  || j >= hz->ny || k < 0 || k >= hz->nz) return;
  int newValue = hz->values[g_idx] 
              + chy * (ex->values[idx_ex_top] - ex->values[idx_ex_cur])
              - chx * (ex->values[idx_ey_right] - ex->values[idx_ey_cur]);

  hz->values[g_idx] = newValue;

}

__global__ void update_ex_kernel(data* ex, const data* hy, const data* hz,
                                 double cey, double cez)
{
  int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int ncells = ex->nx * ex->ny * ex->nz;
  
  int i, j, k;
  get_ijk(g_idx, ex->nx, ex->ny, &i, &j, &k);
  
  int idx_hy_cur  = IDX(i, j, k, hy->nx, hy->ny);
  int idx_hy_back = IDX(i, j, k-1, hy->nx, hy->ny);

  int idx_hz_cur  = IDX(i, j, k, hz->nx, hz->ny);
  int idx_hz_bot  = IDX(i, j-1, k, hz->nx, hz->ny);

  if (g_idx >= ncells || i < 0 || i >= ex->nx - 1 || j < 1 || j >= ex->ny - 1 || k < 1 || k >= ex->nz - 1) return;

  int newValue = ex->values[g_idx] 
                  + cey * (hz->values[idx_hz_cur] - hz->values[idx_hz_bot])
                  - cez * (hy->values[idx_hy_cur] - hy->values[idx_hy_back]);

  ex->values[g_idx] = newValue;

}

__global__ void update_ey_kernel(data* ey, const data* hx, const data* hz,
                                 double cex, double cez)
{
  int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int ncells = ey->nx * ey->ny * ey->nz;
  
  int i, j, k;
  get_ijk(g_idx, ey->nx, ey->ny, &i, &j, &k);

  int idx_hx_cur  = IDX(i, j, k, hx->nx, hx->ny);
  int idx_hx_back  = IDX(i, j, k-1, hx->nx, hx->ny);
  
  int idx_hz_cur  = IDX(i, j, k, hz->nx, hz->ny);
  int idx_hz_left = IDX(i-1, j, k, hz->nx, hz->ny);

  if (g_idx >= ncells || i < 1 || i >= ey->nx - 1 || j < 0 || j >= ey->ny - 1 || k < 1 || k >= ey->nz - 1) return;

  int newValue = ey->values[g_idx] 
                  + cez * (hx->values[idx_hx_cur] - hx->values[idx_hx_back])
                  - cex * (hz->values[idx_hz_cur] - hz->values[idx_hz_left]);

  ey->values[g_idx] = newValue;

}


__global__ void update_ez_kernel(data* ez, const data* hx, const data* hy,
                                 double cex, double cey)
{
  int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int ncells = ez->nx * ez->ny * ez->nz;
 
  int i, j, k;
  get_ijk(g_idx, ez->nx, ez->ny, &i, &j, &k);
  
  int idx_hx_cur  = IDX(i, j, k, hx->nx, hx->ny);
  int idx_hx_bot  = IDX(i, j-1, k, hx->nx, hx->ny);

  int idx_hy_cur  = IDX(i, j, k, hy->nx, hy->ny);
  int idx_hy_left = IDX(i-1, j, k, hy->nx, hy->ny);

  if (g_idx >= ncells || i < 1 || i >= ez->nx - 1 || j < 1 || j >= ez->ny - 1 || k < 0 || k >= ez->nz - 1) return;

  int newValue = ez->values[g_idx] 
                  + cex * (hy->values[idx_hy_cur] - hy->values[idx_hy_left]) 
                  - cey * (hx->values[idx_hx_cur] - hx->values[idx_hx_bot]);

  ez->values[g_idx] = newValue;

}

__global__ void add_source(data* ez, float val)
{
  int idx = IDX(ez->nx/2, ez->ny/2, ez->nz/2, ez->nx, ez->ny);
  ez->values[idx] = val;
}

int init_data(struct data *data_h, struct data **data_d, const char *name, int nx, int ny, int nz, double dx,
              double dy, double dz, float val)
{
  data_h->name = name;
  data_h->nx = nx;
  data_h->ny = ny;
  data_h->nz = nz;
  data_h->dx = dx;
  data_h->dy = dy;
  data_h->dz = dz;
  data_h->values = (float *)malloc(nx * ny * nz * sizeof(float));
  if(!data_h->values) {
    printf("Error: Could not allocate data\n");
    return 1;
  }
  for(int i = 0; i < nx * ny * nz; i++) data_h->values[i] = val;

  struct data *devmat;
  cudaMalloc(&devmat, sizeof(data));
  float* devdata;
  const size_t num_elems = data_h->nx * data_h->ny * data_h->nz;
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

  uint64_t num_points = data->nx * data->ny * data->nz;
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
          data->nx - 1, data->ny - 1, data->nz - 1,
          data->dx, data->dy, data->dz,
          0., 0., 0.,
          data->nx - 1, data->ny - 1, data->nz - 1,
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

  double dx = 1., dy = 1., dz = 1., dt = 1.;
  int nx = 1, ny = 1, nz = 1, nt = 1, sampling_rate = 1;

  double eps = 8.854187817e-12;
  double mu = 1.2566370614359173e-06;

  int problem_id = atoi(argv[1]);
  switch(problem_id) {
  case 1: // small size problem
    dx = dy = dz = (3.e8 / 2.4e9) / 20.; // wavelength / 20
    nx = ny = nz = 100;
    dt = 0.5 / (3.e8 * sqrt(1. / (dx * dx) + 1. / (dy * dy))); // cfl / 2
    nt = 500;
    sampling_rate = 5; // save 1 step out of 5
    break;
  case 2: // larger size problem, usable for initial scaling tests
    dx = dy = dz = (3.e8 / 2.4e9) / 40.; // wavelength / 40
    nx = ny = nz = 300;
    dt = 0.5 / (3.e8 * sqrt(1. / (dx * dx) + 1. / (dy * dy))); // cfl / 2
    nt = 500;
    sampling_rate = 5; // don't save results
    break;
  default:
    printf("Error: unknown problem id %d\n", problem_id);
    return 1;
  }

  const int ncells = nx * ny * nz;
  const int num_threads = 256;

  const int num_blocks_hx = ((nx * (ny - 1) * (nz - 1)) + num_threads - 1) / num_threads;
  const int num_blocks_hy = (((nx - 1) * ny * (nz - 1)) + num_threads - 1) / num_threads;
  const int num_blocks_hz = (((nx - 1) * (ny - 1) * nz) + num_threads - 1) / num_threads;
  const int num_blocks_e = (ncells + num_threads - 1) / num_threads;

  printf("Solving problem %d:\n", problem_id);
  printf(" - space %gm x %gm x %gm (dx=%g, dy=%g, dz=%g; nx=%d, ny=%d, nz=%d)\n",
         dx * nx, dy * ny, dz * nz, dx, dy, dz, nx, ny, nz);
  printf(" - time %gs (dt=%g, nt=%d)\n", dt * nt, dt, nt);


  struct data ex_h, ey_h, ez_h, hx_h, hy_h, hz_h;
  struct data *ex_d, *ey_d, *ez_d, *hx_d, *hy_d, *hz_d;

  if(init_data(&ex_h, &ex_d, "ex", nx, ny, nz, dx, dy, dz, 0.) ||
     init_data(&ey_h, &ey_d, "ey", nx, ny, nz, dx, dy, dz, 0.) ||
     init_data(&ez_h, &ez_d, "ez", nx, ny, nz, dx, dy, dz, 0.) ||
     init_data(&hx_h, &hx_d, "hx", nx, ny - 1, nz - 1, dx, dy, dz, 0.) ||
     init_data(&hy_h, &hy_d, "hy", nx - 1, ny, nz - 1, dx, dy, dz, 0.) ||
     init_data(&hz_h, &hz_d, "hz", nx - 1, ny - 1, nz, dx, dy, dz, 0.)) {
    printf("Error: could not allocate data\n");
    return 1;
  }

  double start = GET_TIME();

  for(int n = 0; n < nt; n++) {
    if(n && (n % (nt / 10)) == 0) {
      double time_sofar = GET_TIME() - start;
      double eta = (nt - n) * time_sofar / n;
      //printf("Computing time step %d/%d (ETA: %g seconds)     \r", n, nt, eta);
      //fflush(stdout);
    }

    // update hx, hy and hz
    double chy = dt / (dy * mu);
    double chz = dt / (dz * mu);
    update_hx_kernel<<<num_blocks_hx, num_threads>>>(hx_d, ey_d, ez_d, chy, chz);

    double chx = dt / (dx * mu);
    update_hy_kernel<<<num_blocks_hy, num_threads>>>(hy_d, ex_d, ez_d, chx, chz);
    update_hz_kernel<<<num_blocks_hz, num_threads>>>(hz_d, ex_d, ey_d, chx, chy);

    // ensure hx and hy are updated before updating ez
    cudaDeviceSynchronize();

    // update ex, ey and ez
    double cex = dt / (dx * eps), cey = dt / (dy * eps), cez = dt / (dz * eps);
    update_ex_kernel<<<num_blocks_e, num_threads>>>(ex_d, hy_d, hz_d, cey, cez);
    update_ey_kernel<<<num_blocks_e, num_threads>>>(ey_d, hx_d, hz_d, cex, cez);
    update_ez_kernel<<<num_blocks_e, num_threads>>>(ez_d, hx_d, hy_d, cex, cey);

    // impose source
    double t = n * dt;
    switch(problem_id) {
    case 1:
    case 2:
      // sinusoidal excitation at 2.4 GHz in the middle of the domain
      add_source<<<1,1>>>(ez_d, sin(2. * M_PI * 2.4e9 * t));
      break;
    default:
      printf("Error: unknown source\n");
      break;
    }

    // output step data in VTK format
    if(sampling_rate && !(n % sampling_rate)) {
      struct data devcopy;
      cudaMemcpy(&devcopy, ex_d, sizeof(devcopy), cudaMemcpyDeviceToHost);
      cudaMemcpy(ex_h.values, devcopy.values, (size_t)nx * ny * nz *sizeof(float), cudaMemcpyDeviceToHost);
      write_data_vtk(&ex_h, n, 0);

      cudaMemcpy(&devcopy, ey_d, sizeof(devcopy), cudaMemcpyDeviceToHost);
      cudaMemcpy(ey_h.values, devcopy.values, (size_t)nx * ny * nz *sizeof(float), cudaMemcpyDeviceToHost);
      write_data_vtk(&ey_h, n, 0);

      cudaMemcpy(&devcopy, ez_d, sizeof(devcopy), cudaMemcpyDeviceToHost);
      cudaMemcpy(ez_h.values, devcopy.values, (size_t)nx * ny * nz *sizeof(float), cudaMemcpyDeviceToHost);
      write_data_vtk(&ez_h, n, 0);
      // write_data_vtk(&hx, n, 0);
      // write_data_vtk(&hy, n, 0);
    }
  }

  // write VTK manifest, linking to individual step data files
  write_manifest_vtk("ex", dt, nt, sampling_rate, 1);
  write_manifest_vtk("ey", dt, nt, sampling_rate, 1);
  write_manifest_vtk("ez", dt, nt, sampling_rate, 1);
  // write_manifest_vtk("hx", dt, nt, sampling_rate, 1);
  // write_manifest_vtk("hy", dt, nt, sampling_rate, 1);

  double time = GET_TIME() - start;
  printf("\nDone: %g seconds (%g MUpdates/s)\n", time,
         1.e-6 * (double)nx * (double)ny * (double)nz * (double)nt / time);

  
  free_data(&ex_h);
  free_data(&ey_h);
  free_data(&ez_h);
  free_data(&hx_h);
  free_data(&hy_h);
  free_data(&hz_h);

  free_data_gpu(ex_d);
  free_data_gpu(ey_d);
  free_data_gpu(ez_d);
  free_data_gpu(hx_d);
  free_data_gpu(hy_d);
  free_data_gpu(hz_d);
  return 0;
}