#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <mpi.h>
#include <stdbool.h>

#if defined(_OPENMP)
#include <omp.h>
#define GET_TIME() (omp_get_wtime()) // wall time
#else
#define GET_TIME() ((double)clock() / CLOCKS_PER_SEC) // cpu time
#endif

struct data {
  const char *name;
  int nx, ny;
  double dx, dy, *values;
};

#define GET(data, i, j) ((data)->values[(data)->nx * (j) + (i)])
#define SET(data, i, j, val) ((data)->values[(data)->nx * (j) + (i)] = (val))

int init_data(struct data *data, const char *name, int nx, int ny, double dx,
              double dy, double val)
{
  data->name = name;
  data->nx = nx;
  data->ny = ny;
  data->dx = dx;
  data->dy = dy;
  data->values = (double *)malloc(nx * ny * sizeof(double));
  if(!data->values) {
    printf("Error: Could not allocate data\n");
    return 1;
  }
  for(int i = 0; i < nx * ny; i++) data->values[i] = val;
  return 0;
}

void free_data(struct data *data) { free(data->values); }

int write_data_vtk(struct data *data, int global_x, int global_y, float origin_x, float origin_y, int step, int rank)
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
  uint64_t num_bytes = num_points * sizeof(double);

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
              "    <Piece Extent=\"%d %d %d %d 0 %d\">\n"
              "      <PointData Scalars=\"scalar_data\">\n"
              "        <DataArray"
              " type=\"Float64\""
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
          origin_x, origin_y, 0.,
          0, data->nx - 1,
          0, data->ny - 1, 0,
          data->name);

  fwrite(&num_bytes, sizeof(uint64_t), 1, fp);
  fwrite(data->values, sizeof(double), num_points, fp);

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

// In order to get the best partitioning, we need to minimize the perimeter of each partition
// The minimization of the perimeter is equivalent to approach a square shape for each partition => ratio = 1
void partition_domain(int* partitions, int ny, int nx, int num_ranks)
{
  partitions[0] = 1;
  partitions[1] = num_ranks;
  double best_ration = INFINITY;
  int num_div = (int)(sqrt(num_ranks));

  for (int px = 2; px <= num_div; px++) {
    if (num_ranks % px == 0) {
      int py = num_ranks / px;
      double ratio = (double)(nx / px) / (double)(ny / py);
      if (ratio < 1.0) {
        ratio = 1.0 / ratio;
      }
      if (ratio < best_ration) {
        best_ration = ratio;
        partitions[0] = px;
        partitions[1] = py;
      }
    }
  }
}

void get_row(double *buffer, struct data *data, int j)
{
  for(int i = 0; i < data->nx; i++) {
    buffer[i] = GET(data, i, j);
  }
}

void get_col(double *buffer, struct data *data, int i)
{
  for(int j = 0; j < data->ny; j++) {
    buffer[j] = GET(data, i, j);
  }
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);

  if(argc != 2) {
    printf("Usage: %s problem_id\n", argv[0]);
    return 1;
  }

  int num_ranks;
  MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  double dx = 1., dy = 1., dt = 1.;
  int nx = 1, ny = 1, nt = 1, sampling_rate = 1;

  double eps = 8.854187817e-12;
  double mu = 1.2566370614359173e-06;

  int problem_id = atoi(argv[1]);
  switch(problem_id) {
  case 1: // small size problem
    dx = dy = (3.e8 / 2.4e9) / 20.; // wavelength / 20
    nx = ny = 200;
    dt = 0.5 / (3.e8 * sqrt(1. / (dx * dx) + 1. / (dy * dy))); // cfl / 2
    nt = 500;
    sampling_rate = 5; // save 1 step out of 5
    break;
  case 2: // larger size problem, usable for initial scaling tests
    dx = dy = (3.e8 / 2.4e9) / 40.; // wavelength / 40
    nx = ny = 2500;
    dt = 0.5 / (3.e8 * sqrt(1. / (dx * dx) + 1. / (dy * dy))); // cfl / 2
    nt = 500;
    sampling_rate = 5; // don't save results
    break;
  default:
    printf("Error: unknown problem id %d\n", problem_id);
    return 1;
  }

  int* partitions = malloc(2 * sizeof(int));
  partition_domain(partitions, ny, nx, num_ranks);
  int px = partitions[0];
  int py = partitions[1];

  int rx = nx % px;   // Remainder in x direction (x rows)
  int ry = ny % py;   // Remainder in y direction (y columns)

  int start_x = 0;
  int start_y = 0;
  int end_x = 0;
  int end_y = 0;

  if(rank < px) { // First row of processes
    start_y = 1;
  }

  if(rank % px == 0) { // First column of processes
    start_x = 1;
  }

  if(rank % px == px - 1) { // Last column of processes
    end_x = 1;
  }

  if(rank >= px * (py - 1)) { // Last row of processes
    end_y = 1;
  }

  const int left_rank  = start_x == 0 ? rank - 1 : MPI_PROC_NULL;
  const int right_rank = end_x == 0 ? rank + 1 : MPI_PROC_NULL;
  const int top_rank  = end_y == 0 ? rank + px : MPI_PROC_NULL;
  const int down_rank = start_y == 0 ? rank - px : MPI_PROC_NULL;

  printf("Rank %d/%d: px=%d, py=%d, start_x=%d, end_x=%d, start_y=%d, end_y=%d, left=%d, right=%d, top=%d, down=%d\n",
         rank, num_ranks, px, py, start_x, end_x, start_y, end_y,
         left_rank, right_rank, top_rank, down_rank);

  int subdom_nx = nx / px + (rank % px < rx ? 1 : 0);  // Give one additional row to the first 'rx' processes from the top
  int subdom_ny = ny / py + (rank / px < ry ? 1 : 0);  // Give one additional column to the first 'ry' processes from the left

  // printf("Solving problem %d:\n", problem_id);
  // printf(" - space %gm x %gm (dx=%g, dy=%g; nx=%d, ny=%d)\n",
  //        dx * nx, dy * ny, dx, dy, nx, ny);
  // printf(" - time %gs (dt=%g, nt=%d)\n", dt * nt, dt, nt);

  struct data ez, hx, hy;
  if(init_data(&ez, "ez", subdom_nx, subdom_ny, dx, dy, 0.) ||
     init_data(&hx, "hx", subdom_nx, subdom_ny - end_y, dx, dy, 0.) ||
     init_data(&hy, "hy", subdom_nx - end_x, subdom_ny, dx, dy, 0.)) {
    printf("Error: could not allocate data\n");
    return 1;
  }

  double *row_buffer = (double *)malloc(subdom_nx * sizeof(double));
  double *col_buffer = (double *)malloc(subdom_ny * sizeof(double));
  double *recv_row_buffer = (double *)malloc(subdom_nx * sizeof(double));
  double *recv_col_buffer = (double *)malloc(subdom_ny * sizeof(double));

  double start = GET_TIME();

  for(int n = 0; n < nt; n++) {
    if(n && (n % (nt / 10)) == 0) {
      double time_sofar = GET_TIME() - start;
      double eta = (nt - n) * time_sofar / n;
      //printf("Computing time step %d/%d (ETA: %g seconds)     \r", n, nt, eta);
      fflush(stdout);
    }

    MPI_Request row_requests[2];
    MPI_Request col_requests[2];

    get_row(row_buffer, &ez, 0);   // Get the first row to send to the top neighbor
    get_col(col_buffer, &ez, 0);   // Get the first column to send to the left neighbor

    MPI_Isend(row_buffer, subdom_nx, MPI_DOUBLE, down_rank, 0, MPI_COMM_WORLD, &row_requests[0]);
    MPI_Irecv(recv_row_buffer, subdom_nx, MPI_DOUBLE, top_rank, 0, MPI_COMM_WORLD, &row_requests[1]);

    MPI_Isend(col_buffer, subdom_ny, MPI_DOUBLE, left_rank, 0, MPI_COMM_WORLD, &col_requests[0]);
    MPI_Irecv(recv_col_buffer, subdom_ny, MPI_DOUBLE, right_rank, 0, MPI_COMM_WORLD, &col_requests[1]);

    // update hx and hy
    double chy = dt / (dy * mu);
    for(int j = 0; j < subdom_ny - 1; j++) {
      for(int i = 0; i < subdom_nx; i++) {
        double hx_ij =
          GET(&hx, i, j) - chy * (GET(&ez, i, j + 1) - GET(&ez, i, j));
        SET(&hx, i, j, hx_ij);
      }
    }
    double chx = dt / (dx * mu);
    for(int j = 0; j < subdom_ny; j++) {
      for(int i = 0; i < subdom_nx - 1; i++) {
        double hy_ij =
          GET(&hy, i, j) + chx * (GET(&ez, i + 1, j) - GET(&ez, i, j));
        SET(&hy, i, j, hy_ij);
      }
    }

    MPI_Waitall(2, row_requests, MPI_STATUSES_IGNORE);
    if (end_y == 0) {
      // update bottom ghost row of ez
      for(int i = 0; i < subdom_nx; i++) {
        double hx_ij =
          GET(&hx, i, subdom_ny - 1) - chy * (recv_row_buffer[i] - GET(&ez, i, subdom_ny - 1));
        SET(&hx, i, subdom_ny - 1, hx_ij);
      }
    }

    MPI_Waitall(2, col_requests, MPI_STATUSES_IGNORE);
    if(end_x == 0) {
      // update right ghost column of ez
      for(int j = 0; j < subdom_ny; j++) {
        double hy_ij =
          GET(&hy, subdom_nx - 1, j) + chx * (recv_col_buffer[j] - GET(&ez, subdom_nx - 1, j));
        SET(&hy, subdom_nx - 1, j, hy_ij);
      }
    }

    get_row(row_buffer, &hx, subdom_ny - end_y - 1);   // Get the last row to send to the bottom neighbor
    get_col(col_buffer, &hy, subdom_nx - end_x- 1);   // Get the last column to send to the right neighbor

    MPI_Isend(row_buffer, subdom_nx - end_x, MPI_DOUBLE, top_rank, 0, MPI_COMM_WORLD, &row_requests[0]);
    MPI_Irecv(recv_row_buffer, subdom_nx - end_x, MPI_DOUBLE, down_rank, 0, MPI_COMM_WORLD, &row_requests[1]);

    MPI_Isend(col_buffer, subdom_ny - end_y, MPI_DOUBLE, right_rank, 0, MPI_COMM_WORLD, &col_requests[0]);
    MPI_Irecv(recv_col_buffer, subdom_ny - end_y, MPI_DOUBLE, left_rank, 0, MPI_COMM_WORLD, &col_requests[1]);

    // update ez
    double cex = dt / (dx * eps), cey = dt / (dy * eps);
    for(int j = 1; j < subdom_ny - end_y; j++) {
      for(int i = 1; i < subdom_nx - end_x; i++) {
        double ez_ij = GET(&ez, i, j) +
                       cex * (GET(&hy, i, j) - GET(&hy, i - 1, j)) -
                       cey * (GET(&hx, i, j) - GET(&hx, i, j - 1));
        SET(&ez, i, j, ez_ij);
      }
    }

    MPI_Waitall(2, row_requests, MPI_STATUSES_IGNORE);
    MPI_Waitall(2, col_requests, MPI_STATUSES_IGNORE);

    if(!start_y) {
      // update top ghost row of ez
      for(int i = 1; i < subdom_nx - end_x; i++) {
        double ez_ij = GET(&ez, i, 0) +
                       cex * (GET(&hy, i, 0) - GET(&hy, i - 1, 0)) -
                       cey * (GET(&hx, i, 0) - recv_row_buffer[i]);
        SET(&ez, i, 0, ez_ij);
      }
    }

    if(!start_x) {
      // update left ghost column of ez
      for(int j = 1; j < subdom_ny - end_y; j++) {
        double ez_ij = GET(&ez, 0, j) +
                       cex * (GET(&hy, 0, j) - recv_col_buffer[j]) -
                       cey * (GET(&hx, 0, j) - GET(&hx, 0, j - 1));
        SET(&ez, 0, j, ez_ij);
      }
    }

    if(!start_y && !start_x) {
      // update top-left corner ghost point of ez
      double ez_00 = GET(&ez, 0, 0) +
                     cex * (GET(&hy, 0, 0) - recv_col_buffer[0]) -
                     cey * (GET(&hx, 0, 0) - recv_row_buffer[0]);
      SET(&ez, 0, 0, ez_00);
    }
    
    int local_start_x = rank % px * (int)(nx / px) + (rank % px < rx ? rank % px : rx);
    int local_end_x = local_start_x + subdom_nx - 1;
    int local_start_y = rank / px * (int)(ny / py) + (rank / px < ry ? rank / px : ry);
    int local_end_y = local_start_y + subdom_ny - 1;

    //printf("Rank %d: local x [%d:%d], local y [%d:%d]\n", rank, local_start_x - 1, local_end_x, local_start_y - 1, local_end_y);

    if (local_start_x <= nx / 2 && local_end_x >= nx / 2 &&
        local_start_y <= ny / 2 && local_end_y >= ny / 2) {
      // impose source
      double t = n * dt;
      switch(problem_id) {
      case 1:
      case 2:
        // sinusoidal excitation at 2.4 GHz in the middle of the domain
        SET(&ez, nx / 2 - local_start_x , ny / 2 - local_start_y, sin(2. * M_PI * 2.4e9 * t));
        break;
      default:
        printf("Error: unknown source\n");
        break;
      }
    }

    local_start_x = (local_start_x == 0) ? local_start_x : local_start_x - 1;
    local_start_y = (local_start_y == 0) ? local_start_y : local_start_y - 1;

    float origin_x = local_start_x * dx;
    float origin_y = local_start_y * dy;

    // output step data in VTK format
    if(sampling_rate && !(n % sampling_rate)) {
      write_data_vtk(&ez, nx, ny, origin_x, origin_y, n, rank);
      // write_data_vtk(&hx, n, 0);
      // write_data_vtk(&hy, n, 0);
    }
  }

  if (rank == 0) {
    // write VTK manifest, linking to individual step data files
    write_manifest_vtk("ez", dt, nt, sampling_rate, num_ranks);
    // write_manifest_vtk("hx", dt, nt, sampling_rate, 1);
    // write_manifest_vtk("hy", dt, nt, sampling_rate, 1);
  }

  double time = GET_TIME() - start;
  if (rank == num_ranks - 1) {
    printf("\nDone: %g seconds (%g MUpdates/s)\n", time,
         1.e-6 * (double)nx * (double)ny * (double)nt / time);
  }

  free_data(&ez);
  free_data(&hx);
  free_data(&hy);

  free(partitions);
  free(row_buffer);
  free(col_buffer);
  free(recv_row_buffer);
  free(recv_col_buffer);

  MPI_Finalize();

  return 0;
}

