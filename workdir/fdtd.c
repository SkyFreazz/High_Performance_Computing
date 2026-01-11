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
  int nx, ny, nz;
  double dx, dy, dz, *values;
};

#define GET(data, i, j, k) ((data)->values[(data)->nx * (data)->ny * (k) + (data)->nx * (j) + (i)])
#define SET(data, i, j, k, val) ((data)->values[(data)->nx * (data)->ny * (k) + (data)->nx * (j) + (i)] = (val))

int init_data(struct data *data, const char *name, int nx, int ny, int nz, double dx,
              double dy, double dz, double val)
{
  data->name = name;
  data->nx = nx;
  data->ny = ny;
  data->nz = nz;
  data->dx = dx;
  data->dy = dy;
  data->dz = dz;
  data->values = (double *)malloc(nx * ny * nz * sizeof(double));
  if(!data->values) {
    printf("Error: Could not allocate data\n");
    return 1;
  }
  for(int i = 0; i < nx * ny * nz; i++) data->values[i] = val;
  return 0;
}

void free_data(struct data *data) { free(data->values); }

int write_data_vtk(struct data *data, int global_x, int global_y, int global_z, float origin_x, float origin_y, float origin_z, int step, int rank)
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
              "    <Piece Extent=\"0 %d 0 %d 0 %d\">\n"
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
          data->nx - 1, data->ny - 1, data->nz - 1,
          data->dx, data->dy, data->dz,
          origin_x, origin_y, origin_z,
          data->nx - 1, data->ny - 1, data->nz - 1,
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

void partition_domain_3d(int *partitions, int nx, int ny, int nz, int num_ranks)
{
  /* partitions[0] = px, partitions[1] = py, partitions[2] = pz */
  partitions[0] = 1;
  partitions[1] = 1;
  partitions[2] = num_ranks;
  double best_ratio = INFINITY;

  for (int px = 1; px <= num_ranks; ++px) {
    if (num_ranks % px != 0) continue;
    int rem = num_ranks / px;
    for (int py = 1; py <= rem; ++py) {
      if (rem % py != 0) continue;
      int pz = rem / py;

      double dx = (double)nx / (double)px;
      double dy = (double)ny / (double)py;
      double dz = (double)nz / (double)pz;

      double mn = fmin(dx, fmin(dy, dz));
      double mx = fmax(dx, fmax(dy, dz));
      double ratio = mx / mn; /* >= 1, lower is better */

      if (ratio < best_ratio) {
        best_ratio = ratio;
        partitions[0] = px;
        partitions[1] = py;
        partitions[2] = pz;
      }
    }
  }
}

void get_row(double *buffer, struct data *data1, struct data *data2, int j)
{
  for (int k = 0; k < data1->nz; k++) {
    for(int i = 0; i < data1->nx; i++) {
      buffer[(k * data1->nx) + i] = GET(data1, i, j, k);
    }
  }

  for (int k = 0; k < data2->nz; k++) {
    for(int i = 0; i < data2->nx; i++) {
      buffer[(data1->nx * data1->nz) + (k * data2->nx) +  i] = GET(data2, i, j, k);
    }
  }
}

void get_col(double *buffer, struct data *data1, struct data *data2, int i)
{
  for(int k = 0; k < data1->nz; k++) {
    for(int j = 0; j < data1->ny; j++) {
      buffer[(k * data1->ny) + j] = GET(data1, i, j, k);
    }
  }

  for(int k = 0; k < data2->nz; k++) {
    for(int j = 0; j < data2->ny; j++) {
      buffer[(data1->ny * data1->nz) + (k * data2->ny) + j] = GET(data2, i, j, k);
    }
  }
}

void get_depth(double *buffer, struct data *data1, struct data *data2, int k)
{
  for(int j = 0; j < data1->ny; j++) {
    for(int i = 0; i < data1->nx; i++) {
      buffer[(j * data1->nx) + i] = GET(data1, i, j, k);
    }
  }

  for(int j = 0; j < data2->ny; j++) {
    for(int i = 0; i < data2->nx; i++) {
      buffer[(data1->nx * data1->ny) + (j * data2->nx) + i] = GET(data2, i, j, k);
    }
  }
}

int main(int argc, char **argv)
{
  MPI_Init(&argc, &argv);
  //if(argc != 2) {
  //  printf("Usage: %s problem_id\n", argv[0]);
  //  return 1;
  //}

  int num_ranks;
  MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);

  int rank;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);

  double dx = 1., dy = 1., dz = 1., dt = 1.;
  int nx = 1, ny = 1, nz = 1, nt = 1, sampling_rate = 1;

  double eps = 8.854187817e-12;
  double mu = 1.2566370614359173e-06;

  int problem_id = atoi(argv[1]);
  bool manual_size = (argc >= 5);

  switch(problem_id) {
  case 1: // small size problem
    dx = dy = dz = (3.e8 / 2.4e9) / 20.; // wavelength / 20
    nx = ny = nz = 50;
    dt = 0.5 / (3.e8 * sqrt(1. / (dx * dx) + 1. / (dy * dy) + 1. / (dz * dz))); // cfl / 2
    nt = 500;
    sampling_rate = 5; // save 1 step out of 5
    break;
  case 2: // larger size problem, usable for initial scaling tests
    dx = dy = dz = (3.e8 / 2.4e9) / 40.; // wavelength / 40
    nx = ny = nz = 300;
    dt = 0.5 / (3.e8 * sqrt(1. / (dx * dx) + 1. / (dy * dy) + 1. / (dz * dz))); // cfl / 2
    nt = 500;
    sampling_rate = 5; // don't save results
    break;
  default:
    printf("Error: unknown problem id %d\n", problem_id);
    return 1;
  }

  if (manual_size) {
    nx = atoi(argv[2]);
    ny = atoi(argv[3]);
    nz = atoi(argv[4]);
  }


  int* partitions = malloc(3 * sizeof(int));
  partition_domain_3d(partitions, nx, ny, nz, num_ranks);
  int px = partitions[0];
  int py = partitions[1];
  int pz = partitions[2];

  int rx = nx % px;   // Remainder in x direction (x rows)
  int ry = ny % py;   // Remainder in y direction (y columns)
  int rz = nz % pz;   // Remainder in z direction (z depths)

  int start_x = 0;
  int start_y = 0;
  int start_z = 0;
  int end_x = 0;
  int end_y = 0;
  int end_z = 0;

  /* Compute 3D process coordinates (ix,iy,iz) for this rank
     assuming rank = ix + px*iy + px*py*iz with x fastest. */
  int ix = rank % px;
  int iy = (rank / px) % py;
  int iz = rank / (px * py);

  /* start_* == 1 means this process is on the low boundary (no neighbor
     in the negative direction). end_* == 1 means on the high boundary
     (no neighbor in the positive direction). */
  start_x = (ix == 0) ? 1 : 0;
  end_x   = (ix == px - 1) ? 1 : 0;

  start_y = (iy == 0) ? 1 : 0;
  end_y   = (iy == py - 1) ? 1 : 0;

  start_z = (iz == 0) ? 1 : 0;
  end_z   = (iz == pz - 1) ? 1 : 0;

  const int left_rank  = start_x == 0 ? rank - 1 : MPI_PROC_NULL;
  const int right_rank = end_x == 0 ? rank + 1 : MPI_PROC_NULL;
  const int back_rank = start_y == 0 ? rank - px : MPI_PROC_NULL;
  const int front_rank = end_y == 0 ? rank + px : MPI_PROC_NULL;
  const int down_rank = start_z == 0 ? rank - (px * py) : MPI_PROC_NULL;
  const int up_rank = end_z == 0 ? rank + (px * py) : MPI_PROC_NULL;

  int subdom_nx = nx / px + (rank % px < rx ? 1 : 0);  // Give one additional row to the first 'rx' processes from the top
  int subdom_ny = ny / py + (rank / px < ry ? 1 : 0);  // Give one additional column to the first 'ry' processes from the left
  int subdom_nz = nz / pz + (rank / (px * py) < rz ? 1 : 0);  // Give one additional depth to the first 'rz' processes from the front

  // printf("Solving problem %d:\n", problem_id);
  // printf(" - space %gm x %gm x %gm (dx=%g, dy=%g, dz=%g; nx=%d, ny=%d, nz=%d)\n",
  //        dx * nx, dy * ny, dz * nz, dx, dy, dz, nx, ny, nz);
  // printf(" - time %gs (dt=%g, nt=%d)\n", dt * nt, dt, nt);
  // fflush(stdout);

  struct data ex, ey, ez, hx, hy, hz;
  if(init_data(&ex, "ex", subdom_nx, subdom_ny, subdom_nz, dx, dy, dz, 0.) ||
     init_data(&ey, "ey", subdom_nx, subdom_ny, subdom_nz, dx, dy, dz, 0.) ||
     init_data(&ez, "ez", subdom_nx, subdom_ny, subdom_nz, dx, dy, dz, 0.) ||
     init_data(&hx, "hx", subdom_nx, subdom_ny - end_y, subdom_nz - end_z, dx, dy, dz, 0.) ||
     init_data(&hy, "hy", subdom_nx - end_x, subdom_ny, subdom_nz - end_z, dx, dy, dz, 0.) ||
     init_data(&hz, "hz", subdom_nx - end_x, subdom_ny - end_y, subdom_nz, dx, dy, dz, 0.)) {
    printf("Error: could not allocate data\n");
    return 1;
  }

  double *row_buffer = (double *)malloc(2 * subdom_nx * subdom_nz * sizeof(double));
  double *col_buffer = (double *)malloc(2 * subdom_ny * subdom_nz * sizeof(double));
  double *depth_buffer = (double *)malloc(2 * subdom_nx * subdom_ny * sizeof(double));
  double *recv_row_buffer = (double *)malloc(2 * subdom_nx * subdom_nz * sizeof(double));
  double *recv_col_buffer = (double *)malloc(2 * subdom_ny * subdom_nz * sizeof(double));
  double *recv_depth_buffer = (double *)malloc(2 * subdom_nx * subdom_ny * sizeof(double));

  double start = GET_TIME();

  for(int n = 0; n < nt; n++) {
    // if(n && (n % (nt / 10)) == 0) {
    //   double time_sofar = GET_TIME() - start;
    //   double eta = (nt - n) * time_sofar / n;
    //   printf("Computing time step %d/%d (ETA: %g seconds)     \r", n, nt, eta);
    //   fflush(stdout);
    // }

    MPI_Request row_requests[2];
    MPI_Request col_requests[2];
    MPI_Request depth_requests[2];

    get_row(row_buffer, &ex, &ez, 0);   // Get the first row to send to the top neighbor
    get_col(col_buffer, &ey, &ez, 0);   // Get the first column to send to the left neighbor
    get_depth(depth_buffer, &ex, &ey, 0); // Get the first depth to send to the back neighbor

    // printf("Rank %d is sending Row E to rank %d\n", rank, back_rank);
    // printf("Rank %d is receiving Row E from rank %d\n", rank, front_rank);
    // fflush(stdout);

    MPI_Isend(row_buffer, 2 * subdom_nx * subdom_nz, MPI_DOUBLE, back_rank, 0, MPI_COMM_WORLD, &row_requests[0]);
    MPI_Irecv(recv_row_buffer, 2 * subdom_nx * subdom_nz, MPI_DOUBLE, front_rank, 0, MPI_COMM_WORLD, &row_requests[1]);

    MPI_Isend(col_buffer, 2 * subdom_ny * subdom_nz, MPI_DOUBLE, left_rank, 0, MPI_COMM_WORLD, &col_requests[0]);
    MPI_Irecv(recv_col_buffer, 2 * subdom_ny * subdom_nz, MPI_DOUBLE, right_rank, 0, MPI_COMM_WORLD, &col_requests[1]);

    MPI_Isend(depth_buffer, 2 * subdom_nx * subdom_ny, MPI_DOUBLE, down_rank, 0, MPI_COMM_WORLD, &depth_requests[0]);
    MPI_Irecv(recv_depth_buffer, 2 * subdom_nx * subdom_ny, MPI_DOUBLE, up_rank, 0, MPI_COMM_WORLD, &depth_requests[1]);

    // update hx, hy and hz
    double chy = dt / (dy * mu);
    double chz = dt / (dz * mu);
    for (int k = 0; k < subdom_nz - 2; k++) {
      for(int j = 0; j < subdom_ny - 2; j++) {
        for(int i = 0; i < subdom_nx; i++) {
          double hx_ijk =
            GET(&hx, i, j, k) 
            - chy * (GET(&ez, i, j + 1, k) - GET(&ez, i, j, k)) 
            + chz * (GET(&ey, i, j, k + 1) - GET(&ey, i, j, k));
          SET(&hx, i, j, k, hx_ijk);
        }
      }
    }

    double chx = dt / (dx * mu);
    for (int k = 0; k < subdom_nz - 2; k++) {
      for(int j = 0; j < subdom_ny; j++) {
        for(int i = 0; i < subdom_nx - 2; i++) {
          double hy_ijk =
            GET(&hy, i, j, k) 
            + chx * (GET(&ez, i + 1, j, k) - GET(&ez, i, j, k)) 
            - chz * (GET(&ex, i, j, k + 1) - GET(&ex, i, j, k));
          SET(&hy, i, j, k, hy_ijk);
        }
      }
    }

    for (int k = 0; k < subdom_nz; k++) {
      for(int j = 0; j < subdom_ny - 2; j++) {
        for(int i = 0; i < subdom_nx - 2; i++) {
          double hz_ijk =
            GET(&hz, i, j, k) 
            + chy * (GET(&ex, i, j + 1, k) - GET(&ex, i, j, k)) 
            - chx * (GET(&ey, i + 1, j, k) - GET(&ey, i, j, k));
          SET(&hz, i, j, k, hz_ijk);
        }
      }
    }

    // printf("Rank %d is waiting for Row messages...\n", rank);
    // fflush(stdout);

    MPI_Waitall(2, row_requests, MPI_STATUSES_IGNORE);

    // printf("Rank %d is waiting for Col messages...\n", rank);
    // fflush(stdout);

    MPI_Waitall(2, col_requests, MPI_STATUSES_IGNORE);

    // printf("Rank %d is waiting for Depth messages...\n", rank);
    // fflush(stdout);

    MPI_Waitall(2, depth_requests, MPI_STATUSES_IGNORE);

    // printf("Rank %d received all E messages.\n", rank);
    // fflush(stdout);

    if (end_y == 0) {
      for(int k = 0; k < subdom_nz - 2; k++) {
        for(int i = 0; i < subdom_nx; i++) {
          double hx_ijk =
            GET(&hx, i, subdom_ny - 1, k) 
            - chy * (recv_row_buffer[(ex.ny * ex.nz) + (k * ez.ny) + i] - GET(&ez, i, subdom_ny - 1, k)) 
            + chz * (GET(&ey, i, subdom_ny - 1, k + 1) - GET(&ey, i, subdom_ny - 1, k));
          SET(&hx, i, subdom_ny - 1, k, hx_ijk);
        }
      }

      for(int k = 0; k < subdom_nz; k++) {
        for(int i = 0; i < subdom_nx - 2; i++) {
          double hz_ijk =
            GET(&hz, i, subdom_ny - 1, k) 
            + chy * (recv_row_buffer[(k * ex.ny) + i] - GET(&ex, i, subdom_ny - 1, k)) 
            - chx * (GET(&ey, i + 1, subdom_ny - 1, k) - GET(&ey, i, subdom_ny - 1, k));
          SET(&hz, i, subdom_ny - 1, k, hz_ijk);
        }
      }
    }

    if (end_x == 0) {
      for(int k = 0; k < subdom_nz - 2; k++) {
        for(int j = 0; j < subdom_ny; j++) {
          double hy_ijk =
            GET(&hy, subdom_nx - 1, j, k) 
            + chx * (recv_col_buffer[(ey.nx * ey.nz) + (k * ez.nx) + j] - GET(&ez, subdom_nx - 1, j, k)) 
            - chz * (GET(&ex, subdom_nx - 1, j, k + 1) - GET(&ex, subdom_nx - 1, j, k));
          SET(&hy, subdom_nx - 1, j, k, hy_ijk);
        }
      }

      for(int k = 0; k < subdom_nz; k++) {
        for(int j = 0; j < subdom_ny - 2; j++) {
          double hz_ijk =
            GET(&hz, subdom_nx - 1, j, k) 
            + chy * (GET(&ex, subdom_nx - 1, j + 1, k) - GET(&ex, subdom_nx - 1, j, k)) 
            - chx * (recv_col_buffer[(k * ey.nx) + j] - GET(&ey, subdom_nx - 1, j, k));
          SET(&hz, subdom_nx - 1, j, k, hz_ijk);
        }
      }
    }

    if (end_z == 0) {
      for(int j = 0; j < subdom_ny - 2; j++) {
        for(int i = 0; i < subdom_nx; i++) {
          double hx_ijk =
            GET(&hx, i, j, subdom_nz - 1) 
            - chy * (GET(&ez, i, j + 1, subdom_nz - 1) - GET(&ez, i, j, subdom_nz - 1)) 
            + chz * (recv_depth_buffer[(ex.nx * ex.ny) + (j * ey.nx) + i] - GET(&ey, i, j, subdom_nz - 1));
          SET(&hx, i, j, subdom_nz - 1, hx_ijk);
        }
      }

      for(int j = 0; j < subdom_ny; j++) {
        for(int i = 0; i < subdom_nx - 2; i++) {
          double hy_ijk =
            GET(&hy, i, j, subdom_nz - 1) 
            + chx * (GET(&ez, i + 1, j, subdom_nz - 1) - GET(&ez, i, j, subdom_nz - 1)) 
            - chz * (recv_depth_buffer[(j * ex.nx) + i] - GET(&ex, i, j, subdom_nz - 1));
          SET(&hy, i, j, subdom_nz - 1, hy_ijk);
        }
      }
    }

    if (end_x == 0 && end_y == 0) {
      for(int k = 0; k < subdom_nz; k++) {
        double hz_ijk =
          GET(&hz, subdom_nx - 1, subdom_ny - 1, k) 
          + chy * (recv_row_buffer[(k * ex.ny) + (subdom_nx - 1)] - GET(&ex, subdom_nx - 1, subdom_ny - 1, k)) 
          - chx * (recv_col_buffer[(k * ey.nx) + (subdom_ny - 1)] - GET(&ey, subdom_nx - 1, subdom_ny - 1, k));
        SET(&hz, subdom_nx - 1, subdom_ny - 1, k, hz_ijk);
      }
    }

    if (end_x == 0 && end_z == 0) {
      for(int j = 0; j < subdom_ny; j++) {
        double hy_ijk =
          GET(&hy, subdom_nx - 1, j, subdom_nz - 1) 
          + chx * (recv_col_buffer[(ey.nx * ey.nz) + ((subdom_nz - 1) * ez.nx) + j] - GET(&ez, subdom_nx - 1, j, subdom_nz - 1)) 
          - chz * (recv_depth_buffer[(j * ex.nx) + (subdom_nx - 1)] - GET(&ex, subdom_nx - 1, j, subdom_nz - 1));
        SET(&hy, subdom_nx - 1, j, subdom_nz - 1, hy_ijk);
      }
    }

    if (end_y == 0 && end_z == 0) {
      for(int i = 0; i < subdom_nx; i++) {
        double hx_ijk =
          GET(&hx, i, subdom_ny - 1, subdom_nz - 1) 
          - chy * (recv_row_buffer[(ex.ny * ex.nz) + ((subdom_nz - 1) * ez.ny) + i] - GET(&ez, i, subdom_ny - 1, subdom_nz - 1)) 
          + chz * (recv_depth_buffer[(ex.nx * ex.ny) + ((subdom_ny - 1) * ey.nx) + i] - GET(&ey, i, subdom_ny - 1, subdom_nz - 1));
        SET(&hx, i, subdom_ny - 1, subdom_nz - 1, hx_ijk);
      }
    }

    get_row(row_buffer, &hx, &hz, subdom_ny - end_y - 1);   // Get the first row to send to the top neighbor
    get_col(col_buffer, &hy, &hz, subdom_nx - end_x - 1);   // Get the first column to send to the left neighbor
    get_depth(depth_buffer, &hx, &hy, subdom_nz - end_z - 1); // Get the first depth to send to the back neighbor

    MPI_Isend(row_buffer, 2 * ((subdom_nz - end_z) * (subdom_nx - end_x)), MPI_DOUBLE, front_rank, 0, MPI_COMM_WORLD, &row_requests[0]);
    MPI_Irecv(recv_row_buffer, 2 * ((subdom_nz - end_z) * (subdom_nx - end_x)), MPI_DOUBLE, back_rank, 0, MPI_COMM_WORLD, &row_requests[1]);

    MPI_Isend(col_buffer, 2 * ((subdom_nz - end_z) * (subdom_ny - end_y)), MPI_DOUBLE, right_rank, 0, MPI_COMM_WORLD, &col_requests[0]);
    MPI_Irecv(recv_col_buffer, 2 * ((subdom_nz - end_z) * (subdom_ny - end_y)), MPI_DOUBLE, left_rank, 0, MPI_COMM_WORLD, &col_requests[1]);

    MPI_Isend(depth_buffer, 2 * ((subdom_nx - end_x)* (subdom_ny - end_y)), MPI_DOUBLE, up_rank, 0, MPI_COMM_WORLD, &depth_requests[0]);
    MPI_Irecv(recv_depth_buffer, 2 * ((subdom_nx - end_x)* (subdom_ny - end_y)), MPI_DOUBLE, down_rank, 0, MPI_COMM_WORLD, &depth_requests[1]);

    // update ex, ey and ez
    double cex = dt / (dx * eps), cey = dt / (dy * eps), cez = dt / (dz * eps);

    for (int k = 1; k < subdom_nz - end_z; k++) {
      for(int j = 1; j < subdom_ny - end_y; j++) {
        for(int i = 0; i < subdom_nx - end_x; i++) {
          double ex_ijk = GET(&ex, i, j, k) +
            cey * (GET(&hz, i, j, k) - GET(&hz, i, j - 1, k)) -
            cez * (GET(&hy, i, j, k) - GET(&hy, i, j, k - 1));
          SET(&ex, i, j, k, ex_ijk);
        }
      }
    }

    for (int k = 1; k < subdom_nz - end_z; k++) {
      for(int j = 0; j < subdom_ny - end_y; j++) {
        for(int i = 1; i < subdom_nx - end_x; i++) {
          double ey_ijk = GET(&ey, i, j, k) +
            cez * (GET(&hx, i, j, k) - GET(&hx, i, j, k - 1)) -
            cex * (GET(&hz, i, j, k) - GET(&hz, i - 1, j, k));
          SET(&ey, i, j, k, ey_ijk);
        }
      }
    }

    for (int k = 0; k < subdom_nz - end_z; k++) {
      for(int j = 1; j < subdom_ny - end_y; j++) {
        for(int i = 1; i < subdom_nx - end_x; i++) {
          double ez_ijk = GET(&ez, i, j, k) +
            cex * (GET(&hy, i, j, k) - GET(&hy, i - 1, j, k)) -
            cey * (GET(&hx, i, j, k) - GET(&hx, i, j - 1, k));
          SET(&ez, i, j, k, ez_ijk);
        }
      }
    }

    MPI_Waitall(2, row_requests, MPI_STATUSES_IGNORE);
    MPI_Waitall(2, col_requests, MPI_STATUSES_IGNORE);
    MPI_Waitall(2, depth_requests, MPI_STATUSES_IGNORE);

    if (start_y == 0) {
      for(int k = 1; k < subdom_nz - end_z; k++) {
        for(int i = 0; i < subdom_nx - end_x; i++) {
          double ex_ijk =
            GET(&ex, i, 0, k) 
            - cey * (recv_row_buffer[(hx.ny * hx.nz) + (k * hz.ny) + i] - GET(&hz, i, 0, k)) 
            + cez * (GET(&hy, i, 0, k - 1) - GET(&hy, i, 0, k));
          SET(&ex, i, 0, k, ex_ijk);
        }
      }

      for(int k = 0; k < subdom_nz - end_z; k++) {
        for(int i = 1; i < subdom_nx - end_x; i++) {
          double ez_ijk =
            GET(&ez, i, 0, k) 
            + cey * (recv_row_buffer[(k * hx.ny) + i] - GET(&hx, i, 0, k)) 
            - cex * (GET(&hy, i - 1, 0, k) - GET(&hy, i, 0, k));
          SET(&ez, i, 0, k, ez_ijk);
        }
      }
    }

    if (start_x == 0) {
      for(int k = 1; k < subdom_nz - end_z; k++) {
        for(int j = 0; j < subdom_ny - end_y; j++) {
          double ey_ijk =
            GET(&ey, 0, j, k) 
            + cex * (recv_col_buffer[(hy.nx * hy.nz) + (k * hz.nx) + j] - GET(&hz, 0, j, k)) 
            - cez * (GET(&hx, 0, j, k - 1) - GET(&hx, 0, j, k));
          SET(&ey, 0, j, k, ey_ijk);
        }
      }

      for(int k = 0; k < subdom_nz - end_z; k++) {
        for(int j = 1; j < subdom_ny - end_y; j++) {
          double ez_ijk =
            GET(&ez, 0, j, k) 
            + cey * (GET(&hx, 0, j - 1, k) - GET(&hx, 0, j, k)) 
            - cex * (recv_col_buffer[(k * hy.nx) + j] - GET(&hy, 0, j, k));
          SET(&ez, 0, j, k, ez_ijk);
        }
      }
    }

    if (start_z == 0) {
      for(int j = 1; j < subdom_ny - end_y; j++) {
        for(int i = 0; i < subdom_nx - end_x; i++) {
          double ex_ijk =
            GET(&ex, i, j, 0) 
            - cey * (GET(&hz, i, j - 1, 0) - GET(&hz, i, j, 0)) 
            + cez * (recv_depth_buffer[(hx.nx * hx.ny) + (j * hy.nx) + i] - GET(&hy, i, j, 0));
          SET(&ex, i, j, 0, ex_ijk);
        }
      }

      for(int j = 0; j < subdom_ny - end_y; j++) {
        for(int i = 1; i < subdom_nx - end_x; i++) {
          double ey_ijk =
            GET(&ey, i, j, 0) 
            + cex * (GET(&hz, i - 1, j, 0) - GET(&hz, i, j, 0)) 
            - cez * (recv_depth_buffer[(j * hx.nx) + i] - GET(&hx, i, j, 0));
          SET(&ey, i, j, 0, ey_ijk);
        }
      }
    }

    if (start_x == 0 && start_y == 0) {
      for(int k = 0; k < subdom_nz - end_z; k++) {
        double ez_ijk =
          GET(&ez, 0, 0, k) 
          + cey * (recv_row_buffer[(k * hx.ny) + (0)] - GET(&hx, 0, 0, k)) 
          - cex * (recv_col_buffer[(k * hy.nx) + (0)] - GET(&hy, 0, 0, k));
        SET(&ez, 0, 0, k, ez_ijk);
      }
    }

    if (start_x == 0 && start_z == 0) {
      for(int j = 0; j < subdom_ny - end_y; j++) {
        double ey_ijk =
          GET(&ey, 0, j, 0) 
          + cex * (recv_col_buffer[(hy.nx * hy.nz) + ((0) * hz.nx) + j] - GET(&hz, 0, j, 0)) 
          - cez * (recv_depth_buffer[(j * hx.nx) + (0)] - GET(&hx, 0, j, 0));
        SET(&ey, 0, j, 0, ey_ijk);
      }
    }

    if (start_y == 0 && start_z == 0) {
      for(int i = 0; i < subdom_nx - end_x; i++) {
        double ex_ijk =
          GET(&ex, i, 0, 0) 
          - cey * (recv_row_buffer[(hx.ny * hx.nz) + ((0) * hz.ny) + i] - GET(&hz, i, 0, 0)) 
          + cez * (recv_depth_buffer[(hx.nx * hx.ny) + ((0) * hy.nx) + i] - GET(&hy, i, 0, 0));
        SET(&ex, i, 0, 0, ex_ijk);
      }
    }

    int local_start_x = rank % px * (int)(nx / px) + (rank % px < rx ? rank % px : rx);
    int local_end_x = local_start_x + subdom_nx - 1;
    int local_start_y = rank / px * (int)(ny / py) + (rank / px < ry ? rank / px : ry);
    int local_end_y = local_start_y + subdom_ny - 1;
    int local_start_z = rank / (px * py) * (int)(nz / pz) + (rank / (px * py) < rz ? rank / (px * py) : rz);
    int local_end_z = local_start_z + subdom_nz - 1;

    if (local_start_x <= nx / 2 && local_end_x >= nx / 2 &&
        local_start_y <= ny / 2 && local_end_y >= ny / 2 &&
        local_start_z <= nz / 2 && local_end_z >= nz / 2) {
      // impose source
      double t = n * dt;
      switch(problem_id) {
      case 1:
      case 2:
        // sinusoidal excitation at 2.4 GHz in the middle of the domain
        SET(&ez, nx / 2 - local_start_x , ny / 2 - local_start_y, nz / 2 - local_start_z, sin(2. * M_PI * 2.4e9 * t));
        break;
      default:
        printf("Error: unknown source\n");
        break;
      }
    }

    local_start_x = local_start_x - (rank % px);
    local_start_y = local_start_y - (int)(rank / py);
    local_start_z = local_start_z - (int)(rank / (px * py));

    float origin_x = local_start_x * dx;
    float origin_y = local_start_y * dy;
    float origin_z = local_start_z * dz;

    // output step data in VTK format
    if(sampling_rate && !(n % sampling_rate)) {
      // write_data_vtk(&ex, nx, ny, nz, origin_x, origin_y, origin_z, n, rank);
      // write_data_vtk(&ey, nx, ny, nz, origin_x, origin_y, origin_z, n, rank);
      // write_data_vtk(&ez, nx, ny, nz, origin_x, origin_y, origin_z, n, rank);
      // write_data_vtk(&hx, n, 0);
      // write_data_vtk(&hy, n, 0);
    }
  }

  // write VTK manifest, linking to individual step data files
  // write_manifest_vtk("ex", dt, nt, sampling_rate, num_ranks);
  // write_manifest_vtk("ey", dt, nt, sampling_rate, num_ranks);
  // write_manifest_vtk("ez", dt, nt, sampling_rate, num_ranks);
  // write_manifest_vtk("hx", dt, nt, sampling_rate, 1);
  // write_manifest_vtk("hy", dt, nt, sampling_rate, 1);

  double time = GET_TIME() - start;
  if (rank == num_ranks - 1) {
    printf("\nDone: %g seconds (%g MUpdates/s)\n", time,
         1.e-6 * (double)nx * (double)ny * (double)nz * (double)nt / time);
  }

  free_data(&ex);
  free_data(&ey);
  free_data(&ez);
  free_data(&hx);
  free_data(&hy);
  free_data(&hz);

  free(partitions);
  free(row_buffer);
  free(col_buffer);
  free(depth_buffer);
  free(recv_row_buffer);
  free(recv_col_buffer);
  free(recv_depth_buffer);

  MPI_Finalize();

  return 0;
}

