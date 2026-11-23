#ifndef KNN2_MPI_UTILS_H
#define KNN2_MPI_UTILS_H

#include <mpi.h>
#include <vector>
#include "sample.h"

namespace mpi {

// Rango del proceso actual dentro de MPI_COMM_WORLD.
int rank();

// Número total de procesos MPI.
int size();

// True solo en el proceso 0 (el que imprime resultados).
bool isRoot();

// Difunde las muestras desde el proceso 0 al resto (MPI_Bcast).
// Asume que todas las muestras comparten las mismas dimensiones de imagen
// (rows/cols), lo cual se cumple para MNIST.
void broadcastSamples(std::vector<TSample>& samples);

} // namespace mpi

#endif
