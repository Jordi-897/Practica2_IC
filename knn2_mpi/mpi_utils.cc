#include "mpi_utils.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace mpi {

int rank() {
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    return r;
}

int size() {
    int s = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &s);
    return s;
}

bool isRoot() {
    return rank() == 0;
}

void broadcastSamples(std::vector<TSample>& samples) {
    // Número de muestras (MPI_LONG_LONG para evitar desbordamientos).
    long long n = static_cast<long long>(samples.size());
    MPI_Bcast(&n, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    // Dimensiones de imagen, comunes a todo el dataset.
    int rows = 0, cols = 0;
    if (isRoot() && n > 0) {
        rows = samples[0].image.rows;
        cols = samples[0].image.cols;
    }
    MPI_Bcast(&rows, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&cols, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Aplanar etiquetas y píxeles en el proceso raíz.
    std::vector<int> labels(static_cast<std::size_t>(n));
    std::vector<float> pixels(static_cast<std::size_t>(n) * rows * cols);
    if (isRoot()) {
        for (long long i = 0; i < n; ++i) {
            labels[static_cast<std::size_t>(i)] = samples[static_cast<std::size_t>(i)].label;
            const std::ptrdiff_t offset = static_cast<std::ptrdiff_t>(i) * rows * cols;
            std::copy(samples[static_cast<std::size_t>(i)].image.pixels.begin(),
                      samples[static_cast<std::size_t>(i)].image.pixels.end(),
                      pixels.begin() + offset);
        }
    }

    MPI_Bcast(labels.data(), static_cast<int>(n), MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(pixels.data(), static_cast<int>(pixels.size()), MPI_FLOAT, 0, MPI_COMM_WORLD);

    // Reconstruir las muestras en los procesos no raíz.
    if (!isRoot()) {
        samples.clear();
        samples.reserve(static_cast<std::size_t>(n));
        for (long long i = 0; i < n; ++i) {
            const std::ptrdiff_t offset = static_cast<std::ptrdiff_t>(i) * rows * cols;
            std::vector<float> p(pixels.begin() + offset, pixels.begin() + offset + rows * cols);
            samples.emplace_back(Image{rows, cols, std::move(p)}, labels[static_cast<std::size_t>(i)]);
        }
    }
}

} // namespace mpi
