#include "knn.h"
#include "mnist.h"
#include "mpi_utils.h"

#include <algorithm>
#include <stdexcept>
#include <cmath>
#include <iostream>
#include <map>
#include <vector>

using namespace knn;

/// <summary>
/// Computes the euclidean distance between two samples.
/// </summary>
/// <param name="a">The first sample.</param>
/// <param name="b">The second sample.</param>
/// <returns>
/// The distance between the two samples.
/// </returns>
float euclidean(const TSample &a, const TSample &b)
{
    if (a.image.rows != b.image.rows || a.image.cols != b.image.cols)
        throw std::invalid_argument("Image dimensions differ");
    float sum = 0.0f;
    const float *imageA = a.image.pixels.data();
    const float *imageB = b.image.pixels.data();

    for(int i=0;i<a.image.rows*a.image.cols;i++)
    {
    	float diff = imageA[i] - imageB[i];
        sum += diff * diff;
    }
    
    return std::sqrt(sum);
}

/// <summary>
/// Struct that represents the result of comparing an input sample with one of the traininig samples.
/// </summary>
typedef struct KNNResult
{
    /// <summary>
    /// Creates a new instance of the KNNResult.
    /// </summary>
    KNNResult()
    {
        this->label = 0;
        this->distance = 0.0;
    };
    
    /// <summary>
    /// Creates a new instance of the KNNResult.
    /// </summary>
    /// <param name="label">The label of the training sample.</param>
    /// <param name="distance">The distance between the training sample and the test sample.</param>
    KNNResult(int label, float distance)
    {
        this->label = label;
        this->distance = distance;
    };
    
    /// <summary>
    /// Classifies the specified sample.
    /// </summary>
    /// <param name="testSample">The test sample.</param>
    /// <param name="trainingSample">The training sample.</param>
    KNNResult(const TSample &testSample, const TSample &trainingSample)
    {
        this->label = trainingSample.label;
        this->distance = euclidean(testSample, trainingSample);
    };
    
    /// <summary>
    /// Determines whether this instance is closer than another instance.
    /// </summary>
    /// <param name="b">The other result to compare.</param>
    /// <returns>
    /// True if this instance is closer than the other instance.
    /// </returns>
    bool operator<(const KNNResult &b) const
    {
        return this->distance < b.distance;
    }
    
    /// <summary>
    /// The label of the training sample.
    /// </summary>
    int label;
    
    /// <summary>
    /// The distance between the test sample and the training sample.
    /// </summary>
    float distance;
}KNNResult;

/// <summary>
/// Computes an histogram of labels of the specified k results.
/// </summary>
/// <param name="results">The results of the KNN ordered by distance.</param>
/// <returns>
/// A map with the label as key and the frequency as value.
/// </returns>
std::map<int, int> histogram(const std::vector<KNNResult> &results, int k)
{
    std::map<int, int> votes;
    for(int i=0;i<k;i++)
    {
        votes[results[i].label]++;
    }
    
    return votes;
}

/// <summary>
/// Calculates the mode label of the specified histogram.
/// </summary>
/// <param name="histogram">A map representing an histogram of label and their frequency.</param>
/// <returns>
/// The most frequent label.
/// </returns>
int maxVotesLabel(std::map<int, int> histogram)
{
    int maxVotes = 0;
    int maxLabel = 0;
    std::map<int, int>::iterator itr;
    for (itr = histogram.begin(); itr != histogram.end(); ++itr) {
        if(itr->second > maxVotes) {
            maxVotes = itr->second;
            maxLabel = itr->first;
        }
    }
    
    return maxLabel;
}

/// <summary>
/// Classifies the specified sample.
/// </summary>
/// <param name="test">The test sample to be classified.</param>
/// <returns>
/// An integer that represents the most common label of the k nearest neighbors of the test samples.
/// </returns>
int KNN::classify(const TSample &test) const
{
    if (k < 1 || static_cast<std::size_t>(k) > train.size())
        throw std::invalid_argument("k must be between 1 and the training size");
    std::vector<KNNResult> results;
    for(int i=0;i<this->train.size();i++)
    {
        results.push_back(KNNResult(test, this->train[i]));
    }
    
    std::sort(results.begin(), results.end());
    
    return maxVotesLabel(histogram(results, this->k));
}

/// <summary>
/// Classifies and evaluates performance with the specified samples.
///
/// Paralelización MPI: el test se reparte en bloques contiguos entre los
/// procesos. Cada proceso clasifica su bloque, cuenta sus aciertos locales y
/// luego:
///   - MPI_Allreduce: suma los aciertos para obtener el total.
///   - MPI_Gatherv:  recoge las etiquetas en el proceso 0.
/// El vector `test` debe ser idéntico en todos los procesos (se consigue
/// difundiéndolo con mpi::broadcastSamples).
/// </summary>
double KNN::classifyAndEvaluate(const std::vector<TSample> &test, std::vector<int> &labels) const
{
    if (test.empty()) throw std::invalid_argument("Test set is empty");

    const int rank = mpi::rank();
    const int nproc = mpi::size();
    const std::size_t total = test.size();

    // Reparto contiguo del test: [begin, end) para este proceso.
    const std::size_t begin = total * static_cast<std::size_t>(rank) / static_cast<std::size_t>(nproc);
    const std::size_t end   = total * static_cast<std::size_t>(rank + 1) / static_cast<std::size_t>(nproc);
    const std::size_t localCount = end - begin;

    int localMatches = 0;
    std::vector<int> localLabels;
    localLabels.reserve(localCount);

    for(std::size_t i = begin; i < end; i++)
    {
        if (mpi::isRoot())
            std::cout<<i<<"/"<<total<<"\r"<<std::flush;
        int label = this->classify(test[i]);
        localLabels.push_back(label);
        
        if(label == test[i].label) localMatches++;
    }

    // Reducción global del número de aciertos.
    int totalMatches = 0;
    MPI_Allreduce(&localMatches, &totalMatches, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    // Recogida de etiquetas en el proceso raíz (ordenadas por índice de test).
    int localCountInt = static_cast<int>(localCount);
    std::vector<int> counts(static_cast<std::size_t>(nproc));
    MPI_Allgather(&localCountInt, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

    std::vector<int> displs(static_cast<std::size_t>(nproc), 0);
    if (mpi::isRoot()) {
        labels.resize(total);
        for (int p = 1; p < nproc; ++p)
            displs[static_cast<std::size_t>(p)] = displs[static_cast<std::size_t>(p - 1)] + counts[static_cast<std::size_t>(p - 1)];
    }

    // Con count 0, el puntero de envío puede ser null; se usa un dummy para
    // evitar problemas con implementaciones de MPI estrictas.
    static int dummy = 0;
    const int* sendbuf = localLabels.empty() ? &dummy : localLabels.data();
    MPI_Gatherv(sendbuf, localCountInt, MPI_INT,
                mpi::isRoot() ? labels.data() : nullptr,
                counts.data(), displs.data(), MPI_INT, 0, MPI_COMM_WORLD);

    return totalMatches / static_cast<double>(total);
}
