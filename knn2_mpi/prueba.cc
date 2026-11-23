#include <math.h>
#include <cstdlib> // Incluido para el uso de atoi
#include <iostream>
#include <mpi.h>
using namespace std;
 
int main(int argc, char *argv[]) 
{ 	
	int size, rank, n, globalpi;
	
	MPI_Init(&argc, &argv);
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	// Calculo de PI
	if(rank==0){
		n;
		cout<<"introduce la precision del calculo (n > 0): ";
		cin>>n;
	}

	MPI_Bcast(&n,1,MPI_INT, 0, MPI_COMM_WORLD);
    if(n <=0){
		MPI_Finalize();
		exit(0);
	}
	double PI25DT = 3.141592653589793238462643;
	double h = 1.0 / (double) n;
	double sum = 0.0;
	for (int i = rank+1; i <= n; i += size) {
		double x = h * ((double)i - 0.5);
		sum += (4.0 / (1.0 + x*x));
	}
	double pi = sum * h;

	MPI_Reduce(&pi,&globalpi,1,MPI_DOUBLE,MPI_SUM, 0, MPI_COMM_WORLD);
	if(rank == 0) cout << "El valor aproximado de PI es: " << pi << ", con un error de " << fabs(pi - PI25DT) << endl;

	MPI_Finalize();
	return 0;
 
}