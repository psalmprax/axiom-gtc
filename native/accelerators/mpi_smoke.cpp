#include <mpi.h>
#include <cstddef>
#include <cstdint>
#include <cmath>
extern "C" int gtc_mpi_mean_f64(const double*,double*,size_t,uint64_t);
int main(int argc,char**argv){
 MPI_Init(&argc,&argv);int r=0,n=0;MPI_Comm_rank(MPI_COMM_WORLD,&r);MPI_Comm_size(MPI_COMM_WORLD,&n);
 double x[3]={double((r+1)*(r+1)),double(r+1),0},y[3]{};
 int bad=(n!=2||gtc_mpi_mean_f64(x,y,3,r+1)||std::abs(y[0]-5.0/3)>1e-12||y[1]!=1||y[2]!=0);
 // Collective shape mismatch must reject on every rank, before reading data.
 if(gtc_mpi_mean_f64(x,y,r==0?2:3,r+1)!=1)bad=1;
 int all=0;MPI_Allreduce(&bad,&all,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);MPI_Finalize();return all;
}
