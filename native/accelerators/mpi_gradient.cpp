#include <mpi.h>
#include <cstddef>
#include <cstdint>
// All ranks must call in the same order, with disjoint valid buffers.
// local is a SUM of per-example gradients, not an already averaged gradient.
// MPI initialization, communicator lifetime and error policy owned by caller.
extern "C" int gtc_mpi_mean_f64(const double* local,double* result,size_t count,uint64_t examples){
 int initialized=0,finalized=0;
 if(MPI_Initialized(&initialized)!=MPI_SUCCESS||!initialized||MPI_Finalized(&finalized)!=MPI_SUCCESS||finalized)return 1;
 uint64_t info[3]={uint64_t(count),examples,(!local||!result||!count||count>10000000||!examples||examples>1000000000||local==result)?1UL:0UL},lo[3],hi[3];
 if(MPI_Allreduce(info,lo,3,MPI_UINT64_T,MPI_MIN,MPI_COMM_WORLD)!=MPI_SUCCESS||MPI_Allreduce(info,hi,3,MPI_UINT64_T,MPI_MAX,MPI_COMM_WORLD)!=MPI_SUCCESS)return 2;
 if(hi[2]||lo[0]!=hi[0])return 1;
 uint64_t total=0;
 if(MPI_Allreduce(&examples,&total,1,MPI_UINT64_T,MPI_SUM,MPI_COMM_WORLD)!=MPI_SUCCESS||!total)return 2;
 if(MPI_Allreduce(local,result,static_cast<int>(count),MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD)!=MPI_SUCCESS)return 2;
 for(size_t i=0;i<count;++i)result[i]/=static_cast<double>(total);
 return 0;
}
