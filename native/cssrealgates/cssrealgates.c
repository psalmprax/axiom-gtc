/* In-place real logical RY/CNOT kernels for independent compact states. */
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#define MAX_ROWS 1024
#define MAX_WIDTH 65536
unsigned cssrealgates_abi(void){return 1;}
static int domain(double*s,size_t rows,size_t width){
    return s&&rows&&rows<=MAX_ROWS&&width&&width<=MAX_WIDTH&&!(width&(width-1));
}
int cssrealgates_ry(double*s,size_t rows,size_t width,unsigned site,const double*angles,size_t count){
    if(!domain(s,rows,width)||!angles||(count!=1&&count!=rows)||site>=16||((size_t)1<<site)>=width)return -1;
    for(size_t r=0;r<count;r++)if(!isfinite(angles[r]))return -1;
    size_t m=(size_t)1<<site;
    for(size_t r=0;r<rows;r++){
        double *v=s+r*width;double a=angles[count==1?0:r],c=cos(a/2),t=sin(a/2);
        for(size_t base=0;base<width;base+=2*m)for(size_t j=0;j<m;j++){
            size_t i=base+j;double x=v[i],y=v[i+m];v[i]=c*x-t*y;v[i+m]=t*x+c*y;
        }
    }
    return 0;
}
int cssrealgates_cnot(double*s,size_t rows,size_t width,unsigned control,unsigned target){
    if(!domain(s,rows,width)||control==target||control>=16||target>=16||((size_t)1<<control)>=width||((size_t)1<<target)>=width)return -1;
    size_t c=(size_t)1<<control,t=(size_t)1<<target;
    for(size_t r=0;r<rows;r++){
        double *v=s+r*width;
        for(size_t i=0;i<width;i++)if((i&c)&&!(i&t)){double a=v[i];v[i]=v[i|t];v[i|t]=a;}
    }
    return 0;
}
