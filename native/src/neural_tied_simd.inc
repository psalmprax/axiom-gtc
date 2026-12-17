namespace {
using FloatDot=double(*)(const double*,const double*,size_t);
using FloatGrad=void(*)(double*,double*,const double*,const double*,size_t,double);
double float_dot_scalar(const double* x,const double* w,size_t n){double z=0;for(size_t i=0;i<n;++i)z+=x[i]*w[i];return z;}
void float_grad_scalar(double* dx,double* dw,const double* x,const double* w,size_t n,double g){for(size_t i=0;i<n;++i){dx[i]+=g*w[i];dw[i]+=g*x[i];}}
#ifdef GTC_NEURAL_X86
__attribute__((target("avx2,fma"))) double float_dot_avx2(const double* x,const double* w,size_t n){
    __m256d a=_mm256_setzero_pd(),b=a;size_t i=0;
    for(;i+8<=n;i+=8){a=_mm256_fmadd_pd(_mm256_loadu_pd(x+i),_mm256_loadu_pd(w+i),a);b=_mm256_fmadd_pd(_mm256_loadu_pd(x+i+4),_mm256_loadu_pd(w+i+4),b);}
    alignas(32) double t[4];_mm256_store_pd(t,_mm256_add_pd(a,b));return (t[0]+t[1]+t[2]+t[3])+float_dot_scalar(x+i,w+i,n-i);
}
__attribute__((target("avx2,fma"))) void float_grad_avx2(double* dx,double* dw,const double* x,const double* w,size_t n,double g){
    const auto v=_mm256_set1_pd(g);size_t i=0;
    for(;i+4<=n;i+=4){_mm256_storeu_pd(dx+i,_mm256_fmadd_pd(v,_mm256_loadu_pd(w+i),_mm256_loadu_pd(dx+i)));_mm256_storeu_pd(dw+i,_mm256_fmadd_pd(v,_mm256_loadu_pd(x+i),_mm256_loadu_pd(dw+i)));}
    float_grad_scalar(dx+i,dw+i,x+i,w+i,n-i,g);
}
#endif
bool float_simd(){
#ifdef GTC_NEURAL_X86
    return __builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma");
#else
    return false;
#endif
}
FloatDot choose_float_dot(){
#ifdef GTC_NEURAL_X86
    if(float_simd())return float_dot_avx2;
#else
    (void)float_simd();
#endif
    return float_dot_scalar;
}
FloatGrad choose_float_grad(){
#ifdef GTC_NEURAL_X86
    if(float_simd())return float_grad_avx2;
#endif
    return float_grad_scalar;
}
}
