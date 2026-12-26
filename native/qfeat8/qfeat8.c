/* Classical numerical simulator for the exact existing 8-qubit RY/CNOT block.
   All weights, states and gradients are double; no physical quantum claim. */
#include <math.h>
#include <stddef.h>
#include <string.h>
#define N 256
#define Q 8
#define F 23
#define MAX_ROWS 1024
#define HALF_PI 1.57079632679489661923132169163975144

unsigned qfeat8_abi(void){return 1;}
static int bit(int q){return 1<<(7-q);}
static void ry(double *s,int q,double angle){
    const int m=bit(q);const double c=cos(angle/2),t=sin(angle/2);
    for(int base=0;base<N;base+=2*m)for(int j=0;j<m;j++){
        int i=base+j;double a=s[i],b=s[i+m];s[i]=c*a-t*b;s[i+m]=t*a+c*b;
    }
}
static void cx(double *s,int q){
    int a=bit(q),b=bit(q+1);
    for(int i=0;i<N;i++)if((i&a)&&!(i&b)){double t=s[i];s[i]=s[i|b];s[i|b]=t;}
}
static void ent(double*s,int layer,int inverse){
    int order[7],n=0;
    for(int p=0;p<2;p++)for(int q=(layer%2)^p;q<Q-1;q+=2)order[n++]=q;
    if(inverse)for(int i=n-1;i>=0;i--)cx(s,order[i]);
    else for(int i=0;i<n;i++)cx(s,order[i]);
}
static void prepare(double*s,const double*x,const double*t){
    memset(s,0,N*sizeof(double));s[0]=1.;
    /* RY(angle) and RY(theta) on the same initial site commute and merge. */
    for(int q=0;q<Q;q++)ry(s,q,HALF_PI*x[q]+t[q]);
    ent(s,0,0);
    for(int q=0;q<Q;q++)ry(s,q,t[Q+q]);
    ent(s,1,0);
}
static void features(const double*s,double*f){
    memset(f,0,F*sizeof(double));
    for(int i=0;i<N;i++){
        double p=s[i]*s[i];
        for(int q=0;q<Q;q++)f[q]+=(i&bit(q))?-p:p;
        for(int q=0;q<Q-1;q++)f[Q+q]+=(((i&bit(q))!=0)^((i&bit(q+1))!=0))?-p:p;
    }
    for(int q=0;q<Q;q++){int m=bit(q);double sum=0.;
        for(int base=0;base<N;base+=2*m)for(int j=0;j<m;j++)sum+=s[base+j]*s[base+j+m];
        f[2*Q-1+q]=2*sum;
    }
}
static int finite_array(const double*v,size_t n){if(!v)return 0;for(size_t i=0;i<n;i++)if(!isfinite(v[i]))return 0;return 1;}
int qfeat8_forward(size_t rows,const double*x,const double*t,double*out){
    if(!rows||rows>MAX_ROWS||!out||!finite_array(x,rows*Q)||!finite_array(t,2*Q))return -1;
    for(size_t r=0;r<rows;r++){double s[N];prepare(s,x+r*Q,t);features(s,out+r*F);}
    return 0;
}
static double angle_grad(const double*s,const double*a,int q){
    int m=bit(q);double sum=0.;
    for(int base=0;base<N;base+=2*m)for(int j=0;j<m;j++){int i=base+j;sum+=a[i+m]*s[i]-a[i]*s[i+m];}
    return .5*sum;
}
int qfeat8_backward(size_t rows,const double*x,const double*t,const double*g,double*dx,double*dt){
    if(!rows||rows>MAX_ROWS||!dx||!dt||!finite_array(x,rows*Q)||!finite_array(t,2*Q)||!finite_array(g,rows*F))return -1;
    memset(dt,0,2*Q*sizeof(double));
    for(size_t r=0;r<rows;r++){
        double s[N],a[N];const double*up=g+r*F;prepare(s,x+r*Q,t);
        for(int i=0;i<N;i++){
            double diag=0.,flip=0.;
            for(int q=0;q<Q;q++){diag+=(i&bit(q))?-up[q]:up[q];flip+=up[2*Q-1+q]*s[i^bit(q)];}
            for(int q=0;q<Q-1;q++)diag+=(((i&bit(q))!=0)^((i&bit(q+1))!=0))?-up[Q+q]:up[Q+q];
            a[i]=2*(diag*s[i]+flip);
        }
        ent(s,1,1);ent(a,1,1);
        for(int q=Q-1;q>=0;q--){
            dt[Q+q]+=angle_grad(s,a,q);
            ry(s,q,-t[Q+q]);ry(a,q,-t[Q+q]);
        }
        ent(s,0,1);ent(a,0,1);
        for(int q=0;q<Q;q++){
            double v=angle_grad(s,a,q);
            dt[q]+=v;dx[r*Q+q]=HALF_PI*v;
        }
    }
    return 0;
}
