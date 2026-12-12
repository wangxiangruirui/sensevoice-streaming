#include <cmath>
#include <algorithm>
#include <vector>

// Log CTC forward recursion with conditional prefix risk. Back-propagate
// reach probability and probability-weighted future cost through each arc.
extern "C" double ctc_risk(int T, int U, int stride, const double* x, const int* id,
                           const double* cost, double* grad) {
    const int S=2*U+1;
    const size_t N=size_t(T+1)*S;
    std::vector<double> logz(N,-INFINITY), mean(N), post(N), future(N);
    logz[0]=0;
    auto jump=[&](int s){return s>=3 && (s&1) && id[s/2]!=id[s/2-1];};
    for(int t=0;t<T;++t) for(int s=0;s<S;++s){
        int i=t*S+s, j=i+S, n=jump(s)?2:(s>0);
        double m=logz[i];
        for(int k=1;k<=n;++k) m=std::max(m,logz[i-k]);
        if(!std::isfinite(m)) continue;
        double z=0,e=0;
        for(int k=0;k<=n;++k){
            double w=std::exp(logz[i-k]-m);
            z+=w;
            e+=w*(mean[i-k]+((s&1)&&k?cost[t*U+s/2]:0));
        }
        logz[j]=m+std::log(z)+x[t*stride+((s&1)?s/2+1:0)];
        mean[j]=e/z;
    }
    int end=T*S+S-1;
    double m=std::max(logz[end],logz[end-1]);
    if(!std::isfinite(m)) return NAN;
    double z=std::exp(logz[end]-m)+std::exp(logz[end-1]-m);
    double loss=0;
    for(int j=end-1;j<=end;++j){
        post[j]=std::exp(logz[j]-m)/z;
        loss+=post[j]*mean[j];
    }
    for(int t=T-1;t>=0;--t) for(int s=0;s<S;++s){
        int i=t*S+s,j=i+S,n=jump(s)?2:(s>0);
        if(!post[j]) continue;
        int col=t*stride+((s&1)?s/2+1:0);
        grad[col]+=post[j]*(mean[j]-loss)+future[j];
        double norm=logz[j]-x[col];
        for(int k=0;k<=n;++k){
            double p=std::exp(logz[i-k]-norm);
            post[i-k]+=p*post[j];
            future[i-k]+=p*(future[j]+post[j]*((s&1)&&k?cost[t*U+s/2]:0));
        }
    }
    return loss;
}
