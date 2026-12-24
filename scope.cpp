#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#ifdef __SSE2__
#include <emmintrin.h>
#endif
#include "model.h"

int dot(const int8_t* x, const int8_t* w) {
#ifdef __SSE2__
    // A negative input selects two's complement negation. Weights exclude -128.
    auto sum = _mm_setzero_si128();
    auto zero = _mm_setzero_si128();
    for (int k=0; k<128; k+=16) {
        auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x+k));
        auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w+k));
        auto mask = _mm_cmpgt_epi8(zero,a);
        auto p = _mm_sub_epi8(_mm_xor_si128(b,mask),mask);
        auto sign = _mm_cmpgt_epi8(zero,p);
        sum = _mm_add_epi16(sum,_mm_unpacklo_epi8(p,sign));
        sum = _mm_add_epi16(sum,_mm_unpackhi_epi8(p,sign));
    }
    alignas(16) int16_t lanes[8];
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes),sum);
    int s=0;
    for (int v:lanes) s+=v;
#else
    int s=0;
    for(int k=0;k<128;k++) s+=x[k]*w[k];
#endif
    return s;
}

template<bool hybrid>
void infer(const int8_t* x, float* out) {
    std::copy_n(offset,5,out);
    for(int j=0;j<64;j++) {
        float v=0;
        if constexpr(hybrid) v=dot(x,quant+j*128)*scales[j];
        else for(int k=0;k<128;k++) v+=x[k]*weights[j*128+k];
        // Fuse bias and ReLU into the output projection without a hidden buffer.
        v=std::max(0.f,v+bias[j]);
        for(int c=0;c<5;c++) out[c]+=v*head[c*64+j];
    }
}

#ifdef TEST
constexpr int N=2500;
int8_t cases[N][128];
int expected[N][64];
float ref[N][5], fp[N][5];
volatile float sink;
template<bool hybrid>
void bench() {
    double times[11];
    for(double& t:times) {
        auto start=std::chrono::steady_clock::now();
        float total=0, out[5];
        for(auto& x:cases) {
            infer<hybrid>(x,out);
            total+=*std::max_element(out,out+5);
        }
        sink=total;
        t=std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count()/N;
    }
    std::sort(times,times+11);
    std::cout<<(hybrid?"Hybrid":"FP32")<<" median ns/trace "<<times[5]<<"\n";
}
int main() {
    std::ifstream in("build/cases.bin",std::ios::binary);
    auto read=[&](auto& a){in.read(reinterpret_cast<char*>(&a),sizeof(a));};
    read(cases); read(expected); read(ref); read(fp);
    if(!in) return 1;
    float err=0;
    for(int i=0;i<N;i++) {
        for(int j=0;j<64;j++)
            if(dot(cases[i],quant+j*128)!=expected[i][j]) return 2;
        float a[5],b[5];
        infer<true>(cases[i],a); infer<false>(cases[i],b);
        for(int c=0;c<5;c++) {
            err=std::max({err,std::abs(a[c]-ref[i][c]),std::abs(b[c]-fp[i][c])});
            if(!std::isfinite(a[c]+b[c]) || err>0.001f) return 3;
        }
    }
    std::cout<<"160000 dots exact, max logit error "<<err<<"\n";
    bench<false>(); bench<true>();
}
#else
int main() {
    std::string s;
    const char* names[]={"clean","missing","runt","extra","late"};
    while(std::cin>>s) {
        if(s.size()!=128 || s.find_first_not_of("01")!=std::string::npos) {
            std::cerr<<"Expected 128 binary samples per trace\n";
            return 1;
        }
        int8_t x[128];
        for(int i=0;i<128;i++) x[i]=s[i]=='1'?1:-1;
        float out[5];
        infer<true>(x,out);
        std::cout<<names[std::max_element(out,out+5)-out]<<"\n";
    }
}
#endif
