// Standalone DCU diagnostic derived from the algorithm, without R9 source dependencies.
// Fixed FP32 input for all four cells. Only precision and first-pass grid vary.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int lanes = 256;
void check(hipError_t code) {
  if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}

template <typename T>
__device__ T block_max(T value) {
  __shared__ T slots[lanes];
  unsigned int i = threadIdx.x;
  slots[i] = value;
  __syncthreads();
  for (unsigned int step = lanes / 2; step > 0; step /= 2) {
    if (i < step && slots[i + step] > slots[i]) slots[i] = slots[i + step];
    __syncthreads();
  }
  return slots[0];
}

template <typename T, bool multi>
__global__ void first_pass(const float* in, std::size_t n, double* stats) {
  T local = 0;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < n; i += gridDim.x * blockDim.x) {
    const T x = in[2*i];
    const T y = in[2*i+1];
    const T norm = x*x + y*y;
    if (norm > local) local = norm;
  }
  const T value = block_max(local);
  if (threadIdx.x == 0) {
    if (multi) stats[2 + blockIdx.x] = value;
    else {
      stats[0] = value;
      stats[1] = value > 0 ? 1.0 / sqrt(static_cast<double>(value)) : 0.0;
    }
  }
}

__global__ void finish_pass(double* stats, unsigned int count) {
  double local = 0;
  for (unsigned int i=threadIdx.x; i<count; i+=blockDim.x)
    if (stats[2+i] > local) local=stats[2+i];
  const double value=block_max(local);
  if (threadIdx.x == 0) {
    stats[0]=value;
    stats[1]=value>0 ? 1.0/sqrt(value) : 0.0;
  }
}

template <typename T, bool multi>
float measure(const float* in, std::size_t n, double* stats, hipEvent_t a, hipEvent_t b, unsigned int blocks) {
  check(hipEventRecord(a,nullptr));
  hipLaunchKernelGGL((first_pass<T,multi>),dim3(multi?blocks:1),dim3(lanes),0,nullptr,in,n,stats);
  check(hipGetLastError());
  if (multi) {
    hipLaunchKernelGGL(finish_pass,dim3(1),dim3(lanes),0,nullptr,stats,blocks);
    check(hipGetLastError());
  }
  check(hipEventRecord(b,nullptr));
  check(hipEventSynchronize(b));
  float ms = 0;
  check(hipEventElapsedTime(&ms,a,b));
  return ms;
}

int main(int argc, char** argv) try {
  if (argc != 3) throw std::runtime_error("usage: reduction_probe scalar_fp32_le.bin formal_samples");
  const int samples=std::stoi(argv[2]);
  if (samples < 1 || samples > 1000) throw std::runtime_error("formal_samples must be 1..1000");
  std::ifstream file(argv[1],std::ios::binary|std::ios::ate);
  const std::streamoff bytes=file.tellg();
  if (!file || bytes<4 || bytes%4!=0 || bytes>256LL*1024*1024) throw std::runtime_error("invalid FP32 input");
  const std::size_t n=static_cast<std::size_t>(bytes)/sizeof(float);
  std::vector<float> scalar(n), input(n*2);
  file.seekg(0);
  if (!file.read(reinterpret_cast<char*>(scalar.data()),bytes)) throw std::runtime_error("incomplete FP32 input");
  double maximum=0;
  for (std::size_t i=0;i<n;++i) {
    if (!std::isfinite(scalar[i]) || std::abs(scalar[i])>253) throw std::runtime_error("probe range is [-253,253]");
    input[2*i]=scalar[i];
    input[2*i+1]=scalar[i]*0.5f;
    maximum=std::max(maximum,1.25*static_cast<double>(scalar[i])*scalar[i]);
  }
  const unsigned int blocks=static_cast<unsigned int>(std::min<std::size_t>(1024,(n+lanes-1)/lanes));
  float* device=nullptr;
  double* stats=nullptr;
  check(hipMalloc(reinterpret_cast<void**>(&device),input.size()*sizeof(float)));
  check(hipMalloc(reinterpret_cast<void**>(&stats),(blocks+2)*sizeof(double)));
  check(hipMemcpy(device,input.data(),input.size()*sizeof(float),hipMemcpyHostToDevice));
  hipEvent_t start, end;
  check(hipEventCreate(&start));
  check(hipEventCreate(&end));
  using Run = float(*)(const float*,std::size_t,double*,hipEvent_t,hipEvent_t,unsigned int);
  const Run run[] = {measure<double,false>,measure<float,false>,measure<double,true>,measure<float,true>};
  const char* names[] = {"one_fp64","one_fp32","multi_fp64","multi_fp32"};
  std::cout << "round,variant,kernel_ms,max_squared\n" << std::setprecision(16);
  for (int r=-5;r<samples;++r) for (int i=0;i<4;++i) {
    const int v=(i+r+8)%4;
    const float ms=run[v](device,n,stats,start,end,blocks);
    double observed=0;
    check(hipMemcpy(&observed,stats,sizeof(double),hipMemcpyDeviceToHost));
    if (std::abs(maximum-observed)>1e-6*std::max(1.0,maximum))
      throw std::runtime_error(std::string("incorrect reduction: ")+names[v]);
    if (r>=0) std::cout << r+1 << ',' << names[v] << ',' << ms << ',' << observed << '\n';
  }
  check(hipEventDestroy(start));
  check(hipEventDestroy(end));
  check(hipFree(stats));
  check(hipFree(device));
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
