// Rectified/pinhole fast path. Distorted calibrations remain on the CPU backend.
#include <cuda_runtime.h>
#include <librealsense2/rs.h>
#include <cstdint>

namespace {
struct Buffers {
  uint16_t *depth = nullptr;
  float *xyz = nullptr, *pixels = nullptr;
  uint8_t *valid = nullptr;
  size_t capacity = 0;
  void clear() {
    cudaFree(depth); cudaFree(xyz); cudaFree(pixels); cudaFree(valid);
    depth=nullptr; xyz=nullptr; pixels=nullptr; valid=nullptr; capacity=0;
  }
  ~Buffers() { clear(); }
  bool reserve(size_t n) {
    if(n<=capacity) return true;
    clear();
    if(cudaMalloc(&depth,n*sizeof(uint16_t)) != cudaSuccess ||
       cudaMalloc(&xyz,n*3*sizeof(float)) != cudaSuccess ||
       cudaMalloc(&pixels,n*2*sizeof(float)) != cudaSuccess ||
       cudaMalloc(&valid,n) != cudaSuccess) { clear(); return false; }
    capacity=n; return true;
  }
};
__global__ void project(const uint16_t *depth,int w,int n,float scale,
                       rs2_intrinsics d,rs2_extrinsics e,rs2_intrinsics c,
                       float *xyz,float *pixels,uint8_t *valid) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n) return;
  valid[i]=depth[i]!=0;
  float x=0,y=0,z=0,u=-1,v=-1;
  if(depth[i]) {
    z=depth[i]*scale;
    x=((float(i%w)-d.ppx)/d.fx)*z;
    y=((float(i/w)-d.ppy)/d.fy)*z;
    float cx=e.rotation[0]*x+e.rotation[3]*y+e.rotation[6]*z+e.translation[0];
    float cy=e.rotation[1]*x+e.rotation[4]*y+e.rotation[7]*z+e.translation[1];
    float cz=e.rotation[2]*x+e.rotation[5]*y+e.rotation[8]*z+e.translation[2];
    if(cz>0) { u=(cx/cz)*c.fx+c.ppx; v=(cy/cz)*c.fy+c.ppy; }
  }
  xyz[3*i]=x; xyz[3*i+1]=y; xyz[3*i+2]=z;
  pixels[2*i]=u; pixels[2*i+1]=v;
}
}
extern "C" const char *realsense_geometry_api_version() { return RS2_API_VERSION_STR; }
extern "C" int realsense_cuda_available() {
  int n=0; return cudaGetDeviceCount(&n)==cudaSuccess && n>0;
}
extern "C" int realsense_deproject_and_project(
    const uint16_t *depth,int w,int h,float scale,const rs2_intrinsics *d,
    const rs2_extrinsics *e,const rs2_intrinsics *c,float *xyz,float *pixels,uint8_t *valid) {
  if(!depth || !d || !e || !c || !xyz || !pixels || !valid || w<=0 || h<=0 || scale<=0) return -1;
  if(d->model!=RS2_DISTORTION_NONE || c->model!=RS2_DISTORTION_NONE) return -2;
  thread_local Buffers b;
  size_t n=size_t(w)*h;
  if(n>2147483647 || !b.reserve(n)) return -3;
  if(cudaMemcpy(b.depth,depth,n*sizeof(uint16_t),cudaMemcpyHostToDevice)!=cudaSuccess) return -3;
  project<<<(n+255)/256,256>>>(b.depth,w,int(n),scale,*d,*e,*c,b.xyz,b.pixels,b.valid);
  if(cudaGetLastError()!=cudaSuccess ||
     cudaMemcpy(xyz,b.xyz,n*3*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess ||
     cudaMemcpy(pixels,b.pixels,n*2*sizeof(float),cudaMemcpyDeviceToHost)!=cudaSuccess ||
     cudaMemcpy(valid,b.valid,n,cudaMemcpyDeviceToHost)!=cudaSuccess) return -3;
  return 0;
}
