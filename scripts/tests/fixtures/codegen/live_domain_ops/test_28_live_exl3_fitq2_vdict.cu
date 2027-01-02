}
__global__ void k_p3(int* errs) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= 65536) return;
  uint32_t p = gpu_triage_cg::exl3_hash_u32((uint32_t)i);
  uint32_t s = gpu_triage_cg::exl3_bytesum_sum(p);
  uint32_t ref_s = (p&255u)+((p>>8)&255u)+((p>>16)&255u)+((p>>24)&255u);
  if (s != ref_s) atomicAdd(errs, 1);
}
int main(){ int* d=nullptr, h=99; cudaMalloc(&d,4); cudaMemset(d,0,4); k_p3<<<256,256>>>(d); cudaMemcpy(&h,d,4,cudaMemcpyDeviceToHost); cudaFree(d); std::printf("EXL3_PRIM_ERRS=%d\n", h); return h ? 1 : 0; }
