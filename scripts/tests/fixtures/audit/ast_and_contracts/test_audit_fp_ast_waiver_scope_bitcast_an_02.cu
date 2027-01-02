namespace ns_a {
// SMEM_BYTE_WIDE_OK(reason=ablation_regression, proof=packed uint32 regressed +120ms on sm_89)
__global__ void k_work(int8_t* out) { out[0] = 1; }
}
namespace ns_b {
__global__ void k_work(int8_t* out) { out[0] = 2; }
}
