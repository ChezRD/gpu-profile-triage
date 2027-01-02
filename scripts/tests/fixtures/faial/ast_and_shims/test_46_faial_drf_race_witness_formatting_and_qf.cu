__global__ void k_cidd_scatter(const int* flags, int* dst) {
    int lane = threadIdx.x & 31;
    unsigned mask = (1u << lane) - 1u;
    int keep = flags[threadIdx.x] > 0;
    unsigned km = __ballot_sync(0xFFFFFFFFu, keep);
    int off = __popc(km & mask);
    if (keep) dst[off] = threadIdx.x;
}
