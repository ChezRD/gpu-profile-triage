struct Tile { unsigned long long scale_ptr; };
__global__ void k_bad(Tile* tile, unsigned long long* consumed_seq, int dim_k, int rank) {
    const int d_use = min(32, dim_k);
    const int r_use = (rank < 32) ? rank : 32;
    tile->scale_ptr = 0ULL;
    if (gridDim.x == 1u && threadIdx.x == 0) {
        __threadfence_system();
        consumed_seq[0] = (unsigned long long)(d_use + r_use);
    }
}
