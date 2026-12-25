#ifndef GPU_TRIAGE_CUDA_PROFILER_API_H
#define GPU_TRIAGE_CUDA_PROFILER_API_H
#include <cuda_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum cudaOutputMode {
    cudaKeyValuePair = 0x00,
    cudaCSV = 0x01
} cudaOutputMode_t;

static inline cudaError_t cudaProfilerInitialize(const char *configFile, const char *outputFile, cudaOutputMode_t outputMode) {
    (void)configFile; (void)outputFile; (void)outputMode;
    return cudaSuccess;
}
static inline cudaError_t cudaProfilerStart(void) { return cudaSuccess; }
static inline cudaError_t cudaProfilerStop(void) { return cudaSuccess; }

#ifdef __cplusplus
}
#endif
#endif
