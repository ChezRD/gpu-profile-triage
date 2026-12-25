#pragma once
#include <stdint.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

typedef uint8_t  __nv_fp8_storage_t;
typedef uint16_t __nv_fp8x2_storage_t;
typedef uint32_t __nv_fp8x4_storage_t;

enum __nv_saturation_t {
  __NV_NOSAT = 0,
  __NV_SATFINITE = 1
};

enum __nv_fp8_interpretation_t {
  __NV_E4M3 = 0,
  __NV_E5M2 = 1
};

struct __nv_fp8_e4m3 {
  __nv_fp8_storage_t __x;
  __host__ __device__ __nv_fp8_e4m3();
  __host__ __device__ explicit __nv_fp8_e4m3(float f);
  __host__ __device__ explicit __nv_fp8_e4m3(double d);
  __host__ __device__ explicit __nv_fp8_e4m3(__half h);
  __host__ __device__ explicit __nv_fp8_e4m3(__nv_bfloat16 b);
  __host__ __device__ explicit operator float() const;
  __host__ __device__ explicit operator __half() const;
};

struct __nv_fp8_e5m2 {
  __nv_fp8_storage_t __x;
  __host__ __device__ __nv_fp8_e5m2();
  __host__ __device__ explicit __nv_fp8_e5m2(float f);
  __host__ __device__ explicit __nv_fp8_e5m2(double d);
  __host__ __device__ explicit __nv_fp8_e5m2(__half h);
  __host__ __device__ explicit __nv_fp8_e5m2(__nv_bfloat16 b);
  __host__ __device__ explicit operator float() const;
  __host__ __device__ explicit operator __half() const;
};

struct __nv_fp8x2_e4m3 {
  __nv_fp8x2_storage_t __x;
  __host__ __device__ __nv_fp8x2_e4m3();
  __host__ __device__ explicit __nv_fp8x2_e4m3(float2 f);
  __host__ __device__ explicit __nv_fp8x2_e4m3(__half2 h);
  __host__ __device__ explicit operator float2() const;
};

struct __nv_fp8x2_e5m2 {
  __nv_fp8x2_storage_t __x;
  __host__ __device__ __nv_fp8x2_e5m2();
  __host__ __device__ explicit __nv_fp8x2_e5m2(float2 f);
  __host__ __device__ explicit __nv_fp8x2_e5m2(__half2 h);
  __host__ __device__ explicit operator float2() const;
};

struct __nv_fp8x4_e4m3 {
  __nv_fp8x4_storage_t __x;
  __host__ __device__ __nv_fp8x4_e4m3();
  __host__ __device__ explicit __nv_fp8x4_e4m3(float4 f);
  __host__ __device__ explicit operator float4() const;
};

struct __nv_fp8x4_e5m2 {
  __nv_fp8x4_storage_t __x;
  __host__ __device__ __nv_fp8x4_e5m2();
  __host__ __device__ explicit __nv_fp8x4_e5m2(float4 f);
  __host__ __device__ explicit operator float4() const;
};

__host__ __device__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(
    float x, __nv_saturation_t saturate, __nv_fp8_interpretation_t fp8_interpretation);
__host__ __device__ __nv_fp8x2_storage_t __nv_cvt_float2_to_fp8x2(
    float2 x, __nv_saturation_t saturate, __nv_fp8_interpretation_t fp8_interpretation);
__host__ __device__ unsigned short __nv_cvt_fp8_to_halfraw(
    __nv_fp8_storage_t x, __nv_fp8_interpretation_t fp8_interpretation);
__host__ __device__ unsigned int __nv_cvt_fp8x2_to_halfraw2(
    __nv_fp8x2_storage_t x, __nv_fp8_interpretation_t fp8_interpretation);
