using namespace gpu_triage_cg;
__global__ void k_prims(int* errs) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int e = 0;
  const double e2m1[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  for (uint32_t c = 0; c < 128u; ++c) {
    uint32_t lo = 0, hi = 0; e2m1_ue4m3_table_sm89(c, lo, hi);
    float sc = (c == 127u) ? 0.0f : e4m3fn_byte_to_f32(c) * (1.0f / 256.0f);
    for (uint32_t n = 0; n < 16u; ++n) {
      uint32_t pk = e2m1_ue4m3_lookup4(n | (n<<4) | (n<<8) | (n<<12), lo, hi);
      float got = e4m3fn_byte_to_f32(pk & 0xFFu);
      double ref = ((n & 8u) ? -1.0 : 1.0) * e2m1[n & 7u] * sc;
      if (c == 127u) { if (got != 0.0f) ++e; }
      else if (c >= 80u) {
        float ref_q = e4m3fn_byte_to_f32(f32x2_to_e4m3x2_sm89(static_cast<float>(ref), 0.0f) & 0xFFu);
        if (std::fabs(got - ref_q) > 1e-6f && std::fabs(got - ref) / (std::fabs(ref) + 1e-9) > 0.08) ++e;
      }
    }
  }
  for (uint32_t b = 0; b < 256u; ++b) {
    float v4 = e4m3fn_byte_to_f32(b);
    if ((b & 0x7Fu) == 0x7Fu) { if (!std::isnan(v4)) ++e; }
    else if (!std::isfinite(v4)) ++e;
    float v5 = e5m2_byte_to_f32(b);
    if (((b >> 2) & 31u) == 31u) { if ((b & 3u) ? !std::isnan(v5) : !std::isinf(v5)) ++e; }
    else if (!std::isfinite(v5)) ++e;
  }
  for (int k = 0; k < 243; ++k) {
    uint32_t b = static_cast<uint32_t>((k * 256 + 242) / 243);
    uint32_t lo = b, hi = b; int rec = 0;
    for (int s = 0; s < 5; ++s) { uint32_t t = trit5_step4(lo, hi) & 0xFFu; rec = rec * 3 + static_cast<int>(t); }
    if (rec != k) ++e;
  }
  for (uint32_t v = 0; v < 16u; ++v) {
    uint32_t w = spread1_pm1_s8x4(v);
    for (int i = 0; i < 4; ++i) { int8_t g = static_cast<int8_t>((w >> (i*8)) & 0xFFu); if (g != (((v>>i)&1u) ? 1 : -1)) ++e; }
  }
  const int8_t iq4[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
  for (uint32_t b = 0; b < 256u; ++b) {
    uint32_t ev=0, od=0; decode_iq4_nl_8(b, ev, od);
    if (static_cast<int8_t>(ev & 0xFFu) != iq4[b & 15u] || static_cast<int8_t>(od & 0xFFu) != iq4[b >> 4]) ++e;
  }
  *errs = e;
}
int main() { int *de=nullptr, he=99; cudaMalloc(&de,4); k_prims<<<1,1>>>(de); cudaMemcpy(&he,de,4,cudaMemcpyDeviceToHost); cudaFree(de); std::printf("PRIM_ERRS=%d\n", he); return he ? 1 : 0; }
