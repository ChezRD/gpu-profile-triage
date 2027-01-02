from __future__ import annotations

from typing import Any

from .common import load_bench_tmpl


def _bench_train_bwd_opt(plan: dict[str, Any], cand: dict[str, Any], kname: str) -> str:
    op = str(plan["op"])
    q = str(plan["quant"])
    th = int(cand["threads"])
    w_cta = th // 32
    if op == "train_bwd":
        if q == "ozaki2_crt_gemm":
            return rf'''
int main(int argc, char** argv) {{
    bool pf=false; for(int i=1;i<argc;++i) if(!std::strcmp(argv[i],"--plant-fault")) pf=true;
    int M=32, N=32, K=64; uint64_t rng=0x1122334455ULL;
    std::vector<int32_t> hA(M*K), hB(N*K), hC(M*N, 0);
    for (auto& x:hA) x=(int32_t)(splitmix64(rng)&4095u)-2048;
    for (auto& x:hB) x=(int32_t)(splitmix64(rng)&4095u)-2048;
    int32_t *dA,*dB,*dC; CG_CK(cudaMalloc(&dA,hA.size()*4)); CG_CK(cudaMalloc(&dB,hB.size()*4)); CG_CK(cudaMalloc(&dC,hC.size()*4));
    CG_CK(cudaMemcpy(dA,hA.data(),hA.size()*4,cudaMemcpyHostToDevice)); CG_CK(cudaMemcpy(dB,hB.data(),hB.size()*4,cudaMemcpyHostToDevice));
    if (pf) {{ int32_t b=9999; CG_CK(cudaMemcpy(dA,&b,4,cudaMemcpyHostToDevice)); }}
    {kname}<<<dim3((N+{w_cta*8-1})/{w_cta*8},(M+15)/16),dim3({th})>>>(dA,dB,dC,M,N,K);
    CG_CK(cudaGetLastError()); CG_CK(cudaDeviceSynchronize());
    CG_CK(cudaMemcpy(hC.data(),dC,hC.size()*4,cudaMemcpyDeviceToHost));
    int64_t max_err=0;
    for (int m=0;m<M;++m) for (int n=0;n<N;++n) {{
        int64_t acc=0; for(int k=0;k<K;++k) acc+=(int64_t)hA[m*K+k]*(int64_t)hB[n*K+k];
        int64_t e=std::llabs((int64_t)hC[m*N+n]-acc); if(e>max_err)max_err=e;
    }}
    cudaFree(dA);cudaFree(dB);cudaFree(dC);
    bool ok=(max_err==0); std::printf("PARITY: %s train_bwd/ozaki2_crt_gemm max_err=%lld\n",ok?"PASS":"FAIL",(long long)max_err); return ok?0:2;
}}
'''
        if q == "ozaki3_gemm":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_0", P0=w_cta*8-1, P1=w_cta*8, P2=kname, P3=th, P4=kname, P5=th)
        if q == "fp8_bwd_2lvl":
            split_active = bool(plan.get("split_active"))
            launch_blk = (
                rf'''    int n_sp = 2;
    float *dPart; CG_CK(cudaMalloc(&dPart, (size_t)n_sp * M * N * 4));
    {kname}<<<dim3((N+63)/64,(M+31)/32,n_sp),dim3({th})>>>(dA,dB,dPart,sa,sb,M,N,K,n_sp);
    CG_CK(cudaGetLastError());
    {kname}_reduce<<<dim3((((M*N+3)/4)+{th-1})/{th}),dim3({th})>>>(dPart,dC,sa,sb,M,N,n_sp);
    CG_CK(cudaGetLastError()); CG_CK(cudaDeviceSynchronize());
    cudaFree(dPart);'''
                if split_active
                else rf'''    {kname}<<<dim3((N+63)/64,(M+31)/32),dim3({th})>>>(dA,dB,dC,sa,sb,M,N,K);
    CG_CK(cudaGetLastError()); CG_CK(cudaDeviceSynchronize());'''
            )
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_1", P0=launch_blk)
        if q == "rmsnorm_bwd":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_2", P0=kname, P1=w_cta-1, P2=w_cta, P3=th, P4=kname, P5=th-1, P6=th, P7=th)
        if q == "rope_bwd":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_3", P0=kname, P1=th-1, P2=th, P3=th)
        if q == "swiglu_bwd":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_4", P0=kname, P1=th-1, P2=th, P3=th)
        if q == "sqrelu_bwd":
            return rf'''
int main(int argc, char** argv) {{
    bool pf=false; for(int i=1;i<argc;++i) if(!std::strcmp(argv[i],"--plant-fault")) pf=true;
    int N=1024; uint64_t rng=0xCCDD3344ULL;
    std::vector<float> hDy(N), hX(N), hDx(N,0);
    for (auto& x:hDy) x=((float)((int)(splitmix64(rng)&31u)-16))*0.05f;
    for (auto& x:hX) x=((float)((int)(splitmix64(rng)&31u)-16))*0.1f;
    if (hX[0] <= 0.0f) hX[0] = 1.0f;
    float *dDy,*dX,*dDx; CG_CK(cudaMalloc(&dDy,N*4)); CG_CK(cudaMalloc(&dX,N*4)); CG_CK(cudaMalloc(&dDx,N*4));
    CG_CK(cudaMemcpy(dDy,hDy.data(),N*4,cudaMemcpyHostToDevice)); CG_CK(cudaMemcpy(dX,hX.data(),N*4,cudaMemcpyHostToDevice));
    if (pf) {{ float b=7.0f; CG_CK(cudaMemcpy(dDy,&b,4,cudaMemcpyHostToDevice)); }}
    {kname}<<<dim3((N+{th-1})/{th}),dim3({th})>>>(dDy,dX,dDx,N);
    CG_CK(cudaGetLastError()); CG_CK(cudaDeviceSynchronize());
    CG_CK(cudaMemcpy(hDx.data(),dDx,N*4,cudaMemcpyDeviceToHost));
    double max_err=0.0;
    for (int i=0;i<N;++i) {{ double ref=(hX[i]>0.0f)?(2.0*hX[i]*hDy[i]):0.0; max_err=std::max(max_err,std::fabs(hDx[i]-ref)); }}
    cudaFree(dDy);cudaFree(dX);cudaFree(dDx);
    bool ok=(max_err<=1e-6); std::printf("PARITY: %s train_bwd/sqrelu_bwd abs=%.6g\n",ok?"PASS":"FAIL",max_err); return ok?0:2;
}}
'''
        if q == "flash_attn_bwd":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_5", P0=kname, P1=th, P2=kname, P3=th, P4=kname, P5=th, P6=kname, P7=th, P8=kname, P9=th, P10=kname, P11=th)
        if q == "gdn_bwd":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_6", P0=kname, P1=th)
        if q == "trit5_bwd_dx":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_7", P0=kname, P1=w_cta*20-1, P2=w_cta*20, P3=th)
        if q == "lora_fused_gemm":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_8", P0=kname, P1=th)
        if q == "conv1d_bwd":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_9", P0=kname, P1=th)
        if q == "embed_bwd":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_10", P0=kname, P1=th)
        return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_11", P0=kname, P1=th)
    if op == "train_opt":
        if q == "grad_norm_clip":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_12", P0=kname, P1=th, P2=kname, P3=th, P4=kname, P5=th, P6=kname, P7=th)
        if q == "lion_fused":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_13", P0=kname, P1=th-1, P2=th, P3=th)
        if q == "adamw_8bit_ue8m7":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_14", P0=kname, P1=w_cta-1, P2=w_cta, P3=th)
        if q == "adamw_q7_24":
            return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_15", P0=kname, P1=th-1, P2=th, P3=th, P4=kname, P5=th)
        return load_bench_tmpl("bench_train.cu.tmpl", "train_bwd_opt_16", P0=kname, P1=th-1, P2=th, P3=th)
    raise ValueError(f"Unsupported train op/quant `{op}/{q}` for bench harness")
