define internal void @helper_bar(i32 %flag) {
entry:
  %cmp = icmp eq i32 %flag, 0
  br i1 %cmp, label %then, label %done
then:
  call void @llvm.nvvm.barrier0()
  call void @llvm.nvvm.barrier0()
  br label %done
done:
  ret void
}
define ptx_kernel void @k_caller() {
entry:
  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  call void @helper_bar(i32 %tid)
  ret void
}
