define ptx_kernel void @k_nb(ptr %o) {
entry:
  %t = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
  %c = icmp ult i32 %t, 64
  br i1 %c, label %a, label %b
a:
  call void asm sideeffect "bar.sync 3, 64;", "~{memory}"()
  br label %done
b:
  call void asm sideeffect "bar.sync 3, 32;", "~{memory}"()
  br label %done
done:
  ret void
}
