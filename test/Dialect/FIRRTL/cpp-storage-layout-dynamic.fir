; RUN: firtool --emit-cpp --cpp-storage-layout %s | FileCheck %s
; CHECK: struct layout_Storage_1 {
; CHECK: groups[field_count]{0, 1, 2, 3}
FIRRTL version 3.3.0
circuit Storage_1 :
  module Storage_1 :
    input argument_0 : UInt<3>[4]
  module Dynamic :
    input argument_0 : UInt<3>[4]
    input index : UInt<2>
    output result : UInt<3>
    connect result, argument_0[index]
