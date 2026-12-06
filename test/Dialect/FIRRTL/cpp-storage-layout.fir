; RUN: split-file %s %t
; RUN: firtool --emit-cpp --cpp-storage-layout %t/grouped.fir | FileCheck %s
; RUN: firtool --emit-cpp --cpp-storage-layout %t/dynamic.fir | FileCheck %s --check-prefix=DYNAMIC
; CHECK: struct layout_Storage_0 {
; CHECK: field_count = 6
; CHECK: widths[field_count]{128, 7, 7, 4, 3, 1}
; CHECK: offsets[field_count]{0, 128, 135, 142, 146, 149}
; CHECK: // group 0: .vmask;
; CHECK: // group 1: .y;
; CHECK: // group 2: .x;
; CHECK: // group 3: .pair.b .pair.a;
; CHECK: // group 4: .valid;
; CHECK: groups[field_count]{0, 1, 2, 3, 3, 4}

;--- grouped.fir
FIRRTL version 3.3.0
circuit Storage_0 :
  module Storage_0 :
    input argument_0 : {valid : UInt<1>, pair : {a : UInt<3>, b : UInt<4>}, x : UInt<7>, y : UInt<7>, vmask : UInt<128>}
  module StorageRead_0_0 :
    input argument_0 : {valid : UInt<1>, pair : {a : UInt<3>, b : UInt<4>}, x : UInt<7>, y : UInt<7>, vmask : UInt<128>}
    output result : {valid : UInt<1>, pair : {a : UInt<3>, b : UInt<4>}, x : UInt<7>, y : UInt<7>, vmask : UInt<128>}
    connect result, argument_0
  module StorageWrite_0_1 :
    input argument_0 : {valid : UInt<1>, pair : {a : UInt<3>, b : UInt<4>}, x : UInt<7>, y : UInt<7>, vmask : UInt<128>}
    input value : {a : UInt<3>, b : UInt<4>}
    output result : {valid : UInt<1>, pair : {a : UInt<3>, b : UInt<4>}, x : UInt<7>, y : UInt<7>, vmask : UInt<128>}
    connect result, argument_0
    connect result.pair, value
  module StorageWrite_0_2 :
    input argument_0 : {valid : UInt<1>, pair : {a : UInt<3>, b : UInt<4>}, x : UInt<7>, y : UInt<7>, vmask : UInt<128>}
    input value : UInt<7>
    output result : {valid : UInt<1>, pair : {a : UInt<3>, b : UInt<4>}, x : UInt<7>, y : UInt<7>, vmask : UInt<128>}
    connect result, argument_0
    connect result.x, value
  module StorageWrite_0_3 :
    input argument_0 : {valid : UInt<1>, pair : {a : UInt<3>, b : UInt<4>}, x : UInt<7>, y : UInt<7>, vmask : UInt<128>}
    input value : UInt<7>
    output result : {valid : UInt<1>, pair : {a : UInt<3>, b : UInt<4>}, x : UInt<7>, y : UInt<7>, vmask : UInt<128>}
    connect result, argument_0
    connect result.y, value

; DYNAMIC: struct layout_Storage_1 {
; DYNAMIC: groups[field_count]{0, 1, 2, 3}

;--- dynamic.fir
FIRRTL version 3.3.0
circuit Storage_1 :
  module Storage_1 :
    input argument_0 : UInt<3>[4]
  module Dynamic :
    input argument_0 : UInt<3>[4]
    input index : UInt<2>
    output result : UInt<3>
    connect result, argument_0[index]
