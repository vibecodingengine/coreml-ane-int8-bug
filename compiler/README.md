# Where the compiler goes wrong

The mistake is in `MirOpt::ChainingCanonicalizer`, a pass of the Neural Engine compiler (`ANECompiler.framework`, part of macOS).

Large convolutions are split by channel and joined again with a concat. The pass then moves the add before the concat:

```
concat(a0, a1) + concat(b0, b1)   ->   concat(a0 + b0, a1 + b1)
```

That is fine, but the output tensor of each new add is made like this (our reading of the machine code, not Apple's source):

```
t = CreateTensor(a[i].output)      # copies shape and type from the INPUT of the add: Float16
new_add[i] = old_add.Clone(t)      # the add also converts to INT8, so t should be INT8
```

The shape has to come from `a[i]`, the type should come from the original add. For a plain Float16 add both types are the same, so the copy is
right. When the add also converts to INT8, it is wrong: the add writes Float16 into memory that is laid out, and read, as INT8.

In macOS 27.3.1 (26C91), from the start of `ANECompiler`, `x25` being the convolution part `a[i]`:

```
159d7a8  mov    x0, x25
159d7b4  blraa  x8, x16          ; get the output tensor of a[i]
159d7b8  mov    x26, x0
159d7d4  mov    x0, x26
159d7d8  bl     ZinIrTensor::CreateTensor(ZinIrTensor const*, string const&)
```

## See it

```
mkdir -p work
clang -fobjc-arc -framework Foundation anecc.m -o work/anecc
python compile.py
lldb -b -o "command script import ./patch_pass.py"
```

`compile.py` prints the compiler's own final graph. At the size that fails, the two new adds are `fp16` with 1 byte per value:

```
PEFUSED_ELEMENTWISE  fp16    256 channels, 1 byte per value  ..._chaining_canonicalizer_xfm_3_peew_layer   <-- WRONG
PEFUSED_ELEMENTWISE  fp16    256 channels, 1 byte per value  ..._chaining_canonicalizer_xfm_5_peew_layer   <-- WRONG
CONCAT               int8    512 channels, 1 byte per value  ..._chaining_canonicalizer_xfm_1
```

`patch_pass.py` stops our own compiler process in the pass and changes only the type of the two new tensors to that of the original add. Both
adds are then `int8`, and their tasks in the compiled file write the same type register value as in the sizes that work.

## Limits

- The corrected file was not run on the Neural Engine. Core ML compiles in its own system process, which this does not touch.
- `compile.py` calls the compiler library directly, for `h17g` (M5). It is not a trace of what Core ML itself ran.
- The offsets are for one macOS build. On another one `patch_pass.py` stops without running.

`anecc.m` is from [the M6 Neural Engine study](https://github.com/751K/Apple-Neural-Engine-Microarchitecture-Study-M6) by 751K, MIT license
(`LICENSE.anecc`), unchanged.
