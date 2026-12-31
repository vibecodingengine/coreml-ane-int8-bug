# Wrong results on the Apple Neural Engine: int8(1 + 2) = 0, 66

A Core ML model that adds (or multiplies) two large convolutions and converts the result to INT8 gives wrong values on the Neural Engine.
There is no error or warning. The CPU is right. It breaks INT8 models with gated layers such as SwiGLU.

```
pip install coremltools==9.0 numpy
python repro.py
```

```
CPU_ONLY   [3. 3. 3. 3. 3. 3. 3. 3.] all values: [3.]
CPU_AND_NE [ 0. 66.  0. 66.  0. 66.  0. 66.] all values: [ 0. 66.]
```

3 in Float16 is `0x4200`. Its two bytes, `0x00` and `0x42`, are 0 and 66 as INT8: the sum is stored as Float16 but read as INT8.

## When it happens

- Two different convolutions feed one add or multiply, and the result becomes INT8, with `cast` or `quantize`.
- Each convolution has more than 1 MiB of Float16 weights: 256 x 2048 is right, 257 x 2048 is wrong.
- The input is longer than 128 positions: 128 is right, 129 is wrong.

These limits were measured on this kind of graph. Other graphs can have other limits.

Tested on one machine only: MacBook Pro M5 (Mac17,2), macOS 27.3.1 (26C91), coremltools 9.0. No iPhone or other chip was tested.
Results from other devices are welcome as issues.

27.3.1 was the newest release on 2026-12-30. In macOS 27.4 beta 1 (26D5036l) the faulty code is unchanged, so the bug is most likely still
there. We compared the code of the compiler, but did not run the beta.

## How to avoid it

**Quantize both inputs of the add or multiply too**, not only its result. This costs a little precision. `python workarounds.py` gives 3 on
the Neural Engine with it.

Splitting the convolutions yourself into parts of 1 MiB does not help: with an add per part and a concat at the end, the same script gives
0.0000458 instead of 3.

## Why

The Neural Engine compiler in macOS gives the wrong type to a tensor. When it splits the large convolutions, its pass
`MirOpt::ChainingCanonicalizer` also splits the add, and copies the output type of the new adds from their Float16 inputs.
[compiler/](compiler/README.md) shows the place, and that correcting the type in a debugger corrects the compiled instructions.

So this is a bug in the Core ML framework, not in the coremltools package.

MIT license. `compiler/anecc.m` is by 751K, also MIT.
