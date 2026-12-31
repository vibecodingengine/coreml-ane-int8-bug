"""Smallest reproduction: int8(1 + 2) is 3 on the CPU, but 0, 66, 0, 66, ... on the Neural Engine.

3 in fp16 is 0x4200. The Neural Engine keeps those two bytes, 0x00 and 0x42, as two INT8 values: 0 and 66.
"""
import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

w = np.full((512, 2048, 1, 1), 1 / 2048, np.float16)     # conv of ones = 1; up to 1 MiB (256 x 2048) is correct


@mb.program(input_specs=[mb.TensorSpec(shape=(1, 2048, 1, 256), dtype=types.fp16)], opset_version=ct.target.iOS18)
def program(x):
    three = mb.add(x=mb.conv(x=x, weight=w), y=mb.conv(x=x, weight=2 * w))
    return mb.cast(x=mb.cast(x=three, dtype="int8"), dtype="fp16", name="y")


for units in (ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_NE):
    model = ct.convert(program, minimum_deployment_target=ct.target.iOS18, compute_units=units)
    y = model.predict({"x": np.ones((1, 2048, 1, 256), np.float16)})["y"]
    print(f"{units.name:10s}", y[0, 0, 0, :8], "all values:", np.unique(y))
