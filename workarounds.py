"""Two tries to avoid the bug, on the graph of repro.py. All outputs should be 3. Only quantize_inputs works."""
import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

w = np.zeros((512, 2048, 1, 1), np.float16)
w[range(512), range(512)] = 1     # every row differs, so that the two halves in split() are not merged into one
S = np.float16(1 / 16)


def int8_and_back(x):
    return mb.cast(x=mb.cast(x=x, dtype="int8"), dtype="fp16")


def bug(x):
    return int8_and_back(mb.add(x=mb.conv(x=x, weight=w), y=mb.conv(x=x, weight=2 * w)))


def split(x):
    """Does not work: split the convolutions yourself, so that each has at most 1 MiB of weights, and concat at the end."""
    half = [int8_and_back(mb.add(x=mb.conv(x=x, weight=v), y=mb.conv(x=x, weight=2 * v))) for v in (w[:256], w[256:])]
    return mb.concat(values=half, axis=1)


def quantize_inputs(x):
    """Works: quantize both inputs of the add or multiply too."""
    q = lambda v: mb.dequantize(input=mb.quantize(input=v, scale=S, output_dtype="int8"), scale=S)
    return int8_and_back(mb.add(x=q(mb.conv(x=x, weight=w)), y=q(mb.conv(x=x, weight=2 * w))))


for f in (bug, split, quantize_inputs):
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 2048, 1, 256), dtype=types.fp16)], opset_version=ct.target.iOS18)
    def program(x):
        return mb.identity(x=f(x), name="y")
    for units in (ct.ComputeUnit.CPU_ONLY, ct.ComputeUnit.CPU_AND_NE):
        model = ct.convert(program, minimum_deployment_target=ct.target.iOS18, compute_units=units)
        plan = ct.models.compute_plan.MLComputePlan.load_from_path(model.get_compiled_model_path(), compute_units=units)
        used = [plan.get_compute_device_usage_for_mlprogram_operation(o) for o in plan.model_structure.program.functions["main"].block.operations]
        on = sum("NeuralEngine" in type(u.preferred_compute_device).__name__ for u in used if u)
        y = model.predict({"x": np.ones((1, 2048, 1, 256), np.float16)})["y"]
        print(f"{f.__name__:16s} {units.name:10s} values: {np.unique(y)}  ops on the Neural Engine: {on} of {sum(map(bool, used))}")
