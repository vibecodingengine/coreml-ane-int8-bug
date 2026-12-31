"""Compile the graph of ../repro.py at sizes that work and fail, and print the compiler's own final graph.   python compile.py"""
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
BYTES = {"fp16": 2, "int8": 1}


def show(folder):
    nodes = json.loads((folder / "model.hwx.zinir_graph_final_fusion_info_main.json").read_text())["Nodes"]
    for n in nodes:
        t = n.get("Tensor", {})
        kind, width = t.get("Fmt"), t.get("Strides", {}).get("W")
        wrong = "   <-- WRONG" if kind in BYTES and width and width != BYTES[kind] else ""
        print(f"  {n['Type']:20s} {kind:5s} {t['Dims']['C']:5d} channels, {width} byte per value  {n['Name'][-55:]}{wrong}")


if __name__ == "__main__":
    source = (HERE.parent / "repro.py").read_text()
    for outputs, length in ((512, 256), (512, 128), (256, 256)):
        code = source.replace("(512, 2048, 1, 1)", f"({outputs}, 2048, 1, 1)").replace("(1, 2048, 1, 256)", f"(1, 2048, 1, {length})")
        print(f"== {outputs} outputs, {length} positions", flush=True)
        ran = {}
        exec(compile(code, "repro.py", "exec"), ran)
        name = f"{outputs}_{length}"
        model, out = WORK / f"{name}.mlmodelc", WORK / name
        shutil.rmtree(model, ignore_errors=True)
        shutil.copytree(ran["model"].get_compiled_model_path(), model)
        subprocess.run([WORK / "anecc", model, out, "h17g", "DumpFusionBoundaryInfo=true"], check=True, capture_output=True)
        show(out)
