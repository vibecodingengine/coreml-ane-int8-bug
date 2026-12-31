"""Show and correct the mistake in a debugger. Only our own anecc process is changed, nothing on disk or in the system.

  lldb -b -o "command script import ./patch_pass.py"      in this folder, after compile.py. The offsets are for macOS 27.3.1 (26C91) only.
"""
import os
import subprocess
import lldb
from compile import WORK, show

BUILD = "26C91"
OLD_ADD, NEW_PIECE = 0x159D668, 0x159D7DC   # in the callback of MirOpt::ChainingCanonicalizer, from the start of ANECompiler
TYPE = 0x68                                 # type field of a ZinIrTensor: 1 is INT8, 3 is Float16


def compile_model(fix, out):
    os.makedirs(out, exist_ok=True)
    d = lldb.SBDebugger.Create()
    d.SetAsync(False)
    t = d.CreateTarget(str(WORK / "anecc"))
    start = t.BreakpointCreateByName("ANECCompile")
    p = t.LaunchSimple([str(WORK / "512_256.mlmodelc"), str(out), "h17g", "DumpFusionBoundaryInfo=true"], None, os.getcwd())
    start.SetEnabled(False)
    base = [m for m in t.modules if m.file.basename == "ANECompiler"][0].GetObjectFileHeaderAddress().GetLoadAddress(t)
    old = t.BreakpointCreateByAddress(base + OLD_ADD).GetID()
    t.BreakpointCreateByAddress(base + NEW_PIECE)
    e, want = lldb.SBError(), None
    while True:
        p.Continue()
        if p.GetState() != lldb.eStateStopped:
            break
        th = [x for x in p if x.GetStopReason() == lldb.eStopReasonBreakpoint][0]
        reg = lambda n: th.GetFrameAtIndex(0).FindRegister(n).GetValueAsUnsigned()
        kind = lambda tensor: p.ReadUnsignedFromMemory(tensor + TYPE, 4, e)
        if th.GetStopReasonDataAtIndex(0) == old:
            want = kind(reg("x0"))
            print("  output of the original add: type", want)
            continue
        new = p.ReadPointerFromMemory(reg("sp") + 0xE0, e)
        print(f"  output of a new add: type {kind(new)}, copied from its input of type {kind(reg('x26'))}")
        if fix:
            p.WriteMemory(new + TYPE, want.to_bytes(4, "little"), e)
            print("    changed to type", kind(new))
    show(out)


def __lldb_init_module(debugger, _):
    build = subprocess.run(["sw_vers", "-buildVersion"], capture_output=True, text=True).stdout.strip()
    if build != BUILD:
        print(f"This macOS is {build}. The offsets are for {BUILD}, so nothing was run.")
        return
    for fix, out in ((False, "unchanged"), (True, "corrected")):
        print("==", out)
        compile_model(fix, WORK / out)
