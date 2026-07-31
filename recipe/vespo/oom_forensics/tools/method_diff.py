#!/usr/bin/env python3
"""Diff the CONTROL FLOW of an overriding method against the upstream method it replaces.

A file-level `git diff` cannot see this: the subclass lives in a different file, so no
diff ever pairs the two functions. Compare the ordered sequence of significant calls.
"""
import ast, sys, difflib

MARKS = ("_save_checkpoint","_validate","update_weights","sleep_replicas","_update_actor",
         "generate_sequences","_update_critic","compute_advantage","wake_up_replicas")

def flow(path, cls, meth):
    t = ast.parse(open(path).read())
    for node in ast.walk(t):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for f in node.body:
                if isinstance(f, ast.FunctionDef) and f.name == meth:
                    out = []
                    for n in ast.walk(f):
                        if isinstance(n, ast.Call):
                            nm = (n.func.attr if isinstance(n.func, ast.Attribute)
                                  else getattr(n.func, "id", ""))
                            if nm in MARKS:
                                out.append((n.lineno, nm))
                    return [f"{nm}" for _, nm in sorted(set(out))]
    return []

a = flow(*sys.argv[1:4])
b = flow(*sys.argv[4:7])
print(f"UPSTREAM {sys.argv[1].split('/')[-1]}::{sys.argv[2]}.{sys.argv[3]}  ({len(a)} calls)")
for i,x in enumerate(a): print(f"   {i+1:2d}. {x}")
print(f"\nOVERRIDE {sys.argv[4].split('/')[-1]}::{sys.argv[5]}.{sys.argv[6]}  ({len(b)} calls)")
for i,x in enumerate(b): print(f"   {i+1:2d}. {x}")
print("\n--- ordered control-flow diff ---")
for line in difflib.unified_diff(a, b, "upstream", "override", lineterm="", n=1):
    print(line)
