"""CPU, no GPU needed: the generated Triton kernel, run by Triton's interpreter, against the library module itself
(one decode step, tiny shapes). Runs in a subprocess because TRITON_INTERPRET must be set before triton loads."""
import os, subprocess, sys, textwrap
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = textwrap.dedent('''
    import os, sys, tempfile, importlib.util
    os.environ["TRITON_INTERPRET"] = "1"
    sys.path.insert(0, {here!r})
    import numpy as np
    from _tiny import compile_tiny, rel_err
    from bytesfirst.codegen import emit_triton, run_compiled, TileConfig
    kind = sys.argv[1]
    tf, ir, attn, rot, plan, spec = compile_tiny(kind)
    p = os.path.join(tempfile.mkdtemp(), f"k_{{kind}}.py")
    open(p, "w").write(emit_triton(spec, f"k_{{kind}}"))
    sp = importlib.util.spec_from_file_location(f"k_{{kind}}", p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    kern = (getattr(m, f"k_{{kind}}_partial"), getattr(m, f"k_{{kind}}_combine"))
    n = 40
    env = tf.AutoEnv(ir, attn, rot, n + 1)
    tc = TileConfig(HB=16, BLOCK_N=16, SPLITS=2, est_us=0, hbm_bytes=0, smem_bytes=0, reg_bytes=0, num_warps=4, num_stages=1)
    print("ERR", rel_err(run_compiled(ir.model, plan, spec, tc, env, kern, n + 1), np.stack(env.ref)))
''').format(here=HERE)


@pytest.mark.parametrize("kind", ["gqa", "qknorm", "mla"])
def test_generated_kernel_matches_library(kind, tmp_path):
    script = tmp_path / "run.py"
    script.write_text(SCRIPT)
    r = subprocess.run([sys.executable, str(script), kind], capture_output=True, text=True, timeout=900)
    line = [l for l in r.stdout.splitlines() if l.startswith("ERR")]
    assert line, r.stdout[-2000:] + r.stderr[-2000:]
    assert float(line[0].split()[1]) < 5e-3  # same fp32 threshold as `aiec compile`
