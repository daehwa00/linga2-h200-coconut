"""One independent CUDA context per process, private immutable inputs via mmap."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WORK = Path("/tmp/baker")
OUT = Path("/app/output")
sys.path.insert(0, str(WORK))


def check():
    if (WORK / "STOP").exists() or time.time() - float(os.environ["START"]) >= int(
        os.environ["LIMIT"]
    ) - 37:
        raise InterruptedError("STOP")


def publish(p, obj):
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(obj, allow_nan=False))
    t.replace(p)


def toolkit():
    if not shutil.which("nvcc"):
        compiler = next(WORK.glob("tools/nvidia/*/bin/nvcc"), None)
        if compiler is None:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--target",
                    str(WORK / "tools"),
                    "--no-cache-dir",
                    "--no-deps",
                    "nvidia-cuda-nvcc==13.0.88",
                    "nvidia-cuda-runtime==13.0.88",
                    "nvidia-cuda-crt==13.0.88",
                    "nvidia-nvvm==13.0.88",
                    "nvidia-cuda-cccl==13.0.85",
                ],
                check=True,
                timeout=120,
            )
            compiler = next(WORK.glob("tools/nvidia/*/bin/nvcc"))
        os.environ["CUDACXX"] = str(compiler)
        os.environ["PATH"] = str(compiler.parent) + ":" + os.environ["PATH"]


def compile_kernels():
    from fast_sym_v3 import sm90_address, wy_dual
    from fast_sym_v3.sm90_frontend import native as front
    from fast_sym_v3.sm90_scan import native as scan

    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(lambda m: m.load_extension(), (front, scan, sm90_address, wy_dual))
        )


def direct(m, x):
    ids = x[:2, :256].contiguous().clone()
    ids[1, 109:] = ids[0, 109:]
    ids[:, 109] = 156891
    trace = []
    with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        y = m(ids, direct=True, trace=trace)
    diff = float((y[0, 109:] - y[1, 109:]).abs().max())
    assert len(trace) == 20 and diff == 0 and torch.isfinite(y).all()
    return {
        "layers": len(trace),
        "fallbacks": 20 - len(trace),
        "post_bos_max_diff": diff,
    }


def stable(engine, x):
    ids = x[:1, :192]
    ref = engine.new_state(1)

    def decode(tokens, state):
        out = []
        for tok in tokens.unbind(1):
            check()
            out.append(engine.decode_step(tok, state, logits=False).hidden.clone())
        return torch.stack(out, 1)

    oracle = decode(ids, ref)
    prefix = engine.prefill(
        ids[:, :64], token_order=True, return_all_hidden=True, logits=False
    )
    stitched = torch.cat((prefix.hidden, decode(ids[:, 64:], prefix.state)), dim=1)
    diff = float((stitched - oracle).abs().max())
    same = all(
        torch.equal(a, b)
        for a, b in zip(ref.tensors(), prefix.state.tensors(), strict=True)
    )
    assert diff == 0 and same
    return {"stable_diff": diff, "state_equal": same, "prefix": 64, "suffix": 128}


def planes(a, b):
    return (a @ b).view(20, 32, 2, 64, 128).transpose(1, 2).contiguous()


def nll(model, ids, state, trace=None):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model(ids[:, :64], states=state, trace=trace)
        logits = model.lm_head(h)
        return torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), ids[:, 1:65].flatten()
        )


def init(model, ids):
    from socket_wy import scan

    trace = []
    baseline = nll(model, ids, None, trace)
    zero = torch.zeros((32, 64, 128), device="cuda", dtype=torch.complex64)
    means = []
    for args in trace:
        final = scan(args, zero)[1].mean(0)
        means.append(torch.cat((final.real, final.imag), 1))
    full = torch.stack(means).reshape(-1, 128, 128)
    # A rank-8 factorization keeps even the worst-case v1 file under 1.8 MiB.
    u, s, v = torch.linalg.svd(full, full_matrices=False)
    scale = s[:, :8].sqrt()
    a = (u[:, :, :8] * scale[:, None, :]).contiguous()
    b = (v[:, :8] * scale[:, :, None]).contiguous()
    return float(baseline), a, b, planes(a, b)


def update(model, ids, a, b, opt, anchor):
    opt.zero_grad(set_to_none=True)
    state = planes(a, b)
    loss = nll(model, ids, state) + 0.01 * (state - anchor).square().mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_([a, b], 1.0, error_if_nonfinite=True)
    assert torch.isfinite(loss) and torch.isfinite(norm)
    opt.step()
    return float(loss.detach()), float(norm)


def optimize(model, ids, steps, rank, key="warmup"):
    global processed
    with torch.no_grad():
        baseline, a, b, anchor = init(model, ids)
    a.requires_grad_()
    b.requires_grad_()
    opt = torch.optim.Adam([a, b], lr=0.003, fused=True)
    for i in range(steps):
        check()
        opt.param_groups[0]["lr"] = 0.003 * (
            0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * i / max(1, steps - 1)))
        )
        loss, norm = update(model, ids, a, b, opt, anchor)
        publish(
            OUT / f"progress{rank}.json",
            {
                "name": key,
                "step": i + 1,
                "loss": loss,
                "grad_norm": norm,
                "total_steps": steps,
            },
        )
        processed += ids.shape[0] * 64
        publish(WORK / f"status{rank}", processed)
    return baseline, planes(a.detach(), b.detach())


def bake_chip(model, ids, tau, key, steps, rank):
    import chip

    torch.cuda.synchronize()
    begin = time.monotonic()
    baseline, state = optimize(model, ids, steps, rank, key)
    check()
    path = OUT / key
    h = chip.pack(path, state, tau, target=0.985)
    restored = chip.unpack(path, "cuda")
    energy = 1 - float((restored - state).square().sum() / state.square().sum())
    with torch.no_grad():
        mounted = float(nll(model, ids, restored))
    assert math.isfinite(mounted + baseline + energy)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    finish = time.monotonic()
    result = {
        "name": key,
        "steps": steps,
        "rank": rank,
        "seconds": finish - begin,
        "finish": finish,
        "sha": digest,
        "mib": path.stat().st_size / 2**20,
        "energy": energy,
        "zero": baseline,
        "mounted": mounted,
        "reduction": baseline - mounted,
        "max_rank": max(h["ranks"]),
    }
    return result, restored


if __name__ == "__main__":
    import torch

    toolkit()
    compile_kernels()
