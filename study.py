"""Coconut-A2. Only token IDs arrive from the authenticated private relay."""

import hashlib
import itertools
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import farm
from farm import OUT, WORK

farm.torch = torch
farm.processed = 0
if torch.cuda.is_available():
    farm.toolkit()

import chip
from core import Core
from fast_sym_v3.infer import LayerState, SymV3InferenceEngine, _serial
from socket_wy import project

STEP, END, SCRATCH, EOS = 157179, 157180, 157181, 156895
TICKS = 11
BF = torch.bfloat16


def tensor(x):
    return torch.tensor(x, device="cuda", dtype=torch.long)


def read(name):
    return json.loads((WORK / name).read_bytes())


def put(job, key, folder="checkpoint"):
    data = (OUT / key).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert job.http(folder + "/" + key, data).decode() == digest
    return digest


class Adapter(nn.Module):
    def __init__(self, model, mode):
        super().__init__()
        self.mode = mode
        self.W = nn.Linear(2048, 2048, bias=False)
        self.norm = nn.RMSNorm(2048, eps=1e-6)
        self.alpha = nn.Parameter(
            torch.tensor(0.25 if mode == "latent" else 0.0),
            requires_grad=mode == "latent",
        )
        self.halt = nn.Linear(2048, 1)
        # The unused original rows have norm ~2e-23 (squared FP32 norm underflows).
        # Give all tuned conditions the same two in-distribution initial rows.
        self.rows = nn.Parameter(model.embed.weight[156903:156905].float().clone())
        with torch.no_grad():
            self.norm.weight.fill_(0.019)  # ~0.86 L2 before the tanh gate
        self.head = nn.Parameter(model.lm_head.weight[STEP : END + 1].float().clone())
        self.out = nn.Parameter(model.blocks[-1].out.weight.float().clone())
        if mode != "latent":
            self.W.requires_grad_(False)
            self.norm.requires_grad_(False)
            self.halt.requires_grad_(False)

    def forward(self, h):
        return self.rows[0] + self.alpha.tanh() * self.norm(self.W(h.float()))

    @torch.no_grad()
    def sync(self, m):
        m.blocks[-1].out.weight.copy_(self.out)
        m.embed.weight[STEP : END + 1].copy_(self.rows)
        m.lm_head.weight[STEP : END + 1].copy_(self.head)


def snapshot(m):
    return [
        p.clone()
        for p in (
            m.blocks[-1].out.weight,
            m.embed.weight[STEP : END + 2],
            m.lm_head.weight[STEP : END + 1],
        )
    ]


@torch.no_grad()
def restore(m, s):
    m.blocks[-1].out.weight.copy_(s[0])
    m.embed.weight[STEP : END + 2].copy_(s[1])
    m.lm_head.weight[STEP : END + 1].copy_(s[2])


@torch.no_grad()
def mount(state, c):
    for l, p in zip(state.layers, c, strict=True):
        l.s_r.copy_(p[0])
        l.s_i.copy_(p[1])


@torch.no_grad()
def refresh(state, c):
    for l, p in zip(state.layers, c, strict=True):
        carry = torch.complex(l.s_r.float(), l.s_i.float())
        result, _ = project(carry, torch.complex(p[0], p[1]))
        l.s_r.copy_(result.real)
        l.s_i.copy_(result.imag)


@torch.no_grad()
def prompt(e, x, c=None, state=None):
    s = e.new_state(len(x)) if state is None else state.zero_()
    if c is not None:
        assert x.size(1) == 64
        mount(s, c)
    h = e.prefill(x, state=s, logits=False).hidden[:, -1]
    if c is not None:
        refresh(s, c)
    return h, s


class Functional:
    """Out-of-place view of the native ring: gradients traverse all prior steps."""

    def __init__(self, s):
        self.s_r = s.s_r.clone()
        self.s_i = s.s_i.clone()
        self.previous = s.history()
        self.conv_buf = self.previous.clone()
        self.conv_pos = torch.zeros_like(s.conv_pos)
        self.conv_len = s.conv_len.clone()
        self.prev_k = s.prev_k.clone()

    def history(self):
        return self.previous

    @property
    def has_prev(self):
        return self.conv_len != 0

    def result(self):
        return LayerState(
            self.s_r, self.s_i, self.conv_buf, self.prev_k, self.conv_pos, self.conv_len
        )


def tick(m, a, emb, layers):
    # Same reference single-token equations and BF16 carry rounding as infer.py.
    x = emb.float()[:, None]
    v0 = m.v0[1](m.v0[0](x).to(BF))
    reset = torch.zeros(x.shape[:2], device=x.device, dtype=torch.bool)
    nxt = []
    for idx, (block, old) in enumerate(zip(m.blocks, layers, strict=True)):
        s = Functional(old)
        p = F.linear(block.in_norm(x).to(BF), block.matrix)
        y = _serial(p, v0, None, block, s, reset)
        x = x + F.linear(y, a.out.to(BF) if idx == 19 else block.out.weight)
        g, v = block.up(block.ff_norm(x).to(BF)).chunk(2, -1)
        x = x + block.down((F.silu(g.float()) * v.float()).to(BF))
        nxt.append(s.result())
    return m.final_norm(x).to(BF)[:, 0], nxt


def chain(row, skip, meta):
    return list(
        itertools.chain.from_iterable(
            ([meta["arrow"]] if i else []) + v
            for i, v in enumerate(row["trace"][skip:])
        )
    )


def schedule(mode, step, hops):
    if mode in ("direct", "text"):
        return 0, 0
    if step < 16:
        m = min(hops, 1 + step // 4)
        return 2 * m, m
    return (4 if step % 2 == 0 else 8), hops


def targets(row, mode, step, meta):
    k, m = schedule(mode, step, len(row["trace"]))
    if mode == "text":
        xs = [meta["think"], *chain(row, 0, meta), meta["close"]]
    else:
        xs = [STEP] * k
        if mode in ("latent", "pause") and step < 16:
            xs += chain(row, m, meta)
        xs.append(END)
    xs.append(row["y"])
    ys = xs[1:] + [EOS]
    ys = [-100 if t in (STEP, END) else t for t in ys]
    assert len(xs) <= TICKS
    return xs + [EOS] * (TICKS - len(xs)), ys + [-100] * (TICKS - len(ys))


@torch.no_grad()
def teacher(e, state, batch, m, meta):
    seq = [[meta["think"], *chain({"trace": r["trace"][:m]}, 0, meta)] for r in batch]
    copy = e.new_state(len(batch))
    copy.copy_(state)
    n = max(map(len, seq))
    ids = tensor([v + [EOS] * (n - len(v)) for v in seq])
    hs = torch.stack(
        [e.decode_step(t, copy, logits=False).hidden for t in ids.unbind(1)], 1
    )
    return hs[
        torch.arange(len(batch), device="cuda"), tensor([len(x) - 1 for x in seq])
    ].float()


def update(e, a, batch, step, meta, cartridges, opt):
    m = e.model
    opt.zero_grad(set_to_none=True)
    a.sync(m)
    x = tensor([r["x"] for r in batch])
    h, s = prompt(e, x, cartridges.get(batch[0]["chip"]))
    hops = len(batch[0]["trace"])
    k, fold = schedule(a.mode, step, hops)
    # Equal teacher workload and padded recurrent budget in each arm.
    align = teacher(e, s, batch, min(hops, 1 + step // 4), meta) if step < 16 else None
    xs, ys = map(
        tensor, zip(*(targets(r, a.mode, step, meta) for r in batch), strict=True)
    )
    layers = s.layers
    seq = []
    halts = []
    for j, token in enumerate(xs.unbind(1)):
        if j < k:
            z = a(h) if a.mode == "latent" else a.rows[0].expand(len(x), -1)
        else:
            z = torch.where((token == END)[:, None], a.rows[1], m.embed(token).float())
        # Use the same input precision as the STABLE inference injection.
        h, layers = tick(m, a, z.to(BF), layers)
        seq.append(h)
        if j < k and a.mode == "latent":
            halts.append(a.halt(h.float()).squeeze(-1))
    hs = torch.stack(seq, dim=1)
    scores = m.lm_head(hs).float()
    scores[..., STEP : END + 1] = F.linear(hs.float(), a.head)
    ce = F.cross_entropy(scores.flatten(0, 1), ys.flatten())
    loss = ce
    if k and align is not None:
        loss = loss + 0.1 * (1 - F.cosine_similarity(seq[k - 1].float(), align)).mean()
    if halts:
        logits = torch.stack(halts, dim=1)
        target = (
            (torch.arange(1, k + 1, device=x.device) >= 2 * hops)
            .float()
            .expand_as(logits)
        )
        loss = loss + 0.025 * F.binary_cross_entropy_with_logits(logits, target)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(a.parameters(), 1.0, error_if_nonfinite=True)
    assert torch.isfinite(loss)
    bridge = float(a.W.weight.grad.norm()) if a.W.weight.grad is not None else 0.0
    opt.step()
    return {
        "step": step,
        "ce": float(ce.detach()),
        "grad": float(grad),
        "bridge_grad": bridge,
        "alpha": float(a.alpha.detach()),
        "k": k,
        "fold": fold,
    }


def train(job, e, baseline, mode, meta, cartridges):
    m = e.model
    restore(m, baseline)
    torch.manual_seed(67451)
    with torch.device("cuda"):
        a = Adapter(m, mode)
    opt = torch.optim.AdamW(
        [
            {"params": [a.out], "lr": 4e-5},
            {"params": [p for p in a.parameters() if p is not a.out], "lr": 0.0005},
        ],
        weight_decay=0.01,
        fused=True,
    )
    history = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    try:
        for step in range(40) if job.mode == "main" else [0, 17]:
            job.check()
            batch = meta["batches"][step]
            if job.mode == "pre":
                batch = next(b for b in meta["batches"] if b[0]["chip"] == 0)
            r = update(e, a, batch, step, meta, cartridges, opt)
            history.append(r)
            job.metrics = {"arm": mode, **r}
            job.tokens += len(batch) * TICKS
            if step in (0, 15, 17, 39):
                print(job.metrics, flush=True)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        assert mode != "latent" or all(v["bridge_grad"] > 0 for v in history)
        assert mode != "pause" or float(a.alpha.detach()) == 0
        name = mode + ".pt"
        torch.save(a.state_dict(), OUT / name)
        digest = put(job, name)
        job.rows.append(
            {
                "arm": mode,
                "seconds": elapsed,
                "peak": torch.cuda.max_memory_allocated(),
                "updates": history,
                "sha": digest,
                "bytes": (OUT / name).stat().st_size,
            }
        )
    except BaseException:
        torch.save(
            {"weights": a.state_dict(), "steps": len(history)}, OUT / "partial.pt"
        )
        raise


class Decoder:
    """Replay one native graph per token. The scratch row is never a target."""

    def __init__(self, e):
        self.e = e
        self.m = e.model
        self.s = e.new_state(1)
        self.token = tensor([END])
        self.hg, self.h = e._capture(
            lambda: e.decode_step(self.token, self.s, logits=False).hidden
        )
        self.og, self.logits = e._capture(
            lambda: self.m.lm_head(self.h.to(BF)).float()[0]
        )
        self.prompts = {}
        self.chip = torch.zeros(chip.SHAPE, device="cuda")
        for size in [64, 128]:
            x = torch.zeros((1, size), device="cuda", dtype=torch.long)
            c = self.chip if size == 64 else None
            graph, h = e._capture(lambda x=x, c=c: prompt(e, x, c, self.s)[0])
            self.prompts[size] = (x, graph, h)

    def prefill(self, ids, c):
        x, g, h = self.prompts[ids.size(1)]
        x.copy_(ids)
        if c is not None:
            self.chip.copy_(c)
        g.replay()
        return h

    def step(self, t):
        if isinstance(t, int):
            self.token.fill_(t)
        else:
            self.token.copy_(t.reshape(1))
        self.hg.replay()
        return self.h

    def output(self):
        self.og.replay()
        return self.logits

    def silent(self, a, h):
        if a.mode == "latent":
            self.m.embed.weight[SCRATCH].copy_(a(h)[0])
            return self.step(SCRATCH)
        return self.step(STEP)


def config(arm):
    return {
        "base": ["base"],
        "direct": ["direct"],
        "pause": ["pause4", "pause8"],
        "latent": ["latent2", "latent4", "latent8", "adaptive"],
        "text": ["text"],
    }[arm]


@torch.no_grad()
def query(d, a, setting, x, c, meta, labels, trace=False):
    h = d.prefill(x, c)
    states = [h.clone()] if trace else []
    k = 0
    emitted = []
    if setting == "base":
        scores = d.m.lm_head(h.to(BF)).float()[0]
    elif setting == "text":
        d.step(meta["think"])
        for _ in range(8):
            tok = int(d.output().argmax())
            if tok in (meta["close"], EOS):
                break
            emitted.append(tok)
            d.step(tok)
        d.step(meta["close"])
        scores = d.output()
    else:
        max_steps = (
            8
            if setting == "adaptive"
            else int(setting[-1])
            if setting != "direct"
            else 0
        )
        for j in range(max_steps):
            h = d.silent(a, h)
            if trace:
                states.append(h.clone())
            k += 1
            if (
                setting == "adaptive"
                and k in (2, 4, 6)
                and float(a.halt(h.float())) >= 0
            ):
                break
        d.step(END)
        scores = d.output()
    raw = int(scores.argmax())
    idx = int(scores[labels].argmax())
    d.step(labels[idx])
    eos = int(d.output().argmax()) == EOS
    return (
        idx,
        raw,
        eos,
        k,
        len(emitted) + (2 if setting == "text" else 0) + 2,
        states,
        emitted,
    )


@torch.no_grad()
def memory(d, a, row, c):
    x = tensor([row["x"]])
    result = []
    for k in (0, 2, 4, 8, 16):
        h = d.prefill(x, c)
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        pointers = tuple(t.data_ptr() for t in d.s.tensors())
        torch.cuda.reset_peak_memory_stats()
        for _ in range(k):
            h = d.silent(a, h)
        d.step(END)
        torch.cuda.synchronize()
        assert pointers == tuple(t.data_ptr() for t in d.s.tensors())
        result.append(
            [
                k,
                d.s.nbytes,
                torch.cuda.memory_allocated() - start,
                torch.cuda.max_memory_allocated() - start,
            ]
        )
    return result


@torch.no_grad()
def evaluate(job, e, baseline, meta, cartridges, data):
    m = e.model
    d = Decoder(e)
    labels = tensor(meta["labels"])
    rows = data["items"]
    bank = F.normalize(m.embed(tensor(data["bank"])).float())
    results = {}
    job.summary["eval"] = results
    for mode in ("base", "direct", "pause", "text", "latent"):
        restore(m, baseline)
        with torch.device("cuda"):
            a = Adapter(m, mode)
        if mode != "base":
            a.load_state_dict(
                torch.load(OUT / (mode + ".pt"), weights_only=True, map_location="cuda")
            )
            a.sync(m)
        for setting in config(mode):
            job.phase = "eval-" + setting
            pred = []
            trajectories = []
            zeros = []
            for i, row in enumerate(rows):
                job.check()
                x = tensor([row["x"]])
                c = cartridges.get(row["chip"])
                assert (c is not None) == (x.shape[1] == 64)
                if i == 0:
                    query(d, a, setting, x, c, meta, labels)
                torch.cuda.synchronize()
                begin = time.perf_counter()
                idx, raw, eos, k, nt, states, seq = query(
                    d, a, setting, x, c, meta, labels, setting == "latent8"
                )
                torch.cuda.synchronize()
                ms = (time.perf_counter() - begin) * 1e3
                pred.append([idx, raw, int(eos), k, nt, round(ms, 4)])
                if states:
                    trajectories.append(
                        (F.normalize(torch.cat(states).float()) @ bank.T).half().cpu()
                    )
                if i % 20 == 0:
                    job.metrics = {"arm": setting, "item": i}
                if c is not None:
                    zeros.append(
                        query(d, a, setting, x, torch.zeros_like(c), meta, labels)[0]
                    )
                if setting == "text":
                    job.summary.setdefault("text_examples", []).append(seq)
            results[setting] = pred
            job.summary.setdefault("zero_mount", {})[setting] = zeros
            if trajectories:
                np.save(OUT / "trajectories.npy", torch.stack(trajectories).numpy())
                job.summary["trajectory_sha"] = put(job, "trajectories.npy")
        if mode == "latent":
            b = next(r for r in rows if r["chip"] >= 0)
            job.summary["memory"] = memory(d, a, b, cartridges[b["chip"]])
    return d


def run(job, plan):
    torch.manual_seed(67451)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    gpu = torch.cuda.get_device_properties(0)
    assert (
        "H200" in gpu.name
        and gpu.total_memory > 130 * 2**30
        and torch.cuda.get_device_capability() == (9, 0)
        and torch.cuda.device_count() == 1
    )
    with torch.device("cuda"):
        model = Core().eval().requires_grad_(False)
    model.load_state_dict(
        torch.load(WORK / "core.pt", map_location="cpu", weights_only=True, mmap=True)
    )
    fact = read("facts.json")
    ids = tensor(fact["0"]).reshape(1, -1)[:, :256].repeat(2, 1)
    ids[1] = ids[1].roll(9)
    info = {
        "gpu": gpu.name,
        "mib": gpu.total_memory // 2**20,
        "sm": 90,
        "torch": str(torch.__version__),
        **farm.direct(model, ids),
    }
    job.summary["device"] = info
    cartridges = {}
    for i in range(12 if job.mode == "main" else 1):
        job.check()
        job.phase = f"bake-{i}"
        key = f"chip{i}.linga2c"
        stats, state = farm.bake_chip(
            model, tensor(fact[str(i)]), read("half_life.json")["tau"], key, 16, 0
        )
        assert stats["energy"] >= 0.98 and stats["mib"] <= 1.8
        assert put(job, key, "chip") == stats["sha"]
        job.chips.append(stats)
        cartridges[i] = state
    e = SymV3InferenceEngine(model, macro_chunk=128, prefill_buckets=(64, 128))
    assert e.fast
    with torch.no_grad():
        info.update(farm.stable(e, ids))
    del model
    torch.cuda.empty_cache()
    e.model.lm_head.bfloat16()
    baseline = snapshot(e.model)
    meta = read("train.json")
    for mode in ("direct", "pause", "text", "latent"):
        job.phase = "train-" + mode
        train(job, e, baseline, mode, meta, cartridges)
        torch.cuda.empty_cache()
    if job.mode == "main":
        job.heartbeat("sealed")
        job.download("test.json", plan["test.json"])
        data = read("test.json")
    else:
        rows = next(b for b in meta["batches"] if b[0]["chip"] == 0)
        data = {
            "items": [rows[0], next(b for b in meta["batches"] if b[0]["chip"] < 0)[0]],
            "bank": meta["labels"],
        }
    evaluate(job, e, baseline, meta, cartridges, data)
