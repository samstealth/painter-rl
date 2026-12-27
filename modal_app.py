"""Everything heavy runs on Modal. Usage: modal run modal_app.py::<entrypoint>. See README.md for the order and the cost."""
import modal, pathlib
R = pathlib.Path(__file__).resolve().parent
app = modal.App("paint-rl")
cpu_image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy==2.2.6", "numba==0.61.2", "pillow==11.3.0").env({"NUMBA_CACHE_DIR": "/tmp/nb"}).add_local_dir(R / "engine", "/root/engine")

# One painting uses one core. The original asked for four and 8 GB, and paid for them.
@app.function(image=cpu_image, cpu=1, memory=2048, timeout=900, block_network=True, scaledown_window=30)
def paint(jobs, size=768, over=2):
    """jobs: [(name, [code, code, ...])]. Each code is one stage. Returns JPEG bytes, errors and timings."""
    import io, time
    from PIL import Image
    from engine.oil import Canvas
    from engine.studio import run
    out = []
    for name, stages in jobs:
        c = Canvas(size, 0, over); errs = []; t = time.time()
        for code in stages: errs.append(run(c, code, 300)); c.dry()
        t1 = time.time(); b = io.BytesIO(); Image.fromarray(c.image()).save(b, "JPEG", quality=93); out.append((name, b.getvalue(), errs, round(t1 - t, 2), round(time.time() - t1, 2), c.strokes, round(c.area)))
    return out

@app.local_entrypoint()
def hand(size: int = 768, over: int = 2):
    jobs = [(p.stem, ["BROKEN = ''\n" + p.read_text()]) for p in sorted((R / "hand").glob("*.py"))]
    if size == 512: jobs = jobs[:1] + jobs          # the first one pays for compilation
    for name, jpg, *info in paint.remote(jobs, size, over): (R / "out" / f"hand-{name}-{size}.jpg").write_bytes(jpg); print(name, *info)

vol = modal.Volume.from_name("paint-rl", create_if_missing=True)
gpu_base = modal.Image.debian_slim(python_version="3.12").pip_install("vllm==0.35.0", "pillow").env({"HF_HOME": "/vol/hf", "HF_XET_HIGH_PERFORMANCE": "1", "VLLM_LOGGING_LEVEL": "WARNING"})
gpu_image = gpu_base.add_local_file(R / "prompts.py", "/root/prompts.py")

def _fence(t):
    import re
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", t, re.S); return max(m, key=len) if m else None

def _play(model, subjects, n, modes, max_tokens=1800, temperature=0.9):
    import base64, time
    from vllm import LLM, SamplingParams
    import prompts as P
    t0 = time.time(); llm = LLM(model, max_model_len=16384, gpu_memory_utilization=0.88, limit_mm_per_prompt={"image": 2}, trust_remote_code=True, max_num_seqs=96); load = time.time() - t0; vol.commit()
    eps = [dict(mode=m, subject=s, i=i, codes=[], notes=[], errs=[], jpgs=[], toks=[], cut=0, msgs=[dict(role="system", content=P.SYSTEM), dict(role="user", content=P.FIRST.format(subject=s))]) for m in modes for s in subjects for i in range(n)]
    clock = dict(load=round(load), write=0, paint=0)
    for stage in range(3):
        t = time.time(); outs = llm.chat([e["msgs"] for e in eps], SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens, seed=stage), use_tqdm=False, chat_template_kwargs={"enable_thinking": False}); clock["write"] += round(time.time() - t, 1)
        for e, o in zip(eps, outs):
            x = o.outputs[0]; e["notes"].append(x.text); e["toks"].append(len(x.token_ids)); e["cut"] += x.finish_reason == "length"; e["codes"].append(_fence(x.text)); e["msgs"].append(dict(role="assistant", content=x.text))
        t = time.time(); jobs = [(str(k), [c or "" for c in e["codes"]]) for k, e in enumerate(eps)]; parts = [jobs[k:k + 6] for k in range(0, len(jobs), 6)]
        for name, jpg, errs, *_ in (r for part in paint.map(parts, kwargs=dict(size=512, over=2)) for r in part):
            e = eps[int(name)]; e["jpgs"].append(jpg); err = errs[-1] if e["codes"][-1] else "no complete ```python block was found in your reply"; e["errs"].append(err)
            if stage < 2:
                txt = dict(subject=e["subject"], stage=P.STAGES[stage + 1], err=f"\nYour last program stopped with an error: {err}" if err else "")
                e["msgs"].append(dict(role="user", content=P.BLIND.format(**txt)) if e["mode"] == "blind" else dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + base64.b64encode(jpg).decode())), dict(type="text", text=P.SEE.format(**txt))]))
        clock["paint"] += round(time.time() - t, 1)
    for e in eps: del e["msgs"]
    return dict(model=model, clock=clock, eps=eps)

@app.function(image=gpu_image, gpu="L40S", timeout=1500, volumes={"/vol": vol})
def play_l40s(*a, **k): return _play(*a, **k)
@app.function(image=gpu_image, gpu="H100", timeout=1500, volumes={"/vol": vol})
def play_h100(*a, **k): return _play(*a, **k)

@app.local_entrypoint()
def baseline(model: str = "Qwen/Qwen3.5-9B", n: int = 2, modes: str = "see,blind", gpu: str = "l40s"):
    import pickle, collections, prompts as P
    r = (play_h100 if gpu == "h100" else play_l40s).remote(model, P.PILOT, n, modes.split(",")); tag = model.split("/")[-1]; pickle.dump(r, open(R / "out" / f"base-{tag}.pkl", "wb"))
    E = r["eps"]; print(tag, r["clock"], "| tokens per stage", round(sum(sum(e["toks"]) for e in E) / len(E) / 3), "| cut", sum(e["cut"] for e in E), "| stages with an error", sum(x is not None for e in E for x in e["errs"]), "of", 3 * len(E))
    print(collections.Counter(str(x)[:110] for e in E for x in e["errs"] if x).most_common(6))

@app.function(image=cpu_image, cpu=2, timeout=300)
def sheet(rows, cell=256):
    import io
    from PIL import Image
    W = max(len(r) for r in rows); im = Image.new("RGB", (W * cell, len(rows) * cell), "white")
    for y, r in enumerate(rows):
        for x, j in enumerate(r): im.paste(Image.open(io.BytesIO(j)).resize((cell, cell), Image.LANCZOS), (x * cell, y * cell))
    b = io.BytesIO(); im.save(b, "JPEG", quality=90); return b.getvalue()

@app.local_entrypoint()
def sheets(model: str = "Qwen3.5-9B", i: int = 0):
    import pickle
    E = pickle.load(open(R / "out" / f"base-{model}.pkl", "rb"))["eps"]; modes = list(dict.fromkeys(e["mode"] for e in E))
    rows = [[e["jpgs"][s] for e in E if e["mode"] == m and e["i"] == i] for m in modes for s in ((0, 1, 2) if m == "see" else (2,))]
    (R / "out" / f"sheet-{model}-{i}.jpg").write_bytes(sheet.remote(rows, 200))

judge_image = gpu_image.add_local_file(R / "judge.py", "/root/judge.py").add_local_file(R / "animals.py", "/root/animals.py")

@app.function(image=judge_image, gpu="H100", timeout=1800, volumes={"/vol": vol})
def grade(model, solo, duels):
    import time
    from judge import Judge
    t = time.time(); J = Judge(model); vol.commit(); load = time.time() - t; t = time.time(); s, m1 = J.solo(solo); ts = time.time() - t; t = time.time(); d, m2, first = J.duel(duels)
    return dict(solo=s, duels=d, legal=(round(m1, 3), round(m2, 3)), first=round(first, 3), secs=dict(load=round(load), solo=round(ts, 1), duels=round(time.time() - t, 1)), n=(len(solo), len(duels)))

ASKED = dict(night="a village under a swirling starry night sky, with a tall cypress tree", pears="two pears on a blue cloth", sea="a sailboat on the sea at sunset")

@app.local_entrypoint()
def judge_test(model: str = "Qwen/Qwen3.8-27B-FP8", bases: str = "Qwen3.5-9B"):
    """Can this judge be trusted? Pairs whose right answer we know, plus every untrained painting for later comparison."""
    import pickle, itertools
    im = {p.stem[5:-4]: p.read_bytes() for p in (R / "out").glob("hand-*-512.jpg")}; good = list(ASKED); bad = ["bad_flat", "bad_scribble", "bad_blobs"]
    known = [(f"{g} > {b}", ASKED[g], im[g], im[b]) for g in good for b in bad] + [(f"{g} > {o} when {g} is asked", ASKED[g], im[g], im[o]) for g in good for o in good if o != g]
    E = [(b, e) for b in bases.split(",") for e in pickle.load(open(R / "out" / f"base-{b}.pkl", "rb"))["eps"]]
    solo = [(k[1], x) for k in known for x in k[2:]] + [(e["subject"], j) for _, e in E for j in (e["jpgs"][0], e["jpgs"][2])]
    groups = {}
    for n, (b, e) in enumerate(E): groups.setdefault((e["subject"]), []).append(n)
    pairs = [(a, c) for g in groups.values() for a, c in itertools.combinations(g, 2)]
    r = grade.remote(model, solo, [k[1:] for k in known] + [(E[a][1]["subject"], E[a][1]["jpgs"][2], E[c][1]["jpgs"][2]) for a, c in pairs])
    r.update(known=[k[0] for k in known], pairs=pairs, eps=[(b, e["mode"], e["subject"], e["i"]) for b, e in E]); pickle.dump(r, open(R / "out" / f"judge-{model.split('/')[-1]}.pkl", "wb"))
    mean = lambda d: sum(d.values()) / len(d); ks = r["solo"][:2 * len(known)]; kd = r["duels"][:len(known)]
    print(model, r["secs"], r["n"], "legal answers", r["legal"], "P(first)", r["first"])
    for i, k in enumerate(known): print(f"{'ok ' if mean(ks[2*i]) > mean(ks[2*i+1]) else 'BAD'} {'ok ' if mean(kd[i]) > .5 else 'BAD'} {k[0]:44s} solo {mean(ks[2*i]):.2f} vs {mean(ks[2*i+1]):.2f}   duel {mean(kd[i]):.2f}")
    es = r["solo"][2 * len(known):]
    for key in dict.fromkeys((b, e["mode"]) for b, e in E):
        idx = [n for n, (b, e) in enumerate(E) if (b, e["mode"]) == key]; print(key, "after stage 1:", round(sum(mean(es[2*n]) for n in idx) / len(idx), 3), " finished:", round(sum(mean(es[2*n+1]) for n in idx) / len(idx), 3), {c: round(sum(es[2*n+1][c] for n in idx) / len(idx), 2) for c in es[0]})

@app.function(image=gpu_image, cpu=4, memory=16384, timeout=1800, volumes={"/vol": vol})
def fetch(model):
    from huggingface_hub import snapshot_download
    import os
    p = snapshot_download(model, ignore_patterns=["*.gguf", "original/*"]); vol.commit(); return model, round(sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs) / 1e9, 1)

@app.local_entrypoint()
def fetch_all(models: str):
    for x in fetch.map(models.split(","), return_exceptions=True): print(x)

train_image = gpu_base.pip_install("peft", "accelerate", "torchvision")
for f in ("prompts.py", "judge.py", "painter.py", "trainer.py", "study.py", "subjects.py", "animals.py"): train_image = train_image.add_local_file(R / f, f"/root/{f}")

def _paint(jobs, k=4):
    return [r for part in paint.map([jobs[i:i + k] for i in range(0, len(jobs), k)], kwargs=dict(size=512, over=2)) for r in part]

@app.function(image=train_image, gpu="H200:2", cpu=8, memory=131072, timeout=4 * 3600, volumes={"/vol": vol})
def train(tag, painter_model="Qwen/Qwen3.8-27B-FP8", full="Qwen/Qwen3.8-27B", judge_model="Qwen/Qwen3.6-35B-A3B-FP8", guide=True, **kw):
    import time
    from painter import Painter
    from judge import Judge
    from trainer import Trainer
    import study
    t = time.time(); P = Painter(painter_model, util=0.45, guide=guide); J = Judge(judge_model, util=0.42, slots=96); T = Trainer(full, lr=kw.pop("lr", 5e-5)); vol.commit(); print("ready after", round(time.time() - t), "s; LoRA on", T.targets, "layers", flush=True)
    study.run(P, J, T, _paint, f"/vol/runs/{tag}", commit=vol.commit, **kw)

SMALL = "Qwen/Qwen3.5-9B"

@app.function(image=train_image, gpu="H200", cpu=4, memory=65536, timeout=2 * 3600, volumes={"/vol": vol})
def train_small(tag, model=SMALL, judge_model="Qwen/Qwen3.6-35B-A3B-FP8", guide=True, **kw):
    """The same loop with a 9B painter. Painter, judge and trainer share ONE card, so reward ideas can be compared for a fraction of the price."""
    import time
    from painter import Painter
    from judge import Judge
    from trainer import Trainer
    import study
    t = time.time(); P = Painter(model, util=0.21, guide=guide); J = Judge(judge_model, util=0.34, slots=96); T = Trainer(model, lr=kw.pop("lr", 1e-4), device="cuda:0"); vol.commit(); print("ready after", round(time.time() - t), "s; LoRA on", T.targets, "layers", flush=True)
    study.run(P, J, T, _paint, f"/vol/runs/{tag}", commit=vol.commit, **kw)

# Every recipe practises the same scenes in the same order (5 of 8 groups are animals) with the same guide. Only the reward differs.
RECIPES = dict(
    original=dict(),                                                # half grade, half duel, weights .45 .25 .30
    animals=dict(anatomy=0.5, boost=1.5),                           # half of an animal's reward is its anatomy
    duel=dict(use="only_duel"),
    grade=dict(use="solo"),
    subject=dict(w=(0.70, 0.15, 0.15)),
    beauty=dict(w=(0.15, 0.25, 0.60)),
    mixed=dict(w=(0.60, 0.25, 0.15), anatomy=0.5, boost=1.5))       # the two ideas that helped animals, with craft kept at .25

@app.local_entrypoint()
def smoke(size: str = "small", steps: int = 2, recipe: str = "animals"):
    """A rehearsal: 2 steps of 16 paintings. Use a new tag each time, because a finished tag has nothing left to do."""
    import time
    (train if size == "big" else train_small).remote(f"smoke-{size}-{int(time.time())}", steps=steps, exam_every=99, first_exam=False, groups=4, n=4, animal_groups=2, minutes=15, **RECIPES[recipe])

@app.local_entrypoint()
def arms(recipes: str = "original,animals,duel,grade,subject", steps: int = 16, seed: int = 0, minutes: int = 45, prefix: str = "arm"):
    """One small painter for each recipe, at the same time. Only the first one takes the exam at step 0, since all start from the same painter."""
    for k, r in enumerate(recipes.split(",")):
        c = train_small.spawn(f"{prefix}-{r}", steps=steps, seed=seed, exam_every=99, minutes=minutes, first_exam=k == 0, animal_groups=5, lr=1e-4, **RECIPES[r]); print("STARTED", f"{prefix}-{r}", c.object_id)

@app.function(image=train_image, gpu="H200", cpu=4, memory=65536, timeout=2400, volumes={"/vol": vol})
def look(tag, lora="lora-final", model="Qwen/Qwen3.8-27B-FP8", judge_model="Qwen/Qwen3.6-35B-A3B-FP8", modes=("see", "swap", "blind"), guide=True, seed=777):
    """Was it looking? The same trained painter takes the same exam three times: with its own canvas, with somebody else's canvas, and with none.
    The first sitting is the same in all three, because the seeds are the same. An empty lora is the untrained painter."""
    import json
    from painter import Painter
    from judge import Judge
    import study
    P = Painter(model, util=0.45, guide=guide); J = Judge(judge_model, util=0.42, slots=96); vol.reload()
    if lora: P.load(f"/vol/runs/{tag}/{lora}")
    for m in modes: print("LOOK", tag, lora or "untrained", m, json.dumps(study.exam(P, J, _paint, m, f"/vol/runs/{tag}", f"look-{m}", 1, seed)), flush=True); vol.commit()

@app.local_entrypoint()
def swap(tag: str, lora: str = "lora-final", model: str = "Qwen/Qwen3.8-27B-FP8", modes: str = "see,swap,blind"): look.spawn(tag, lora, model, modes=tuple(modes.split(","))).get()

@app.function(image=judge_image, gpu="A100-80GB", timeout=1200, volumes={"/vol": vol})
def anatomy_check(items, model="Qwen/Qwen3.6-35B-A3B-FP8"):
    import animals as A
    from judge import Judge
    J = Judge(model); vol.commit(); s, _ = J.solo([(q, j) for _, q, j in items]); a = J.anatomy([(A.find(q)[0], A.find(q)[1] + A.COMMON, *A.options(q), j) for _, q, j in items]); return [(n, q, x, y) for (n, q, _), x, y in zip(items, s, a)]

@app.local_entrypoint()
def acheck():
    """Does the anatomy score catch what the grade missed? The two foxes of the README, and one hand-made fox that is then broken on purpose."""
    from study import WEIGHTS
    q = "a red fox in fresh snow"; code = (R / "hand" / "fox.py").read_text(); broken = ["", "no_ears", "no_legs", "no_tail", "loose_ears", "loose_head"]
    J = [(n, jpg) for n, jpg, errs, *_ in paint.remote([(b or "whole", [f"BROKEN = '{b}'\n" + code]) for b in broken], 512, 2) if not print(n, errs)]
    for n, j in J: (R / "out" / f"fox-{n}.jpg").write_bytes(j)
    for n, _, s, a in anatomy_check.remote([("README before", q, (R / "pictures/fox-before.jpg").read_bytes()), ("README after", q, (R / "pictures/fox.jpg").read_bytes())] + [(n, q, j) for n, j in J]):
        print(f"ACHECK {n:14s} grade {sum(w * s[c] for w, c in zip(WEIGHTS, ('subject', 'craft', 'beauty'))):.3f}  anatomy {a['anatomy']:.3f}  named {a['named']:.2f}  features {[round(x, 2) for x in a['features']]}")

@app.function(image=train_image, gpu="H200:2", cpu=8, memory=131072, timeout=1800, volumes={"/vol": vol})
def trainer_check(model="Qwen/Qwen3.6-35B-A3B-FP8", full="Qwen/Qwen3.6-35B-A3B"):
    """Do painter and trainer agree on every token's probability, before AND after an update is shipped? Does an update move the right way?"""
    import time
    from painter import Painter
    from trainer import Trainer
    T = Trainer(full, lr=2e-4, device="cuda:1"); import torch; print("CHECK trainable layers", T.targets, "GB", round(torch.cuda.memory_allocated(1) / 1e9), sorted({n.split(".")[-1] for n, p in T.m.named_modules() if hasattr(p, "lora_A")}), flush=True); P = Painter(model, util=0.80)
    t = time.time(); E, clock = P.play([("a red poppy", "see"), ("a red poppy", "blind"), ("a sailboat at sunset", "see"), ("a sailboat at sunset", "blind")], _paint); print("CHECK played", clock, "tokens written", [sum(e["mask"]) for e in E], "sequence", [len(e["ids"]) for e in E], "errors", [e["errs"] for e in E], flush=True)
    print("CHECK same weights, painter vs trainer:", T.gap(E), flush=True); t = time.time(); adv = [1.0, -1.0, 1.0, -1.0]; before = [float(T.logp(e)[0].mean()) for e in E]
    for _ in range(2): info = T.step(E, adv)
    after = [float(T.logp(e)[0].mean()) for e in E]; print("CHECK learn", info, round(time.time() - t, 1), "s; peak GB", round(torch.cuda.max_memory_allocated(1) / 1e9), "; mean logp change (want + - + -)", [round(b - a, 4) for a, b in zip(before, after)], flush=True)
    import subjects as S; X, _ = P.play([(s, "see") for s in S.training(0)[:32]], _paint, seed=5); print("CHECK crashed stages", sum(x is not None for e in X for x in e["errs"]), "of", 3 * len(X), "cut", sum(e["cut"] for e in X), flush=True)
    P.load(T.save("/dev/shm/lora/1")); F, _ = P.play([("a red poppy", "see"), ("a sailboat at sunset", "blind")], _paint); print("CHECK after shipping:", T.gap(F), flush=True)
    P.lora = None; G, _ = P.play([("a red poppy", "see")], _paint); print("CHECK old weights against new trainer (should be clearly larger):", T.gap(G), flush=True)

@app.local_entrypoint()
def tcheck(model: str = "Qwen/Qwen3.6-35B-A3B-FP8", full: str = "Qwen/Qwen3.6-35B-A3B"): trainer_check.remote(model, full)

@app.function(image=cpu_image, cpu=2, memory=4096, timeout=600, block_network=True)
def engine_check():
    """Slips are forgiven, dangers are refused, and the same program always gives the same picture."""
    import numpy as np
    from engine.oil import Canvas
    from engine.studio import run
    ok = ["stroke([(1,1),(50,50)], '#ff0000', 3, angle=20)", "ellipse(50,50,10,10,'#00ff00',smooth=True)", "for _ in range(3): dab(50,50,'red',3,light=2)", "fill([(0,0),(50,0),(50,50)], '#112233', '#445566', 5, width=7)", "import math\nstroke([(1,1),(50,50*math.sin(1))], mix('red','blue',.3), 2)", "import math, random\nfrom math import radians, cos\ndab(50*cos(radians(9)),50,random.choice(['red','blue']),3)", "dab(50,50,''.join(['#ff','0000']).replace('0000','1111'),3)", "dab(rand(9),50,'red',3)"]
    no = ["import os", "from os import system", "from math import sin as os", "import math, os", "from random import _os", "from . import math", "random._os", "gauss.__self__", "shuffle.__func__", "open('/etc/passwd')", "().__class__", "stroke.__globals__", "eval('1')", "__import__('os')", "ground.__self__", "math.__dict__", "x = [].__class__", "while True: pass", "stroke([(1,1),(2,2)], 'red', 2, _mask=1)", "for i in range(99999): dab(1,1,'red',9)", "print(mix.__globals__)", "'{0.__class__}'.format(1)", "x = 10**10**10"]
    a = [(c, run(Canvas(64, 0, 1), c, 3)) for c in ok]; b = [(c, run(Canvas(64, 0, 1), c, 3)) for c in no]; pic = []
    for _ in range(2): c = Canvas(128, 0, 2); run(c, "for i in range(40): stroke([(rand(0,99),rand(0,99)),(50,50)], mix('red','blue',rand(0,1)), 4)"); pic.append(c.image())
    return [x for x in a if x[1]], [x for x in b if not x[1]], bool(np.array_equal(*pic)), dict(b)

@app.local_entrypoint()
def echeck():
    bad_ok, bad_no, same, why = engine_check.remote(); print("ENGINE harmless slips refused:", bad_ok, "| dangers allowed:", bad_no, "| repeatable:", same); [print("   ", k[:44].replace(chr(10), " "), "->", v[:90]) for k, v in why.items()]

@app.local_entrypoint()
def go(tag: str, mode: str = "see", steps: int = 40, seed: int = 0, exam_every: int = 10, minutes: int = 80, lr: float = 1e-4, per: int = 1, recipe: str = "original", animal_groups: int = 0, guide: bool = False):
    """The big painter. The defaults are the original experiment. `minutes` is the real spending limit: it also counts time before a restart."""
    c = train.spawn(tag, per=per, mode=mode, steps=steps, seed=seed, exam_every=exam_every, minutes=minutes, lr=lr, animal_groups=animal_groups, guide=guide, **RECIPES[recipe]); print("STARTED", tag, c.object_id)

@app.function(image=cpu_image, cpu=0.25, timeout=300, volumes={"/vol": vol})
def read_logs(tags):
    import os
    vol.reload(); return {t: open(f"/vol/runs/{t}/log.jsonl").read() for t in tags or sorted(os.listdir("/vol/runs")) if os.path.exists(f"/vol/runs/{t}/log.jsonl")}

@app.local_entrypoint()
def logs(tags: str = ""):
    """Copies the logs to logs/, so progress can be read without a GPU."""
    for t, x in read_logs.remote([t for t in tags.split(",") if t]).items(): (R / "logs" / f"{t}.jsonl").write_text(x); print(t, "|", x.strip().splitlines()[-1][:400])

@app.function(image=cpu_image, cpu=2, timeout=600, volumes={"/vol": vol})
def progress(tags, exams, picks, cell=220, stage=2):
    """One row per exam, one column per subject: how the same unseen pictures change during training."""
    import io, os
    from PIL import Image
    vol.reload(); rows = [(t, x) for t in tags for x in exams if os.path.exists(f"/vol/runs/{t}/exam-{x:04d}/log.json")]; im = Image.new("RGB", (len(picks) * cell, len(rows) * cell), "white")
    for y, (t, x) in enumerate(rows):
        for q, k in enumerate(picks): im.paste(Image.open(f"/vol/runs/{t}/exam-{x:04d}/{k:03d}-{stage}.jpg").resize((cell, cell), Image.LANCZOS), (q * cell, y * cell))
    b = io.BytesIO(); im.save(b, "JPEG", quality=90); return b.getvalue(), rows

@app.local_entrypoint()
def show(tags: str = "pilot-see", exams: str = "0,10,20,30,40", picks: str = "0,1,2,3,4,5,6,7", out: str = "progress", stage: int = 2):
    b, rows = progress.remote(tags.split(","), [int(x) for x in exams.split(",")], [int(x) for x in picks.split(",")], stage=stage); (R / "out" / f"{out}.jpg").write_bytes(b); print("ROWS", rows)

@app.function(image=train_image, gpu="H100", cpu=4, memory=65536, timeout=1200, volumes={"/vol": vol})
def resume_check(model="Qwen/Qwen3.5-9B"):
    """Train two steps, save, train a third. A fresh trainer that resumes must give the same third step."""
    import torch, shutil
    from trainer import Trainer
    d = "/dev/shm/r"; T = Trainer(model, lr=1e-3, device="cuda:0"); enc = T.proc.tokenizer.encode; E = []
    for a, b in (("Paint a poppy.", " ground('#ffffff')"), ("Paint a boat.", " stroke([(1,2),(3,4)], '#112233', 5)")): x, y = enc(a), enc(b); E.append(dict(ids=x + y, mask=[0] * len(x) + [1] * len(y), logp=[-1.0] * (len(x) + len(y)), images=[], temp=0.85))
    p = lambda: torch.cat([T.logp(e)[0].detach().float().cpu() for e in E]); out = {"start": p()}
    for _ in range(2): T.step(E, [1.0, -1.0])
    out["two"] = p(); T.keep(d, 2); T.step(E, [1.0, -1.0]); out["three"] = p(); del T; torch.cuda.empty_cache()
    T = Trainer(model, lr=1e-3, device="cuda:0"); fresh = p(); n = T.resume(d); back = p(); T.step(E, [1.0, -1.0]); again = p(); f = lambda a, b: round(float((a - b).abs().max()), 5)
    def g(adv):
        keep, T.opt.step = T.opt.step, lambda: None; z = T.opt.zero_grad; T.opt.zero_grad = lambda **k: None; clip, torch.nn.utils.clip_grad_norm_ = torch.nn.utils.clip_grad_norm_, lambda p, m: 0.0
        T.step(E, adv); v = torch.cat([p.grad.flatten().cpu() for p in T.params if p.grad is not None]); T.opt.step, T.opt.zero_grad, torch.nn.utils.clip_grad_norm_ = keep, z, clip; z(set_to_none=True); return v
    up, down = g([1.0, -1.0]), g([-1.0, 1.0]); print("RESUME hidden push, as a share of the learning signal (want 0):", round(float((up + down).norm() / (up - down).norm()), 5), flush=True)
    return dict(step=n, fresh_vs_start=f(fresh, out["start"]), learned=f(out["two"], out["start"]), resumed_vs_saved=f(back, out["two"]), third_step_moves=f(out["three"], out["two"]), third_step_repeats=f(again, out["three"]))

@app.local_entrypoint()
def rcheck(): print("RESUME", resume_check.remote())

@app.function(image=judge_image, gpu="H100", timeout=1800, volumes={"/vol": vol})
def examine(matches, model="google/gemma-4-31B-it"):
    """The independent examiner. matches: [((tag, exam), (tag, exam))]. Every painting of A meets every painting of B on the same subject, in both orders."""
    import json, collections
    from judge import Judge
    J = Judge(model); vol.reload(); read = {}
    for t, x in {s for m in matches for s in m}:
        d = f"/vol/runs/{t}/{x}"; g = collections.defaultdict(list)
        for k, e in enumerate(json.load(open(f"{d}/log.json"))): g[e["subject"]].append(open(f"{d}/{k:03d}-2.jpg", "rb").read())
        read[t, x] = g
    P = [(n, s, i, j) for n, (a, b) in enumerate(matches) for s in read[tuple(a)] if s in read[tuple(b)] for i in range(len(read[tuple(a)][s])) for j in range(len(read[tuple(b)][s]))]
    D, legal, first = J.duel([(s, read[tuple(matches[n][0])][s][i], read[tuple(matches[n][1])][s][j]) for n, s, i, j in P]); import animals as A; body = {}
    for k, g in read.items():
        X = [(s, j) for s, v in g.items() if A.find(s) for j in v]; body[k] = [(s, d["anatomy"], d["named"]) for (s, _), d in zip(X, J.anatomy([(A.find(s)[0], A.find(s)[1] + A.COMMON, *A.options(s), j) for s, j in X]))] if X else []
    return [(p, d) for p, d in zip(P, D)], legal, first, body

@app.local_entrypoint()
def versus(matches: str, out: str = "versus"):
    """matches like see-0:exam-0060>see-0:exam-0000,... Subjects, not pairs, are the unit for the uncertainty range."""
    import collections, pickle, random, statistics as st
    M = [tuple(tuple(q.split(":")) for q in m.split(">")) for m in matches.split(",")]; Q, legal, first, body = examine.remote(M); pickle.dump((M, Q, body), open(R / "out" / f"{out}.pkl", "wb")); print("EXAMINER legal", round(legal, 3), "P(first)", round(first, 3))
    W = dict(subject=.45, craft=.25, beauty=.30); import animals as A
    for k, v in body.items():
        if v: print("ANATOMY", ":".join(k), round(st.mean(x[1] for x in v), 3), "right animal", round(st.mean(x[2] for x in v), 3), "paintings", len(v))
    for (n, m), kind in ((q, kind) for q in enumerate(M) for kind in ("all", "animals", "others")):
        g = collections.defaultdict(list); c = collections.defaultdict(list)
        for (k, s, i, j), d in Q:
            if k == n and (kind == "all" or bool(A.find(s)) == (kind == "animals")): g[s].append(float(sum(W[q] * d[q] for q in W) > .5)); [c[q].append(float(d[q] > .5)) for q in W]
        if not g: continue
        x = [st.mean(v) for v in g.values()]; rng = random.Random(0); b = sorted(st.mean(rng.choices(x, k=len(x))) for _ in range(4000))
        print("VERSUS", kind, ":".join(m[0]), "beats", ":".join(m[1]), f"{st.mean(x):.0%} (95% range {b[100]:.0%} to {b[3899]:.0%})", "subjects", len(x), "won/tied/lost", sum(q > .5 for q in x), sum(q == .5 for q in x), sum(q < .5 for q in x), {q: round(st.mean(v), 2) for q, v in c.items()})

@app.function(image=train_image, gpu="H200:2", cpu=8, memory=131072, timeout=3000, volumes={"/vol": vol})
def diagnose(groups=8, n=8):
    """Why did see-0 collapse? One untrained batch. (1) Does the reward itself favour short programs? (2) Does the clipped loss push even when praise and blame cancel out?"""
    import pickle, random, statistics as st, torch
    from painter import Painter
    from judge import Judge
    from trainer import Trainer
    import study, subjects as S
    P = Painter("Qwen/Qwen3.8-27B-FP8", util=0.45); J = Judge("Qwen/Qwen3.6-35B-A3B-FP8", util=0.42, slots=96); T = Trainer("Qwen/Qwen3.8-27B", lr=1e-4)
    E, _ = P.play([(s, "see") for s in random.Random(0).sample(S.training(0), groups) for _ in range(n)], _paint, seed=1); sc = study.score_groups(J, E, n); r = [study.reward_of(e, s) for e, s in zip(E, sc)]; adv = study.advantages(r, n)
    pickle.dump((E, sc, r, adv), open("/vol/runs/diagnose.pkl", "wb")); vol.commit(); L = [float(sum(e["mask"])) for e in E]
    def within(x, y): f = lambda v: [q - st.mean(v[g - g % n:g - g % n + n]) for g, q in enumerate(v)]; return round(st.correlation(f(x), f(y)), 3)
    print("DIAG within-group correlation with length: reward", within(r, L), "| solo", within([e["score"] for e in E], L), "| duel", within([2 * s - e["score"] for e, s in zip(E, sc)], L), "| crash cost", within([a - b for a, b in zip(r, sc)], L), "| sum(adv*len)/total", round(sum(a * l for a, l in zip(adv, L)) / sum(L), 4), flush=True)
    W = {"signal": [], "bias": [], "all": []}; R = []
    with torch.no_grad():
        for e, a in zip(E, adv):
            new, old = T.logp(e); q = torch.exp(new - old); R.append(q.cpu()); w = lambda a: a * q * ((q < 1.2) if a > 0 else (q > 0.8)); W["signal"].append((w(a) - w(-a)) / 2); W["bias"].append((w(a) + w(-a)) / 2); W["all"].append(torch.ones_like(q))
    q = torch.cat(R).float(); print("DIAG ratio trainer/painter: mean", round(float(q.mean()), 4), "min", round(float(q.min()), 4), "max", round(float(q.max()), 2), "over 1.2:", round(float((q > 1.2).float().mean()), 4), "under 0.8:", round(float((q < 0.8).float().mean()), 4), flush=True)
    for k in ("signal", "bias"): v = torch.cat(W[k]); print("DIAG token weights", k, "net", round(float(v.sum()) / len(q), 5), "size", round(float(v.abs().sum()) / len(q), 5), flush=True)
    G = {}
    for k in W:
        for e, w in zip(E, W[k]): (T.logp(e)[0] * w.detach()).sum().div(len(q)).backward()
        G[k] = torch.cat([p.grad.flatten().cpu() for p in T.params if p.grad is not None]); T.opt.zero_grad(set_to_none=True)
    c = lambda a, b: round(float(a @ b / (a.norm() * b.norm())), 4); print("DIAG gradient sizes", {k: round(float(v.norm()), 5) for k, v in G.items()}, "cos(bias, all)", c(G["bias"], G["all"]), "cos(signal, all)", c(G["signal"], G["all"]), "cos(bias, signal)", c(G["bias"], G["signal"]), flush=True)

@app.local_entrypoint()
def diag(): diagnose.remote()
