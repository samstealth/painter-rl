"""The orchestrator: hands out subjects, collects paintings, asks the judge, computes advantages, calls the trainer, ships the new weights."""
import collections, itertools, json, os, random, statistics as st, time
import subjects as S


def reward_of(e, score):
    """Mostly the judge. Small, honest costs for code that crashed or ran out of room, so there is always a way up."""
    bad = sum(x is not None for x in e["errs"]) / 3
    return score - 0.05 * bad - (0.10 if e["cut"] else 0)


def score_groups(judge, E, n, use="duel", w=(0.45, 0.25, 0.30)):
    """One score per painting. duel: the average chance of beating the others in its group, in both orders. solo: the absolute expected grade."""
    W = dict(zip(("subject", "craft", "beauty"), w)); solo, _ = judge.solo([(e["subject"], e["jpgs"][-1]) for e in E]); s = [sum(W[c] * d[c] for c in W) for d in solo]
    for e, d, x in zip(E, solo, s): e["solo"] = d; e["score"] = x
    if use == "solo": return s
    pairs = [(g + a, g + b) for g in range(0, len(E), n) for a, b in itertools.combinations(range(n), 2)]; D, _, first = judge.duel([(E[a]["subject"], E[a]["jpgs"][-1], E[b]["jpgs"][-1]) for a, b in pairs]); win = collections.defaultdict(list)
    for (a, b), d in zip(pairs, D): p = sum(W[c] * d[c] for c in W); win[a].append(p); win[b].append(1 - p)
    return [0.5 * st.mean(win[k]) + 0.5 * s[k] for k in range(len(E))]


def advantages(r, n, floor=0.03):
    out = []
    for g in range(0, len(r), n): x = r[g:g + n]; m = st.mean(x); sd = max(st.pstdev(x), floor); out += [max(-3, min(3, (q - m) / sd)) for q in x]
    return out


def exam(painter, judge, paint, mode, out, tag, per=1, seed=777):
    """The same unseen subjects every time. Pictures are kept so that an independent examiner can grade them later."""
    E, _ = painter.play([(s, mode) for s in S.EXAM for _ in range(per)], paint, temperature=0.8, top_p=0.95, seed=seed); score_groups(judge, E, 1, "solo"); os.makedirs(f"{out}/{tag}", exist_ok=True)
    for k, e in enumerate(E):
        for q, j in enumerate(e["jpgs"]): open(f"{out}/{tag}/{k:03d}-{q}.jpg", "wb").write(j)
    json.dump([{q: e[q] for q in ("subject", "mode", "codes", "notes", "errs", "cut", "solo", "score")} for e in E], open(f"{out}/{tag}/log.json", "w"))
    return dict(score=round(st.mean(e["score"] for e in E), 4), **{c: round(st.mean(e["solo"][c] for e in E), 4) for c in E[0]["solo"]}, errors=round(st.mean(sum(x is not None for x in e["errs"]) / 3 for e in E), 3))


def failing(solo, tokens, k=4, drop=0.05, short=0.6):
    """Stop a run whose paintings are getting worse, or whose programs are withering, compared with its first k steps."""
    if len(solo) < 2 * k: return None
    a, b = st.mean(solo[:k]), st.mean(solo[-k:]); x, y = st.mean(tokens[:k]), st.mean(tokens[-k:])
    return f"judge score fell from {a:.3f} to {b:.3f}" if b < a - drop else f"programs shrank from {x:.0f} to {y:.0f} tokens" if y < short * x else None


def run(painter, judge, trainer, paint, out, mode="see", steps=2, groups=8, n=8, seed=0, exam_every=20, minutes=130, commit=lambda: None, use="duel", per=1):
    os.makedirs(out, exist_ok=True); T = S.training(0); rng = random.Random(seed); t0 = time.time(); log = open(f"{out}/log.jsonl", "a"); first = None
    say = lambda **k: (log.write(json.dumps(k) + "\n"), log.flush(), print(json.dumps(k), flush=True))
    start = trainer.resume(f"{out}/resume")
    if start: painter.load(trainer.save(f"/dev/shm/lora/{start}")); say(resumed=start); [rng.sample(T, groups) for _ in range(start)]
    past = [json.loads(l) for l in open(f"{out}/log.jsonl") if '"reward"' in l]; past = [d for d in {d["step"]: d for d in past}.values() if d["step"] < start]; solo = [d["solo"] for d in past]; toks = [d["tokens"] for d in past]; why = None
    for step in range(start, steps + 1):
        last = step == steps or why or (time.time() - t0) / 60 > minutes
        if step % exam_every == 0 or last: say(step=step, exam=exam(painter, judge, paint, mode, out, f"exam-{step:04d}", per)); commit()
        if last: break
        t = time.time(); E, clock = painter.play([(s, mode) for s in rng.sample(T, groups) for _ in range(n)], paint, seed=seed * 1000 + step + 1); t1 = time.time()
        score = score_groups(judge, E, n, use); t2 = time.time(); r = [reward_of(e, s) for e, s in zip(E, score)]; adv = advantages(r, n)
        gap = trainer.gap(E[:3]) if step < 3 else None; info = trainer.step(E, adv); t3 = time.time(); painter.load(trainer.save(f"/dev/shm/lora/{step + 1}"))
        if step: __import__("shutil").rmtree(f"/dev/shm/lora/{step}", ignore_errors=True)
        say(step=step, reward=round(st.mean(r), 4), solo=round(st.mean(e["score"] for e in E), 4), spread=round(st.mean(st.pstdev(r[g:g + n]) for g in range(0, len(r), n)), 4), errors=round(st.mean(sum(x is not None for x in e["errs"]) / 3 for e in E), 3), cut=sum(e["cut"] for e in E),
            gap=gap, **{k: round(v, 5) for k, v in info.items()}, secs=dict(**clock, judge=round(t2 - t1, 1), learn=round(t3 - t2, 1), ship=round(time.time() - t3, 1)), minutes=round((time.time() - t0) / 60, 1))
        solo.append(st.mean(e["score"] for e in E)); toks.append(info["tokens"]); why = failing(solo, toks)
        if why: say(step=step, stopped=why)
        os.makedirs(f"{out}/batches", exist_ok=True); json.dump([dict(subject=e["subject"], codes=e["codes"], notes=e["notes"], errs=e["errs"], cut=e["cut"], solo=e["solo"], score=e["score"], reward=q, adv=a) for e, q, a in zip(E, r, adv)], open(f"{out}/batches/{step:04d}.json", "w"))
        if step % 5 == 0:
            os.makedirs(f"{out}/train", exist_ok=True); g = range(n); b, w = max(g, key=lambda k: r[k]), min(g, key=lambda k: r[k])
            for q, k in (("best", b), ("worst", w)): open(f"{out}/train/{step:04d}-{q}.jpg", "wb").write(E[k]["jpgs"][-1])
        if (step + 1) % 5 == 0: trainer.keep(f"{out}/resume", step + 1); commit()
        if (step + 1) % 20 == 0: trainer.save(f"{out}/lora-{step + 1:04d}"); commit()
    trainer.save(f"{out}/lora-final"); commit()
