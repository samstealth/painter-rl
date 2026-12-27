"""The orchestrator: hands out subjects, collects paintings, asks the judge, computes advantages, calls the trainer, ships the new weights."""
import animals as A, collections, itertools, json, os, random, statistics as st, time
import subjects as S


WEIGHTS = (0.45, 0.25, 0.30)          # subject, craft, beauty


def reward_of(e, score):
    """Mostly the judge. Small, honest costs for code that crashed or ran out of room, so there is always a way up."""
    bad = sum(x is not None for x in e["errs"]) / 3
    return score - 0.05 * bad - (0.10 if e["cut"] else 0)


def score_groups(judge, E, n, use="duel", w=WEIGHTS):
    """One score per painting. solo: the absolute expected grade. only_duel: the average chance of beating the others in its group, in both orders. duel: half of each."""
    W = dict(zip(("subject", "craft", "beauty"), w)); solo, _ = judge.solo([(e["subject"], e["jpgs"][-1]) for e in E]); s = [sum(W[c] * d[c] for c in W) for d in solo]
    for e, d, x in zip(E, solo, s): e["solo"] = d; e["score"] = x
    if use == "solo": return s
    pairs = [(g + a, g + b) for g in range(0, len(E), n) for a, b in itertools.combinations(range(n), 2)]; D, _, first = judge.duel([(E[a]["subject"], E[a]["jpgs"][-1], E[b]["jpgs"][-1]) for a, b in pairs]); win = collections.defaultdict(list)
    for (a, b), d in zip(pairs, D): p = sum(W[c] * d[c] for c in W); win[a].append(p); win[b].append(1 - p)
    if use == "only_duel": return [st.mean(win[k]) for k in range(len(E))]
    return [0.5 * st.mean(win[k]) + 0.5 * s[k] for k in range(len(E))]


def score_anatomy(judge, E):
    """Adds e["anatomy"] to every painting of an animal: is it the right animal, with the right parts in the right places?"""
    X = [(e, A.find(e["subject"])) for e in E]; X = [(e, a) for e, a in X if a]
    for (e, _), d in zip(X, judge.anatomy([(name, F + A.COMMON, *A.options(e["subject"]), e["jpgs"][-1]) for e, (name, F) in X]) if X else []): e["anatomy"] = d
    return [e for e, _ in X]


def with_anatomy(E, scores, share):
    """Paintings of animals: `share` of the score comes from anatomy. Everything else keeps its score."""
    return [(1 - share) * s + share * e["anatomy"]["anatomy"] if share and "anatomy" in e else s for e, s in zip(E, scores)]


def boosted(E, adv, boost):
    """Advantages are divided by the spread of their group, so a bigger reward alone cannot make animals count for more. This does."""
    return [a * boost if A.find(e["subject"]) else a for e, a in zip(E, adv)]


def pools(): return S.training(0), S.animal_training()


def draw(rng, T, P, groups, animal_groups):
    """The scenes of one step. animal_groups=0 is the original recipe, scene for scene."""
    return rng.sample(T, groups) if not animal_groups else rng.sample(P, animal_groups) + rng.sample([t for t in T if not A.find(t)], groups - animal_groups)


def advantages(r, n, floor=0.03):
    out = []
    for g in range(0, len(r), n): x = r[g:g + n]; m = st.mean(x); sd = max(st.pstdev(x), floor); out += [max(-3, min(3, (q - m) / sd)) for q in x]
    return out


def exam(painter, judge, paint, mode, out, tag, per=1, seed=777):
    """The same unseen subjects every time. Pictures are kept so that an independent examiner can grade them later."""
    E, _ = painter.play([(s, mode) for s in S.EXAM_ALL for _ in range(per)], paint, temperature=0.8, top_p=0.95, seed=seed); score_groups(judge, E, 1, "solo"); Z = score_anatomy(judge, E); os.makedirs(f"{out}/{tag}", exist_ok=True)
    for k, e in enumerate(E):
        for q, j in enumerate(e["jpgs"]): open(f"{out}/{tag}/{k:03d}-{q}.jpg", "wb").write(j)
    json.dump([{q: e.get(q) for q in ("subject", "mode", "codes", "notes", "errs", "cut", "solo", "score", "anatomy")} for e in E], open(f"{out}/{tag}/log.json", "w"))
    return dict(score=round(st.mean(e["score"] for e in E), 4), **{c: round(st.mean(e["solo"][c] for e in E), 4) for c in E[0]["solo"]}, animals=round(st.mean(e["score"] for e in Z), 4), anatomy=round(st.mean(e["anatomy"]["anatomy"] for e in Z), 4), named=round(st.mean(e["anatomy"]["named"] for e in Z), 4), others=round(st.mean(e["score"] for e in E if "anatomy" not in e), 4), errors=round(st.mean(sum(x is not None for x in e["errs"]) / 3 for e in E), 3))


def failing(solo, tokens, k=4, drop=0.05, short=0.6):
    """Stop a run whose paintings are getting worse, or whose programs are withering, compared with its first k steps."""
    if len(solo) < 2 * k: return None
    a, b = st.mean(solo[:k]), st.mean(solo[-k:]); x, y = st.mean(tokens[:k]), st.mean(tokens[-k:])
    return f"judge score fell from {a:.3f} to {b:.3f}" if b < a - drop else f"programs shrank from {x:.0f} to {y:.0f} tokens" if y < short * x else None


def run(painter, judge, trainer, paint, out, mode="see", steps=2, groups=8, n=8, seed=0, exam_every=20, minutes=130, commit=lambda: None, use="duel", per=1, w=WEIGHTS, animal_groups=0, anatomy=0.0, boost=1.0, first_exam=True):
    os.makedirs(out, exist_ok=True); T, P = pools(); rng = random.Random(seed); t0 = time.time(); log = open(f"{out}/log.jsonl", "a"); first = None
    say = lambda **k: (log.write(json.dumps(k) + "\n"), log.flush(), print(json.dumps(k), flush=True))
    start = trainer.resume(f"{out}/resume")
    if start: painter.load(trainer.save(f"/dev/shm/lora/{start}")); say(resumed=start); [draw(rng, T, P, groups, animal_groups) for _ in range(start)]
    old = [json.loads(l) for l in open(f"{out}/log.jsonl")]; used = max([d.get("minutes", 0) for d in old], default=0); clock_now = lambda: used + (time.time() - t0) / 60          # a restarted machine must not get a fresh allowance
    if not old: say(settings=dict(mode=mode, steps=steps, groups=groups, n=n, seed=seed, use=use, w=w, animal_groups=animal_groups, anatomy=anatomy, boost=boost, minutes=minutes))
    past = [json.loads(l) for l in open(f"{out}/log.jsonl") if '"reward"' in l]; past = [d for d in {d["step"]: d for d in past}.values() if d["step"] < start]; solo = [d["solo"] for d in past]; toks = [d["tokens"] for d in past]; why = None
    for step in range(start, steps + 1):
        last = step == steps or why or clock_now() > minutes
        if (step % exam_every == 0 and (step or first_exam)) or last: say(step=step, exam=exam(painter, judge, paint, mode, out, f"exam-{step:04d}", per)); commit()
        if last: break
        t = time.time(); E, clock = painter.play([(s, mode) for s in draw(rng, T, P, groups, animal_groups) for _ in range(n)], paint, seed=seed * 1000 + step + 1); t1 = time.time()
        score = score_groups(judge, E, n, use, w); Z = score_anatomy(judge, E); plain = [reward_of(e, s) for e, s in zip(E, score)]; score = with_anatomy(E, score, anatomy); t2 = time.time(); r = [reward_of(e, s) for e, s in zip(E, score)]; adv = boosted(E, advantages(r, n), boost)
        sp = lambda x, want: round(st.mean([st.pstdev(x[g:g + n]) for g in range(0, len(x), n) if bool(A.find(E[g]["subject"])) == want] or [0]), 4)
        gap = trainer.gap(E[:3]) if step < 3 else None; info = trainer.step(E, adv); t3 = time.time(); painter.load(trainer.save(f"/dev/shm/lora/{step + 1}"))
        if step: __import__("shutil").rmtree(f"/dev/shm/lora/{step}", ignore_errors=True)
        say(step=step, reward=round(st.mean(r), 4), solo=round(st.mean(e["score"] for e in E), 4), spread=round(st.mean(st.pstdev(r[g:g + n]) for g in range(0, len(r), n)), 4), spread_animals=sp(r, True), spread_animals_plain=sp(plain, True), spread_others=sp(r, False), anatomy=round(st.mean([e["anatomy"]["anatomy"] for e in Z] or [0]), 4), named=round(st.mean([e["anatomy"]["named"] for e in Z] or [0]), 4),
            errors=round(st.mean(sum(x is not None for x in e["errs"]) / 3 for e in E), 3), cut=sum(e["cut"] for e in E),
            gap=gap, **{k: round(v, 5) for k, v in info.items()}, secs=dict(**clock, judge=round(t2 - t1, 1), learn=round(t3 - t2, 1), ship=round(time.time() - t3, 1)), minutes=round(clock_now(), 1))
        solo.append(st.mean(e["score"] for e in E)); toks.append(info["tokens"]); why = failing(solo, toks)
        if why: say(step=step, stopped=why)
        os.makedirs(f"{out}/batches", exist_ok=True); json.dump([dict(subject=e["subject"], codes=e["codes"], notes=e["notes"], errs=e["errs"], cut=e["cut"], solo=e["solo"], score=e["score"], anatomy=e.get("anatomy"), reward=q, adv=a) for e, q, a in zip(E, r, adv)], open(f"{out}/batches/{step:04d}.json", "w"))
        if step % 5 == 0:
            os.makedirs(f"{out}/train", exist_ok=True); g = range(n); hi, lo = max(g, key=lambda k: r[k]), min(g, key=lambda k: r[k])
            for q, k in (("best", hi), ("worst", lo)): open(f"{out}/train/{step:04d}-{q}.jpg", "wb").write(E[k]["jpgs"][-1])
        if (step + 1) % 5 == 0: trainer.keep(f"{out}/resume", step + 1); commit()
        if (step + 1) % 20 == 0: trainer.save(f"{out}/lora-{step + 1:04d}"); commit()
    trainer.save(f"{out}/lora-final"); commit()
