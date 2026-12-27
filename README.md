# Painter RL: better animals, and which reward works

A fork of the [painter experiment](https://github.com/RajatDandekar/RL-in-Production-Cohort/tree/main/painter-experiment) by Rajat Dandekar and Vizuara. The first commit is their code, unchanged. Their README follows below.

## Why the animals went wrong

The original judge grades a fox after reading "a red fox in fresh snow", so it finds one. It gave a higher grade to the second fox below, whose ears float in the air. There were also only 12 animals among 86 practice subjects.

| Change | Where |
|---|---|
| 36 practice animals and 16 unseen exam animals, each with a list of its features | `animals.py` |
| A drawing guide for animals: one connected body, no loose parts | `prompts.py` |
| An **anatomy score**: one yes/no question for each feature, plus "which animal is this?" asked without saying what was requested | `judge.py` |
| Half of an animal's reward is anatomy, and animal advantages count 1.5 times | `study.py` |
| 5 of the 8 scenes in every step are animals | `study.py` |

Advantages are divided by the spread of their group, so simply making the animal reward bigger would change nothing. The boost is applied after that division.

## Results

The 27B painter on animals it never practised. Rows: before training, step 14, step 28. All pictures and tables are in [RESULTS.md](RESULTS.md).

![27B animals](results/27b-animals-1.jpg)
![27B animals](results/27b-animals-2.jpg)

- A judge that was never used in training prefers the trained paintings 68% of the time (range 58 to 76%). Animals gained craft and beauty, not better anatomy.
- With a small 9B painter, weighting the subject at .70 gave the most recognisable animals: 53%, against 6% with the original reward.
- We found no clear sign that the painter looks at its own canvas between sittings.

## The experiments

| Recipe | Reward |
|---|---|
| `original` | half grade, half duel; subject .45, craft .25, beauty .30 |
| `animals` | original, plus anatomy and the boost |
| `duel` | only the duel |
| `grade` | only the grade |
| `subject` | weights .70 / .15 / .15 |
| `beauty` | weights .15 / .25 / .60 (not run) |
| `mixed` | weights .60 / .25 / .15, plus anatomy and the boost |

All recipes practise the same scenes in the same order. They use a 9B painter on one H200, because the 27B painter would cost far more for each. The canvas swap needs no training: the same trained painter takes the exam with its own canvas, somebody else's, and none.

```bash
modal run modal_app.py::acheck                                     # does the anatomy score notice a broken fox?
modal run modal_app.py::smoke                                      # rehearsal, 9B
modal run --detach modal_app.py::arms --steps 16 --minutes 45      # five rewards, 9B
modal run modal_app.py::smoke --size big                           # rehearsal, 27B
modal run --detach modal_app.py::go --tag animals-27b --recipe animals --animal-groups 5 --guide --steps 20 --exam-every 10 --minutes 130
modal run modal_app.py::swap --tag animals-27b                     # was it looking?
modal run modal_app.py::logs                                       # copy the logs here
```

`--minutes` is the real spending limit of a run. It keeps counting when a machine restarts.

---

# Teach a language model to paint, with GRPO

A 27B model writes short Python programs that move a brush. Our own oil paint engine runs them. A judge that can see scores the paintings, and GRPO does the rest. The story is on [our blog](https://vizuara.ai/painter/blog/), and slides 77 to 87 of [Lecture 3](https://rl-production-lecture-3.vercel.app/#/77) explain it step by step.

| | Before | After training |
|---|---|---|
| "a carousel at night" | <img src="pictures/carousel-before.jpg" width="240"> | <img src="pictures/carousel.jpg" width="240"> |
| "a mountain cabin beside a frozen stream" | <img src="pictures/cabin-before.jpg" width="240"> | <img src="pictures/cabin.jpg" width="240"> |
| "a red fox in fresh snow" (this one got worse) | <img src="pictures/fox-before.jpg" width="240"> | <img src="pictures/fox.jpg" width="240"> |

## What it costs

Everything heavy runs on [Modal](https://modal.com), on two H200 GPUs. Your laptop only sends the commands.

| | Our bill |
|---|---|
| One full run, 50 steps, about 5 hours 10 minutes | about $75 |
| One training step (64 paintings) | about $1.50 |
| The whole study: one failed run, four finished runs, tests and judging | about $295 |

Plan for **$75 to $100** for one full run with the small tests and the final judging. You can also stop at 20 steps, which should cost roughly $30. In our run the second judge already preferred step 20 to the untrained painter 71% of the time (range 60 to 81%). Prices change, so check [Modal's prices](https://modal.com/pricing) first.

> **Set a spending limit in your Modal workspace before you start.** Runs started with `--detach` keep going when you close the laptop. To stop one, use `modal app list` and then `modal app stop <app id>`.

## Run it

You need Python 3.10 or newer, and a Modal account with a payment method.

**1. Set up**

```bash
git clone https://github.com/RajatDandekar/RL-in-Production-Cohort.git
cd RL-in-Production-Cohort/painter-experiment
pip install modal
modal setup
```

**2. Test the paint engine (CPU only, a few cents).** The first command also builds the GPU image, so give it several minutes. It paints the programs in `hand/` and puts the pictures in `out/`. The second one checks that unsafe programs are refused.

```bash
modal run modal_app.py::hand
modal run modal_app.py::echeck
```

**3. Download the models** to a Modal volume called `paint-rl`: 31, 56 and 38 GB. The last one, Gemma (63 GB), is only for the final judging.

```bash
modal run modal_app.py::fetch_all --models Qwen/Qwen3.8-27B-FP8,Qwen/Qwen3.8-27B,Qwen/Qwen3.6-35B-A3B-FP8
modal run modal_app.py::fetch_all --models google/gemma-4-31B-it
```

**4. A small rehearsal.** Two steps with 16 paintings each. Do not skip it: a mistake here costs a few dollars, and a mistake in step 5 costs much more.

```bash
modal run modal_app.py::smoke
```

**5. The real run.** These are the exact settings of our run `see-1a`.

```bash
modal run --detach modal_app.py::go --tag see-1 --mode see --steps 50 --seed 0 --exam-every 10 --per 2 --minutes 360 --lr 1e-4
```

If the machine stops, run the same command with the same `--tag`. It continues from the last finished step.

**6. Look at the paintings.** One row for each exam, one column for each scene. The picture is saved as `out/see-1.jpg`.

```bash
modal run modal_app.py::show --tags see-1 --exams 0,10,20,30,40,50 --out see-1
```

**7. Ask the second judge.** Gemma was never used in training, so the painter could not learn to please it.

```bash
modal run modal_app.py::versus --matches "see-1:exam-0040>see-1:exam-0000"
```

## How to read the log

Each training step prints one line, and each exam prints another. The logs of our five runs are in [`logs/`](logs/), so you can compare yours step by step.

| Field | Meaning | Ours (`see-1a`) |
|---|---|---|
| `exam` → `score` | The training judge's grade on 32 scenes it never practised | 0.622 at step 0, 0.670 at step 40, 0.657 at step 50 |
| `reward` | Average reward of the 64 paintings | noisy, because the scenes change every step |
| `tokens` | Tokens the painter wrote in this step | if this falls quickly, the painter is giving up |
| `errors` | Share of sittings where the program crashed | 0.13 at the first step |
| `clipped` | Share of tokens where rounding alone moves the ratio outside 0.8 to 1.2 | about 0.04. It is only reported, never used |

The run stops itself when the judge's score falls by more than 0.05, or when the programs shrink below 60% of their first length.

## What is in each file

| File | Job |
|---|---|
| `modal_app.py` | All the commands, and which machine each one uses |
| `study.py` | The GRPO loop: scenes, paintings, reward, advantages, update, exam |
| `painter.py` | Writes the paintings with vLLM, in three sittings |
| `trainer.py` | The LoRA and the GRPO update |
| `judge.py` | The grade and the duel |
| `prompts.py`, `subjects.py` | What the painter is told, 718 practice scenes and 32 exam scenes |
| `engine/` | The oil paint, and the safety check that every program must pass |
| `compare.py` | Compares two exams from a run you downloaded |

Start with `study.py`. The reward and the advantage are in its first 35 lines.

## What we found

- **Practice works.** All four finished painters beat their untrained selves at step 40, with 79 to 88% preference from the second judge.
- **Seeing the canvas gave no clear gain.** Two painters saw their own canvas between sittings, and two worked blind (`--mode blind`). The seeing painters won 55% of the matches, with a range of 47 to 63%.
- **Our first run collapsed.** In `logs/see-0.jsonl` the exam falls from 0.61 to 0.21 by step 20. We think the main reason was PPO's clip reacting to rounding, because the painter runs a compressed copy of the model. We also made the cost for crashed programs smaller at the same time, so this is our best explanation and not a proof. The code here has both fixes.

## Good to know

- **Your numbers will differ.** We have only two seeds for each kind of painter.
- **More steps did not help us.** Step 50 was no better than step 40.
- **The judge can be fooled.** Look at the fox above. The judge gave the second one a higher grade.
- **Not tested by us:** other GPUs, smaller painters with these exact commands, or people as judges.

## Ideas to try

- Swap the canvas: show the painter somebody else's painting between sittings. If nothing changes, it was never looking. We did not run this one.
- Change the weights of subject, craft and beauty in `study.py`.
- Reward only the duel, or only the grade.

The idea of teaching a model to paint with RL comes from [Paint-RL by OpenVerify](https://github.com/OpenVerify-AI/Paint-RL). The paint engine, the judge prompts and the training code here are our own.

No GPU budget? The [Tiny Painter](../lecture-03/) runs the same loop on a free Colab GPU in about 25 to 30 minutes.
