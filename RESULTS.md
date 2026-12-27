# Results, 27 December 2026

Total Modal spend: about $65.40. "Second judge" is Gemma 4 31B, never used in training. Ranges are 95%, over scenes. Every variant was trained once, so small differences are noise.

## The paintings

None of these scenes was ever practised. Each picture is one painting per scene, so do not read too much into a single one.

### 27B painter, animals

Rows from the top: before training, step 14, step 28.

Columns: fox, horse, peacock, penguin, crab, hedgehog, whale, hummingbird.

![27b-animals](results/27b-animals-1.jpg)

Columns: giraffe, zebra, frog, squirrel, camel, flamingo, lion, rabbit.

![27b-animals](results/27b-animals-2.jpg)

### 27B painter, other scenes

Rows from the top: before training, step 14, step 28.

Columns: balloon, lemons, sunflower, rowing boat, cottage, snowman, volcano, greenhouse.

![27b-others](results/27b-others-1.jpg)

Columns: coffee, treehouse, pyramids, pagoda, carousel, scarecrow, cabin, boots.

![27b-others](results/27b-others-2.jpg)

### 9B painter, original reward

Rows from the top: before training, step 16.

Columns: fox, horse, peacock, penguin, crab, hedgehog, whale, hummingbird.

![9b-original](results/9b-original-1.jpg)

Columns: giraffe, zebra, frog, squirrel, camel, flamingo, lion, rabbit.

![9b-original](results/9b-original-2.jpg)

### 9B painter, the five rewards at step 16

Rows from the top: `original`, `animals`, `duel`, `grade`, `subject`.

Columns: fox, horse, peacock, penguin, crab, hedgehog, whale, hummingbird.

![9b-rewards](results/9b-rewards-1.jpg)

Columns: giraffe, zebra, frog, squirrel, camel, flamingo, lion, rabbit.

![9b-rewards](results/9b-rewards-2.jpg)

### 9B painter, the combined reward at step 16

Rows from the top: `subject`, `grade`, `mixed`.

Columns: fox, horse, peacock, penguin, crab, hedgehog, whale, hummingbird.

![9b-mixed](results/9b-mixed-1.jpg)

Columns: giraffe, zebra, frog, squirrel, camel, flamingo, lion, rabbit.

![9b-mixed](results/9b-mixed-2.jpg)

## Which reward works (9B painter, 16 steps, same scenes in the same order)

| Reward | Right animal | Anatomy | Beats `original`, all scenes | Craft, share won |
|---|---|---|---|---|
| untrained | 15% | 0.065 | | |
| `original` | 6% | 0.031 | | |
| `animals` | 16% | 0.099 | 70% (55 to 82) | 50% |
| `duel` | 29% | 0.148 | 68% (52 to 80) | 47% |
| `grade` | 46% | 0.256 | 60% (45 to 75) | 38% |
| `subject` | 53% | 0.260 | 65% (50 to 80) | 30% |
| `mixed` | 19% | 0.115 | 60% (45 to 75) | 45% |

`mixed` won only 30% (15 to 45) against `subject`. The two recipes with the anatomy reward ended below `subject` and `grade` on animals.

The same 16 unseen animals from every variant, one painting each:

![Sixteen animals painted by the untrained 9B painter and by each reward variant](pictures/9b-rewards.jpg)

## The 27B painter (`subject` recipe, 28 steps, animal practice and guide)

| | Before | After |
|---|---|---|
| Training judge, overall grade | 0.626 | 0.632 |
| Second judge, prefers the trained painter | | 68% (58 to 76) |
| Same, animals only | | 66% (52 to 80) |
| Second judge, anatomy | 0.627 | 0.596 |
| Second judge, right animal | 97% | 92% |

Animals got better craft and beauty, not better anatomy. The anatomy reward was not tried on the 27B painter. The 27B run has no control run beside it, so it cannot separate the effect of the reward from that of the extra animal practice.

Animals before, halfway through and after training:

![Sixteen animals by the 27B painter before, halfway through and after training](pictures/27b-animals.jpg)

Other scenes:

![Sixteen other scenes by the 27B painter before, halfway through and after training](pictures/27b-others.jpg)

## Was it looking? (trained 27B painter)

| Its own canvas against | Wins |
|---|---|
| somebody else's canvas | 55% (40 to 70) |
| no canvas | 48% (32 to 62) |

No clear sign that it uses the picture. With 40 scenes a small effect could be hidden.

Finished paintings when the painter was shown its own canvas between sittings, somebody else's, or none:

![Sixteen scenes painted with the painter's own canvas, somebody else's canvas and no canvas](pictures/canvas-swap.jpg)

## Does the anatomy score work?

One hand-made fox was broken in five ways (`hand/fox.py`). All five scored below the whole fox on anatomy. The ordinary grade put the fox without legs above the whole one (0.723 against 0.697).

Not run: the beauty-heavy weights.
