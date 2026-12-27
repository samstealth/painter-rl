"""What gets painted. Exam things never appear in training, in any wording: tests/check at the bottom."""
import random
import animals as A
TRAIN = {
    "land": ["a lighthouse on a rocky cliff", "a stone bridge over a river", "a windmill in a tulip field", "a red barn beside a wheat field", "a winding road between cypress trees", "a waterfall in a green forest", "terraced rice fields", "a snowy mountain above a lake", "a lone oak tree on a hill", "birch trees in autumn", "sand dunes with long shadows", "a small island with palm trees", "a castle on a hill", "a village church among pine trees", "a haystack in a mown field", "a vineyard on rolling hills", "a desert canyon with red rocks", "a wooden pier reaching into a lake", "an orchard in blossom", "a bamboo grove with a path"],
    "water": ["a sailboat on open sea", "fishing boats in a harbour", "a big breaking wave", "a pond with water lilies", "a canoe on a quiet river", "a steamship leaving port", "reflections of trees in a canal", "a tide pool with starfish"],
    "life": ["two pears on a blue cloth", "a bowl of oranges", "a basket of red apples", "a sliced watermelon on a plate", "a loaf of bread and a knife", "a copper kettle on a table", "a wine bottle with a glass", "a stack of old books with a candle", "a teapot and two cups", "a bunch of grapes on a wooden board", "a violin leaning on a chair", "an oil lamp on a windowsill", "a pumpkin with autumn leaves", "a jug of milk and eggs", "a fish on a white plate", "a pocket watch on red velvet"],
    "flower": ["roses in a glass vase", "tulips in a white jug", "a field of lavender", "a branch of cherry blossom", "irises in a garden", "daisies in a tin can", "a single red poppy", "peonies in a round bowl", "a potted geranium", "a cactus in bloom"],
    "animal": ["a black cat on a windowsill", "a goldfish in a round bowl", "a rooster in a farmyard", "a swan on a dark lake", "an owl on a branch", "a sleeping dog on a rug", "two sheep in a meadow", "a blue bird on a fence", "a turtle on the beach", "a butterfly on a leaf", "an elephant at a waterhole", "a deer at the edge of a wood"],
    "city": ["a cafe terrace", "a street with tram tracks in the rain", "a row of colourful houses", "a clock tower above rooftops", "a market stall with fruit", "a steam train crossing a viaduct", "a narrow alley with laundry lines", "a park bench under a street lamp"]}
LIGHT = ["at sunrise", "at sunset", "by moonlight", "in thick fog", "on a bright noon", "in a storm", "in late autumn light", "in deep winter", "in soft morning light", "at dusk"]
INDOOR = ["against a dark background", "in warm candlelight", "by a sunny window", "in cool grey light", "against a yellow wall", "on a green tablecloth"]
EXAM = ["a red fox in fresh snow", "a hot air balloon over green hills at sunrise", "a bowl of lemons beside a blue glass bottle", "a sunflower in a clay vase", "a wooden rowing boat on a misty lake", "a thatched cottage with lit windows on a winter night", "a white horse in a poppy meadow", "a peacock with its tail open", "an old bicycle against a brick wall", "a snowman with a red scarf", "a volcano erupting at night", "a greenhouse full of ferns", "an umbrella in a rainy square", "a penguin on an ice floe", "a cup of coffee with steam rising", "a crab on wet sand", "a treehouse in a giant tree", "a full moon over the pyramids", "a slice of chocolate cake on a plate", "a kite above a beach", "a hedgehog among mushrooms", "a grand piano in an empty hall", "a Christmas tree with candles", "a whale leaping out of the sea",
        "a pagoda beside a maple tree", "a bunch of carrots on a kitchen table", "a carousel at night", "a scarecrow in a corn field", "an astronaut standing on the moon", "a mountain cabin beside a frozen stream", "a pair of worn leather boots", "a hummingbird at a hibiscus flower"]


EXAM_ANIMALS = [s for s in A.EXAM if s not in EXAM]          # eight more unseen animals: 8 are too few to measure anything
EXAM_ALL = EXAM + EXAM_ANIMALS


def animal_training():
    """Every practice animal, plain and in each light."""
    return [t for a in A.TRAIN for t in [a] + [f"{a} {x}" for x in LIGHT]]


def training(seed=0):
    out = []
    for kind, things in TRAIN.items():
        for t in things: out += [t] + [f"{t} {x}" for x in (INDOOR if kind in ("life", "flower") and "field" not in t and "garden" not in t else LIGHT)]
    random.Random(seed).shuffle(out); return out


if __name__ == "__main__":
    T = training(); words = lambda s: set(s.lower().replace(",", "").split()); key = "fox balloon lemons sunflower rowing cottage horse peacock bicycle snowman volcano greenhouse umbrella penguin coffee crab treehouse pyramids cake kite hedgehog piano christmas whale pagoda carrots carousel scarecrow astronaut cabin boots hummingbird".split()
    assert len(key) == len(EXAM) and all(k in e.lower() for k, e in zip(key, EXAM)); bad = [k for k in key if any(k in words(t) for t in T)]
    print(len(T), "training pictures,", len(EXAM), "exam pictures, exam things found in training:", bad, "| duplicates:", len(T) - len(set(T))); assert not bad
    P = animal_training(); names = {v[0] for v in A.EXAM.values()}; bad = [k for k in names if any(k in words(t) for t in P + T)]
    print(len(P), "animal scenes from", len(A.TRAIN), "animals;", len(A.EXAM), "exam animals, found in training:", bad); assert not bad and len(P) == len(set(P)) and all(a in A.TRAIN for a in TRAIN["animal"]) and set(A.EXAM) <= set(EXAM_ALL) and all(A.find(t) for t in P)
