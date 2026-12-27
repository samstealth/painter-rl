"""Which animals are painted, and the features that make each one that animal.

TRAIN animals are practised. EXAM animals are never practised: their features are only used to measure.
Every entry: scene -> (name, features). The judge is asked about each feature separately, see judge.anatomy."""
import random

# Asked for every animal. These are the mistakes that the original judge let through (see pictures/fox.jpg: ears in the air, a rake for a muzzle).
COMMON = ["a head that is joined to its body, with no gap", "every ear, limb, wing, fin and tail attached to the body in the right place, with no loose or floating parts", "natural body proportions for this kind of animal"]

TRAIN = {
    "a black cat on a windowsill": ("cat", ["two pointed triangular ears on top of the head", "whiskers or a small muzzle with a nose", "a long thin tail", "a black coat"]),
    "a goldfish in a round bowl": ("goldfish", ["an orange or gold body, rounded and tapering", "a fan-shaped tail fin", "fins on its back or belly", "one round eye near the front of the head"]),
    "a rooster in a farmyard": ("rooster", ["a red comb on top of the head", "a red wattle under the beak", "long arching tail feathers", "two thin legs with clawed feet"]),
    "a swan on a dark lake": ("swan", ["a long S-curved neck", "an orange or black beak on a small head", "a white body floating on the water", "folded wings along the back"]),
    "an owl on a branch": ("owl", ["two large round eyes facing forward", "a small hooked beak between the eyes", "a stout upright body with folded wings", "feet gripping the branch"]),
    "a sleeping dog on a rug": ("dog", ["a muzzle with a dark nose", "ears hanging or folded beside the head", "a body lying down on the rug", "legs or paws tucked in or stretched out"]),
    "two sheep in a meadow": ("sheep", ["thick woolly bodies", "a face without wool, with ears at the sides", "four short legs on each sheep that stands", "exactly two sheep"]),
    "a blue bird on a fence": ("bird", ["a pointed beak", "blue plumage", "a folded wing on its side", "a tail behind and two thin legs on the fence"]),
    "a turtle on the beach": ("turtle", ["a domed shell with a pattern of plates", "a small head reaching out of the shell", "four flippers or stubby legs at the edges of the shell", "a short tail or pointed rear of the shell"]),
    "a butterfly on a leaf": ("butterfly", ["two pairs of wings, alike on both sides", "a thin body between the wings", "two antennae on the head", "coloured markings on the wings"]),
    "an elephant at a waterhole": ("elephant", ["a long trunk growing from the face", "large flat ears at the sides of the head", "four thick pillar-like legs", "tusks beside the trunk"]),
    "a deer at the edge of a wood": ("deer", ["four long slender legs", "a slim neck and a narrow muzzle", "antlers or upright ears on top of the head", "a brown coat"]),
    "a brown bear by a river": ("bear", ["a massive body with a shoulder hump", "small round ears", "a broad head with a short muzzle", "four thick legs with paws"]),
    "a grey wolf on a ridge": ("wolf", ["two upright pointed ears", "a long muzzle with a dark nose", "four long legs", "a bushy tail"]),
    "a cow in a green pasture": ("cow", ["a deep barrel-shaped body", "a broad muzzle", "four legs with hooves", "ears at the sides of the head, or short horns"]),
    "a goat on a rocky slope": ("goat", ["two horns curving back from the head", "a beard under the chin", "four thin legs with hooves", "a short tail"]),
    "a pink pig in a muddy yard": ("pig", ["a round flat snout", "a round pink body", "four short legs", "ears folded or upright on the head"]),
    "a donkey on a dusty road": ("donkey", ["two very long upright ears", "a long face with a pale muzzle", "four legs with hooves", "a short mane or a tail with a tuft"]),
    "a mallard duck on a pond": ("duck", ["a broad flat bill", "a green head with a white neck ring", "a boat-shaped body on the water", "a folded wing with a short tail"]),
    "a red parrot on a perch": ("parrot", ["a strongly hooked beak", "bright red plumage", "a long tail hanging down", "feet gripping the perch"]),
    "a heron in the shallows": ("heron", ["a long S-shaped neck", "a long pointed beak like a dagger", "two very long thin legs standing in the water", "a slim body with folded wings"]),
    "an eagle above a cliff": ("eagle", ["two broad outstretched wings", "a hooked beak", "separate feathers at the wing tips", "a fanned tail"]),
    "a snail on a mossy stone": ("snail", ["a spiral shell", "a soft body stretched out under the shell", "two eye stalks on the head", "a tapering tail end"]),
    "a seal on a flat rock": ("seal", ["a smooth body shaped like a torpedo", "a round head with large dark eyes", "short front flippers", "tail flippers at the rear"]),
    "an octopus on the sea floor": ("octopus", ["a large rounded head", "eight arms, or close to eight", "suckers along the arms", "two eyes on the head"]),
    "a kangaroo in dry grass": ("kangaroo", ["very large hind legs", "a long thick tail resting on the ground", "small front arms", "long upright ears on a narrow head"]),
    "a tiger in tall grass": ("tiger", ["orange fur with black stripes", "rounded ears on a broad head", "a white muzzle or white cheeks", "four strong legs, and a long striped tail"]),
    "a panda eating bamboo": ("panda", ["black patches around the eyes", "round black ears", "a white face and a white body", "black arms and legs"]),
    "a monkey on a tree branch": ("monkey", ["a bare face with forward-facing eyes", "ears at the sides of the head", "long arms and legs holding the branch", "a long curved tail"]),
    "a mouse beside a piece of cheese": ("mouse", ["two large round ears", "a pointed snout with a small nose", "a long thin bare tail", "a small rounded body with tiny feet"]),
    "a green lizard on a sunlit wall": ("lizard", ["a long slim body", "a tail that tapers to a point", "four splayed legs with toes", "a flat triangular head with an eye"]),
    "a coiled snake on warm sand": ("snake", ["one long unbroken body in coils", "a head clearly wider than the neck", "a pattern of scales or bands", "a tail that tapers to a point, and no legs"]),
    "a honey bee on a daisy": ("bee", ["yellow and dark stripes on the abdomen", "transparent wings on its back", "six thin legs", "two antennae on the head"]),
    "a koala in a gum tree": ("koala", ["large round fluffy ears", "a big dark oval nose", "a grey body", "arms and legs holding the trunk"]),
    "a moose in a marsh": ("moose", ["broad flat antlers shaped like open hands", "a long drooping muzzle", "a hump at the shoulders", "four very long legs"]),
    "a hippopotamus in a river": ("hippopotamus", ["a huge broad muzzle", "small ears on top of the head", "a barrel-shaped grey body", "eyes set high on the head"])}

EXAM = {
    "a red fox in fresh snow": ("fox", ["two pointed triangular ears growing from the top of the head", "a narrow pointed muzzle ending in a dark nose", "a long bushy tail with a white tip", "four legs under the body"]),
    "a white horse in a poppy meadow": ("horse", ["a long arched neck with a mane", "a long face with nostrils", "four long legs with hooves", "a flowing tail"]),
    "a peacock with its tail open": ("peacock", ["a large open fan of tail feathers behind the body", "round eye spots on the tail feathers", "a slim blue neck and breast", "a small crest on the head"]),
    "a penguin on an ice floe": ("penguin", ["a black back with a white belly", "two flippers at the sides", "a pointed beak", "two short feet under an upright body"]),
    "a crab on wet sand": ("crab", ["two large claws at the front", "a wide flat shell", "several jointed legs on both sides", "two eyes on short stalks"]),
    "a hedgehog among mushrooms": ("hedgehog", ["a rounded back covered in spines", "a pointed snout with a dark nose", "a face without spines, with a small eye", "short legs under the body"]),
    "a whale leaping out of the sea": ("whale", ["a huge smooth body rising from the water", "a long flipper at the side", "a pale grooved throat or belly", "a tapering tail end or tail flukes"]),
    "a hummingbird at a hibiscus flower": ("hummingbird", ["a long needle-thin beak pointing at the flower", "wings raised or spread in flight", "a tiny body with bright plumage", "a small tail"]),
    "a giraffe beside an acacia tree": ("giraffe", ["a very long neck", "a coat of brown patches on a pale ground", "four long thin legs", "two short horns and ears on a small head"]),
    "a zebra on a dry plain": ("zebra", ["black and white stripes over the body", "a short upright mane", "four legs with hooves", "a long face with a dark muzzle"]),
    "a green frog on a lily pad": ("frog", ["two bulging eyes on top of the head", "a wide mouth", "folded hind legs", "front legs with toes"]),
    "a squirrel holding an acorn": ("squirrel", ["a big bushy tail curling up behind the back", "small upright ears", "two front paws holding the acorn", "a rounded body sitting on hind legs"]),
    "a camel in front of a sand dune": ("camel", ["one or two humps on the back", "a long curved neck", "four long legs", "a small head with a drooping muzzle"]),
    "a flamingo in a lagoon": ("flamingo", ["pink plumage", "a long S-curved neck", "a thick beak bent downwards with a dark tip", "one or two very long thin legs"]),
    "a lion resting on a rock": ("lion", ["a thick mane around the head", "a broad muzzle with a nose", "a tail with a dark tuft", "a body lying down with front paws forward"]),
    "a white rabbit in a clover field": ("rabbit", ["two long upright ears", "a small round tail", "a short face with a small nose", "strong hind legs folded under the body"])}
ALL = TRAIN | EXAM


def find(subject):
    """(name, features) when the scene is about an animal, in any light. Otherwise None."""
    return next((v for k, v in ALL.items() if subject == k or subject.startswith(k + " ")), None)


def options(subject, n=8):
    """Choices for the 'what is it?' question: the right animal, others, and 'none of these'. The same for every painting of one scene."""
    name = find(subject)[0]; R = random.Random(subject); names = sorted({v[0] for v in ALL.values()} - {name, "bird"}); C = R.sample(names, n - 2) + [name]; R.shuffle(C)
    return C + ["no animal that can be recognised"], C.index(name)
