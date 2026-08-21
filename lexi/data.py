"""Deterministic synthetic data tailored to short Roblox-style messages."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import random
from typing import Sequence

from .tokenization import Token, tokenize
from .schema import LABEL_TO_ID, SLOT_TO_LABEL


SLOTS: dict[str, tuple[str, ...]] = {
    "food": (
        "banana", "apple", "pizza", "burger", "taco", "sushi", "cookie", "cake",
        "strawberry", "watermelon", "sandwich", "pasta", "chocolate", "carrot", "mango",
        "ice cream", "french fries", "hot dog",
    ),
    "game": (
        "roblox", "minecraft", "fortnite", "valorant", "terraria", "bedwars", "bloxburg",
        "jailbreak", "arsenal", "doors", "brookhaven", "piggy", "obby", "murdermystery",
        "adopt me", "tower of hell", "murder mystery",
    ),
    "animal": (
        "dog", "cat", "hamster", "rabbit", "parrot", "horse", "turtle", "dragon", "dolphin",
        "penguin", "fox", "panda", "kitten", "puppy",
        "polar bear", "sea turtle", "red panda",
    ),
    "person": (
        "alex", "sam", "jamie", "charlie", "robin", "taylor", "jordan", "casey", "morgan",
        "avery", "riley", "cameron", "quinn", "skyler",
        "alex smith", "jamie lee", "taylor reed",
    ),
    "place": (
        "amsterdam", "london", "tokyo", "paris", "school", "beach", "park", "airport",
        "castle", "village", "city", "mall", "stadium", "netherlands",
        "new york", "los angeles", "san francisco", "las vegas", "south korea",
        "united kingdom",
    ),
    "time": (
        "today", "tomorrow", "friday", "monday", "tonight", "morning", "weekend", "summer",
        "midnight", "noon", "night", "yesterday", "afternoon", "evening",
    ),
    "object": (
        "phone", "computer", "keyboard", "backpack", "bicycle", "camera", "book", "chair",
        "table", "headphones", "controller", "laptop", "sword", "lantern", "spaceship",
        "video camera", "gaming chair", "school backpack",
    ),
    "item": (
        "coins", "robux", "diamonds", "sword", "shield", "potion", "avatar", "pet", "skin",
        "key", "badge", "crown", "gem", "ticket", "backpack",
        "magic sword", "health potion", "golden crown",
    ),
    "activity": (
        "swimming", "running", "building", "drawing", "coding", "trading", "dancing", "gaming",
        "reading", "climbing", "fishing", "racing",
        "rock climbing", "horse racing", "video gaming",
    ),
    "emotion": (
        "happy", "sad", "angry", "excited", "scared", "bored", "confused", "proud", "tired",
        "amazing", "terrible", "awesome", "exciting", "boring",
    ),
}

@dataclass(frozen=True, slots=True)
class Example:
    text: str
    tokens: tuple[Token, ...]
    labels: tuple[int, ...]
    source: str = "synthetic"


# A template contains text plus the slot names that should be marked as keywords.
TEMPLATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Food: many different verbs and sentence lengths prevent memorizing one phrase.
    ("i ate a {food} today", ("food",)),
    ("my favorite food is {food}", ("food",)),
    ("i eat {food}", ("food",)),
    ("i really like {food}", ("food",)),
    ("we ordered {food}", ("food",)),
    ("could you bring some {food}", ("food",)),
    ("do you want {food}", ("food",)),
    ("there is {food} in the kitchen", ("food",)),
    ("{person} baked {food}", ("person", "food")),
    ("{person} dropped the {food}", ("person", "food")),
    ("the {food} tastes good", ("food",)),
    ("we had {food} for dinner", ("food",)),
    ("put the {food} inside the {object}", ("food", "object")),
    ("i found a {food}", ("food",)),
    ("save that {food} for {person}", ("food", "person")),

    # Games.
    ("can we play {game} tonight", ("game",)),
    ("the new {game} update is {emotion}", ("game", "emotion")),
    ("join me in {game}", ("game",)),
    ("i played {game} after {place}", ("game", "place")),
    ("{game} is my favorite game", ("game",)),
    ("want to join {game}", ("game",)),
    ("we won a round in {game}", ("game",)),
    ("{person} invited me to {game}", ("person", "game")),
    ("the update for {game} looks {emotion}", ("game", "emotion")),
    ("everyone is playing {game}", ("game",)),
    ("do you own {game}", ("game",)),
    ("let us stream {game} {time}", ("game", "time")),

    # Animals and people.
    ("my {animal} is called {person}", ("animal", "person")),
    ("i saw a {animal} at the {place}", ("animal", "place")),
    ("my {animal} is sleeping", ("animal",)),
    ("look at that {animal}", ("animal",)),
    ("the {animal} ate my {food}", ("animal", "food")),
    ("a {animal} ran through the {place}", ("animal", "place")),
    ("we adopted a {animal}", ("animal",)),
    ("where is the {animal}", ("animal",)),
    ("{person} has a {animal}", ("person", "animal")),
    ("the {animal} moved slowly", ("animal",)),
    ("{person} sent me a message", ("person",)),
    ("where did {person} go", ("person",)),
    ("please invite {person}", ("person",)),
    ("i was talking with {person}", ("person",)),
    ("{person} joined our server", ("person",)),
    ("this gift is for {person}", ("person",)),
    ("{person} found my {object}", ("person", "object")),
    ("{person} and {person2} are playing", ("person", "person2")),

    # Places and times.
    ("meet {person} in {place} on {time}", ("person", "place", "time")),
    ("we are going to {place} {time}", ("place", "time")),
    ("{time} i went to the {place}", ("time", "place")),
    ("we will visit {place} {time}", ("place", "time")),
    ("meet me at the {place} on {time}", ("place", "time")),
    ("the {place} was busy this {time}", ("place", "time")),
    ("i live near {place}", ("place",)),
    ("our hotel is in {place}", ("place",)),
    ("the {place} opens at {time}", ("place", "time")),
    ("{place} looks beautiful at {time}", ("place", "time")),
    ("see you {time}", ("time",)),
    ("we leave for {place} {time}", ("place", "time")),
    ("{person} moved to {place}", ("person", "place")),
    ("the party starts at {time}", ("time",)),
    ("i saw {person} last {time}", ("person", "time")),

    # Objects and game items.
    ("i bought a new {object}", ("object",)),
    ("where did you put my {object}", ("object",)),
    ("trade my {item} for your {item2}", ("item", "item2")),
    ("i need more {item}", ("item",)),
    ("my {object} stopped working", ("object",)),
    ("where are the {object}", ("object",)),
    ("i left my {object} on the {object2}", ("object", "object2")),
    ("the {object} needs batteries", ("object",)),
    ("someone took my {object}", ("object",)),
    ("use the {item} to open it", ("item",)),
    ("i earned a new {item}", ("item",)),
    ("that {item} costs too many {item2}", ("item", "item2")),
    ("put the {item} in your {object}", ("item", "object")),
    ("the {item} belongs to {person}", ("item", "person")),
    ("i lost my {item} near the {place}", ("item", "place")),
    ("{person} bought a {object}", ("person", "object")),

    # Activities and emotions.
    ("let us go {activity} {time}", ("activity", "time")),
    ("{activity} makes me feel {emotion}", ("activity", "emotion")),
    ("i feel really {emotion}", ("emotion",)),
    ("we went {activity}", ("activity",)),
    ("{activity} was {emotion}", ("activity", "emotion")),
    ("{person} loves {activity}", ("person", "activity")),
    ("the dark room made me {emotion}", ("emotion",)),
    ("i am {emotion} after {activity}", ("emotion", "activity")),
    ("why are you so {emotion}", ("emotion",)),
    ("{time} we are going {activity}", ("time", "activity")),

    # Mixed-domain messages.
    ("{person} found a {item} near the {place}", ("person", "item", "place")),
    ("the {object} is on the {object2}", ("object", "object2")),
    ("please bring {food} to {person}", ("food", "person")),
    ("{person} ate {food} in {place}", ("person", "food", "place")),
    ("{time} {person} will bring the {object}", ("time", "person", "object")),
    ("my {animal} stole a {food} from {person}", ("animal", "food", "person")),
    ("we played {game} with {person} on {time}", ("game", "person", "time")),
    ("the {object} is inside the {object2}", ("object", "object2")),
    ("{person} bought {food} at the {place}", ("person", "food", "place")),
    ("after {activity} i felt {emotion}", ("activity", "emotion")),
)

NEGATIVE_SENTENCES: tuple[str, ...] = (
    "how are you doing",
    "yes i can help you",
    "that sounds really good",
    "please wait for me",
    "i do not know yet",
    "what are you talking about",
    "thanks for joining us",
    "we should try again",
    "can you hear me",
    "i will be right back",
    "do you want to go",
    "i went over there",
    "it looks really good",
    "we ordered something",
    "she baked it herself",
    "he dropped it again",
    "where did it go",
    "someone joined the server",
    "i sent you a message",
    "this is for you",
    "please bring it here",
    "we played after lunch",
    "the update is ready",
    "i found it near you",
    "what are we doing",
    "why did you leave",
    "it stopped working",
    "put it inside there",
    "that costs too much",
    "the room was dark",
    "we had a good time",
    "i live nearby",
    "our team won again",
    "could you send it",
    "she moved very slowly",
    "everyone is waiting",
    "let us start now",
    "this belongs to me",
    "i feel much better",
    "that one is mine",
    "mine is over here",
    "her friend is waiting",
    "i already told her",
    "it happened again",
    "something happened before",
)


def _render_example(rng: random.Random) -> Example:
    if rng.random() < 0.12:
        text = rng.choice(NEGATIVE_SENTENCES)
        tokens = tuple(tokenize(text))
        return Example(text, tokens, (0,) * len(tokens))

    template, keyword_fields = rng.choice(TEMPLATES)
    chosen: dict[str, str] = {}
    fields: list[str] = []
    for _, field, _, _ in __import__("string").Formatter().parse(template):
        if field and field not in fields:
            fields.append(field)
    for field in fields:
        source = field[:-1] if field.endswith("2") else field
        choices = SLOTS[source]
        value = rng.choice(choices)
        if field.endswith("2") and value == chosen.get(source):
            value = choices[(choices.index(value) + 1) % len(choices)]
        chosen[field] = value
        chosen.setdefault(source, value)

    pieces: list[str] = []
    keyword_spans: list[tuple[int, int, int]] = []
    cursor = 0
    for literal, field, _, _ in __import__("string").Formatter().parse(template):
        pieces.append(literal)
        cursor += len(literal)
        if not field:
            continue
        value = chosen[field]
        pieces.append(value)
        if field in keyword_fields:
            source = field[:-1] if field.endswith("2") else field
            keyword_spans.append((cursor, cursor + len(value), LABEL_TO_ID[SLOT_TO_LABEL[source]]))
        cursor += len(value)

    text = "".join(pieces)
    tokens = tuple(tokenize(text))
    labels = tuple(
        next(
            (
                label
                for start, finish, label in keyword_spans
                if token.start >= start and token.finish <= finish
            ),
            LABEL_TO_ID["O"],
        )
        for token in tokens
    )
    return Example(text, tokens, labels)


def generate_examples(count: int, seed: int) -> list[Example]:
    if count < 0:
        raise ValueError("count must be non-negative")
    rng = random.Random(seed)
    return [_render_example(rng) for _ in range(count)]


def keyword_label(
    word: str,
    expected: set[str] | None = None,
    expected_types: dict[str, str] | None = None,
) -> int:
    """Resolve a known domain type, with OTHER for explicitly expected unknown keywords."""
    for slot, values in SLOTS.items():
        if word in values:
            return LABEL_TO_ID[SLOT_TO_LABEL[slot]]
        if expected is not None and word in expected:
            if any(word in {token.normalized for token in tokenize(value)} for value in values):
                return LABEL_TO_ID[SLOT_TO_LABEL[slot]]
    overrides = {
        "pineapple": "FOOD",
        "museum": "PLACE",
        "berlin": "PLACE",
        "ferret": "ANIMAL",
    }
    if word in overrides:
        return LABEL_TO_ID[overrides[word]]
    if expected_types is not None and word in expected_types:
        return LABEL_TO_ID[expected_types[word]]
    if expected is not None and word in expected:
        return LABEL_TO_ID["OTHER"]
    return LABEL_TO_ID["O"]


def build_vocabulary(examples: Sequence[Example], max_size: int = 4096) -> dict[str, int]:
    """Build a zero-indexed vocabulary with PAD=0 and UNK=1."""
    if max_size < 2:
        raise ValueError("max_size must be at least 2")
    counts = Counter(token.normalized for example in examples for token in example.tokens)
    words = sorted(counts, key=lambda word: (-counts[word], word))[: max_size - 2]
    return {"<PAD>": 0, "<UNK>": 1, **{word: index + 2 for index, word in enumerate(words)}}
