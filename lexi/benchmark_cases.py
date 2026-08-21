"""Hand-authored evaluation phrases that are never used by the training generator."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    category: str
    text: str
    keywords: tuple[str, ...]
    types: tuple[str, ...] = ()


CASES: tuple[BenchmarkCase, ...] = (
    # Food phrasing deliberately differs from the training templates.
    BenchmarkCase("food", "i eat pizza", ("pizza",)),
    BenchmarkCase("food", "we ordered sushi for dinner", ("sushi",)),
    BenchmarkCase("food", "could you bring me a banana", ("banana",)),
    BenchmarkCase("food", "there was chocolate in my backpack", ("chocolate", "backpack")),
    BenchmarkCase("food", "she baked a cake for us", ("cake",)),
    BenchmarkCase("food", "do you want a sandwich", ("sandwich",)),
    BenchmarkCase("food", "the mango tastes really good", ("mango",)),
    BenchmarkCase("food", "my lunch was pasta", ("pasta",)),
    BenchmarkCase("food", "he dropped the watermelon", ("watermelon",)),
    BenchmarkCase("food_ood", "i found a pineapple", ("pineapple",)),

    BenchmarkCase("game", "i played minecraft after school", ("minecraft", "school")),
    BenchmarkCase("game", "roblox is down again", ("roblox",)),
    BenchmarkCase("game", "want to join bedwars", ("bedwars",)),
    BenchmarkCase("game", "the fortnite update looks awesome", ("fortnite", "awesome")),
    BenchmarkCase("game", "we won a round in arsenal", ("arsenal",)),
    BenchmarkCase("game", "doors scared me last night", ("doors", "scared", "night")),
    BenchmarkCase("game", "my favorite game is terraria", ("terraria",)),
    BenchmarkCase("game", "sam invited me to jailbreak", ("sam", "jailbreak")),

    BenchmarkCase("place_time", "today i went to the park", ("today", "park")),
    BenchmarkCase("place_time", "we will visit paris tomorrow", ("paris", "tomorrow")),
    BenchmarkCase("place_time", "meet me at the airport on friday", ("airport", "friday")),
    BenchmarkCase("place_time", "the beach was busy this morning", ("beach", "morning")),
    BenchmarkCase("place_time", "i live near amsterdam", ("amsterdam",)),
    BenchmarkCase("place_time", "our hotel is in london", ("london",)),
    BenchmarkCase("place_time", "the castle opens at noon", ("castle", "noon")),
    BenchmarkCase("place_time", "tokyo looks beautiful at midnight", ("tokyo", "midnight")),
    BenchmarkCase("place_ood", "meet me at the museum tomorrow", ("museum", "tomorrow")),
    BenchmarkCase("place_ood", "we visited berlin on monday", ("berlin", "monday")),
    BenchmarkCase("multiword_place", "we will visit new york tomorrow", ("new", "york", "tomorrow")),

    BenchmarkCase("person", "alex sent me a message", ("alex",)),
    BenchmarkCase("person", "where did jordan go", ("jordan",)),
    BenchmarkCase("person", "please invite riley", ("riley",)),
    BenchmarkCase("person", "i was talking with jamie", ("jamie",)),
    BenchmarkCase("person", "taylor joined our server", ("taylor",)),
    BenchmarkCase("person", "this gift is for quinn", ("quinn",)),
    BenchmarkCase("person", "cameron found my phone", ("cameron", "phone")),
    BenchmarkCase("person", "avery and morgan are playing", ("avery", "morgan")),
    # These Dutch names are held out of training: they test context, not a name lookup table.
    BenchmarkCase(
        "person_ood", "Guus played Roblox with Riley on Friday",
        ("guus", "roblox", "riley", "friday"),
        ("PERSON", "GAME", "PERSON", "TIME"),
    ),
    BenchmarkCase(
        "person_ood", "Thijs is playing Minecraft with Sanne",
        ("thijs", "minecraft", "sanne"),
        ("PERSON", "GAME", "PERSON"),
    ),

    BenchmarkCase("object_item", "my keyboard stopped working", ("keyboard",)),
    BenchmarkCase("object_item", "where are the headphones", ("headphones",)),
    BenchmarkCase("object_item", "i left my camera on the table", ("camera", "table")),
    BenchmarkCase("object_item", "the controller needs batteries", ("controller",)),
    BenchmarkCase("object_item", "someone took my bicycle", ("bicycle",)),
    BenchmarkCase("object_item", "use the key to open it", ("key",)),
    BenchmarkCase("object_item", "i earned a new badge", ("badge",)),
    BenchmarkCase("object_item", "that crown costs too many robux", ("crown", "robux")),
    BenchmarkCase("object_item", "put the potion in your backpack", ("potion", "backpack")),
    BenchmarkCase("object_item", "the sword and shield are mine", ("sword", "shield")),

    BenchmarkCase("animal", "my dog is sleeping", ("dog",)),
    BenchmarkCase("animal", "look at that penguin", ("penguin",)),
    BenchmarkCase("animal", "the rabbit ate my carrot", ("rabbit", "carrot")),
    BenchmarkCase("animal", "we saw a dolphin at the beach", ("dolphin", "beach")),
    BenchmarkCase("animal", "her parrot is called alex", ("parrot", "alex")),
    BenchmarkCase("animal", "a fox ran through the park", ("fox", "park")),
    BenchmarkCase("animal", "the turtle moved slowly", ("turtle",)),
    BenchmarkCase("animal_ood", "my ferret is sleeping", ("ferret",)),
    BenchmarkCase("multiword_animal", "look at that polar bear", ("polar", "bear")),

    BenchmarkCase("activity_emotion", "coding makes me happy", ("coding", "happy")),
    BenchmarkCase("activity_emotion", "i feel really confused", ("confused",)),
    BenchmarkCase("activity_emotion", "we went swimming yesterday", ("swimming", "yesterday")),
    BenchmarkCase("activity_emotion", "racing was exciting", ("racing", "exciting")),
    BenchmarkCase("activity_emotion", "she loves drawing", ("drawing",)),
    BenchmarkCase("activity_emotion", "the dark room made me scared", ("scared",)),
    BenchmarkCase("activity_emotion", "fishing is boring today", ("fishing", "boring", "today")),
    BenchmarkCase("activity_emotion", "i am proud of my building", ("proud", "building")),

    BenchmarkCase("mixed", "alex ate pizza in paris", ("alex", "pizza", "paris")),
    BenchmarkCase("mixed", "tomorrow sam will bring the camera", ("tomorrow", "sam", "camera")),
    BenchmarkCase("mixed", "my dog stole a cookie from jordan", ("dog", "cookie", "jordan")),
    BenchmarkCase("mixed", "we played roblox with riley on friday", ("roblox", "riley", "friday")),
    BenchmarkCase("mixed", "the laptop is inside the backpack", ("laptop", "backpack")),
    BenchmarkCase("mixed", "i lost my ticket near the stadium", ("ticket", "stadium")),
    BenchmarkCase("mixed", "quinn bought sushi at the mall", ("quinn", "sushi", "mall")),
    BenchmarkCase("mixed", "after running i felt tired", ("running", "tired")),
    BenchmarkCase("multiword_food", "do you want ice cream", ("ice", "cream")),
    BenchmarkCase("multiword_game", "want to join tower of hell", ("tower", "of", "hell")),

    # Conversational glue should not become a keyword.
    BenchmarkCase("negative", "how are you doing", ()),
    BenchmarkCase("negative", "i will be right back", ()),
    BenchmarkCase("negative", "can you help me", ()),
    BenchmarkCase("negative", "that is what i meant", ()),
    BenchmarkCase("negative", "please wait a moment", ()),
    BenchmarkCase("negative", "yes i understand", ()),
    BenchmarkCase("negative", "what happened over there", ()),
    BenchmarkCase("negative", "thanks for telling me", ()),
    BenchmarkCase("negative", "we should try again", ()),
    BenchmarkCase("negative", "i do not know", ()),
)
