"""Create dialogue drills for everyday conversation, math, and basic science."""

from collections import Counter
from itertools import product
import json
from pathlib import Path
from random import Random

from make_arithmetic_replay import held_out_starts, prompts, read_blocks
from make_expanded_dialogues import Dialogue, context_filter


DATA = Path(__file__).resolve().parent.parent / "data"

# Each explanation has a short example for a context-dependent second turn.
SCIENCE = (
    ("gravity", "Gravity is the attraction between objects with mass.", "Gravity pulls a dropped ball toward Earth."),
    ("friction", "Friction resists motion between surfaces in contact.", "Friction helps shoes grip the floor."),
    ("inertia", "Inertia is resistance to a change in motion.", "A moving cart keeps rolling until a force slows it."),
    ("energy", "Energy is the capacity to do work or cause change.", "A battery stores chemical energy."),
    ("kinetic energy", "Kinetic energy is the energy of motion.", "A rolling ball has kinetic energy."),
    ("potential energy", "Potential energy depends on position or arrangement.", "A raised book stores potential energy."),
    ("conduction", "Thermal conduction transfers energy through direct contact.", "A spoon gets warm in hot soup."),
    ("convection", "Convection transfers heat through the movement of a fluid.", "Warm water rises in a heated pot."),
    ("radiation", "Thermal radiation transfers energy by electromagnetic waves.", "Sunlight warms Earth through space."),
    ("reflection", "Reflection occurs when a wave bounces off a surface.", "A mirror reflects light."),
    ("refraction", "Refraction is a change in a wave's direction as its speed changes.", "A straw looks bent in a glass of water."),
    ("sound", "Sound is a vibration that travels through a material.", "A vibrating drum moves the air around it."),
    ("frequency", "Frequency is the number of cycles per unit of time.", "A higher sound frequency gives a higher pitch."),
    ("density", "Density is mass per unit volume.", "Iron is denser than wood."),
    ("buoyancy", "Buoyancy is the upward force a fluid exerts on an object.", "Water pushes upward on a floating boat."),
    ("evaporation", "Evaporation is the change from liquid to gas at a surface.", "A puddle shrinks as water evaporates."),
    ("condensation", "Condensation occurs when a gas changes into a liquid.", "Water droplets form on a cold glass."),
    ("melting", "Melting is the change from a solid to a liquid.", "Ice melts into liquid water."),
    ("freezing", "Freezing is the change from a liquid to a solid.", "Water freezes into ice."),
    ("an atom", "An atom is the smallest unit of a chemical element.", "A helium atom contains two protons."),
    ("a molecule", "A molecule is a group of chemically bonded atoms.", "A water molecule has two hydrogen atoms and one oxygen atom."),
    ("an element", "An element consists of atoms with the same number of protons.", "Gold is a chemical element."),
    ("a compound", "A compound contains two or more elements chemically combined.", "Water is a compound of hydrogen and oxygen."),
    ("a mixture", "A mixture is a physical combination of substances.", "Sand and salt can form a mixture."),
    ("a solution", "A solution is a mixture that is uniform throughout.", "Salt dissolved in water forms a solution."),
    ("an electric circuit", "A circuit provides a path for electric current.", "A battery lights a bulb in a closed circuit."),
    ("a conductor", "An electrical conductor lets charge flow easily.", "Copper wire is an electrical conductor."),
    ("an insulator", "An electrical insulator resists the flow of electric charge.", "Plastic can insulate a wire."),
    ("a cell", "A cell is the basic unit of life.", "An oak leaf is made of many cells."),
    ("photosynthesis", "Photosynthesis uses light energy to make sugars.", "A leaf uses light, water, and carbon dioxide to make sugars."),
    ("a producer", "A producer makes its own food.", "Grass is a producer in a food chain."),
    ("a decomposer", "A decomposer breaks down dead organic matter.", "Many fungi decompose fallen leaves."),
    ("an ecosystem", "An ecosystem includes organisms and their physical environment.", "A pond and its living things form an ecosystem."),
    ("a habitat", "A habitat is the place where an organism lives.", "A pond can be a frog's habitat."),
    ("pollination", "Pollination transfers pollen to a receptive plant structure.", "A bee can carry pollen between flowers."),
    ("an orbit", "An orbit is a path an object follows around another object.", "The Moon orbits Earth."),
    ("an eclipse", "An eclipse happens when one object blocks light from reaching another.", "The Moon blocks part of the Sun during a solar eclipse."),
    ("rotation", "Rotation is spinning around an axis.", "Earth's rotation causes day and night."),
    ("weathering", "Weathering breaks down rock in place.", "Water freezing in cracks can break rock apart."),
    ("erosion", "Erosion moves soil or rock from one place to another.", "Flowing water can carry soil downstream."),
    ("precipitation", "Precipitation is water falling from the atmosphere.", "Rain and snow are forms of precipitation."),
    ("a fossil", "A fossil is a preserved trace or remnant of ancient life.", "A footprint preserved in rock is a fossil."),
)

MATH_CONCEPTS = (
    ("an even number", "An even number is divisible by two.", "Eight is even because eight divided by two is four."),
    ("a prime number", "A prime number has exactly two positive divisors.", "Seven is prime because its only positive divisors are one and seven."),
    ("a fraction", "A fraction represents a numerator divided by a denominator.", "One half can represent one of two equal pieces."),
    ("a percentage", "A percentage expresses an amount per hundred.", "Twenty-five percent is one quarter."),
    ("the mean", "The mean is the sum of the values divided by their count.", "The mean of two and six is four."),
    ("the median", "The median is the middle value after sorting.", "The median of two, four, and nine is four."),
    ("perimeter", "Perimeter is the distance around a shape.", "A square with sides of three centimeters has perimeter twelve centimeters."),
    ("area", "Area measures the space inside a flat shape.", "A three-by-four rectangle has area twelve square units."),
    ("a right angle", "A right angle measures ninety degrees.", "The corner of a square is a right angle."),
    ("a ratio", "A ratio compares two quantities.", "Two red beads to three blue beads gives a ratio of two to three."),
)

# The second prompt is deliberately shared so the answer depends on the topic.
EVERYDAY = (
    ("sketch more often", "Try a short sketch each day.", "Draw a cup or a leaf for five minutes."),
    ("practice reading", "Read a little at a time.", "Read one page and summarize it in a sentence."),
    ("write a thank-you note", "Keep it brief and specific.", "Name what they did and why you appreciated it."),
    ("organize my desk", "Sort things into a few groups.", "Put pens and loose paper in separate piles."),
    ("plan my week", "List the things that have a deadline.", "Put the earliest deadline on your calendar first."),
    ("learn guitar", "Practice in short sessions.", "Start with one chord and change to another slowly."),
    ("grow herbs", "Start with one pot and a simple routine.", "Try basil in a sunny spot."),
    ("plan a picnic", "Choose a place and make a short list.", "Pick a park and list what each person will bring."),
    ("learn a poem", "Break it into short sections.", "Read the first two lines aloud and repeat them."),
    ("tidy my room", "Pick one small area to finish.", "Clear one shelf and put each item back where it belongs."),
    ("make a shopping list", "Group items by type.", "Write fruit, bread, and drinks in separate groups."),
    ("prepare a short talk", "Choose one clear point.", "Write one sentence that states your main idea."),
    ("build a new habit", "Start with a small action you can repeat.", "Choose a two-minute task and set a regular time."),
    ("learn basic coding", "Start with a tiny program.", "Write a program that prints your name."),
    ("write a story", "Start with a character and a goal.", "Give the character one thing they want today."),
    ("pick a weekend project", "Choose something you can finish in one session.", "Make a bookmark or draw a small poster."),
)


FIRST = ("What is {}?", "Explain {}.", "Define {}.", "Tell me about {}.",
         "Please explain {}.", "Describe {} in simple terms.", "I'm learning about {}.")
SECOND = ("Give an example.", "Show an example.", "What is an example?",
          "Can you give an example?", "Give me a simple example.", "What's one example of that?")


def topics(entries, kind):
    for topic, answer, example in entries:
        for frame in FIRST:
            first = (frame.format(topic), answer)
            yield kind, (first,)
            for follow_up in SECOND:
                yield kind, (first, (follow_up, example))


def everyday():
    for goal, advice, action in EVERYDAY:
        for frame in ("I want to {}.", "I'd like to {}.", "Can you help me {}?", "I need to {}.",
                      "Give me a tip to {}.", "I am trying to {}.", "I'm hoping to {}."):
            first = (frame.format(goal), advice)
            yield "conversation", (first,)
            for follow_up in ("What should I do first?", "Give me a first step.",
                              "What is one thing I could do?", "How do I start?"):
                yield "conversation", (first, (follow_up, action))


def word_problems():
    for a, b in product(range(2, 12), repeat=2):
        for item in ("books", "marbles", "cards"):
            yield "math", (
                (f"I have {a} {item} and get {b} more. How many do I have?", f"{a + b}."),
                (f"I give away {b}. How many are left?", f"{a}."),
            )
            if a >= b:
                yield "math", ((f"I have {a} {item} and give away {b}. How many are left?", f"{a - b}."),)
            yield "math", ((f"There are {a} boxes with {b} {item} in each. How many {item} is that?", f"{a * b}."),)
            yield "math", ((f"Share {a * b} {item} equally among {a} people. How many does each get?", f"{b}."),)
        yield "math", (
            (f"A rectangle is {a} meters long and {b} meters wide. What is its area?", f"{a * b} square meters."),
            ("What is its perimeter?", f"{2 * (a + b)} meters."),
        )
        yield "math", ((f"What is the mean of {2 * a} and {2 * b}?", f"{a + b}."),)
        yield "math", ((f"How many centimeters are in {a} meters?", f"{100 * a}."),)


def personal_plans():
    for (name, hobby, place), day in product(
        (("Emma", "drawing", "the library"), ("Noah", "running", "the park"),
         ("Mia", "reading", "the bookstore"), ("Liam", "swimming", "the pool"),
         ("Zoe", "music", "the hall"), ("Ava", "chess", "the club")),
        ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    ):
        for intro in (f"I'm {name}. I like {hobby}.", f"Call me {name}. My hobby is {hobby}."):
            for plan in (f"I'll visit {place} on {day}.", f"My plan is {place} on {day}."):
                base = ((intro, "Got it."), (plan, "Got it."))
                answers = (
                    ("What is my name?", f"Your name is {name}."),
                    ("What is my hobby?", f"Your hobby is {hobby}."),
                    ("Where am I going?", f"You are going to {place}."),
                    ("What day is the visit?", f"The visit is on {day}."),
                )
                for question in answers:
                    yield "conversation", base + (question,)
                for first, second in ((answers[0], answers[3]), (answers[1], answers[2])):
                    yield "conversation", base + (first, second)


def evaluation():
    for index, (topic, answer, example) in enumerate(SCIENCE):
        if index % 2 == 0:
            yield "science", ((f"Could you explain {topic}?", answer),)
        else:
            yield "science", ((f"What is {topic}, exactly?", answer), ("An example, please?", example))
    for goal, advice, action in EVERYDAY:
        yield "conversation", ((f"How can I {goal}?", advice), ("First step?", action))
    plans = (("Emma", "drawing", "Friday"), ("Noah", "running", "Tuesday"),
             ("Mia", "reading", "Wednesday"), ("Liam", "swimming", "Monday"),
             ("Zoe", "music", "Sunday"), ("Ava", "chess", "Thursday"))
    for index, (name, activity, day) in enumerate(plans):
        question = ("What do I enjoy?", f"Your hobby is {activity}.") if index % 2 == 0 else (
            "What day did I say?", f"The visit is on {day}."
        )
        yield "conversation", ((f"{name} here. I enjoy {activity}.", "Got it."),
                               (f"My plan is on {day}.", "Got it."), question)
    for index, (topic, answer, example) in enumerate(MATH_CONCEPTS):
        turns = ((f"Can you define {topic}?", answer),)
        if index % 2:
            turns += (("Could you illustrate that with an example?", example),)
        yield "math", turns
    for a, b in ((3, 8), (6, 7), (9, 4), (2, 5), (7, 3), (10, 4), (8, 6), (5, 9), (11, 3), (4, 7)):
        yield "math", ((f"There are {a} bags with {b} shells in each. How many shells are there?", f"{a * b}."),)
        yield "math", ((f"I have {a} pencils and find {b} more. How many pencils now?", f"{a + b}."),
                       (f"I lose {b} pencils. How many are left?", f"{a}."))


def serialize(turns):
    return "\n".join(f"User: {prompt}\nAssistant: {reply}" for prompt, reply in turns)


def test_case(kind, turns):
    answers = []
    for _, reply in turns:
        value = reply.removesuffix(".")
        answers.append(None if reply == "Got it." else value if value.isdigit() else reply)
    return {"kind": kind, "messages": [prompt for prompt, _ in turns], "expected": answers}


def review_mix(rng, fits, holdout, mixed):
    """Repeat a small set of common concepts while replaying the broader mix."""
    science = {"gravity", "friction", "kinetic energy", "density", "evaporation", "condensation",
               "a molecule", "a cell", "photosynthesis", "erosion"}
    math = {"an even number", "a fraction", "the mean", "perimeter", "area", "a right angle"}
    goals = {"sketch more often", "practice reading", "write a thank-you note", "organize my desk",
             "plan my week", "learn guitar", "write a story", "pick a weekend project"}
    review = rng.sample(mixed, 600)

    def keep(kind, turns, count):
        if turns[0][0] not in holdout and fits(Dialogue(kind, (), turns)):
            review.extend([serialize(turns)] * count)

    for kind, entries, selected in (("science", SCIENCE, science), ("math", MATH_CONCEPTS, math)):
        for topic, answer, example in entries:
            if topic not in selected:
                continue
            for frame in FIRST + ("Could you explain {}?", "Can you define {}?", "What exactly is {}?"):
                first = (frame.format(topic), answer)
                keep(kind, (first,), 7 if kind == "science" else 5)
                for question in ("Give an example.", "An example, please?", "Can you give an example?"):
                    keep(kind, (first, (question, example)), 2)

    for goal, advice, action in EVERYDAY:
        if goal not in goals:
            continue
        for frame in ("I want to {}.", "How do I {}?", "Can you help me {}?", "Give me a tip to {}."):
            first = (frame.format(goal), advice)
            keep("conversation", (first,), 6)
            for question in ("First step?", "How do I start?", "What should I do first?"):
                keep("conversation", (first, (question, action)), 4)
    rng.shuffle(review)
    return review


def main():
    rng = Random(3229)
    fits = context_filter()
    cases = list(evaluation())
    holdout = {turns[0][0] for _, turns in cases} | held_out_starts()
    for name in ("math_followup_eval.json",):
        earlier = json.loads((DATA / name).read_text(encoding="ascii"))
        holdout.update(case["messages"][0] for case in earlier)
    replay_pool = {block for block in read_blocks("arithmetic_retention_dialogues.txt")
                   if prompts(block)[0] not in holdout}
    earlier = {prompts(block) for block in replay_pool}
    candidates = {}
    streams = (topics(SCIENCE, "science"), topics(MATH_CONCEPTS, "math"),
               everyday(), word_problems(), personal_plans())
    for stream in streams:
        for kind, turns in stream:
            key = tuple(prompt for prompt, _ in turns)
            if key[0] not in holdout and key not in earlier and fits(Dialogue(kind, (), turns)):
                candidates.setdefault(key, (kind, turns))
    if any(not fits(Dialogue(kind, (), turns)) for kind, turns in cases):
        raise ValueError("one of the evaluation conversations exceeds the model's context")
    new = [serialize(turns) for _, turns in candidates.values()]
    mixed = new + rng.sample(sorted(replay_pool), 3000)
    rng.shuffle(new)
    rng.shuffle(mixed)
    review = review_mix(Random(3241), fits, holdout, mixed)
    for filename, blocks in (("topic_dialogues.txt", new), ("topic_replay_dialogues.txt", mixed),
                             ("topic_review_dialogues.txt", review)):
        (DATA / filename).write_bytes(("\n\n".join(blocks) + "\n").encode("ascii"))
    (DATA / "topic_dialogues_eval.json").write_text(
        json.dumps([test_case(kind, turns) for kind, turns in cases], indent=2) + "\n", encoding="ascii", newline="\n"
    )
    print(f"New dialogues by topic: {dict(Counter(kind for kind, _ in candidates.values()))}")
    print(f"Training mix: {len(mixed):,} dialogues, {sum(len(prompts(block)) for block in mixed):,} replies")
    print(f"Focused review mix: {len(review):,} dialogues with deliberate repetition,"
          f" {sum(len(prompts(block)) for block in review):,} replies")
    print(f"Held-out conversations by topic: {dict(Counter(kind for kind, _ in cases))}")


if __name__ == "__main__":
    main()
