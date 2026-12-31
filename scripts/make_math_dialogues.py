"""Build arithmetic drills, follow-up conversations, and a comparison set."""

from itertools import product
import json
from pathlib import Path
from random import Random


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


MATH_PROBES = [
    ("Calculate 2 + 2.", 4), ("Compute 3 plus 4", 7), ("Calculate 0 + 8.", 8),
    ("Compute 5 plus 6", 11), ("Calculate 7 + 8.", 15), ("Compute 9 plus 9", 18),
    ("Calculate 1 + 9.", 10), ("Compute 8 plus 4", 12), ("Calculate 12 + 3.", 15),
    ("Compute 17 plus 2", 19), ("Calculate 9 - 4.", 5), ("Compute 6 minus 6", 0),
    ("Calculate 3 - 2.", 1), ("Compute 8 minus 3", 5), ("Calculate 7 - 0.", 7),
    ("Compute 5 minus 4", 1), ("Calculate 2 * 3.", 6), ("Compute 4 times 5", 20),
    ("Calculate 6 * 7.", 42), ("Compute 7 times 8", 56), ("Calculate 9 * 2.", 18),
    ("Compute 0 times 9", 0), ("Calculate 12 / 3.", 4), ("Compute 18 divided by 6", 3),
    ("Calculate 24 / 8.", 3), ("Compute 15 divided by 5", 3),
]

TOPICS = [
    ("loop", "A loop repeats a set of instructions.", "A loop can print the numbers one through five."),
    ("variable", "A variable is a named place for a value.", "A variable called score can hold the number 10."),
    ("function", "A function is a reusable block of code.", "An add function can return the sum of two numbers."),
    ("triangle", "A triangle has three sides.", "A three-sided road sign is a triangle."),
    ("even number", "An even number is divisible by two.", "The number 8 is even."),
    ("square", "A square has four equal sides and four right angles.", "A square tile has four equal edges."),
]

COLORS = ("red", "blue", "green", "yellow", "purple", "orange", "white", "black")
FRUITS = ("apple", "banana", "pear", "orange", "plum", "peach", "grape", "mango")
NAMES = ("Alex", "Sam", "Maya", "Leo", "Jamie", "Pat", "Nina", "Max")


def evaluation():
    cases = [
        {"kind": "arithmetic", "messages": [prompt], "expected": [str(answer)]}
        for prompt, answer in MATH_PROBES
    ]
    for a, b, extra in ((2, 3, 2), (4, 5, 1), (5, 2, 3), (7, 4, 2), (6, 6, 4), (3, 8, 4)):
        cases.append({
            "kind": "math follow-up",
            "messages": [f"What is {a}+{b}?", f"Add {extra} to that."],
            "expected": [str(a + b), str(a + b + extra)],
        })
    for color, fruit, name in zip(COLORS[:4], FRUITS[:4], NAMES[:4]):
        cases.extend((
            {"kind": "conversation follow-up",
             "messages": [f"My favorite color is {color}.", "Which color did I pick?"],
             "expected": [None, f"You picked {color}."]},
            {"kind": "conversation follow-up",
             "messages": [f"I chose a {fruit}.", "What fruit did I choose?"],
             "expected": [None, f"You chose {fruit}."]},
            {"kind": "conversation follow-up",
             "messages": [f"My name is {name}.", "Do you remember my name?"],
             "expected": [None, f"Your name is {name}."]},
        ))
    return cases


def generate():
    cases = evaluation()
    holdout = {tuple(case["messages"]) for case in cases}
    old_holdout = {(line.split("\t", 1)[0],) for line in (DATA / "synthetic_holdout.tsv").read_text().splitlines()}
    holdout.update(old_holdout)
    blocks = {}

    def add(*turns):
        key = tuple(question for question, _ in turns)
        if any(key[:length] in holdout for length in range(1, len(key) + 1)):
            return
        text = "\n".join(f"User: {question}\nAssistant: {reply}" for question, reply in turns)
        if len(text) + 1 <= 225:
            previous = blocks.setdefault(key, text)
            assert previous == text, key

    for a, b in product(range(10), repeat=2):
        total = a + b
        for question in (
            f"What is {a}+{b}?", f"What is {a} + {b}?", f"{a} + {b}",
            f"Add {a} and {b}", f"{a} plus {b}", f"Calculate {a} + {b}.",
            f"Compute {a} plus {b}", f"How much is {a} plus {b}?",
        ):
            add((question, f"{total}."))
        for question in (
            f"What is {a}*{b}?", f"{a} * {b}", f"Multiply {a} by {b}",
            f"Calculate {a} * {b}.", f"Compute {a} times {b}",
        ):
            add((question, f"{a * b}."))
        if a >= b:
            for question in (
                f"What is {a}-{b}?", f"{a} - {b}", f"Subtract {b} from {a}",
                f"Calculate {a} - {b}.", f"Compute {a} minus {b}",
            ):
                add((question, f"{a - b}."))
        if a > 0:
            for question in (
                f"What is {a * b}/{a}?", f"Divide {a * b} by {a}",
                f"Calculate {a * b} / {a}.", f"Compute {a * b} divided by {a}",
            ):
                add((question, f"{b}."))

        for start in (f"What is {a}+{b}?", f"Add {a} and {b}"):
            add((start, f"{total}."), ("How did you get that?", f"{a} plus {b} equals {total}."))
            extra = (a + 2 * b) % 4 + 1
            add((start, f"{total}."), (f"Add {extra} to that.", f"{total + extra}."))
            add((start, f"{total}."), (f"Now add {extra}.", f"{total + extra}."))
            if total >= extra:
                add((start, f"{total}."), (f"Now subtract {extra}.", f"{total - extra}."))
            if a < 5 and b < 5:
                add((start, f"{total}."), (f"Now add {extra}.", f"{total + extra}."),
                    ("What was the original answer?", f"{total}."))

    for a, b in product(range(10, 20), range(1, 6)):
        add((f"Calculate {a} + {b}.", f"{a + b}."))
        add((f"Compute {a} plus {b}", f"{a + b}."))
        add((f"What is {a}+{b}?", f"{a + b}."))

    for color in COLORS:
        for first, second in product(
            (f"My favorite color is {color}.", f"I picked {color}.", f"I like the color {color}."),
            ("Which color did I pick?", "What color did I say?", "Remind me of my color."),
        ):
            add((first, "Got it."), (second, f"You picked {color}."))
    for fruit in FRUITS:
        for first, second in product(
            (f"I chose a {fruit}.", f"I picked {fruit}.", f"My fruit is {fruit}."),
            ("What fruit did I choose?", "Which fruit did I pick?", "Remind me what fruit I chose."),
        ):
            add((first, "Got it."), (second, f"You chose {fruit}."))
    for name in NAMES:
        for first, second in product(
            (f"My name is {name}.", f"Call me {name}.", f"I'm {name}."),
            ("Do you remember my name?", "What is my name?", "What did I ask you to call me?"),
        ):
            add((first, f"Nice to meet you, {name}."), (second, f"Your name is {name}."))

    for topic, reply, example in TOPICS:
        article = "an" if topic == "even number" else "a"
        for first, second in product(
            (f"What is {article} {topic}?", f"Explain {topic}.", f"Define {topic}."),
            ("Can you give an example?", "Show me an example.", "What is an example of that?"),
        ):
            add((first, reply), (second, example))
            add((first, reply), (second, example), ("Thanks!", "You're welcome!"))

    targeted = len(blocks)
    random = Random(2083)
    original = (DATA / "synthetic_dialogues.txt").read_text(encoding="ascii").strip().split("\n\n")
    for text in random.sample(original, 900):
        questions = tuple(line[6:] for line in text.splitlines() if line.startswith("User: "))
        if questions not in holdout:
            blocks.setdefault(questions, text)
    dialogues = list(blocks.values())
    random.shuffle(dialogues)
    return dialogues, targeted, cases


def focused_curriculum(dialogues, cases):
    """Emphasize compact arithmetic and the answer carried between turns."""
    holdout = {tuple(case["messages"]) for case in cases}
    holdout.update((line.split("\t", 1)[0],) for line in (DATA / "synthetic_holdout.tsv").read_text().splitlines())
    arithmetic = []
    memory = []
    for dialogue in dialogues:
        lines = dialogue.splitlines()
        first = lines[0].removeprefix("User: ")
        if len(lines) == 2 and first.startswith(("Calculate ", "Compute ", "What is ")) and any(
            character.isdecimal() for character in first
        ):
            arithmetic.append(dialogue)
        if len(lines) == 4 and lines[2].startswith(("User: Which ", "User: What color", "User: What fruit",
                                                    "User: Remind ", "User: Do you remember", "User: What is my name",
                                                    "User: What did I ask")):
            memory.append(dialogue)

    chained = []
    for initial, extra in product(range(0, 19), range(1, 6)):
        for follow_up in (f"Add {extra} to that.", f"Now add {extra}."):
            chained.append(f"User: Start with {initial}.\nAssistant: {initial}.\n"
                           f"User: {follow_up}\nAssistant: {initial + extra}.")
        for left in range(max(0, initial - 9), min(initial, 9) + 1):
            right = initial - left
            follow_up = f"Add {extra} to that."
            for start in (f"What is {left}+{right}?", f"What is {left} + {right}?"):
                if (start, follow_up) not in holdout:
                    chained.append(f"User: {start}\nAssistant: {initial}.\n"
                                   f"User: {follow_up}\nAssistant: {initial + extra}.")
    for initial, extra in product(range(1, 19), range(1, 6)):
        if initial >= extra:
            chained.append(f"User: Start with {initial}.\nAssistant: {initial}.\n"
                           f"User: Now subtract {extra}.\nAssistant: {initial - extra}.")

    random = Random(2113)
    replay = random.sample(dialogues, 300)
    curriculum = arithmetic * 4 + memory * 7 + sorted(set(chained)) + replay
    random.shuffle(curriculum)
    return curriculum


def normalized_curriculum(dialogues):
    def digits(value):
        return " ".join(f"{value:02}")

    def question(op, a, b):
        return f"Math {op} {digits(a)} {digits(b)}"

    def turn(prompt, answer):
        return f"User: {prompt}\nAssistant: {answer}."

    arithmetic = []
    follow_ups = []
    for a, b in product(range(10), repeat=2):
        addition = turn(question("+", a, b), a + b)
        arithmetic.extend((addition, turn(question("*", a, b), a * b)))
        if a >= b:
            arithmetic.append(turn(question("-", a, b), a - b))
        if a > 0:
            arithmetic.append(turn(question("/", a * b, a), b))
        for n in range(1, 6):
            follow_ups.append(addition + "\n" + turn(f"Math next + {digits(n)}", a + b + n))
            if n <= a + b:
                follow_ups.append(addition + "\n" + turn(f"Math next - {digits(n)}", a + b - n))
    for a, b in product(range(10, 20), range(1, 6)):
        arithmetic.append(turn(question("+", a, b), a + b))

    memory = [block for block in dialogues if block.startswith(
        ("User: My favorite color", "User: I picked ", "User: I chose ", "User: My name is ",
         "User: Call me ", "User: My fruit is ", "User: I like the color ")
    )]
    random = Random(2141)
    curriculum = arithmetic * 12 + follow_ups + memory * 8 + random.sample(dialogues, 650)
    random.shuffle(curriculum)
    return curriculum


if __name__ == "__main__":
    dialogues, targeted, cases = generate()
    (DATA / "math_followup_dialogues.txt").write_bytes(("\n\n".join(dialogues) + "\n").encode("ascii"))
    (DATA / "math_followup_eval.json").write_text(json.dumps(cases, indent=2) + "\n", encoding="ascii", newline="\n")
    curriculum = focused_curriculum(dialogues, cases)
    (DATA / "math_followup_focus.txt").write_bytes(("\n\n".join(curriculum) + "\n").encode("ascii"))
    normalized = normalized_curriculum(dialogues)
    (DATA / "math_normalized_dialogues.txt").write_bytes(("\n\n".join(normalized) + "\n").encode("ascii"))
    print(f"Wrote {len(dialogues):,} dialogues ({targeted:,} targeted) and {len(cases)} evaluation conversations.")
    print(f"Wrote {len(curriculum):,} focused curriculum entries, including deliberate repetitions.")
    print(f"Wrote {len(normalized):,} normalized curriculum entries, including deliberate repetitions.")
