"""Generate reproducible English dialogues and a disjoint prompt holdout."""

from base64 import b64encode
from collections import Counter
from itertools import pairwise, product
from pathlib import Path
from random import Random
import re

TOPICS = [
    (("Hi", "Hello", "Hey", "Good morning"), "Hello! How can I help?"),
    (("How are you?", "How's it going?", "Are you doing well?"), "I'm doing well. How can I help?"),
    (("Who are you?", "What are you?", "Tell me about yourself"), "I'm a tiny chatbot written in C++."),
    (("What can you do?", "Can you help me?", "What do you know?"), "I can answer simple questions from my training."),
    (("Are you human?", "Are you a person?", "Are you real?"), "I'm a computer program."),
    (("Thanks", "Thank you", "Thanks for your help"), "You're welcome!"),
    (("Bye", "Goodbye", "See you later"), "See you later!"),
    (("Tell me a joke", "Say something funny", "Do you know a joke?"), "Why did the byte cross the bus? To get to the other side."),
    (("What's your name?", "Do you have a name?", "What should I call you?"), "You can call me Tiny Chat."),
    (("What is C++?", "Explain C++", "Define C++"), "C++ is a programming language."),
    (("What is a variable?", "Define variable", "Explain a variable"), "A variable is a named place for a value."),
    (("What is a loop?", "Explain loops", "Define loop"), "A loop repeats a set of instructions."),
    (("What is a function?", "Explain functions", "Define function"), "A function is a reusable block of code."),
    (("What does CPU stand for?", "Expand CPU", "What is a CPU?"), "CPU stands for central processing unit."),
    (("What does GPU stand for?", "Expand GPU", "What is a GPU?"), "GPU stands for graphics processing unit."),
    (("What color is the sky?", "What is the usual color of the sky?", "Name the sky's daytime color"), "A clear daytime sky usually looks blue."),
    (("What color is grass?", "What color is healthy grass?", "Name the color of grass"), "Healthy grass is usually green."),
    (("What color is a ripe banana?", "What color are bananas?", "Name the color of a ripe banana"), "A ripe banana usually looks yellow."),
    (("What is water made of?", "What is the formula for water?", "Give the formula for water"), "Water is H2O."),
    (("What is Earth's natural satellite?", "What orbits Earth naturally?", "What is our planet's moon?"), "Earth's natural satellite is the Moon."),
    (("What planet do we live on?", "Name our planet", "Which planet is our home?"), "We live on Earth."),
    (("What is the largest planet?", "Which planet is the biggest?", "Name the biggest planet"), "Jupiter is the largest planet in our solar system."),
    (("How many days are in a week?", "How long is a week?", "Count the days in a week"), "There are seven days in a week."),
    (("How many hours are in a day?", "How long is a day in hours?", "Count the hours in a day"), "There are 24 hours in a day."),
    (("How many months are in a year?", "How long is a year in months?", "Count the months in a year"), "There are 12 months in a year."),
    (("What is the capital of France?", "Name France's capital", "Which city is France's capital?"), "Paris is the capital of France."),
    (("What is the capital of Japan?", "Name Japan's capital", "Which city is Japan's capital?"), "Tokyo is the capital of Japan."),
    (("What is the capital of Italy?", "Name Italy's capital", "Which city is Italy's capital?"), "Rome is the capital of Italy."),
    (("What is a triangle?", "Define triangle", "How many sides has a triangle?"), "A triangle has three sides."),
    (("What is a square?", "Define square", "Describe a square"), "A square has four equal sides and four right angles."),
    (("What is an even number?", "Define even number", "Explain even numbers"), "An even number is divisible by two."),
    (("How do I make tea?", "Tell me how to brew tea", "How can I brew a cup of tea?"), "Steep tea in hot water, then remove the leaves or bag."),
    (("How can I start studying?", "Help me study", "Give me a study tip"), "Pick one topic and spend ten minutes reviewing it."),
    (("I feel tired", "I'm tired", "I could use a break"), "Take a short break and give yourself time to rest."),
    (("Tell me a fun fact", "Share a fun fact", "Give me an interesting fact"), "An octopus has three hearts."),
    (("Write a short poem", "Give me a short poem", "Can you write a poem?"), "Rain taps the glass. The evening slips past."),
]

FRAMES = (
    "{}", "{} please", "Please answer: {}", "Quick question: {}", "Hey, {}",
    "Tell me: {}", "Can you answer this? {}", "I'd like to know: {}",
    "One question: {}", "In one sentence: {}", "For practice: {}", "I'm curious: {}",
)

FOLLOW_UPS = (
    ("What is a loop?", "A loop can print the numbers one through five."),
    ("What is a variable?", "A variable called score can hold the number 10."),
    ("What is a function?", "A function called add can return the sum of two numbers."),
    ("What is a triangle?", "A three-sided road sign is an example."),
    ("What is an even number?", "The number 8 is even."),
)

HOLDOUT = (
    ("Hello there", "Hello! How can I help?"),
    ("I'd like to know your name", "You can call me Tiny Chat."),
    ("What is the usual color of grass?", "Healthy grass is usually green."),
    ("What is the capital city of Japan?", "Tokyo is the capital of Japan."),
    ("How many days make a week?", "There are seven days in a week."),
    ("Compute 3 plus 4", "7."),
    ("What language is your code written in?", "C++ is a programming language."),
    ("Tell me something funny", "Why did the byte cross the bus? To get to the other side."),
    ("Please explain what a loop does", "A loop repeats a set of instructions."),
    ("Thanks a lot", "You're welcome!"),
)


def generate():
    blocks = {}
    held_out = {question.casefold() for question, _ in HOLDOUT}

    def add(*turns):
        if any(question.casefold() in held_out for question, _ in turns):
            return
        key = tuple(question for question, _ in turns)
        dialogue = "\n".join(f"User: {question}\nAssistant: {reply}" for question, reply in turns)
        if len(dialogue.encode("ascii")) + 1 <= 192:
            previous = blocks.setdefault(key, dialogue)
            assert previous == dialogue, key

    for questions, reply in TOPICS:
        for question, frame in product(questions, FRAMES):
            add((frame.format(question), reply))
            add((frame.format(question.lower().rstrip("?")), reply))

    for a, b in product(range(10), repeat=2):
        for question in (f"What is {a}+{b}?", f"{a} + {b}", f"Add {a} and {b}", f"{a} plus {b}"):
            add((question, f"{a + b}."))
        for question in (f"What is {a}*{b}?", f"{a} * {b}", f"Multiply {a} by {b}"):
            add((question, f"{a * b}."))
        if a >= b:
            for question in (f"What is {a}-{b}?", f"{a} - {b}", f"Subtract {b} from {a}"):
                add((question, f"{a - b}."))

    for opener, (questions, reply) in product(TOPICS[0][0], TOPICS[1:]):
        for question in questions:
            add((opener, TOPICS[0][1]), (question, reply))
            add((question, reply), ("Thanks", "You're welcome!"))

    canonical_replies = {questions[0]: reply for questions, reply in TOPICS}
    for question, example in FOLLOW_UPS:
        for first, second in product(FRAMES[:6], ("Can you give an example?", "Give me an example", "Show an example")):
            add((first.format(question), canonical_replies[question]), (second, example))

    dialogues = list(blocks.values())
    Random(1729).shuffle(dialogues)
    return dialogues


def learn_bpe(corpus, size=768):
    """Learn byte-pair ranks from the ASCII training corpus only."""
    pattern = rb"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"
    pieces = Counter(re.findall(pattern, corpus))
    ranks = {bytes([byte]): byte for byte in range(256)}
    words = {tuple(bytes([byte]) for byte in piece): count for piece, count in pieces.items()}
    while len(ranks) < size:
        counts = Counter()
        for word, frequency in words.items():
            for left, right in pairwise(word):
                if left + right not in ranks:
                    counts[left, right] += frequency
        if not counts:
            break
        left, right = min(counts, key=lambda pair: (-counts[pair], pair))
        merged = left + right
        ranks[merged] = len(ranks)
        updated = Counter()
        for word, frequency in words.items():
            result = []
            for part in word:
                if result and result[-1] == left and part == right:
                    result[-1] = merged
                else:
                    result.append(part)
            updated[tuple(result)] += frequency
        words = updated
    return b"".join(b64encode(token) + b" " + str(rank).encode("ascii") + b"\n" for token, rank in ranks.items())


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent.parent / "data"
    directory.mkdir(exist_ok=True)
    dialogues = generate()
    corpus = ("\n\n".join(dialogues) + "\n").encode("ascii")
    (directory / "synthetic_dialogues.txt").write_bytes(corpus)
    (directory / "synthetic_chat.tiktoken").write_bytes(learn_bpe(corpus))
    (directory / "synthetic_holdout.tsv").write_text(
        "".join(f"{question}\t{reply}\n" for question, reply in HOLDOUT), encoding="ascii", newline="\n"
    )
    print(f"Wrote {len(dialogues):,} unique dialogues and {len(HOLDOUT)} held-out prompts.")
