"""Small, controlled lessons supplement the public data."""
import random
import sys
from pathlib import Path

BASICS = Path(__file__).resolve().parents[1] / "basics"
sys.path.insert(0, str(BASICS))
from lessons import concepts, programs

# These counts stay out of the numbered practice problems.
RESERVED = {7, 13, 19}


def friendly():
    path = Path(__file__).with_name("voice.txt")
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            turns = line.replace("\\n", "\n").split("|")
            assert len(turns) % 2 == 0
            yield turns

    # Reuse the handwritten questions, without multiplying them by fixed prefixes.
    for line in (BASICS / "chat.txt").read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            answer, *questions, unused = line.split("|")
            for question in questions:
                yield [question, answer]


def python_lessons():
    for topic, answer in concepts.items():
        short = topic.removeprefix("a ").removeprefix("an ").removeprefix("the ")
        questions = [f"what is {topic}", f"explain {short}", f"define {short}",
                     f"can you explain {topic}", f"what is {short}"]
        if topic != "python":
            questions += [f"what is {topic} in python", f"explain {short} in python",
                          f"what is a python {short}", f"how does {short} work in python"]
        for question in questions:
            yield [question, answer]

    for names, answer in programs:
        for name in names.split("|"):
            for q in [name, f"show me {name}", f"{name} in python", f"write {name} in python",
                      f"python code for {name}", f"write a python program for {name}"]:
                yield [q, answer]

    rng = random.Random(42)
    for n in range(1, 33):
        if n in RESERVED:
            continue
        for loop in ["for", "while"]:
            fib = f"a, b = 0, 1\nfor i in range({n}):\n    print(a)\n    a, b = b, a + b"
            if loop == "while":
                fib = f"a, b = 0, 1\ni = 0\nwhile i < {n}:\n    print(a)\n    a, b = b, a + b\n    i += 1"
            for phrase in [f"first {n} fibonacci numbers", f"the first {n} fibonacci terms",
                           f"fibonacci series for {n} terms", f"{n} terms of the fibonacci sequence"]:
                for verb in ["print", "generate", "show me", "write python code for"]:
                    yield [f"{verb} {phrase} using a {loop} loop", fib]
                    if loop == "for":
                        yield [f"{verb} {phrase}", fib]
                        yield [f"{verb} {phrase} in python", fib]

            for start in range(min(n, 6)):
                for operation, value in [("", "i"), ("the squares of ", "i * i"),
                                         ("twice each number from ", "i * 2")]:
                    body = f"for i in range({start}, {n + 1}):\n    print({value})"
                    if loop == "while":
                        body = f"i = {start}\nwhile i <= {n}:\n    print({value})\n    i += 1"
                    task = f"print {operation}{start} to {n}"
                    yield [f"{task} using a {loop} loop", body]
                    yield [f"write a {loop} loop to {task}", body]
                    if not operation:
                        if start == 1:
                            yield [f"count from 1 to {n} using a {loop} loop", body]
                        yield [f"print numbers from {start} to {n} with a {loop} loop", body]
                        if loop == "for":
                            yield [f"{task} in python", body]

        # Vary both syntax and values instead of memorizing one whole program.
        for _ in range(8):
            a, b = rng.sample(range(1, 51), 2)
            for word, op in [("sum", "+"), ("product", "*"), ("difference", "-")]:
                yield [f"write python code to print the {word} of {a} and {b}", f"print({a} {op} {b})"]
        for what, formula in [("square", "n * n"), ("cube", "n ** 3"), ("double", "n * 2")]:
            yield [f"write a function to {what} a number and call it with {n}",
                   f"def {what}(n):\n    return {formula}\n\nprint({what}({n}))"]
