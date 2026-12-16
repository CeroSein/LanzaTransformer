"""Evaluate fresh wording without executing any model-generated code."""
import ast
from lessons import examples
from talk import reply


def matches(code, reference):
    # Compare Python structures so harmless spaces or quotation marks don't matter.
    try:
        return ast.dump(ast.parse(code)) == ast.dump(ast.parse(reference))
    except (SyntaxError, ValueError, RecursionError):
        return False


def check(model, tokenizer):
    train, valid = examples()
    familiar = dict(train)
    questions = ["Hi!", "What are you doing?", "Hey! Did you miss me?",
                 "What is a Python function?", "Write a for loop in Python",
                 "Write a while loop in Python", "Fibonacci series in Python"]
    print("Familiar prompts (these check recall)")
    for q in questions:
        print("\nYou:", q, "\nLANZA:", reply(model, tokenizer, q))

    print("\nDifferent wording, same skills (validation prompts)")
    groups = {"text": [0, 0], "program": [0, 0]}
    wrong = []
    for q, expected in valid:
        assert q not in familiar
        answer = reply(model, tokenizer, q)
        kind = "program" if "\n" in expected or expected.startswith(("print(", "age =")) else "text"
        correct = matches(answer, expected) if kind == "program" else answer == expected
        groups[kind][0] += int(correct)
        groups[kind][1] += 1
        if not correct:
            wrong.append((q, answer, expected))
    for kind, (count, total) in groups.items():
        print(f"{kind}: {count}/{total} strict reference matches")
    for q, answer, expected in wrong[:5]:
        print("\nQuestion:", q, "\nGenerated:", answer, "\nReference:", expected)
    print("Different valid answers can score zero. These checks cover known tasks, not general ability.")
    return groups
