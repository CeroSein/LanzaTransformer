"""Check tiny loop programs without eval, exec, subprocesses or access to user files."""
import ast
import json
from pathlib import Path
from respond import reply, normalize


def simulate(code):
    """Interpret only assignments, integer arithmetic, range loops, while and print."""
    if code.strip().startswith(("\x60\x60\x60python\n", "\x60\x60\x60\n")):
        code = code.strip().split("\n", 1)[1].removesuffix("\x60\x60\x60").strip()
    if len(code) > 1800:
        raise ValueError("Too long")
    tree = ast.parse(code)
    variables, printed = {}, []
    remaining = 450

    def number(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            result = node.value
        elif isinstance(node, ast.Name):
            result = variables[node.id]
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            a, b = number(node.left), number(node.right)
            result = a + b if isinstance(node.op, ast.Add) else a - b if isinstance(node.op, ast.Sub) else a * b
        else:
            raise ValueError("Unsupported expression")
        if abs(result) > 10**9:
            raise ValueError("Too large")
        return result

    def named_call(node, name):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == name and not node.keywords)

    def run(lines):
        nonlocal remaining
        for line in lines:
            remaining -= 1
            if remaining < 0:
                raise ValueError("Step limit")
            if isinstance(line, ast.Assign) and len(line.targets) == 1:
                left, right = line.targets[0], line.value
                if isinstance(left, ast.Name):
                    variables[left.id] = number(right)
                elif isinstance(left, ast.Tuple) and isinstance(right, ast.Tuple) and len(left.elts) == len(right.elts):
                    values = [number(v) for v in right.elts]
                    for target, value in zip(left.elts, values):
                        if not isinstance(target, ast.Name):
                            raise ValueError("Unsupported assignment")
                        variables[target.id] = value
                else:
                    raise ValueError("Unsupported assignment")
            elif isinstance(line, ast.AugAssign) and isinstance(line.target, ast.Name) and isinstance(line.op, ast.Add):
                variables[line.target.id] += number(line.value)
            elif isinstance(line, ast.Expr) and named_call(line.value, "print") and len(line.value.args) == 1:
                printed.append(number(line.value.args[0]))
            elif isinstance(line, ast.For) and isinstance(line.target, ast.Name) and named_call(line.iter, "range") and not line.orelse:
                for i in range(*(number(arg) for arg in line.iter.args)):
                    variables[line.target.id] = i
                    run(line.body)
            elif isinstance(line, ast.While) and isinstance(line.test, ast.Compare) and not line.orelse:
                test = line.test
                if len(test.ops) != 1 or not isinstance(test.ops[0], (ast.Lt, ast.LtE)):
                    raise ValueError("Unsupported condition")
                while True:
                    a, b = number(test.left), number(test.comparators[0])
                    if a > b or (a == b and isinstance(test.ops[0], ast.Lt)):
                        break
                    run(line.body)
            else:
                raise ValueError("Unsupported statement")
    run(tree.body)
    return printed, {type(node) for node in ast.walk(tree)}


def challenges():
    for n in (7, 13, 19):
        fib = []
        a, b = 0, 1
        for _ in range(n):
            fib.append(a)
            a, b = b, a + b
        yield f"print the first {n} fibonacci numbers", fib, None
        yield f"use a for loop to print 2 through {n}", list(range(2, n + 1)), ast.For
        yield f"print numbers from 1 to {n} with a while loop", list(range(1, n + 1)), ast.While
        yield f"write a for loop to print the squares of 3 to {n}", [i*i for i in range(3,n+1)], ast.For


def evaluate(run, model, tok):
    questions, answers = set(), set()
    with (Path(run) / "chat.jsonl").open() as f:
        for line in f:
            kind, ids, learn = json.loads(line)
            start = 0
            for j, token in enumerate(ids):
                if token == 5:
                    start = j + 1
                if token == 6:
                    questions.add(tok.decode(ids[start:j]))
                    start = j + 1
                if token == 3:
                    answers.add(tok.decode(ids[start:j]).strip().lower())

    print("Conversation samples • judge whether each reply fits the question.")
    for q in ["Hi!", "What are you doing?", "Hey, did you miss me?",
              "I'm feeling sad today.", "I have a few minutes free. What are you up to?",
              "What does a Python function do?", "Can you show a simple Fibonacci program in Python?"]:
        a = reply(model, tok, q)
        seen = normalize(q) in questions
        copied = a.strip().lower() in answers
        print(f"\n{q}  [seen prompt: {seen}, exact training reply: {copied}]\n{a}")

    print("\nNumbered programming tasks • strict syntax subset")
    passed = tested = 0
    for q, expected, required in challenges():
        if normalize(q) in questions:
            print("Skipped familiar prompt:", q)
            continue
        tested += 1
        code = reply(model, tok, q)
        try:
            output, nodes = simulate(code)
            ok = output == expected and (required is None or required in nodes)
            status = "PASS" if ok else "Different result or loop"
            passed += int(ok)
        except (ValueError, SyntaxError, KeyError, TypeError, RecursionError, OverflowError):
            status = "Invalid or unsupported code"
        print("\n", status, "|", q, "\n", code)
    print(f"\n{passed}/{tested} passed. A valid alternative outside the checker can be marked unsupported.")
    return passed, tested
