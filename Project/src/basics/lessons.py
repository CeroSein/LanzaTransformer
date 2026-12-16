"""Make examples for training only. The model never reads this file during chat."""
from pathlib import Path

# A short definition and an example for each beginner topic.
concepts = {
    "python": "Python is a programming language. You can use it to build apps, automate tasks and work with data.",
    "a variable": "A variable is a name that refers to a value. For example, age = 18.",
    "a function": "A function is a reusable block of code. Define it with def and call it by its name.",
    "a loop": "A loop repeats a block of code. Python has for loops and while loops.",
    "a for loop": "A for loop visits each item in a sequence. For example, for i in range(5): runs five times.",
    "a while loop": "A while loop repeats while its condition is true. Make sure the condition can become false.",
    "a list": "A list stores items in order. You can change it. For example, nums = [1, 2, 3].",
    "a tuple": "A tuple is an ordered collection whose items cannot be replaced. For example, point = (2, 3).",
    "a dictionary": "A dictionary stores key and value pairs. For example, person = {'name': 'Alex'}.",
    "a string": "A string is text inside quotes. For example, name = 'Alex'.",
    "an integer": "An integer is a whole number, like 7, 0 or -3.",
    "a boolean": "A boolean is either True or False.",
    "an if statement": "An if statement runs a block of code only when its condition is true.",
    "indentation": "Indentation is the space at the start of a line. Python uses it to group lines into blocks.",
    "range": "range gives a sequence of integers. range(5) goes from 0 to 4. The stop value is excluded.",
    "print": "print displays a value on the screen. For example, print('Hello').",
    "input": "input reads a line of text. Use int(input()) if you need an integer.",
    "return": "return ends a function and sends a value back to the caller.",
    "break": "break exits the nearest loop immediately.",
    "continue": "continue skips the rest of the current loop iteration and moves to the next one.",
    "the fibonacci series": "Each Fibonacci number is the sum of the two before it. Starting from 0 and 1 gives 0, 1, 1, 2, 3, 5, 8.",
    "a factorial": "The factorial of a positive integer is the product of all integers from 1 to that number. For example, 4! = 24. Also, 0! = 1.",
    "a prime number": "A prime number is an integer greater than 1 with exactly two positive divisors, 1 and itself."
}

# Each group teaches one task with several ways of asking for it.
programs = [
    ("a for loop|for loop|simple for loop|for loop syntax|for loop example|basic for loop|a loop|a python for loop",
     "for i in range(5):\n    print(i)"),
    ("a while loop|while loop|simple while loop|while loop syntax|while loop example|basic while loop|a python while loop",
     "i = 0\nwhile i < 5:\n    print(i)\n    i += 1"),
    ("fibonacci|the fibonacci series|fibonacci series|fibonacci sequence|fibonacci program|the fibonacci sequence|fibonacci numbers|fibonacci using a for loop|a fibonacci series|the first ten fibonacci numbers",
     "a, b = 0, 1\nfor i in range(10):\n    print(a)\n    a, b = b, a + b"),
    ("fibonacci using a while loop|fibonacci series using while loop|fibonacci with a while loop",
     "a, b = 0, 1\ni = 0\nwhile i < 10:\n    print(a)\n    a, b = b, a + b\n    i += 1"),
    ("a fibonacci function|a function for fibonacci|a function to print fibonacci numbers",
     "def fibonacci(n):\n    a, b = 0, 1\n    for i in range(n):\n        print(a)\n        a, b = b, a + b\n\nfibonacci(10)"),
    ("hello world|print hello world|a hello world program|a print statement",
     "print('Hello, World!')"),
    ("add two numbers|sum of two numbers|addition of two numbers|a function to add two numbers|a simple function|a function|function syntax",
     "def add(a, b):\n    return a + b\n\nprint(add(2, 3))"),
    ("even or odd|odd or even|check whether a number is even or odd|an if else statement|if else|an if statement",
     "n = int(input())\nif n % 2 == 0:\n    print('Even')\nelse:\n    print('Odd')"),
    ("factorial|factorial of a number|find the factorial|calculate factorial|factorial using a for loop",
     "n = int(input())\nif n < 0:\n    print('Enter a nonnegative integer')\nelse:\n    result = 1\n    for i in range(1, n + 1):\n        result *= i\n    print(result)"),
    ("prime number|check prime|check if a number is prime|prime number check|check a prime number",
     "n = int(input())\nprime = n > 1\nfor i in range(2, n):\n    if n % i == 0:\n        prime = False\n        break\nprint(prime)"),
    ("a list|iterate over a list|loop through a list|print each item in a list|a for loop over a list",
     "items = [1, 2, 3]\nfor item in items:\n    print(item)"),
    ("reverse a string|string reversal|reverse text", "text = input()\nprint(text[::-1])"),
    ("palindrome|check a palindrome|check if a string is a palindrome", "text = input()\nprint(text == text[::-1])"),
    ("a variable|variable assignment|create a variable", "age = 18\nprint(age)"),
    ("a dictionary|create a dictionary", "person = {'name': 'Alex'}\nprint(person['name'])"),
    ("swap two numbers|swap two variables", "a, b = 2, 3\na, b = b, a\nprint(a, b)"),
    ("sum of a list|sum a list|add all numbers in a list", "numbers = [1, 2, 3]\nprint(sum(numbers))"),
    ("a multiplication table|multiplication table|times table", "n = int(input())\nfor i in range(1, 11):\n    print(n * i)")
]


def examples():
    train, valid = {}, {}

    def add(question, answer):
        if question in train and train[question] != answer:
            raise ValueError("Conflicting answers for " + question)
        train[question] = answer

    path = Path(__file__).with_name("chat.txt")
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        answer, *questions, unseen = line.split("|")
        valid[unseen] = answer
        for q in questions:
            add(q, answer)
            add("hey, " + q, answer)
            add("hey lanza, " + q, answer)
            add("lanza, " + q, answer)

    for name, answer in concepts.items():
        short = name.removeprefix("a ").removeprefix("an ").removeprefix("the ")
        for topic in {name, short, "python " + short}:
            for start in ["what is ", "explain ", "define ", "what's ", "tell me about ", "can you explain "]:
                add(start + topic, answer)
                if "python" not in topic:
                    add(start + topic + " in python", answer)
        valid["could you explain " + name + " to me"] = answer

    for names, code in programs:
        for task in names.split("|"):
            for start in ["", "write ", "show me ", "give me ", "how to ", "how do i write ",
                          "python code for ", "write a program for ", "write a program to ",
                          "write python code for ", "write a python program for ", "can you write ",
                          "print ", "python ", "code for ", "generate ", "show me an example of "]:
                add(start + task, code)
                if "python" not in start:
                    add(start + task + " in python", code)
        valid["could you show me " + names.split("|")[0] + " in python"] = code

    for n in range(1, 21):
        fib = f"a, b = 0, 1\nfor i in range({n}):\n    print(a)\n    a, b = b, a + b"
        for phrase in [f"first {n} fibonacci numbers", f"the first {n} fibonacci numbers",
                       f"{n} fibonacci numbers", f"fibonacci series for {n} terms",
                       f"fibonacci sequence of {n} terms", f"fibonacci series of {n} terms"]:
            for start in ["", "print ", "write ", "generate ", "show me "]:
                add(start + phrase, fib)
                add(start + phrase + " in python", fib)
        valid[f"list the first {n} fibonacci numbers in python"] = fib
        for loop in ["for", "while"]:
            code = f"for i in range(1, {n+1}):\n    print(i)"
            if loop == "while":
                code = f"i = 1\nwhile i <= {n}:\n    print(i)\n    i += 1"
            for action in ["print", "display", "count", "print numbers", "print the numbers"]:
                for span in [f"1 to {n}", f"from 1 to {n}"]:
                    for article in ["", "a "]:
                        task = action + " " + span
                        add(f"{task} using {article}{loop} loop", code)
                        add(f"{task} with {article}{loop} loop in python", code)
                        add(f"write {article}{loop} loop to {task}", code)
                        if loop == "for":
                            add(task, code)
                            add(task + " in python", code)
            valid[f"use a {loop} loop to print 1 to {n}"] = code
    assert not train.keys() & valid.keys()
    return sorted(train.items()), sorted(valid.items())
