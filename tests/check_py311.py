"""Check that every f-string is valid for Python 3.11 (run with Python >= 3.12):
no nested string with the same quote, no backslash inside the {...} expressions."""
import glob
import io
import sys
import tokenize

problems = []
for path in sorted(glob.glob("**/*.py", recursive=True)):
    stack = []                                       # quotes of the open f-strings
    for tok in tokenize.generate_tokens(io.StringIO(open(path).read()).readline):
        name = tokenize.tok_name[tok.type]
        if name == "FSTRING_START":
            quote = tok.string.lstrip("rRfFbBuU")[:1]
            if stack and quote == stack[-1]:
                problems.append((path, tok.start[0], "nested f-string with the same quote"))
            stack.append(quote)
        elif name == "FSTRING_END":
            stack.pop()
        elif stack and name == "STRING":
            quote = tok.string.lstrip("rRbBuU")[:1]
            if quote == stack[-1]:
                problems.append((path, tok.start[0], "string with the same quote inside an f-string"))
            if "\\" in tok.string:
                problems.append((path, tok.start[0], "backslash inside an f-string expression"))
for p in problems:
    print(*p)
print("OK for Python 3.11" if not problems else f"{len(problems)} problem(s)")
sys.exit(1 if problems else 0)
