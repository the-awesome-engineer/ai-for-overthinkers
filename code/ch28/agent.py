"""Chapter 28: a complete agent loop (with a scripted stand-in for the model) and the reliability arithmetic."""


def run(model, tools, task, max_steps=10):
    msgs = [{"role": "user", "content": task}]
    for _ in range(max_steps):
        reply = model(msgs)
        if "answer" in reply:
            return reply["answer"]
        tool = tools.get(reply["tool"])
        out = tool(**reply["args"]) if tool else "error: unknown tool"
        msgs.append({"role": "assistant", "content": reply})
        msgs.append({"role": "tool", "content": out})
    return "stopped: step limit"


def chain_success(p, n):
    return p**n  # n steps in a row, each right with probability p


def tokens_read(
    first, per_step, n, cached
):  # input tokens processed over an n-step run
    return (
        first + per_step * (n - 1)
        if cached
        else sum(first + per_step * (i - 1) for i in range(1, n + 1))
    )


if __name__ == "__main__":
    script = iter(
        [
            {"tool": "add", "args": {"a": 2, "b": 3}},
            {"tool": "oops", "args": {}},
            {"answer": "5"},
        ]
    )
    print(run(lambda m: next(script), {"add": lambda a, b: a + b}, "2+3?"))
    print(
        round(chain_success(0.95, 20), 3),
        tokens_read(3000, 1500, 20, False),
        tokens_read(3000, 1500, 20, True),
    )
