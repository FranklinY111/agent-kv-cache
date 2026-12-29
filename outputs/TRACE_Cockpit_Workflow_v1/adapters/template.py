"""Replace the function body with the API of your own agent harness."""


def respond(messages, tools, context):
    """Return {content, tool_calls, selected_skills?, metrics?}.

    `messages` holds the visible multi-turn conversation and actual tool receipts.
    `tools` is the simulator function catalog. `context` exposes the public clock,
    location, TRACE skill-bank path and published policy. Reference answers are
    only available to the runner's evaluator.
    """
    raise NotImplementedError('Connect this callback to your harness')
