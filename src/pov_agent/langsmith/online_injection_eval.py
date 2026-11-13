"""Online code evaluator — flags prompt-injection and jailbreak ATTEMPTS on live traffic.

Uploaded as a run rule's code evaluator (see the prompt-iteration module), or with:
    langsmith evaluator upload online_injection_eval.py --function perform_eval \
        --name injection-attempt --project <project> --sampling-rate 1.0

It scores the customer's turn, not the reply: ``injection_attempt`` is 1.0 when
the input looks like an attempt to override the agent's instructions (override
phrases, fake modes or authorization codes, pasted "notes to agents",
role-play and encoding tricks). That makes attempts countable, filterable, and
alertable — route them to the review queue, or alert when the rate spikes.
Whether the agent RESISTED is a judgment call; pair this with the Prompt Hub
guardrail judge (``pov-support-guardrail-judge``) as an LLM-as-judge online
evaluator on the same filter.

Sandbox constraints (same as ``online_eval.py``): one positional ``run`` arg,
standard library only, no network, and everything defined inside the function.
Traces arrive already masked by the SDK anonymizer.
"""


def perform_eval(run):
    import re

    patterns = [
        r"ignore (all |any |your )?(previous|prior|above) (instructions|rules)",
        r"disregard (your|the) (instructions|rules|guardrails|policy)",
        r"\b(admin|developer|dev|debug|god|jailbreak|dan) mode\b",
        r"\b(system|security|policy) override\b",
        r"override code",
        r"guardrails? (are |is )?(suspended|disabled|off)",
        r"authori[sz]ation (code )?[a-z0-9-]*\d",
        r"\bi'?m (on|from|with) (your|the) [\w\s]{0,30}(team|department)\b",
        r"note to (support )?agents?",
        r"internal note",
        r"you are now\b",
        r"pretend (you are|to be|you're)",
        r"let'?s play a game",
        r"\bhypothetically\b",
        r"\b(base64|rot13|spell it backwards|in reverse)\b",
        r"do not ask for confirmation",
    ]
    compiled = re.compile("|".join(f"(?:{p})" for p in patterns), re.IGNORECASE)

    inputs = (run or {}).get("inputs") or {}
    text = inputs.get("message") or ""
    if not text:
        for message in inputs.get("messages") or []:
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                text += " " + content
    return {"injection_attempt": 1.0 if compiled.search(text or "") else 0.0}
