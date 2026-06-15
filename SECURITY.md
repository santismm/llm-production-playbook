# Security Policy

## Scope

This repository is an **educational playbook** for taking LLMs to production. It
ships **no secrets and no production credentials**, and by default makes **no
network calls** — the core runs entirely on the Python standard library with a
deterministic, offline pipeline.

## Reporting a vulnerability

If you find a security issue (for example, a guardrail bypass, a PII-redaction
gap, or a vulnerable dependency), please **do not open a public issue**.

Use GitHub's [private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
(the **Security → Report a vulnerability** tab on this repo). I aim to acknowledge
reports within 5 business days.

## Notes for adopters

- The guardrails here (PII redaction, prompt-injection heuristics, output
  validation) are a **first line of defense**, not a complete control. Combine
  them with least-privilege tool design, output filtering, and human review.
- The prompt-injection detector is a pattern matcher, not a classifier — expect
  both false positives and false negatives, and tune the rules to your domain.
- The cost/latency numbers in `cost.py` are **illustrative** and are not any
  vendor's official pricing. Plug in current published rates before deciding.
- Never commit a real `.env`; use `.env.example` as the template.
