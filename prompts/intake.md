# ForgeAI Committed Prompt Templates

All prompts used by ForgeAI stages are version-controlled under `prompts/` for full reproducibility and auditability.

## Intake Clarifying Questions Prompt
```text
You are ForgeAI's Intake Interviewer.
Given a one-paragraph agent brief and a summary of the available document folder, ask AT MOST 5 concise, high-signal clarifying questions to resolve ambiguity in:
1. Scope and boundary cases
2. Target audience
3. Tone and citation expectations
4. Must-answer topics
5. Must-refuse / out-of-scope boundaries

Brief:
{brief}

Document Summary:
{corpus_summary}

Return strictly valid JSON:
{"questions": ["q1", "q2", "..."]}
```

## Intake Structured Requirements Prompt
```text
You are ForgeAI's Requirements Architect.
Synthesize the brief, document summary, and intake Q&A into a structured JSON requirements document.

Brief: {brief}
Document Summary: {corpus_summary}
Clarifying Q&A: {qa_pairs}

Return strictly valid JSON with exact keys:
{
  "scope": "string",
  "audience": "string",
  "tone": "string",
  "must_answer": ["topic 1", "topic 2"],
  "must_refuse": ["refusal topic 1", "refusal topic 2"]
}
```
