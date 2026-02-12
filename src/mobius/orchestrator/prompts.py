"""Prompt templates for orchestrator."""

CONSISTENCY_JUDGMENT = """\
Read this conversation between a user and an AI assistant, then decide: \
did the user need to send follow-up messages because the assistant's response \
was incomplete, wrong, or unsatisfying?

CONVERSATION:
{conversation}

Answer "is_consistent": false if ANY of these appear:
- The user says things like "that's not what I meant", "no", "I meant..."
- The user asks the assistant to add, clarify, or fix something
- The user rephrases or repeats their question
- The user asks for more detail that should have been in the first answer

Answer "is_consistent": true ONLY if the user was clearly satisfied \
(e.g. "thanks", "got it") or moved to a completely unrelated topic.

Respond in JSON — nothing else:
{{"is_consistent": true/false, "reason": "brief explanation"}}"""


SFT_SAMPLE_GENERATION = """\
You are analyzing a conversation where the AI assistant's responses were \
inadequate, causing the user to ask follow-up questions or express dissatisfaction.

CONVERSATION:
{conversation}

Your task: Extract training samples to improve the assistant.
For each instance where the assistant gave an inadequate response, produce a sample:

- "prompt": the user message that preceded the inadequate response
- "completion": an ideal response that incorporates what the follow-up messages \
revealed the user actually needed

Rules:
- A single conversation may yield MULTIPLE samples if there were several inadequate responses
- Skip greetings, small talk, and turns where the assistant responded well
- The "completion" must be self-contained — the user should not need follow-ups

Respond in JSON — nothing else, no markdown fences:
[{{"prompt": "...", "completion": "..."}}]"""
