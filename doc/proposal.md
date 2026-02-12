# Möbius: Continuous Learning for LLMs

## Summary

Möbius is a system that enables LLMs to learn continuously — from conversations and feeds — just like humans do. Serving and learning form one continuous loop, like a Möbius strip with no beginning or end.

Currently, we achieve this through system-level mechanisms (collecting conversations, synthesizing samples, nightly training). Looking forward, we envision version releases evolving model architecture (intelligence), while pseudo-real-time learning accumulates knowledge.

## Motivation

Current LLMs are frozen between releases — no learning from interactions. Through memory, RAG, and tools, they can appear smarter. But the model itself remains unchanged.

Humans don't work this way. When you have a conversation, your neural connections physically change. Even if you forget the details later, you've learned *how* to think about similar problems. **Your parameters have been updated.**

Current transformer architectures make real-time parameter updates difficult. Möbius proposes a **system-level solution**: a closed loop where inference and training form one continuous process — like a Möbius strip. The result: a model that appears to evolve from every interaction, while the underlying mechanisms stay transparent to users.

## Goal

- Dialogue-based learning: Extract implicit feedback from multi-turn conversations
- Small models for personal use: 1-7B models are easier to fine-tune
- Daily iteration cycle: User's downtime aligns with training windows

## Non-Goal

Potential optimizations:

- Objective judgment (current: purely subjective — user's preference rules)
- Explicit user feedback (current: implicit signals only, no thumbs-up or text feedback)

Future directions:

- Feeds-based learning: fetch and learn from web content in real-time

## User Story

**As a developer**, I frequently ask my AI assistant for shell commands. Here's a typical interaction:

> **Me**: What's the command to view listening ports?
>
> **Assistant**: `ss -tlnp`
>
> **Me**: Can you explain each parameter?
>
> **Assistant**: Sure! `-t` shows TCP connections, `-l` shows only listening sockets, `-n` displays numeric addresses, `-p` shows the process using each socket.

After this conversation, I realize: **the assistant should have explained the parameters in the first place**. My follow-up question was a signal that the initial response wasn't complete enough for my needs.

**What I want**: The next time I (or someone like me) asks for a command, the assistant should proactively include parameter explanations — without being asked.

**How Möbius achieves this**:

1. The system captures this multi-turn conversation
2. It recognizes my follow-up as a "refinement request" — implicit feedback that the first answer was incomplete
3. It synthesizes a new training sample:
   - **Input**: "What's the command to view listening ports?"
   - **Ideal output**: "`ss -tlnp` — where `-t` shows TCP, `-l` shows listening, `-n` shows numeric, `-p` shows process"
4. Tonight, the model trains on this sample
5. Tomorrow, the model naturally provides more complete answers

---

## Design Details

### System Architecture

![arch](images/arch.png)
