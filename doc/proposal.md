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

| Before (Day 1) | After (Day 2) |
|----------------|---------------|
| **Me**: What's the command to view listening ports? | **Me**: What's the command to view listening ports? |
| **AI**: `ss -tlnp` | **AI**: `ss -tlnp` — `-t` shows TCP, `-l` shows listening, `-n` shows numeric, `-p` shows process |
| **Me**: Can you explain each parameter? | |
| **AI**: Sure! `-t` shows TCP... | |

**Follow-up question = incomplete response signal.** Möbius captures this, synthesizes training sample, trains overnight. Next day: complete answers.

---

## Design Details

### System Architecture

![arch](images/arch.png)
