"""
tarkon-transpiler — Conversational Transpiler Layer

Converts raw STT speech transcripts into clean, structured English
queries before forwarding to the orchestrator.

Pipeline:
  raw speech → normalizer → [LLM if needed] → structured query → orchestrator
"""
