# Experiments & Design Decisions

## 1. Experiment Matrix (To Be Populated in Step 6)

| Experiment | Variable Tested | Values | Observation / Impact |
| :--- | :--- | :--- | :--- |
| Router Consistency | `temperature` | `0.0` vs `0.7` | *Pending Step 6* |
| Model Size vs Cost | Router / Critic model | `flash-lite` vs `flash` | *Pending Step 6* |
| RAG Chunking | `chunk_size` / `overlap` | `500/50` vs `1000/150` | *Pending Step 6* |
| RAG Retrieval Depth | `top_k` | `3` vs `6` | *Pending Step 6* |
| Generation Sampling | `top_p` / `max_tokens` | Default vs constrained | *Pending Step 6* |

## 2. Prompt Engineering Choices
| Technique | Used? | Where | Rationale |
| :--- | :--- | :--- | :--- |
| System / Role Prompt | Yes | All agents | Establishes clear boundaries and persona per agent |
| Few-Shot Examples | Yes | Router | Stabilizes routing decisions across edge-case queries |
| Structured Output (JSON) | Yes | Router, Critic | Guarantees machine-parseable routing plans and verdicts |
| Chain-of-Thought | Selective | Planner, Critic | Improves multi-step decomposition and hallucination checks |
| Grounding + Citations | Yes | Web, RAG | Prevents unsupported claims and enables source verification |
| Refusal Rules | Yes | RAG | Enforces `"I don't know"` when context lacks evidence |
| Delimiters (`<document>`) | Yes | Web, RAG | Defends against prompt injection in untrusted data |

## 3. Architecture & Trade-Off Log
- **2026-12-09:** Chose **Gemini API Free Tier** (`flash-lite` for Router/Memory, `flash` for Synthesis/Critic), **DuckDuckGo + arXiv** for zero-key web/paper search, **Chroma** for local persistence, and **Streamlit** for rapid trace-first UI.
