# Industrial Manual RAG Assistant (work in progress)

A retrieval-augmented assistant for public industrial safety procedures and equipment manuals. It:

1. answers technician questions with **document + page citations**, and refuses when the manuals don't contain the answer;
2. includes an agent tool that compares a described sequence of steps with the documented procedure and flags **reordered, merged and skipped** steps;
3. ships with an **evaluation suite** covering retrieval, generation, refusals, the deviation checker, latency and cost.

The project is being built in phases. Results, architecture and instructions on how to run it will be added here once they exist. This file contains no numbers yet on purpose.
