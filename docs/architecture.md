# Architecture

TEC is organised into five layers:

- **Core:** orchestration, planning, tool selection, and execution limits.
- **Models:** model loading and adapters for exposing neural network internals.
- **Tools:** bounded capabilities such as activation inspection and comparison.
- **Experiments:** reproducible procedures with declared inputs, metrics, and outputs.
- **Evaluation:** software tests and scientific checks of evidence quality.

## Initial execution flow

1. A user supplies a bounded research objective and experiment inputs.
2. The controller selects an explicitly registered experiment tool.
3. The tool runs against a configured model and records its settings.
4. Analysis computes descriptive measurements.
5. TEC writes a structured report with limitations and provenance.

## Design constraints

- Start with a deterministic controller; add an LLM planner after tool contracts work.
- Keep model loading separate from experiment logic.
- Do not equate activation differences with feature identity or causal importance.
- Record prompts, model identifiers, seeds, configuration, and software versions.
- Restrict tools to declared operations. Consequential actions require human approval.
- Treat agent-generated interpretations as hypotheses requiring validation.
