# TEC

**An AI agent for mechanistic interpretability research.**

TEC is an open-source project exploring how AI agents can assist with empirical investigations of neural network internals. The long-term goal is an agent that can formulate mechanistic hypotheses, design and run controlled experiments, analyse evidence, and produce reproducible research reports.

## Research goals

- Inspect activations and internal computations in transformer models.
- Formulate testable hypotheses about features, attention heads, and circuits.
- Execute reproducible experiments, beginning with activation analysis.
- Use causal interventions such as ablation and activation patching to test hypotheses.
- Evaluate the reliability, scientific validity, and oversight requirements of agent-generated findings.

## Initial scope

The first development target is GPT-2 Small, using PyTorch and TransformerLens. Early milestones focus on a reliable experimentation layer before introducing an LLM planner or autonomous research loop.

## Research principles

- Treat model interpretations as hypotheses, not facts.
- Distinguish correlational observations from causal evidence.
- Preserve experiment configurations and results for reproducibility.
- Make tool permissions explicit and keep humans in control of consequential actions.
- Report uncertainty, limitations, and failed experiments.

## Development status

Early development. The initial milestone is a tested activation-inspection and contrastive-analysis pipeline.
