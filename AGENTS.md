# ModelLab project guidance

- Treat the README and roadmap as working plans. Update decisions as benchmark results and hardware checks come in.
- Use the RTX 5050 laptop for all local development, smoke checks, data preparation, training, inference, and evaluation. Use it as the client for hosted API and ECS tests.
- Qwen2.5-0.5B-Instruct is the smoke model. Qwen3-4B-Instruct-2507 (`qwen3`) is the selected student based on the eight-model development benchmark. Verify laptop training feasibility before full runs.
- Compare SFT and DPO checkpoints with E0, the original Qwen3 before Sahara fine-tuning, using the same prompts for every checkpoint. Include the task instructions, supplied case facts, and applicable current policies in every Sahara evaluation.
- Pass `use_kernels=False` when the model loader supports it. Keep optional optimized kernels and Triton out of the project setup.
- Use the latest GPT-Terra model for LLM-as-a-Judge. Resolve the exact model ID when integrating the judge and record it in the run metadata.
- Read the relevant `study_materials/` examples before writing code. Check which parts fit the current task, then use the simplest implementation that meets the experiment's needs. Favor small, readable steps that make the model behavior and experimental choices easy to explain.
- Use clear comments throughout the code to explain what each meaningful step does and why it matters. Explain model inputs and outputs, training and evaluation choices, and settings that affect behavior or the fairness of comparisons. Keep comments close to the code they describe.
- Follow [commands.md](commands.md) for CLI examples. Activate the virtual environment once per PowerShell session, then use plain `python`, `python -m pip`, and `python -m checks.<module>` commands. Avoid PowerShell command variables and the `&` invocation operator.
- Keep `commands.md` as a concise run guide. When adding or changing a command, document its purpose, prerequisites, expected output, and created files in the relevant phase.
- Keep measured outcomes, benchmark scores, timings, costs, and findings in [results.md](results.md). Use tables when they help readers compare results and link recorded figures to their saved runs. Link there from the README or command guide for supporting evidence.
- Group related files in folders. Keep the compatibility checks and inspection walkthrough under `checks/` and launch them as modules from the repository root.
- Use the [verified Phase 1.1 environment](results.md#verified-laptop-environment) as the starting point for GPU work. Free VRAM varies by run.
