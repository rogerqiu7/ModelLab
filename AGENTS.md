# ModelLab project guidance

- Treat the README and roadmap as working plans. Update decisions as benchmark results and hardware checks come in.
- Benchmark Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, Qwen3-4B-Instruct-2507, SmolLM2-360M-Instruct, Gemma 3 270M IT, and Granite 4.0 350M before choosing a post-training candidate. Qwen2.5-0.5B-Instruct is both the smoke model and one benchmark candidate. Select the post-training model from measured benchmark results and laptop training feasibility, then compare its SFT/DPO checkpoints with its own untouched baseline.
- Pass `use_kernels=False` when the model loader supports it. Keep optional optimized kernels and Triton out of the project setup.
- Use the latest GPT-Terra model for LLM-as-a-Judge. Resolve the exact model ID when integrating the judge and record it in the run metadata.
- Read the relevant `study_materials/` examples before writing code. Check which parts fit the current task, then use the simplest implementation that meets the experiment's needs. Favor small, readable steps that make the model behavior and experimental choices easy to explain.
- Use clear comments throughout the code to explain what each meaningful step does and why it matters. Explain model inputs and outputs, training and evaluation choices, and settings that affect behavior or the fairness of comparisons. Keep comments close to the code they describe.
- Follow [commands.md](commands.md) for CLI examples. Activate the virtual environment once per PowerShell session, then use plain `python`, `python -m pip`, and `python -m checks.<module>` commands. Avoid PowerShell command variables and the `&` invocation operator. When adding files with runnable commands or changing existing commands, update the relevant phase in `commands.md` with the command, its purpose, and its expected result.
- Group related files in folders. Keep the compatibility checks and inspection walkthrough under `checks/` and launch them as modules from the repository root.
- Use the [verified Phase 1.1 environment](commands.md#verified-laptop-environment) as the starting point for GPU work. CUDA, BF16, and bitsandbytes NF4 passed on the RTX 5050 Laptop GPU. Free VRAM varies by run.

### Verified laptop environment

The GPU and NF4 checks passed on Python 3.12.13 with PyTorch
`2.11.0+cu128` (CUDA 12.8) and bitsandbytes `0.51.0`.

- **GPU check** — NVIDIA GeForce RTX 5050 Laptop GPU, compute capability
  `(12, 0)`, BF16 supported, and CUDA calculation `[2, 4, 6]`. The run
  reported 6.89 GiB free out of 7.96 GiB total. Free VRAM varies by run.
- **NF4 check** — CUDA forward pass returned `OK` with shape `(1, 32)`,
  packed weights in `torch.uint8`, and compute in `torch.bfloat16`.
  The Triton warning concerned FLOP counting for Triton kernels. The NF4
  check passed with Triton absent.
