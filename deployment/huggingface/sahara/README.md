---
license: cc-by-4.0
language:
- en
configs:
- config_name: sft
  data_files:
  - split: train
    path: data/training/stage2/distilled_train.jsonl
  - split: validation
    path: data/training/stage2/distilled_validation.jsonl
- config_name: dpo
  data_files:
  - split: train
    path: data/training/stage2/dpo_train.jsonl
  - split: validation
    path: data/training/stage2/dpo_validation.jsonl
- config_name: evaluation
  data_files:
  - split: dev
    path: viewer/sahara_dev.jsonl
  - split: test
    path: viewer/sahara_final.jsonl
---

# ModelLab Sahara

Sahara is a fictional online retailer. This English-language dataset contains synthetic support cases used to train and evaluate the [ModelLab E4 adapter](https://huggingface.co/rogerqiu77/modellab-qwen3-4b-e4-sft-dpo). It covers ticket classification, information extraction, policy questions, and customer replies.

| Configuration | Splits | Provenance |
| --- | --- | --- |
| `sft` | 300 train, 64 validation | DeepSeek V4 Pro generated the draft answers. ModelLab reviewed the answers used in SFT. |
| `dpo` | 160 train, 40 validation | ModelLab authored the chosen replies and deliberately flawed rejected replies. |
| `evaluation` | 50 dev, 100 test | ModelLab authored the cases and reference answers. The test split is the frozen final evaluation. |

Use the evaluation splits to score models. Keep the test cases and their answers out of training and model selection. As a public benchmark, the test is useful for reproducing the reported results. Use new held-out cases to measure performance on unseen examples.

The original evaluation JSONL is under `data/evaluation/`. In `viewer/`, the `expected`, `facts`, and `policy_overrides` fields are serialized as JSON strings so the Hub viewer can display cases with different schemas. Cases with no policy overrides use an empty object for that viewer field. Use the originals with the ModelLab evaluator. The manifests retain their original references and describe some project files outside this release.

See `data/retailer/` for the policies, task definitions, labels, and extraction schema. Provide the applicable policies and case facts at inference time, including any supplied policy override. The synthetic cases do not measure performance on real customer traffic. See the [ModelLab project](https://github.com/rogerqiu7/ModelLab) for the training, evaluation, and saved results.

## Licensing

ModelLab releases this dataset under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/), to the extent ModelLab holds rights it can license in the dataset and its contents. To give credit, cite **Roger Qiu, ModelLab Sahara**, link to [this dataset](https://huggingface.co/datasets/rogerqiu77/modellab-sahara), and indicate any changes you made.

The SFT split includes AI-generated drafts from DeepSeek V4 Pro that ModelLab reviewed. Section 4.2 of the [DeepSeek Open Platform Terms](https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html) assigns any rights DeepSeek has in API outputs to the account holder, subject to those terms and applicable law. The dataset license covers only rights ModelLab can grant. The E4 adapter remains Apache 2.0, and the ModelLab code remains MIT.
