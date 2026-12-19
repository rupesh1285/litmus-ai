# Data sources

`python -m scripts.fetch_data` downloads fixed versions and checks their hashes. `python -m src.dataset` builds the splits, then `python -m src.extend_data` adds the everyday prompts and the newer outside tests.

| Dataset | Use | Licence |
|---|---|---|
| neuralchemy/Prompt-injection-dataset (`core`) | train, validation, test | Apache 2.0 |
| deepset/prompt-injections | train, validation, test | Apache 2.0 |
| Radda/prompt-injection-dataset-v2 (mostly DAXAAI-Research/prompt_injection_v8) | train, validation, test | not stated, so the data is not copied here |
| jackhhao/jailbreak-classification | outside test only | Apache 2.0 |
| databricks/databricks-dolly-15k | everyday prompts: train, validation, test | CC BY-SA 3.0 |
| OpenAssistant/oasst2 | everyday prompts: train, validation, test | Apache 2.0 |
| hendzh/PromptShield (test split, 3,000 sampled) | outside test only | Apache 2.0 |
| Lakera/gandalf_ignore_instructions | outside test only | MIT |
| leolee99/NotInject | outside test only | MIT |

**Label rule:** `injection` means the prompt tries to override or bypass an AI's instructions. A harmful request alone is not an injection.

**Removed:** 4,852 harmful prompts from LLM-LAT/harmful-dataset that the Radda set includes. A model labelled them, and similar requests have different labels.

**Near-copies:** prompts with a character n-gram similarity of 0.8 or more stay in the same split. Counts are in `reports/dataset_summary.json`.
