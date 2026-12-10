Launch pretraining, convert checkpoints to Hugging Face format, and launch evals. From the repo root:

```bash
python3.11 src/pretrain/launch_trainings.py cscs

bash src/pretrain/conversion/convert-snr.sh --submit

bash src/evals/scripts/launch_pretraining_hf.sh

python3.11 src/evals/scripts/push_all_results.py

python3.11 src/evals/scripts/build_hf_dataset.py \
    --include-multilingual-evals \
    --push --private \
    --repo-id multilingual-snr/multilingual-snr-eval-results
```
