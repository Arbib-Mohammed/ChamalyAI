# Modal RAG Testing

This is an isolated Modal entrypoint for testing the existing FastAPI backend without changing the Kaggle flow.

## 1. Install and authenticate Modal

```bash
pip install modal
python -m modal setup
```

## 2. Create the Modal secret

Create a Modal secret named `chamalyai-hf` with at least:

```text
HF_TOKEN2=<your Hugging Face token>
```

PowerShell example:

```powershell
modal secret create chamalyai-hf HF_TOKEN2="$env:HF_TOKEN2"
```

Optional values can also be added to the same secret if you want to override defaults:

```text
RAG_BASE_MODEL_ID=ChamalyAI/gemma4-E4B-darija-north-filtered-v2_merged
RAG_ADAPTER_ID=ChamalyAI/gemma4-E4B-darija-north-filtered-v2_merged-raft-adapter
RAG_DATASET_ID=ChamalyAI/rag_data
RAG_DATASET_REPO_TYPE=dataset
RAG_MAX_SEQ_LENGTH=1024
RAG_MAX_NEW_TOKENS=512
```

## 3. Serve temporarily on the cheapest GPU first

PowerShell:

```powershell
$env:MODAL_GPU="T4"
modal serve modal_app.py
```

Modal prints a public URL. Use it in the frontend as the backend URL.

Start by testing:

```text
/api/health
/api/rag/status
/modal/gpu
/modal/status
/modal/cache
```

Then in the UI:

```text
RAG tab -> Check -> Index docs -> Load model
```

## 4. If T4 is too small

Stop `modal serve`, change only the GPU, then run again:

```powershell
$env:MODAL_GPU="L4"
modal serve modal_app.py
```

If still out of memory:

```powershell
$env:MODAL_GPU="A10"
modal serve modal_app.py
```

Last reasonable step for this model:

```powershell
$env:MODAL_GPU="L40S"
modal serve modal_app.py
```

Recommended order for saving credits:

```text
T4 -> L4 -> A10 -> L40S
```

For debugging `/api/rag/index`, prefer going back to `T4` first. Indexing mainly tests the
embedding model and dataset access, not the large generation model.

CMD:

```cmd
set MODAL_GPU=T4
modal deploy modal_app.py
```

If `/modal/status` shows a `rag_data_error` with `401`, check:

```text
1. HF_TOKEN2 exists in the Modal secret and belongs to an account with access.
2. RAG_DATASET_ID is exact.
3. RAG_DATASET_REPO_TYPE is correct: use dataset for Hugging Face Datasets, or model if the files were uploaded as a model repo.
```

## 6. Large model download behavior

The E4B base model is large. During the first `Load model`, the frontend can show
`Failed to fetch` before the Modal worker finishes downloading/loading the model.
Do not click `Load model` repeatedly. Watch the terminal logs until one of these appears:

```text
RAG model ready
POST /api/rag/load -> 200 OK
```

or a Python traceback.

This Modal app uses a persistent volume mounted at `/cache` for Hugging Face files.
Check cache growth with:

```text
/modal/cache
```

## 5. Deploy only after the test works

```bash
modal deploy modal_app.py
```

Use `modal serve` while testing so the app stops when you press `Ctrl+C`.
