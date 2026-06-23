# Backend

FastAPI backend for Chamaliya Chat.

## Setup V0/V1 API

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Health check:

```powershell
Invoke-RestMethod http://localhost:8000/api/health
```

Model status:

```powershell
Invoke-RestMethod http://localhost:8000/api/model/status
```

## V1 Model Dependencies

Use this only in a GPU environment such as Kaggle, Colab, or a CUDA machine.

```powershell
python -m pip install -r requirements-model.txt
```

The model is not loaded automatically by default. This keeps local development fast and prevents startup crashes on machines without GPU/Unsloth.

Load the model:

```powershell
Invoke-RestMethod -Method Post http://localhost:8000/api/model/load
```

Send a chat request:

```powershell
$body = @{
  message = "شنو هو fine-tuning؟"
  history = @()
  generation = @{
    temperature = 0.7
    top_p = 0.9
    top_k = 50
    max_new_tokens = 128
    min_new_tokens = 1
    repetition_penalty = 1.05
    do_sample = $true
  }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  -Method Post `
  -Uri http://localhost:8000/api/chat `
  -ContentType "application/json" `
  -Body $body
```

## Kaggle + ngrok

Set secrets/environment variables:

```text
HF_TOKEN2=your_huggingface_token
NGROK_AUTHTOKEN=your_ngrok_token
```

Install dependencies in Kaggle:

```bash
pip install -r backend/requirements-model.txt
```

Start backend and print the public ngrok URL:

```bash
cd backend
python kaggle_start.py
```

Then call:

```text
GET  <ngrok-url>/api/health
POST <ngrok-url>/api/model/load
POST <ngrok-url>/api/chat
```

## Inference Controls

Generation stopping, cleanup, repetition control, and dynamic token limits are configured in:

```text
backend/app/core/inference_controls.json
```

You can edit this file before starting the backend in Kaggle. To use another JSON file, set:

```text
INFERENCE_CONTROLS_PATH=/kaggle/working/my_inference_controls.json
```

The backend reloads the controls file on each chat request, so small stop-word or generation-control edits do not require a full model reload.
