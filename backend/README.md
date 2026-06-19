# Backend V0

FastAPI backend for Chamaliya Chat.

## Setup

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

V0 does not load the model. Model loading and `/api/chat` are planned for V1.
