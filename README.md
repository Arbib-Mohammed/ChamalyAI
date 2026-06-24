# ChamalyAI

Application web pour tester et utiliser des adapters LoRA Darija/Nord Marocain autour de Gemma 4, avec backend FastAPI deployable sur Kaggle/Colab/serveur GPU et frontend Next.js type ChatGPT.

## Etat Actuel

- Backend: FastAPI
- Frontend: Next.js App Router
- Inference: Unsloth + PEFT
- Base model par defaut: `google/gemma-4-E2B-it`
- Adapter final par defaut: `ChamalyAI/gemma4-E2B-darija-north-unsloth`
- Checkpoints epoch par defaut: `arbib/darija-gemma-checkpoints`
- Mode test notebook: disponible par defaut dans l'interface avec `Evaluation mode`
- Controle inference: fichier JSON editable dans `backend/app/core/inference_controls.json`

## Fonctionnalites

- Chat multi-conversations avec persistance `localStorage`
- URL backend configurable dans l'interface
- Chargement modele/adapters depuis l'interface
- Comparaison:
  - Base model
  - Final adapter
  - Epoch 01
  - Epoch 02
  - Epoch 03
- UI claire entre modele selectionne et modele actif:
  - `Selected`
  - `Active`
  - avertissement `Load required`
- Mode evaluation notebook:
  - historique non envoye
  - system prompt non envoye
  - seul le prompt courant est envoye au backend
- Mode chat:
  - historique envoye
  - system prompt envoye
- Controle configurable:
  - stop tokens
  - soft stop tokens
  - nettoyage texte
  - anti-repetition
  - max tokens dynamique
  - sampling

## Structure

```text
backend/
  app/
    api/routes/
      chat.py
      health.py
      model.py
    core/
      config.py
      inference_controls.json
      inference_controls.py
      logging.py
    schemas/
    services/
      generation_service.py
      model_loader.py
      prompt_builder.py
    main.py
  kaggle_start.py
  requirements.txt
  requirements-model.txt

frontend/
  app/
    layout.tsx
    page.tsx
  src/
    components/ChatApp.tsx
    services/api.ts
    styles.css
    types/api.ts
  package.json

docker/
scripts/
context_AI.md
```

## Lancement Local Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Endpoints principaux:

```text
GET  http://localhost:8000/api/health
GET  http://localhost:8000/api/model/status
POST http://localhost:8000/api/model/load
POST http://localhost:8000/api/chat
POST http://localhost:8000/api/chat/cancel/{request_id}
```

## Lancement Local Frontend

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Ouvrir:

```text
http://localhost:3000
```

Config frontend:

```env
NEXT_PUBLIC_BACKEND_URL=http://localhost:8000
```

## Lancement Kaggle

Installer les dependances modele:

```bash
pip install -r backend/requirements-model.txt
```

Cellule de configuration recommandee:

```python
import os
from kaggle_secrets import UserSecretsClient

user_secrets = UserSecretsClient()

os.environ["HF_TOKEN2"] = user_secrets.get_secret("HF_TOKEN2")
os.environ["NGROK_AUTHTOKEN"] = user_secrets.get_secret("NGROK_AUTHTOKEN")

os.environ["BASE_MODEL_ID"] = "google/gemma-4-E2B-it"
os.environ["FINAL_ADAPTER_ID"] = "ChamalyAI/gemma4-E2B-darija-north-unsloth"
os.environ["EPOCH_ADAPTER_REPO_ID"] = "arbib/darija-gemma-checkpoints"

os.environ["CORS_ORIGINS"] = ",".join([
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://169.254.70.79:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://169.254.70.79:5173",
])

os.environ["HF_HUB_DISABLE_XET"] = "1"
```

Demarrer:

```bash
cd backend
python kaggle_start.py
```

Dans l'interface, utiliser seulement l'URL de base ngrok:

```text
https://xxxx.ngrok-free.app
```

Ne pas ajouter `/api/health` dans le champ URL backend.

## Tester E2B Et E4B Sans Surcharger La VRAM

Ne pas charger E2B et E4B en meme temps. Utiliser une session backend par famille de modele.

E2B:

```python
os.environ["BASE_MODEL_ID"] = "google/gemma-4-E2B-it"
os.environ["FINAL_ADAPTER_ID"] = "ChamalyAI/gemma4-E2B-darija-north-unsloth"
os.environ["EPOCH_ADAPTER_REPO_ID"] = "arbib/darija-gemma-checkpoints"
```

E4B:

```python
os.environ["BASE_MODEL_ID"] = "google/gemma-4-E4B-it"
os.environ["FINAL_ADAPTER_ID"] = "TON_REPO_ADAPTER_FINAL_E4B"
os.environ["EPOCH_ADAPTER_REPO_ID"] = "TON_REPO_CHECKPOINTS_E4B"
```

Changer E2B/E4B implique de redemarrer le backend Kaggle.

## Controle Inference

Le fichier principal est:

```text
backend/app/core/inference_controls.json
```

Il permet de changer sans toucher au code:

- `temperature`
- `top_p`
- `repetition_penalty`
- `no_repeat_ngram_size`
- `hard_stop_token_strings`
- `soft_stop_token_strings`
- `cut_strings`
- `cut_regex`
- estimation dynamique de `max_new_tokens`

Le backend relit ce fichier a chaque requete chat. Pour utiliser un autre fichier:

```env
INFERENCE_CONTROLS_PATH=/kaggle/working/my_inference_controls.json
```

## GitHub

Remote attendu:

```text
https://github.com/Arbib-Mohammed/ChamalyAI.git
```

## Contexte IA Et RAG

Le fichier [context_AI.md](context_AI.md) contient le contexte technique complet du projet et la proposition d'integration RAG avec ChromaDB sans conflit avec l'architecture actuelle.
