# Chamaliya Chat Web App

Ce projet va transformer le modele Hugging Face Chamaliya en application web independante, avec un backend FastAPI et un frontend professionnel de type ChatGPT. Le backend pourra tourner sur Kaggle, Colab, une machine locale GPU, ou un serveur cloud. Le frontend restera separe du backend et communiquera avec lui via une URL configurable, par exemple une URL ngrok quand le backend tourne dans Kaggle.

Le notebook de reference est:

`chamaliya_unsloth_eval_50_requests_complete (1).ipynb`

Informations extraites du notebook:

- Modele actuel: `ChamalyAI/gemma4-E2B-darija-north-unsloth`
- Chargement: `unsloth.FastModel.from_pretrained`
- Mode inference: `FastModel.for_inference(model)`
- Longueur contexte: `MAX_SEQ_LENGTH = 1024`
- Quantization: `LOAD_IN_4BIT = True`
- Token Hugging Face: variable/secret `HF_TOKEN2`
- Environnement teste: GPU Tesla T4, environ 7.69 GB VRAM utilisee apres chargement
- Tokenizer: application du `chat_template` quand disponible, avec fallback manuel
- Conversation: system prompt + historique user/assistant + dernier message utilisateur

## Objectif

Construire une application conversationnelle autour du modele Chamaliya. La premiere version doit seulement couvrir le chat avec le modele, mais l'architecture doit rester propre pour evoluer plus tard vers un systeme RAG sans reecrire tout le projet.

Les priorites sont:

- Code complet, clair et debuggable, sans TODO volontaire ni donnees fake.
- Configuration centralisee pour changer facilement le modele, les tokens, les limites de generation, les URLs et les options de chargement.
- Separation stricte backend/frontend pour faciliter le deploiement.
- Architecture simple, maintenable, appliquee avec les principes SOLID et DRY.
- Messages de logs pratiques pour comprendre les erreurs de chargement modele, generation, CORS, ngrok, GPU, memoire et configuration.

## Fonctionnalites Cibles

### Backend FastAPI

Le backend expose une API HTTP pour charger le modele et generer des reponses.

Fonctionnalites prevues:

- Endpoint de sante: verifier que le serveur tourne.
- Endpoint modele: verifier si le modele est charge, quel `model_id` est utilise, GPU disponible, memoire, backend d'inference.
- Endpoint chat: envoyer un message, un historique, un system prompt et des parametres de generation.
- Gestion du contexte: le backend doit recevoir l'historique du chat pour que le modele garde la memoire dans une meme conversation.
- Configuration par fichier `.env` et module de config unique.
- CORS configurable pour autoriser le frontend local ou deploye.
- Support ngrok: le backend peut tourner sur Kaggle et exposer une URL publique temporaire.
- Gestion d'erreurs lisible: modele non charge, token manquant, GPU absent, OOM CUDA, requete invalide, timeout.

Parametres de generation a supporter:

- `temperature`
- `top_p`
- `top_k`
- `max_new_tokens`
- `min_new_tokens`
- `repetition_penalty`
- `do_sample`
- `system_prompt`

### Frontend

Le frontend doit ressembler a une interface ChatGPT professionnelle, sobre et utilisable.

Fonctionnalites prevues:

- Sidebar avec liste des chats.
- Bouton nouveau chat.
- Menu `...` sur chaque chat il  soit non lisible c'est  poit seul que je fait le pointeur comme dnas chatgpt.
- Actions du menu: renommer le chat, supprimer le chat.
- Zone principale de conversation.
- Messages utilisateur et assistant bien separes.
- Formulaire d'envoi avec etat loading pendant la generation.
- Reglages de generation dans un panneau propre.
- Reglage du system prompt.
- Champ configurable pour l'URL backend, utile pour changer entre local, Kaggle/ngrok ou cloud.
- Memoire par chat cote frontend: l'historique complet est garde et envoye au backend avec chaque nouveau message.
- Persistance locale des chats avec `localStorage` au debut, extensible plus tard vers une base de donnees (possible d'ajouter une base donner apres pens a ca).

### Evolution RAG Plus Tard

Le RAG ne sera pas developpe maintenant. L'architecture doit seulement prevoir son ajout futur.

Preparation prevue:

- Isoler le service de generation du modele.
- Definir des schemas API propres pour les messages.
- Laisser une place logique pour ajouter plus tard un service de retrieval.
- Eviter de melanger logique UI, logique chat, configuration modele et stockage.

## Architecture Proposee

Structure cible:

```text
app/
  backend/
    app/
      api/
        routes/
          health.py
          model.py
          chat.py
      core/
        config.py
        logging.py
      schemas/
        chat.py
        model.py
      services/
        model_loader.py
        generation_service.py
        prompt_builder.py
      main.py
    requirements.txt
    .env.example
    kaggle_start.py
    README.md
  frontend/
    src/
      components/
      hooks/
      services/
      stores/
      types/
      App.tsx
    package.json
    .env.example
  docker/
    Dockerfile.backend
    docker-compose.yml
  README.md
```

Cette structure permet de remplacer le modele plus tard sans modifier toute l'application. Par exemple, passer de `gemma4-E2B` vers `gemma4-E4B`, `gemma3`, ou `qwen` devra surtout changer la configuration et, si necessaire, une classe d'adaptateur d'inference.

## Configuration Centrale

Toutes les valeurs importantes doivent etre dans `.env` ou dans un fichier de configuration unique.

Exemples:

```env
MODEL_ID=ChamalyAI/gemma4-E2B-darija-north-unsloth
MODEL_BACKEND=unsloth
HF_TOKEN_ENV=HF_TOKEN2
MAX_SEQ_LENGTH=1024
LOAD_IN_4BIT=true
DEVICE=cuda
DEFAULT_TEMPERATURE=0.7
DEFAULT_TOP_P=0.9
DEFAULT_TOP_K=50
DEFAULT_MAX_NEW_TOKENS=256
DEFAULT_MIN_NEW_TOKENS=1
DEFAULT_REPETITION_PENALTY=1.05
CORS_ORIGINS=http://localhost:5173
LOG_LEVEL=INFO
```

Le frontend aura aussi sa configuration:

```env
VITE_BACKEND_URL=http://localhost:8000
```

Quand le backend tourne sur Kaggle avec ngrok:

```env
VITE_BACKEND_URL=https://xxxx-xx-xx-xx-xx.ngrok-free.app
```

## Docker: Oui Ou Non?

Docker est utile, mais pas obligatoire pour la premiere validation.

Decision proposee:

- V0 et V1: developper sans Docker d'abord, pour reduire la complexite et verifier rapidement que FastAPI charge le modele sur l'environnement GPU disponible.
- Ajouter Docker ensuite comme option de deploiement reproductible.
- Docker sera surtout utile pour le frontend, les tests locaux, et un backend CPU/GPU sur serveur controle.
- Kaggle n'est pas un environnement Docker classique pour lancer notre propre container, donc le workflow Kaggle utilisera plutot un script Python/Notebook de demarrage backend + ngrok.

Conclusion: oui, on prepare Docker dans le projet, mais on ne bloque pas V0/V1 dessus. La priorite est d'abord: environnement installe, backend lance, modele charge, endpoint chat verifie.

## Plan De Realisation

### V0 - Base Projet Et Connexion

Objectif: installer l'environnement proprement et verifier que les blocs communiquent.

Statut: implemente sur la branche `chamaliya-chat-v0`.

Travail realise:

- Creer la structure du projet backend/frontend.
- Ajouter `.env.example` backend et frontend.
- Ajouter `requirements.txt` backend avec FastAPI, Uvicorn, Pydantic, torch/transformers/unsloth selon l'environnement.
- Ajouter une app FastAPI minimale avec `/health`.
- Ajouter configuration centralisee.
- Ajouter CORS configurable.
- Ajouter un frontend minimal qui peut appeler `/health`.
- Documenter comment lancer localement.
- Documenter ce que l'utilisateur doit faire manuellement si necessaire: token Hugging Face, lancement Kaggle, creation URL ngrok.

Critere de validation:

- Backend lance.
- Frontend lance.
- Frontend affiche que le backend est joignable.
- Pas encore besoin de charger le modele.

Commandes backend V0:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Commandes frontend V0:

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Ouvrir ensuite:

```text
http://localhost:5173
```

Endpoints V0:

```text
GET http://localhost:8000/
GET http://localhost:8000/api/health
GET http://localhost:8000/api/model/status
```

### V1 - Backend Modele Et Tests API

Objectif: verifier que le modele se charge et repond correctement via API.

Statut: implemente sur la branche `chamaliya-chat-v1`.

Travail realise:

- Implementer `ModelLoader` pour Unsloth.
- Charger `ChamalyAI/gemma4-E2B-darija-north-unsloth` avec la configuration du notebook.
- Implementer `PromptBuilder` avec system prompt + historique + `apply_chat_template`.
- Implementer `GenerationService`.
- Ajouter schemas Pydantic pour requetes/reponses chat.
- Ajouter endpoint `POST /api/chat`.
- Ajouter endpoint `GET /api/model/status`.
- Ajouter logs utiles pour chargement modele, GPU, VRAM, temps de generation.
- Ajouter script de lancement Kaggle avec ngrok.
- Ajouter exemples de test Postman/cURL.

Critere de validation:

- Le modele est charge dans Kaggle ou autre machine GPU.
- `GET /api/model/status` confirme le modele charge.
- `POST /api/chat` repond avec une vraie generation.
- Un historique envoye dans la requete influence la reponse.

Endpoints V1:

```text
GET  http://localhost:8000/api/model/status
POST http://localhost:8000/api/model/load
POST http://localhost:8000/api/chat
POST http://localhost:8000/api/chat/cancel/{request_id}
```

Exemple request body pour `POST /api/chat`:

```json
{
  "message": "شنو هو fine-tuning؟",
  "request_id": "req-example-1",
  "history": [],
  "system_prompt": null,
  "generation": {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 50,
    "max_new_tokens": 128,
    "min_new_tokens": 1,
    "repetition_penalty": 1.05,
    "do_sample": true
  }
}
```

### V2 - Frontend ChatGPT-Like

Objectif: construire l'interface finale de conversation.

Statut: implemente sur la branche `chamaliya-chat-v1`.

Travail realise:

- Construire layout type ChatGPT: sidebar + conversation + input.
- Ajouter creation de chat.
- Ajouter suppression et renommage via menu `...`.
- Ajouter persistance locale des conversations.
- Ajouter panneau reglages: temperature, top_p, top_k, max/min tokens, repetition penalty, system prompt.
- Ajouter configuration de l'URL backend dans l'interface ou via `.env`.
- Envoyer l'historique complet du chat courant au backend.
- Afficher erreurs de facon claire: backend offline, ngrok invalide, modele non charge, timeout.
- Ajouter etats loading/disabled pendant generation.

Critere de validation:

- L'utilisateur peut creer plusieurs chats.
- Chaque chat garde son contexte.
- Le modele peut repondre a une information donnee plus tot dans la meme conversation, si elle reste dans la limite du contexte.
- Le frontend peut basculer entre backend local et backend Kaggle/ngrok.

Commandes V2:

```powershell
cd "C:\desctop folder\ENIAD\SATAGE_PFE\chamaliya-chat-app\frontend"
npm run dev
```

Dans l'interface, mets l'URL backend de base:

```text
http://127.0.0.1:8000
```

ou l'URL ngrok Kaggle:

```text
https://xxxx.ngrok-free.app
```

Ne mets pas `/api/health` dans le champ URL backend. Le frontend ajoute lui-meme les routes API.

## Workflow Kaggle + ngrok

Le cas cible est:

1. Lancer le backend FastAPI dans Kaggle avec GPU.
2. Charger le modele Hugging Face avec `HF_TOKEN2`.
3. Lancer ngrok pour exposer le port FastAPI.
4. Copier l'URL ngrok dans le frontend.
5. Utiliser l'interface web depuis la machine locale.

Points importants:

- L'URL ngrok change souvent en version gratuite.
- Le frontend doit permettre de changer facilement l'URL backend.
- CORS doit autoriser l'origine du frontend.
- Les logs backend doivent afficher clairement l'URL publique et les endpoints utiles.

## Contraintes Techniques

- Ne pas hardcoder le `model_id` dans plusieurs fichiers.
- Ne pas dupliquer la logique de prompt.
- Ne pas melanger chargement modele et routes API.
- Ne pas stocker les tokens dans le code.
- Ne pas ajouter de fausses reponses pour simuler le modele dans la version finale.
- Ajouter des messages d'erreur pratiques pour deboguer rapidement.
- Garder le code extensible pour ajouter RAG plus tard.

## Prompt De Travail Resume

Construire une application web independante pour discuter avec le modele Hugging Face Chamaliya. Le modele actuel vient du notebook `chamaliya_unsloth_eval_50_requests_complete (1).ipynb` et utilise `ChamalyAI/gemma4-E2B-darija-north-unsloth` avec Unsloth. L'application doit etre composee d'un backend FastAPI deployable localement, sur Kaggle, ou dans le cloud, et d'un frontend separe type ChatGPT. Le backend doit exposer des endpoints de sante, statut modele et chat. Le frontend doit permettre de creer, renommer et supprimer des chats, garder l'historique par conversation, modifier le system prompt et les parametres de generation, puis envoyer le contexte au backend. La configuration doit etre centralisee pour changer plus tard de modele vers Gemma 4 E4B, Gemma 3 ou Qwen sans chercher dans tout le code. Le projet doit etre propre, SOLID, DRY, debuggable, sans TODO ni donnees fake. Le RAG est une evolution future a prendre en compte dans l'architecture, sans l'implementer maintenant.

## Prochaine Etape

Apres validation de ce plan, commencer par V0: structure projet, configuration, backend `/health`, frontend minimal connecte au backend, et documentation de lancement.
