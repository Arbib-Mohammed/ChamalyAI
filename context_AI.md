# Context AI - ChamalyAI

Ce document sert de contexte technique pour les futurs travaux IA sur le projet. Il explique l'etat courant, les choix d'architecture, les points a ne pas casser, et comment ajouter plus tard un systeme RAG avec ChromaDB sans entrer en conflit avec le chat, les adapters LoRA, ou le mode evaluation.

## Objectif Du Projet

ChamalyAI est une application web pour tester, comparer et utiliser des adapters LoRA Darija/Nord Marocain sur Gemma 4.

Le projet doit permettre:

- tester le base model seul;
- tester l'adapter final;
- tester les checkpoints par epoch;
- comparer les reponses en mode evaluation notebook;
- utiliser le modele en mode chat avec historique;
- garder une architecture extensible vers RAG.

## Stack Actuelle

Backend:

- FastAPI
- Pydantic
- Unsloth
- PEFT
- Hugging Face Hub
- pyngrok pour Kaggle

Frontend:

- Next.js App Router
- React Client Component
- localStorage pour les conversations
- lucide-react pour les icones

Modele:

- Base model par defaut: `google/gemma-4-E2B-it`
- Adapter final par defaut: `ChamalyAI/gemma4-E2B-darija-north-unsloth`
- Epoch adapters par defaut: `arbib/darija-gemma-checkpoints`

## Branches Importantes

Historique recent:

```text
feature/base-model-adapter-switching
feature/nextjs-frontend
feature/notebook-evaluation-mode
feature/configurable-inference-controls
```

La branche la plus avancee actuellement est:

```text
feature/configurable-inference-controls
```

## Backend - Architecture

Routes:

```text
GET  /api/health
GET  /api/model/status
POST /api/model/load
POST /api/chat
POST /api/chat/cancel/{request_id}
```

Fichiers importants:

```text
backend/app/main.py
backend/app/core/config.py
backend/app/core/inference_controls.json
backend/app/core/inference_controls.py
backend/app/services/model_loader.py
backend/app/services/generation_service.py
backend/app/services/prompt_builder.py
backend/app/schemas/chat.py
backend/app/schemas/model.py
```

## Logique Modele

Le backend charge un seul base model en memoire GPU:

```text
BASE_MODEL_ID=google/gemma-4-E2B-it
```

Puis il charge/active des adapters LoRA:

```text
base      -> base model sans adapter
final     -> FINAL_ADAPTER_ID
epoch-01  -> EPOCH_ADAPTER_REPO_ID / epoch-checkpoints/epoch-01
epoch-02  -> EPOCH_ADAPTER_REPO_ID / epoch-checkpoints/epoch-02
epoch-03  -> EPOCH_ADAPTER_REPO_ID / epoch-checkpoints/epoch-03
```

Le frontend selectionne un `adapter_key`. Le backend active l'adapter correspondant avec PEFT sans recharger le base model si possible.

Important:

- Ne pas charger E2B et E4B dans le meme processus.
- Pour passer E2B vers E4B, changer les variables d'environnement et redemarrer le backend.
- Ne pas confondre modele complet et adapter LoRA.

## Mode Evaluation Vs Mode Chat

Frontend Settings contient `Evaluation mode`.

Evaluation mode ON par defaut:

```json
{
  "history": [],
  "system_prompt": null
}
```

Ce mode imite les notebooks d'evaluation: seul le prompt courant est envoye.

Evaluation mode OFF:

```json
{
  "history": "messages precedents",
  "system_prompt": "system prompt UI"
}
```

Ce mode est le vrai mode chat avec memoire.

## Controle Inference

Le fichier:

```text
backend/app/core/inference_controls.json
```

controle:

- generation sampling;
- max tokens dynamique;
- hard stop token strings;
- soft stop token strings;
- stop repetition;
- nettoyage textuel;
- tokenisation compatible Gemma 4.

Le backend relit ce JSON a chaque requete chat.

Bonnes pratiques:

- privilegier les tokens structurels comme stop fort;
- eviter de couper sur des mots naturels darija comme `واخا`, `ياك`, `إيه`;
- mettre les mots parasites techniques dans soft stops;
- tester chaque changement sur les memes prompts.

## Frontend - Architecture

Fichiers:

```text
frontend/app/layout.tsx
frontend/app/page.tsx
frontend/src/components/ChatApp.tsx
frontend/src/services/api.ts
frontend/src/types/api.ts
frontend/src/styles.css
```

Le composant principal est un Client Component Next.js:

```tsx
"use client";
```

Pourquoi:

- utilise `localStorage`;
- utilise `useState`;
- utilise `useEffect`;
- appelle directement le backend depuis le navigateur.

## Variables D'Environnement

Backend:

```env
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173
BASE_MODEL_ID=google/gemma-4-E2B-it
FINAL_ADAPTER_ID=ChamalyAI/gemma4-E2B-darija-north-unsloth
EPOCH_ADAPTER_REPO_ID=arbib/darija-gemma-checkpoints
HF_TOKEN_ENV=HF_TOKEN2
INFERENCE_CONTROLS_PATH=
```

Frontend:

```env
NEXT_PUBLIC_BACKEND_URL=http://localhost:8000
```

Kaggle doit definir:

```python
os.environ["HF_TOKEN2"] = user_secrets.get_secret("HF_TOKEN2")
os.environ["NGROK_AUTHTOKEN"] = user_secrets.get_secret("NGROK_AUTHTOKEN")
```

## Ajouter RAG Avec ChromaDB Sans Conflit

Le RAG ne doit pas etre melange directement dans:

```text
model_loader.py
generation_service.py
prompt_builder.py
```

Ces fichiers ont deja des responsabilites claires:

- `model_loader.py`: charger modele/adapters et generer;
- `generation_service.py`: orchestrer la generation chat;
- `prompt_builder.py`: construire les messages;
- `inference_controls.json`: config inference.

### Structure Recommandee RAG

Ajouter des modules separes:

```text
backend/app/rag/
  __init__.py
  config.py
  document_loader.py
  chunker.py
  embeddings.py
  vector_store.py
  retrieval_service.py
  rag_prompt.py

backend/app/api/routes/rag.py
backend/app/schemas/rag.py
```

### Services RAG

`document_loader.py`

- lire PDF, TXT, Markdown, DOCX plus tard;
- retourner des documents bruts avec metadata.

`chunker.py`

- decouper les documents;
- garder `source`, `page`, `chunk_index`;
- eviter de perdre les references.

`embeddings.py`

- isoler le modele embedding;
- permettre changement futur de provider.

`vector_store.py`

- encapsuler ChromaDB;
- ne pas appeler Chroma directement depuis les routes.

`retrieval_service.py`

- recevoir une query;
- chercher les chunks pertinents;
- retourner une liste de contexts.

`rag_prompt.py`

- transformer les chunks retrouves en contexte lisible pour le modele;
- garder une separation claire entre:
  - question utilisateur;
  - contexte RAG;
  - system prompt.

### Endpoints RAG Proposes

```text
POST /api/rag/collections
POST /api/rag/documents
GET  /api/rag/collections
POST /api/rag/search
DELETE /api/rag/collections/{collection_name}
```

Plus tard, pour le chat:

```json
{
  "message": "...",
  "history": [],
  "system_prompt": null,
  "generation": {},
  "rag": {
    "enabled": true,
    "collection": "darija_docs",
    "top_k": 4
  }
}
```

### Modification Chat Minimale

Ne pas casser `ChatRequest` existant brutalement. Ajouter un champ optionnel:

```python
class RagOptions(BaseModel):
    enabled: bool = False
    collection: str | None = None
    top_k: int = 4

class ChatRequest(BaseModel):
    ...
    rag: RagOptions | None = None
```

Dans `GenerationService`:

```text
1. construire messages de base;
2. si rag.enabled:
   - appeler RetrievalService;
   - injecter contexte via RagPromptBuilder;
3. appeler ModelManager.generate().
```

### Injection Prompt RAG

Format recommande:

```text
Contexte trouve dans les documents:

[Source: file.pdf, page 2]
...

Question utilisateur:
...
```

Ne pas injecter le RAG comme historique assistant. Le contexte RAG doit etre un bloc separe, idealement dans system ou dans le premier user message selon le chat template.

### ChromaDB

Dependances possibles:

```text
chromadb
sentence-transformers
```

Attention Kaggle/GPU:

- ChromaDB peut etre CPU;
- embeddings peuvent etre CPU ou GPU selon modele;
- eviter de charger un gros embedding model en meme temps que Gemma 4 si VRAM limitee;
- preferer embeddings CPU au debut.

Config proposee:

```env
RAG_ENABLED=false
CHROMA_PERSIST_DIR=/kaggle/working/chroma
RAG_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
RAG_TOP_K=4
```

### Eviter Les Conflits

Regles:

- ne pas mettre ChromaDB dans `model_loader.py`;
- ne pas changer les stop tokens pour RAG;
- ne pas melanger adapters LoRA et retrieval;
- garder RAG optionnel;
- garder Evaluation mode sans RAG par defaut;
- tester RAG seulement en Chat mode au debut;
- ajouter logs separes `chamaliya.rag`.

### Plan D'Implementation RAG

1. Ajouter config RAG.
2. Ajouter schemas RAG.
3. Ajouter service ChromaDB minimal.
4. Ajouter endpoint upload/indexation document.
5. Ajouter endpoint search.
6. Ajouter `rag` optionnel dans `ChatRequest`.
7. Ajouter injection contexte dans `GenerationService`.
8. Ajouter UI frontend:
   - toggle RAG;
   - collection;
   - top_k;
   - panneau sources recuperees.
9. Ajouter tests API sur retrieval sans modele.
10. Tester chat RAG avec backend deja charge.

## Points A Surveiller

- CORS doit inclure `http://localhost:3000`.
- Le backend Kaggle doit etre redemarre apres changement E2B/E4B.
- `inference_controls.json` peut changer sans reload modele.
- Evaluation mode ne doit pas envoyer l'historique.
- Chat mode peut envoyer l'historique et system prompt.
- Les notebooks non suivis ne doivent pas etre commits sans decision explicite.
