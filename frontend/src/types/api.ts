export type HealthResponse = {
  status: string;
  app_name: string;
  environment: string;
  model_id: string;
  model_backend: string;
};

export type ModelStatusResponse = {
  loaded: boolean;
  base_model_id: string;
  active_adapter_key: string;
  active_adapter_label: string;
  model_backend: string;
  device: string;
  message: string;
  details?: Record<string, string | number | boolean | null>;
};

export type ModelLoadResponse = {
  loaded: boolean;
  base_model_id: string;
  active_adapter_key: string;
  active_adapter_label: string;
  message: string;
  load_seconds: number | null;
};

export type ModelLoadRequest = {
  adapter_key?: string | null;
};

export type ChatRole = "user" | "assistant" | "system";

export type ChatMessagePayload = {
  role: ChatRole;
  content: string;
};

export type GenerationSettings = {
  temperature: number;
  top_p: number;
  top_k: number;
  max_new_tokens: number;
  min_new_tokens: number;
  repetition_penalty: number;
  do_sample: boolean;
};

export type ChatRequest = {
  request_id: string;
  message: string;
  history: ChatMessagePayload[];
  system_prompt: string | null;
  generation: GenerationSettings;
};

export type ChatResponse = {
  answer: string;
  model_id: string;
  generation_seconds: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  cancelled: boolean;
};

export type CancelChatResponse = {
  request_id: string;
  cancelled: boolean;
  message: string;
};
