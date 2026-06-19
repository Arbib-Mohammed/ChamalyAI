export type HealthResponse = {
  status: string;
  app_name: string;
  environment: string;
  model_id: string;
  model_backend: string;
};

export type ModelStatusResponse = {
  loaded: boolean;
  model_id: string;
  model_backend: string;
  device: string;
  message: string;
};
