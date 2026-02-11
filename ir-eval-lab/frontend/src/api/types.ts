// Matches backend Pydantic schemas (backend/app/models/schemas.py)

export type RetrieverType = 'bm25' | 'dense' | 'hybrid';

export type ChunkingStrategy = 'fixed' | 'sentence' | 'recursive' | 'sliding_window';

export interface EmbeddingConfig {
  model_name: string;
  batch_size: number;
}

export interface RerankConfig {
  enabled: boolean;
  model_name: string;
  top_k: number;
}

export interface RetrievalConfig {
  retriever_type: RetrieverType;
  model_name?: string | null;
  top_k: number;
  embedding?: EmbeddingConfig;
  rerank?: RerankConfig;
  chunking_strategy?: ChunkingStrategy | null;
  chunk_size?: number;
  chunk_overlap?: number;
  rrf_k?: number;
}

export interface EvalRequest {
  dataset_name: string;
  retrieval_config: RetrievalConfig;
  metrics: string[];
  description?: string;
}

export interface MetricResult {
  metric_name: string;
  value: number;
  per_query?: Record<string, number> | null;
}

export interface EvalResult {
  eval_id: string;
  dataset_name: string;
  retrieval_config: RetrievalConfig;
  metrics: MetricResult[];
  status: string;
  error?: string | null;
  metadata?: Record<string, any>;
}

/** Returned from POST /api/eval/run */
export interface EvalSubmitResponse {
  eval_id: string;
  status: string;
}

export interface HPCStatus {
  connected: boolean;
  worker_url: string;
  gpu_available: boolean;
  models_loaded: string[];
  error?: string | null;
}

export interface ModelInfo {
  name: string;
  type: string;
  location: string;
  dimension: number | null;
  gpu_memory_gb: number;
  notes: string;
}

export interface DatasetInfo {
  name: string;
  num_queries: number | null;
  num_documents: number | null;
  description: string;
}
