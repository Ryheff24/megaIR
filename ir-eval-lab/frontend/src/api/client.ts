import axios from 'axios';
import type {
  EvalRequest,
  EvalResult,
  EvalSubmitResponse,
  HPCStatus,
  ModelInfo,
  DatasetInfo,
} from './types';

const api = axios.create({
  baseURL: '/api',
  headers: { 'Content-Type': 'application/json' },
});

export async function getHealth(): Promise<{ status: string }> {
  const { data } = await api.get('/health');
  return data;
}

export async function getHPCStatus(): Promise<HPCStatus> {
  const { data } = await api.get('/hpc/status');
  return data;
}

export async function getModels(): Promise<ModelInfo[]> {
  const { data } = await api.get('/models');
  return data;
}

export async function getDatasets(): Promise<DatasetInfo[]> {
  const { data } = await api.get('/datasets');
  return data;
}

export async function runEval(request: EvalRequest): Promise<EvalSubmitResponse> {
  const { data } = await api.post('/eval/run', request);
  return data;
}

export async function getResults(): Promise<EvalResult[]> {
  const { data } = await api.get('/eval/results');
  return data;
}

export async function getResult(id: string): Promise<EvalResult> {
  const { data } = await api.get(`/eval/results/${id}`);
  return data;
}
