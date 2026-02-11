import { useState, type FormEvent } from 'react';
import type { EvalRequest, RetrievalConfig, RetrieverType } from '../api/types';
import DatasetSelector from './DatasetSelector';
import ModelSelector from './ModelSelector';
import './EvalForm.css';

const RETRIEVER_TYPES: RetrieverType[] = ['bm25', 'dense', 'hybrid'];

const AVAILABLE_METRICS = [
  'ndcg@10',
  'mrr@10',
  'recall@100',
  'precision@10',
  'map',
];

interface Props {
  onSubmit: (request: EvalRequest) => Promise<void>;
  loading: boolean;
  error: string | null;
}

export default function EvalForm({ onSubmit, loading, error }: Props) {
  const [datasetName, setDatasetName] = useState('');
  const [retrieverType, setRetrieverType] = useState<RetrieverType>('bm25');
  const [embeddingModel, setEmbeddingModel] = useState('sentence-transformers/all-MiniLM-L6-v2');
  const [topK, setTopK] = useState(100);
  const [useReranker, setUseReranker] = useState(false);
  const [rerankerModel, setRerankerModel] = useState('flashrank');
  const [rerankerTopK, setRerankerTopK] = useState(10);
  const [metrics, setMetrics] = useState<string[]>(['ndcg@10', 'mrr@10']);

  const needsModel = retrieverType === 'dense' || retrieverType === 'hybrid';

  function toggleMetric(m: string) {
    setMetrics((prev) =>
      prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m]
    );
  }

  async function handleSubmit(e: FormEvent) {
    e.preventDefault();

    const retrieval_config: RetrievalConfig = {
      retriever_type: retrieverType,
      top_k: topK,
    };

    if (needsModel) {
      retrieval_config.embedding = {
        model_name: embeddingModel,
        batch_size: 64,
      };
    }

    if (useReranker) {
      retrieval_config.rerank = {
        enabled: true,
        model_name: rerankerModel,
        top_k: rerankerTopK,
      };
    }

    await onSubmit({ dataset_name: datasetName, retrieval_config, metrics });
  }

  const canSubmit = datasetName && metrics.length > 0 && (!needsModel || embeddingModel);

  return (
    <form className="eval-form" onSubmit={handleSubmit}>
      <h2>New Evaluation</h2>

      <div className="form-group">
        <DatasetSelector value={datasetName} onChange={setDatasetName} />
      </div>

      <div className="form-group">
        <label htmlFor="retriever-type">Retriever Type</label>
        <select
          id="retriever-type"
          value={retrieverType}
          onChange={(e) => setRetrieverType(e.target.value as RetrieverType)}
        >
          {RETRIEVER_TYPES.map((t) => (
            <option key={t} value={t}>
              {t.toUpperCase()}
            </option>
          ))}
        </select>
      </div>

      {needsModel && (
        <div className="form-group">
          <ModelSelector
            value={embeddingModel}
            onChange={setEmbeddingModel}
            modelType="embedding"
          />
        </div>
      )}

      <div className="form-group">
        <label htmlFor="top-k">Top-K</label>
        <input
          id="top-k"
          type="number"
          min={1}
          max={1000}
          value={topK}
          onChange={(e) => setTopK(Number(e.target.value))}
        />
      </div>

      <div className="form-group">
        <div className="reranker-toggle">
          <input
            id="use-reranker"
            type="checkbox"
            checked={useReranker}
            onChange={(e) => setUseReranker(e.target.checked)}
          />
          <label htmlFor="use-reranker">Add Reranker</label>
        </div>

        {useReranker && (
          <>
            <ModelSelector
              value={rerankerModel}
              onChange={setRerankerModel}
              modelType="reranker"
            />
            <label htmlFor="reranker-top-k" style={{ marginTop: '0.5rem' }}>
              Reranker Top-K
            </label>
            <input
              id="reranker-top-k"
              type="number"
              min={1}
              max={1000}
              value={rerankerTopK}
              onChange={(e) => setRerankerTopK(Number(e.target.value))}
            />
          </>
        )}
      </div>

      <div className="form-group">
        <label>Metrics</label>
        <div className="metrics-group">
          {AVAILABLE_METRICS.map((m) => (
            <label key={m}>
              <input
                type="checkbox"
                checked={metrics.includes(m)}
                onChange={() => toggleMetric(m)}
              />
              {m}
            </label>
          ))}
        </div>
      </div>

      <button
        className="btn-submit"
        type="submit"
        disabled={loading || !canSubmit}
      >
        {loading ? 'Running…' : 'Run Evaluation'}
      </button>

      {error && <p className="error-msg">{error}</p>}
    </form>
  );
}
