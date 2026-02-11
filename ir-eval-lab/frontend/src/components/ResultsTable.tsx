import { useState } from 'react';
import type { EvalResult, MetricResult } from '../api/types';
import './ResultsTable.css';

interface Props {
  results: EvalResult[];
}

type SortKey = 'dataset_name' | 'status' | string;

/** Convert MetricResult[] to a name→value map for display. */
function metricsMap(metrics: MetricResult[]): Record<string, number> {
  const map: Record<string, number> = {};
  for (const m of metrics) {
    map[m.metric_name] = m.value;
  }
  return map;
}

export default function ResultsTable({ results }: Props) {
  const [sortKey, setSortKey] = useState<SortKey>('dataset_name');
  const [sortAsc, setSortAsc] = useState(false);
  const [expandedId, setExpandedId] = useState<string | null>(null);

  // Collect all metric keys across results
  const metricKeys = Array.from(
    new Set(results.flatMap((r) => r.metrics.map((m) => m.metric_name)))
  );

  function handleSort(key: SortKey) {
    if (sortKey === key) {
      setSortAsc((prev) => !prev);
    } else {
      setSortKey(key);
      setSortAsc(false);
    }
  }

  const sorted = [...results].sort((a, b) => {
    let cmp = 0;
    if (sortKey === 'dataset_name') {
      cmp = a.dataset_name.localeCompare(b.dataset_name);
    } else if (sortKey === 'status') {
      cmp = a.status.localeCompare(b.status);
    } else {
      const mapA = metricsMap(a.metrics);
      const mapB = metricsMap(b.metrics);
      const va = mapA[sortKey] ?? -Infinity;
      const vb = mapB[sortKey] ?? -Infinity;
      cmp = va - vb;
    }
    return sortAsc ? cmp : -cmp;
  });

  function arrow(key: string) {
    if (sortKey !== key) return null;
    return <span className="sort-arrow">{sortAsc ? '▲' : '▼'}</span>;
  }

  return (
    <div className="results-table-wrapper">
      <h2>Results</h2>
      {results.length === 0 ? (
        <p className="empty-state">No evaluation results yet. Run one!</p>
      ) : (
        <table className="results-table">
          <thead>
            <tr>
              <th onClick={() => handleSort('dataset_name')}>
                Dataset {arrow('dataset_name')}
              </th>
              <th>Retriever</th>
              <th>Reranker</th>
              {metricKeys.map((k) => (
                <th key={k} onClick={() => handleSort(k)}>
                  {k} {arrow(k)}
                </th>
              ))}
              <th onClick={() => handleSort('status')}>
                Status {arrow('status')}
              </th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((r) => {
              const mMap = metricsMap(r.metrics);
              const rerankerLabel =
                r.retrieval_config.rerank?.enabled
                  ? r.retrieval_config.rerank.model_name
                  : '—';
              return (
                <>
                  <tr
                    key={r.eval_id}
                    onClick={() =>
                      setExpandedId(expandedId === r.eval_id ? null : r.eval_id)
                    }
                    style={{ cursor: 'pointer' }}
                  >
                    <td>{r.dataset_name}</td>
                    <td>
                      {r.retrieval_config.retriever_type.toUpperCase()}
                      {r.retrieval_config.embedding
                        ? ` / ${r.retrieval_config.embedding.model_name}`
                        : ''}
                    </td>
                    <td>{rerankerLabel}</td>
                    {metricKeys.map((k) => (
                      <td key={k} className="metric-val">
                        {mMap[k] !== undefined ? mMap[k].toFixed(4) : '—'}
                      </td>
                    ))}
                    <td>{r.status}</td>
                  </tr>
                  {expandedId === r.eval_id && (
                    <tr key={`${r.eval_id}-detail`} className="detail-row">
                      <td colSpan={4 + metricKeys.length}>
                        <dl className="detail-card">
                          <dt>ID</dt>
                          <dd>{r.eval_id}</dd>
                          <dt>Top-K</dt>
                          <dd>{r.retrieval_config.top_k}</dd>
                          {r.retrieval_config.rerank?.enabled && (
                            <>
                              <dt>Reranker Top-K</dt>
                              <dd>{r.retrieval_config.rerank.top_k}</dd>
                            </>
                          )}
                          {r.error && (
                            <>
                              <dt>Error</dt>
                              <dd className="error-msg">{r.error}</dd>
                            </>
                          )}
                        </dl>
                      </td>
                    </tr>
                  )}
                </>
              );
            })}
          </tbody>
        </table>
      )}
    </div>
  );
}
