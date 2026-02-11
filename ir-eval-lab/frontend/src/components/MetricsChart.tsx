import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
  ResponsiveContainer,
} from 'recharts';
import type { EvalResult } from '../api/types';

interface Props {
  results: EvalResult[];
}

const COLORS = ['#4a6cf7', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c'];

export default function MetricsChart({ results }: Props) {
  if (results.length === 0) return null;

  // Collect all metric keys
  const metricKeys = Array.from(
    new Set(results.flatMap((r) => r.metrics.map((m) => m.metric_name)))
  );

  // Build chart data: one bar group per result
  const data = results.map((r) => {
    const retrieverLabel = r.retrieval_config.retriever_type.toUpperCase();
    const modelLabel = r.retrieval_config.embedding
      ? `/${r.retrieval_config.embedding.model_name.split('/').pop()}`
      : '';
    const rerankerLabel =
      r.retrieval_config.rerank?.enabled
        ? `+${r.retrieval_config.rerank.model_name.split('/').pop()}`
        : '';

    const entry: Record<string, string | number> = {
      name: `${retrieverLabel}${modelLabel}${rerankerLabel}`,
    };
    for (const m of r.metrics) {
      entry[m.metric_name] = m.value;
    }
    return entry;
  });

  return (
    <div
      style={{
        background: '#fff',
        borderRadius: 8,
        padding: '1.5rem',
        boxShadow: '0 1px 3px rgba(0,0,0,0.12)',
      }}
    >
      <h2 style={{ margin: '0 0 1rem', fontSize: '1.25rem', color: '#1a1a2e' }}>
        Metrics Comparison
      </h2>
      <ResponsiveContainer width="100%" height={320}>
        <BarChart data={data} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#eee" />
          <XAxis
            dataKey="name"
            tick={{ fontSize: 11 }}
            interval={0}
            angle={-20}
            textAnchor="end"
            height={60}
          />
          <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
          <Tooltip />
          <Legend />
          {metricKeys.map((k, i) => (
            <Bar
              key={k}
              dataKey={k}
              fill={COLORS[i % COLORS.length]}
              radius={[3, 3, 0, 0]}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
