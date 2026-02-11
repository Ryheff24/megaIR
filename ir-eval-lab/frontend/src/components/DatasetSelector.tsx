import { useEffect, useState } from 'react';
import type { DatasetInfo } from '../api/types';
import { getDatasets } from '../api/client';

interface Props {
  value: string;
  onChange: (dataset: string) => void;
}

export default function DatasetSelector({ value, onChange }: Props) {
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getDatasets()
      .then(setDatasets)
      .catch(() => setDatasets([]))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="selector">
      <label htmlFor="dataset-select">Dataset</label>
      <select
        id="dataset-select"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={loading}
      >
        <option value="">-- Select dataset --</option>
        {datasets.map((ds) => (
          <option key={ds.name} value={ds.name}>
            {ds.name} ({ds.num_queries} queries, {ds.num_docs} docs)
          </option>
        ))}
      </select>
    </div>
  );
}
