import { useEffect, useState } from 'react';
import type { ModelInfo } from '../api/types';
import { getModels } from '../api/client';

interface Props {
  value: string;
  onChange: (model: string) => void;
  /** Filter by model_type: 'embedding' or 'reranker' */
  modelType?: string;
}

export default function ModelSelector({ value, onChange, modelType }: Props) {
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getModels()
      .then(setModels)
      .catch(() => setModels([]))
      .finally(() => setLoading(false));
  }, []);

  const filtered = modelType
    ? models.filter((m) => m.model_type === modelType)
    : models;

  const grouped = filtered.reduce<Record<string, ModelInfo[]>>((acc, m) => {
    const key = m.location;
    if (!acc[key]) acc[key] = [];
    acc[key].push(m);
    return acc;
  }, {});

  return (
    <div className="selector">
      <label htmlFor="model-select">Model</label>
      <select
        id="model-select"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={loading}
      >
        <option value="">-- Select model --</option>
        {Object.entries(grouped).map(([location, items]) => (
          <optgroup key={location} label={location.toUpperCase()}>
            {items.map((m) => (
              <option key={m.hf_id} value={m.hf_id}>
                {m.hf_id}
                {m.dimension ? ` (dim=${m.dimension})` : ''}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
    </div>
  );
}
