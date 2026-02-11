import type { HPCStatus as HPCStatusType } from '../api/types';
import './HPCStatus.css';

interface Props {
  status: HPCStatusType;
}

export default function HPCStatus({ status }: Props) {
  const indicator = status.connected ? 'ok' : 'disconnected';

  return (
    <div className="hpc-status-card">
      <div className="status-indicator">
        <span className={`status-dot ${indicator}`} />
        HPC: {status.connected ? 'CONNECTED' : 'DISCONNECTED'}
        {status.gpu_available && ' (GPU)'}
      </div>

      {status.worker_url && (
        <div className="worker-url">Worker: {status.worker_url}</div>
      )}

      {status.models_loaded.length > 0 && (
        <div className="loaded-models">
          Models:{' '}
          {status.models_loaded.map((m) => (
            <span key={m} className="model-tag">
              {m.split('/').pop()}
            </span>
          ))}
        </div>
      )}

      {status.error && (
        <div className="error-msg">Error: {status.error}</div>
      )}
    </div>
  );
}
