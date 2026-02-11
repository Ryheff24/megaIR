import { useState, useEffect, useCallback } from 'react';
import type { HPCStatus } from '../api/types';
import { getHPCStatus } from '../api/client';

const POLL_INTERVAL_MS = 30_000;

export function useHPCStatus() {
  const [status, setStatus] = useState<HPCStatus>({
    connected: false,
    worker_url: '',
    gpu_available: false,
    models_loaded: [],
  });
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const data = await getHPCStatus();
      setStatus(data);
      setError(null);
    } catch (err) {
      setStatus((prev) => ({ ...prev, connected: false }));
      setError(err instanceof Error ? err.message : 'Failed to fetch HPC status');
    }
  }, []);

  useEffect(() => {
    refresh();
    const id = setInterval(refresh, POLL_INTERVAL_MS);
    return () => clearInterval(id);
  }, [refresh]);

  return { status, error, refresh };
}
