import { useState, useCallback, useEffect } from 'react';
import type { EvalRequest, EvalResult } from '../api/types';
import { runEval, getResults } from '../api/client';

export function useEval() {
  const [results, setResults] = useState<EvalResult[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshResults = useCallback(async () => {
    try {
      const data = await getResults();
      setResults(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch results');
    }
  }, []);

  const runEvaluation = useCallback(
    async (request: EvalRequest) => {
      setLoading(true);
      setError(null);
      try {
        const { eval_id } = await runEval(request);
        await refreshResults();
        return eval_id;
      } catch (err) {
        const message =
          err instanceof Error ? err.message : 'Evaluation failed';
        setError(message);
        throw err;
      } finally {
        setLoading(false);
      }
    },
    [refreshResults]
  );

  useEffect(() => {
    refreshResults();
  }, [refreshResults]);

  return { results, loading, error, runEvaluation, refreshResults };
}
