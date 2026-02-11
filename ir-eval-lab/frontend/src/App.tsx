import { useEval } from './hooks/useEval';
import { useHPCStatus } from './hooks/useHPCStatus';
import EvalForm from './components/EvalForm';
import ResultsTable from './components/ResultsTable';
import HPCStatus from './components/HPCStatus';
import MetricsChart from './components/MetricsChart';
import type { EvalRequest } from './api/types';
import './App.css';

export default function App() {
  const { results, loading, error, runEvaluation } = useEval();
  const { status } = useHPCStatus();

  async function handleSubmit(request: EvalRequest) {
    await runEvaluation(request);
  }

  return (
    <>
      <header className="app-header">
        <h1>IR Evaluation Lab</h1>
        <span className="subtitle">Interactive retrieval evaluation</span>
      </header>

      <main className="app-main">
        <HPCStatus status={status} />

        <div className="app-layout">
          <EvalForm onSubmit={handleSubmit} loading={loading} error={error} />
          <ResultsTable results={results} />
        </div>

        <MetricsChart results={results} />
      </main>
    </>
  );
}
