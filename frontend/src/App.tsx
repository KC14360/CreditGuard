import { useCallback, useEffect, useState } from "react";
import { fetchHealth, type HealthResponse } from "./api/health";
import { WorkstationShell } from "./components/layout/WorkstationShell";
import type { NavSection } from "./types/navigation";
import { InvestigationsView } from "./views/InvestigationsView";
import { MethodologyView } from "./views/MethodologyView";
import { ModelIntelligenceView } from "./views/ModelIntelligenceView";
import { OverviewView } from "./views/OverviewView";
import { TransactionsView } from "./views/TransactionsView";

export default function App() {
  const [activeSection, setActiveSection] = useState<NavSection>("overview");
  const [globalSearch, setGlobalSearch] = useState("");
  const [submittedSearch, setSubmittedSearch] = useState("");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);

  const loadHealth = useCallback((signal?: AbortSignal) => {
    setHealthLoading(true);
    setHealthError(null);

    fetchHealth(signal)
      .then((data) => {
        setHealth(data);
        setHealthLoading(false);
      })
      .catch((err: unknown) => {
        if (signal?.aborted) {
          return;
        }
        setHealth(null);
        setHealthError(
          err instanceof Error ? err.message : "Unable to reach the CreditGuard backend API."
        );
        setHealthLoading(false);
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    loadHealth(controller.signal);
    return () => controller.abort();
  }, [loadHealth]);

  const handleGlobalSearchSubmit = (value: string) => {
    setSubmittedSearch(value);
    setActiveSection("transactions");
  };

  return (
    <WorkstationShell
      activeSection={activeSection}
      onSelectSection={setActiveSection}
      globalSearch={globalSearch}
      onGlobalSearchChange={setGlobalSearch}
      onGlobalSearchSubmit={handleGlobalSearchSubmit}
      health={health}
      healthLoading={healthLoading}
      healthError={healthError}
      onRetryHealth={() => loadHealth()}
    >
      {activeSection === "overview" && (
        <OverviewView
          health={health}
          healthLoading={healthLoading}
          healthError={healthError}
          onNavigate={setActiveSection}
        />
      )}

      {activeSection === "transactions" && (
        <TransactionsView
          key={submittedSearch}
          initialSearch={submittedSearch}
          health={health}
        />
      )}

      {activeSection === "investigations" && <InvestigationsView />}

      {activeSection === "model-intelligence" && (
        <ModelIntelligenceView health={health} healthLoading={healthLoading} />
      )}

      {activeSection === "methodology" && <MethodologyView />}
    </WorkstationShell>
  );
}
