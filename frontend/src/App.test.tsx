import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "./App";

const HEALTH_PAYLOAD = {
  service: "creditguard",
  status: "ok",
  version: "0.1.0",
  environment: "test",
  timestamp: "2026-12-28T00:00:00Z",
  dataset_present: false,
  dataset_path: "data/raw/creditcard.csv",
  database_present: false,
  active_model_loaded: false,
  disclaimer: "Independent POC.",
};

function mockHealthyResponse() {
  vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
    new Response(JSON.stringify(HEALTH_PAYLOAD), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    })
  );
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("CreditGuard Risk Intelligence Workstation", () => {
  it("renders live backend health status in the shell and Overview without fabricated stats", async () => {
    mockHealthyResponse();
    render(<App />);

    expect(screen.getByText("Risk Operations Overview")).toBeVisible();
    await waitFor(() => {
      expect(screen.getByText("v0.1.0")).toBeVisible();
    });
    expect(screen.getByText("ULB Missing")).toBeVisible();
    expect(screen.getByText("Missing creditcard.csv")).toBeVisible();
    expect(screen.getByText("Investigation queue is empty")).toBeVisible();
  });

  it("shows explicit error banner when backend API is unavailable", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(new Error("Network offline"));
    render(<App />);

    await waitFor(() => {
      expect(screen.getByRole("alert")).toBeVisible();
    });
    expect(screen.getByText(/Backend API unavailable/i)).toBeVisible();
    expect(screen.getByText("Network offline")).toBeVisible();
  });

  it("navigates across all five workstation sections", async () => {
    mockHealthyResponse();
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: "Transactions" }));
    expect(screen.getByText("Transaction Ledger")).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: "Investigations" }));
    expect(screen.getByText("Transaction Investigation Dossier")).toBeVisible();
    expect(screen.getByText("Model Signal Decomposition")).toBeVisible();
    expect(screen.getByText(/NOT a probability/i)).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: "Model Intelligence" }));
    expect(screen.getByText("Model Intelligence & Evaluation")).toBeVisible();
    expect(screen.getByText("Confusion Matrix (Test Split)")).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: "Methodology" }));
    expect(screen.getByText("Methodology & Governance")).toBeVisible();
    expect(screen.getByText("ULB Benchmark Data Contract")).toBeVisible();
  });

  it("routes global search submissions to Transactions with the entered query", async () => {
    mockHealthyResponse();
    render(<App />);

    const searchInput = screen.getByLabelText("Global transaction search");
    fireEvent.change(searchInput, { target: { value: "TX-1042" } });
    fireEvent.submit(searchInput.closest("form")!);

    await waitFor(() => {
      expect(screen.getByText("Transaction Ledger")).toBeVisible();
    });
    expect(screen.getByText(/No ledger records match "TX-1042"/i)).toBeVisible();
  });
});
