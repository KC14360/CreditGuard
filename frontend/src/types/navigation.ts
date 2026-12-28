export type NavSection =
  | "overview"
  | "transactions"
  | "investigations"
  | "model-intelligence"
  | "methodology";

export interface NavItem {
  id: NavSection;
  label: string;
  shortLabel: string;
  description: string;
}

export const NAV_ITEMS: NavItem[] = [
  {
    id: "overview",
    label: "Overview",
    shortLabel: "Overview",
    description: "Risk operations summary, activity frames, queue, and runtime status",
  },
  {
    id: "transactions",
    label: "Transactions",
    shortLabel: "Transactions",
    description: "Paginated ledger search across the untouched chronological test split",
  },
  {
    id: "investigations",
    label: "Investigations",
    shortLabel: "Investigations",
    description: "Individual transaction dossier, signal decomposition, and analyst review",
  },
  {
    id: "model-intelligence",
    label: "Model Intelligence",
    shortLabel: "Models",
    description: "Leakage-safe evaluation metrics, confusion matrix, and scoring policy",
  },
  {
    id: "methodology",
    label: "Methodology",
    shortLabel: "Methodology",
    description: "Data contract, PCA limitations, terminology rules, and POC boundaries",
  },
];
