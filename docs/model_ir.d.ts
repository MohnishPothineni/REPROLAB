// Shared TypeScript contract matching backend/reprolab/schemas/model_ir.py (v1.0.0)

export type DomainType =
  | "epidemiology"
  | "pharmacokinetics"
  | "ecology"
  | "physics"
  | "biology"
  | "other";

export type SolverType = "RK45" | "Radau" | "BDF";
export type IssueSeverity = "error" | "warning" | "info";

export interface PaperMetadata {
  title: string;
  authors: string[];
  source_id?: string | null;
  domain: DomainType;
  abstract_summary?: string | null;
}

export interface StateVariable {
  symbol: string;
  name: string;
  initial_value: number | null;
  initial_value_missing?: boolean;
  unit?: string | null;
  description?: string | null;
}

export interface ParameterSpec {
  symbol: string;
  name: string;
  value: number | null;
  value_missing?: boolean;
  unit?: string | null;
  min_value?: number | null;
  max_value?: number | null;
  description?: string | null;
  source_quote?: string | null;
}

export interface EquationSpec {
  target_variable: string;
  rhs_latex: string;
  rhs_sympy?: string | null;
  source_quote?: string | null;
}

export interface FigureSpec {
  figure_id: string;
  label: string;
  caption: string;
  page_number: number;
  x_label?: string | null;
  y_label?: string | null;
  x_bounds?: [number, number] | null;
  y_bounds?: [number, number] | null;
  plotted_variables: string[];
  image_path?: string | null;
  image_base64?: string | null;
}

export interface ExtractionMetadata {
  extractor: string;
  model_name?: string | null;
  confidence: number;
  notes: string[];
}

export interface ModelIR {
  schema_version: string;
  paper: PaperMetadata;
  time_variable: string;
  time_unit?: string | null;
  time_span: [number, number];
  state_variables: StateVariable[];
  parameters: ParameterSpec[];
  equations: EquationSpec[];
  target_figure?: FigureSpec | null;
  assumptions: string[];
  extraction_metadata: ExtractionMetadata;
}

export interface ValidationIssue {
  severity: IssueSeverity;
  code: string;
  message: string;
  symbol?: string | null;
  suggestion?: string | null;
}

export interface ConservationLaw {
  expression: string;
  variables: string[];
  initial_total?: number | null;
}

export interface ValidationReport {
  is_valid: boolean;
  is_simulatable: boolean;
  canonical_equations: Record<string, string>;
  canonical_latex: Record<string, string>;
  jacobian_symbolic: string[][];
  conservation_laws: ConservationLaw[];
  missing_parameters: string[];
  missing_initial_conditions: string[];
  recommended_solver: SolverType;
  issues: ValidationIssue[];
}

export interface ExtractedFigure {
  figure_id: string;
  page_number: number;
  caption: string;
  width: number;
  height: number;
  bbox: [number, number, number, number];
  source_type: "raster" | "vector_crop";
  image_path?: string | null;
  image_base64?: string | null;
}

export interface ExtractionResponse {
  session_id: string;
  model_ir: ModelIR;
  figures: ExtractedFigure[];
  validation: ValidationReport;
  raw_text_preview: string;
}

export interface PreviewSimulationRequest {
  model_ir: ModelIR;
  parameter_overrides?: Record<string, number>;
  initial_overrides?: Record<string, number>;
  num_points?: number;
  method?: "auto" | SolverType;
}

export interface PreviewSimulationResponse {
  t: number[];
  series: Record<string, number[]>;
  summary: Record<string, { min: number; max: number; final: number; peak_time: number }>;
  solver_used: string;
  success: boolean;
  message?: string | null;
  conservation_drift: Record<string, number>;
}

export interface NotebookExportRequest {
  model_ir: ModelIR;
  parameter_overrides?: Record<string, number>;
  initial_overrides?: Record<string, number>;
  replication_metrics?: Record<string, number> | null;
  include_counterfactual_cell?: boolean;
}

export interface BenchmarkSummary {
  id: string;
  title: string;
  domain: DomainType;
  time_unit?: string | null;
  time_span: [number, number];
  state_variables: string[];
  parameter_count: number;
  summary?: string | null;
  has_intentional_unit_mismatch: boolean;
}
