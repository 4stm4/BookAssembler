export type Split = 'train' | 'valid' | 'test';
export type TaskType = 'explain' | 'distinguish' | 'apply_rule' | 'example_counterexample' | 'insufficient_information';

export interface SourceSelection {
  document_id: string;
  section_ids: string[];
  first_page: number | null;
  last_page: number | null;
}

export interface DatasetConfig {
  sources: SourceSelection[];
  objective: string;
  task_types: TaskType[];
  language: 'ru' | 'en';
  profile: 'negation-evidence-v1' | null;
  model: string;
  seed: number;
  split_sizes: Record<Split, number>;
  material_limit: number;
  candidates_per_unit: number;
  temperature: number;
  max_tokens: number;
}

export interface Dataset {
  id: string;
  created_at: string;
  task_id: string | null;
  status: string;
  stage: string;
  config: DatasetConfig;
  counts: Record<string, number>;
  accepted_by_split: Record<Split, number>;
  done: number;
  total: number;
  error: string | null;
  warnings: string[];
  failed_units: number;
  duplicate_count: number;
  exports: { id: string }[];
  semantic_exports: { dataset_version: string; sha256: string }[];
}

export interface Example {
  example_id: string;
  split: Split;
  group_id: string;
  review_status: string;
  task_type: TaskType;
  input?: string;
  target?: string;
  unit?: { concept: string; applicability: string; common_errors: string[] };
  source_refs?: { krm_id: string; title: string; section: string[]; pdf_page: number | null;
    printed_page: string | null; anchor: string; document_id: string }[];
  generation_metadata?: { method: string; model: string | null; usage: Record<string, number> | null };
  validation_results?: { name: string; status: string; detail: string }[];
  terms?: Record<string, string>;
  review?: { kind: string; reviewer: string; basis: string };
}

export interface Section { id: string; path: string[]; pages: number[]; chunks: number }
export interface Review {
  decision: 'accepted' | 'rejected' | 'needs_review'; reviewer: string; basis: string;
  verified_extraction: boolean; verified_source: boolean; verified_answer: boolean;
  input?: string; target?: string;
}

const root = '/api/v1/sft';

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(root + path, body === undefined ? undefined : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(typeof error.detail === 'string' ? error.detail : `BookAssembler ${response.status}`);
  }
  return response.json();
}

export const sftApi = {
  models: () => request<{ models: string[] }>('/models'),
  sections: (doc: string) => request<{ sections: Section[] }>(`/sources/${encodeURIComponent(doc)}/sections`),
  list: () => request<{ datasets: Dataset[] }>('/datasets'),
  get: (id: string) => request<Dataset>(`/datasets/${encodeURIComponent(id)}`),
  examples: (id: string) => request<{ examples: Example[]; unit_errors: Record<string, string> }>(`/datasets/${encodeURIComponent(id)}/examples`),
  start: (config: DatasetConfig) => request<Dataset>('/datasets', config),
  control: (id: string, action: 'cancel' | 'resume') => request<Dataset>(`/datasets/${encodeURIComponent(id)}/${action}`, {}),
  review: (id: string, example: string, body: Review) => request<Example>(`/datasets/${encodeURIComponent(id)}/examples/${encodeURIComponent(example)}/review`, body),
  publishSemantic: (id: string) => request<{ dataset_version: string }>(`/datasets/${encodeURIComponent(id)}/semantic-exports`, {}),
  semanticDownload: (id: string, version: string) => `${root}/datasets/${encodeURIComponent(id)}/semantic-exports/${encodeURIComponent(version)}`,
  publish: (id: string) => request<{ id: string }>(`/datasets/${encodeURIComponent(id)}/exports`, {}),
  download: (id: string, version: string, scope: 'evaluator' | 'train-only') =>
    `${root}/datasets/${encodeURIComponent(id)}/exports/${encodeURIComponent(version)}?scope=${encodeURIComponent(scope)}`,
};
