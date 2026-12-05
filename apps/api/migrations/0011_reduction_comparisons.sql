CREATE TABLE reduction_comparisons (
  id TEXT PRIMARY KEY,
  full_model_version_id TEXT NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
  reduced_model_version_id TEXT NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
  request_sha256 TEXT NOT NULL,
  result_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE(reduced_model_version_id, request_sha256)
);
CREATE INDEX reduction_comparisons_history_idx
  ON reduction_comparisons(reduced_model_version_id, created_at DESC, id DESC);
