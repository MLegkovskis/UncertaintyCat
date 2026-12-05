CREATE TABLE calibration_validations (
  model_version_id TEXT PRIMARY KEY REFERENCES model_versions(id) ON DELETE CASCADE,
  calibration_task_id TEXT NOT NULL REFERENCES analysis_tasks(id) ON DELETE CASCADE,
  validation_data_sha256 TEXT NOT NULL,
  evidence_json TEXT NOT NULL,
  UNIQUE(calibration_task_id, validation_data_sha256)
);
