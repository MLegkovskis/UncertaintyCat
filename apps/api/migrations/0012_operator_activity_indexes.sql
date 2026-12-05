CREATE INDEX IF NOT EXISTS operator_user_registered_idx
  ON user (CASE WHEN createdAt < 10000000000 THEN createdAt * 1000 ELSE createdAt END);

CREATE INDEX IF NOT EXISTS operator_projects_created_idx ON projects(created_at, owner_id);
CREATE INDEX IF NOT EXISTS operator_models_created_idx ON model_versions(created_at, project_id);
CREATE INDEX IF NOT EXISTS operator_datasets_created_idx ON datasets(created_at, owner_id);
CREATE INDEX IF NOT EXISTS operator_datasets_owner_idx ON datasets(owner_id, created_at);
