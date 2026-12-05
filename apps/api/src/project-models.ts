import {
  comparisonResultSchema,
  type ComparisonSummary,
  type ModelComparison,
  type ModelDefinition,
  type ProjectModelEvidence,
} from "@uncertaintycat/contracts";

import type { Env } from "./env";

export function planMorrisReduction(
  definition: ModelDefinition,
  requested: readonly { index: number; value: number }[],
) {
  const dimension = definition.modelVersion.metadata.input_dimension;
  const fixed = [...requested].sort((left, right) => left.index - right.index);
  const indices = new Set(fixed.map((input) => input.index));
  if (!fixed.length || fixed.length >= dimension || indices.size !== fixed.length ||
      fixed.some(({ index }) => index < 0 || index >= dimension)) return null;

  const name = (index: number) => definition.modelVersion.metadata.inputs[index]?.name ?? `X${index}`;
  const retainedIndices = Array.from({ length: dimension }, (_, index) => index)
    .filter((index) => !indices.has(index));
  const fixedVariables = fixed.map(({ index, value }) => ({ index, name: name(index), value }));
  const retainedVariables = retainedIndices.map(name);
  // This template also verifies reductions saved before paired comparisons were available.
  const source = `${definition.source.trimEnd()}

# UncertaintyCat derived reduction; parent source above remains immutable.
import openturns as _uncertaintycat_ot
_uncertaintycat_parent_model = model
_uncertaintycat_parent_problem = problem
_uncertaintycat_fixed_indices = ${JSON.stringify(fixed.map(({ index }) => index))}
_uncertaintycat_fixed_values = ${JSON.stringify(fixed.map(({ value }) => value))}
_uncertaintycat_retained_indices = ${JSON.stringify(retainedIndices)}
model = _uncertaintycat_ot.ParametricFunction(
    _uncertaintycat_parent_model,
    _uncertaintycat_fixed_indices,
    _uncertaintycat_fixed_values,
)
problem = _uncertaintycat_parent_problem.getMarginal(_uncertaintycat_retained_indices)
problem.setDescription(${JSON.stringify(retainedVariables)})
`;
  return { source, retainedIndices, fixedVariables, retainedVariables };
}

const comparisonSummaryColumns = `c.id, c.full_model_version_id AS fullModelVersionId,
  c.reduced_model_version_id AS reducedModelVersionId, c.created_at AS createdAt,
  json_extract(c.result_json, '$.output_name') AS outputName,
  json_array_length(c.result_json, '$.rows') AS points,
  json_extract(c.result_json, '$.metrics.rmse') AS rmse,
  json_extract(c.result_json, '$.tolerance.outside') AS outsideTolerance,
  json_extract(c.result_json, '$.event.disagreed_count') AS eventDisagreements`;

export async function projectModelEvidence(env: Env, projectId: string, ownerId: string): Promise<ProjectModelEvidence | null> {
  const project = await env.DB.prepare("SELECT id FROM projects WHERE id = ? AND owner_id = ?")
    .bind(projectId, ownerId).first();
  if (!project) return null;

  const [calibrations, reductions, surrogates, empiricalSurrogates] = await Promise.all([
    env.DB.prepare(
      `SELECT m.id AS modelVersionId, t.run_id AS runId,
              json_array_length(v.evidence_json, '$.rows') AS points,
              json_extract(v.evidence_json, '$.fitted.rmse') AS rmse
       FROM model_versions m JOIN calibration_validations v ON v.model_version_id = m.id
       JOIN analysis_tasks t ON t.id = v.calibration_task_id
       WHERE m.project_id = ?`,
    ).bind(projectId).all<ProjectModelEvidence["calibrations"][number]>(),
    env.DB.prepare(
      `SELECT ${comparisonSummaryColumns} FROM model_versions m
       JOIN reduction_comparisons c ON c.id = (
         SELECT id FROM reduction_comparisons
         WHERE reduced_model_version_id = m.id ORDER BY created_at DESC, id DESC LIMIT 1
       )
       WHERE m.project_id = ?`,
    ).bind(projectId).all<ComparisonSummary>(),
    env.DB.prepare(
      `SELECT id, source_model_version_id AS sourceModelVersionId, method, status,
              json_extract(validation_json, '$.outputTargets[0]') AS outputIndex,
              json_extract(validation_json, '$.guidance.score') AS score,
              json_extract(validation_json, '$.guidance.normalizedRmse') AS normalizedRmse,
              CASE WHEN json_extract(acknowledgement_json, '$.acknowledgeOverride') = 1
                THEN json_extract(acknowledgement_json, '$.reason') END AS overrideReason,
              created_at AS createdAt
       FROM surrogate_models WHERE project_id = ? AND owner_id = ?
       ORDER BY created_at DESC, id DESC`,
    ).bind(projectId, ownerId).all<ProjectModelEvidence["surrogates"][number]>(),
    env.DB.prepare(
      `SELECT s.id, d.name AS datasetName, d.id AS datasetId, s.output_column AS outputName,
              json_extract(s.validation_json, '$.validationSize') AS points,
              json_extract(s.validation_json, '$.r2') AS score,
              json_extract(s.validation_json, '$.normalizedRmse') AS normalizedRmse, s.created_at AS createdAt
       FROM data_surrogate_models s JOIN datasets d ON d.id = s.dataset_id
       WHERE s.project_id = ? AND s.owner_id = ?
       ORDER BY s.created_at DESC, s.id DESC`,
    ).bind(projectId, ownerId).all<ProjectModelEvidence["empiricalSurrogates"][number]>(),
  ]);
  return {
    calibrations: calibrations.results,
    reductions: reductions.results,
    surrogates: surrogates.results,
    empiricalSurrogates: empiricalSurrogates.results,
  };
}

export async function comparisonHistory(env: Env, reducedModelId: string, ownerId: string): Promise<ComparisonSummary[]> {
  const rows = await env.DB.prepare(
    `SELECT ${comparisonSummaryColumns} FROM reduction_comparisons c
     JOIN model_versions m ON m.id = c.reduced_model_version_id
     JOIN projects p ON p.id = m.project_id
     WHERE c.reduced_model_version_id = ? AND p.owner_id = ?
     ORDER BY c.created_at DESC, c.id DESC`,
  ).bind(reducedModelId, ownerId).all<ComparisonSummary>();
  return rows.results;
}

export async function readComparison(env: Env, id: string, ownerId: string): Promise<ModelComparison | null> {
  const row = await env.DB.prepare(
    `SELECT c.id, c.full_model_version_id AS fullModelVersionId,
            c.reduced_model_version_id AS reducedModelVersionId, c.created_at AS createdAt, c.result_json
     FROM reduction_comparisons c JOIN model_versions m ON m.id = c.reduced_model_version_id
     JOIN projects p ON p.id = m.project_id WHERE c.id = ? AND p.owner_id = ?`,
  ).bind(id, ownerId).first<Omit<ModelComparison, "result"> & { result_json: string }>();
  if (!row) return null;
  const { result_json, ...modelVersions } = row;
  return { ...modelVersions, result: comparisonResultSchema.parse(JSON.parse(result_json)) };
}
