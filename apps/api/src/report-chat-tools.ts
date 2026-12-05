import type { AnalysisResult, AnalysisTask, ReportEvidenceKind } from "@uncertaintycat/contracts";
import { tool } from "ai";
import { z } from "zod";

function ownField<T>(record: Record<string, T> | undefined, name: string) {
  return record && Object.hasOwn(record, name) ? record[name] : undefined;
}

export function reportChatTools(tasks: readonly AnalysisTask[]) {
  const observedFields = new Set<string>();
  const payloadFor = (analysis: string) =>
    tasks.find((task) => task.analysisKey === analysis)?.result?.payload;
  const record = (analysis: string, kind: ReportEvidenceKind, field: string) =>
    observedFields.add(`analysis.${kind}:${analysis}.${field}`);
  const readScalars = (analysis: string, payload: AnalysisResult["payload"]) => {
    const { metrics, facts } = payload;
    for (const field of Object.keys(metrics)) record(analysis, "metric", field);
    for (const field of Object.keys(facts)) record(analysis, "fact", field);
    return { metrics, facts };
  };
  const tools = {
    getReportOutline: tool({
      description:
        "Discover analysis sections, completion states, available field names, and scalar values. Cite scalar values directly. Read a table, series or matrix before citing it.",
      inputSchema: z.object({}),
      execute: async () => tasks.map(({ analysisKey: analysis, status, result }) => ({
        analysis,
        status,
        ...(result ? {
          available: {
            tables: Object.keys(result.payload.tables),
            series: Object.keys(result.payload.series),
            matrices: Object.keys(result.payload.matrices),
          },
          scalarValues: readScalars(analysis, result.payload),
        } : {}),
      })),
    }),
    getAnalysisSummary: tool({
      description: "Read scalar metrics, facts, warnings and method assumptions for one analysis.",
      inputSchema: z.object({ analysisKey: z.string() }),
      execute: async ({ analysisKey }) => {
        const result = tasks.find((task) => task.analysisKey === analysisKey)?.result;
        if (!result) return { error: "Analysis result is unavailable." };
        return {
          ...readScalars(analysisKey, result.payload),
          warnings: result.warnings,
          assumptions: result.assumptions,
          availableTables: Object.keys(result.payload.tables),
          availableSeries: Object.keys(result.payload.series),
          availableMatrices: Object.keys(result.payload.matrices),
        };
      },
    }),
    getResultTable: tool({
      description: "Read a bounded page of a stored numerical table before making row-level claims.",
      inputSchema: z.object({
        analysisKey: z.string(),
        tableName: z.string(),
        offset: z.number().int().min(0).default(0),
        limit: z.number().int().min(1).max(50).default(25),
      }),
      execute: async ({ analysisKey, tableName, offset, limit }) => {
        const table = ownField(payloadFor(analysisKey)?.tables, tableName);
        if (!table) return { error: "The requested stored table does not exist." };
        const rows = table.rows.slice(offset, offset + limit);
        if (rows.length) record(analysisKey, "table", tableName);
        return { columns: table.columns, rows, rowCount: table.row_count, offset };
      },
    }),
    getResultSeries: tool({
      description: "Read a bounded page of a stored chart series for distribution or convergence evidence.",
      inputSchema: z.object({
        analysisKey: z.string(),
        seriesName: z.string(),
        offset: z.number().int().min(0).default(0),
        limit: z.number().int().min(1).max(200).default(100),
      }),
      execute: async ({ analysisKey, seriesName, offset, limit }) => {
        const series = ownField(payloadFor(analysisKey)?.series, seriesName);
        if (!series) return { error: "The requested stored series does not exist." };
        if (offset < Math.min(series.x.length, series.y.length))
          record(analysisKey, "series", seriesName);
        return {
          name: series.name,
          xLabel: series.x_label,
          yLabel: series.y_label,
          x: series.x.slice(offset, offset + limit),
          y: series.y.slice(offset, offset + limit),
          pointCount: Math.max(series.x.length, series.y.length),
          offset,
        };
      },
    }),
    getResultMatrix: tool({
      description: "Read a bounded window of a stored matrix for correlation or interaction evidence.",
      inputSchema: z.object({
        analysisKey: z.string(),
        matrixName: z.string(),
        rowOffset: z.number().int().min(0).default(0),
        rowLimit: z.number().int().min(1).max(50).default(25),
        columnOffset: z.number().int().min(0).default(0),
        columnLimit: z.number().int().min(1).max(50).default(25),
      }),
      execute: async ({ analysisKey, matrixName, rowOffset, rowLimit, columnOffset, columnLimit }) => {
        const matrix = ownField(payloadFor(analysisKey)?.matrices, matrixName);
        if (!matrix) return { error: "The requested stored matrix does not exist." };
        const values = matrix.values.slice(rowOffset, rowOffset + rowLimit)
          .map((row) => row.slice(columnOffset, columnOffset + columnLimit));
        if (values.some((row) => row.length)) record(analysisKey, "matrix", matrixName);
        return {
          rowLabels: matrix.row_labels.slice(rowOffset, rowOffset + rowLimit),
          columnLabels: matrix.column_labels.slice(columnOffset, columnOffset + columnLimit),
          values,
          rowCount: matrix.row_labels.length,
          columnCount: matrix.column_labels.length,
          rowOffset,
          columnOffset,
        };
      },
    }),
  };
  return { tools, observedFields };
}
