export const REPORT_EVIDENCE_CITATION =
  /(?:\[|【)analysis\.(metric|fact|table|series|matrix):([A-Za-z0-9_-]+)\.([A-Za-z0-9_.-]+)(?:\]|】)/g;

export type ReportEvidenceKind = "metric" | "fact" | "table" | "series" | "matrix";

export function reportEvidenceAnchor(kind: ReportEvidenceKind, analysis: string, field: string) {
  return `evidence-${analysis}-${kind}-${encodeURIComponent(field)}`;
}
