import type { ComponentProps } from "react";
import { REPORT_EVIDENCE_CITATION, reportEvidenceAnchor, type ReportEvidenceKind } from "@uncertaintycat/contracts";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";

const EVIDENCE_LINK_PREFIX = "#evidence-";

const ANALYSIS_LABELS: Record<string, string> = {
  ancova: "ANCOVA",
  calibration_nlls: "Nonlinear Least-Squares Calibration",
  target_hsic: "Target-Domain HSIC Sensitivity",
  eda: "EDA",
  fast: "FAST",
  hsic: "HSIC",
  morris: "Morris",
  sobol: "Sobol",
  taylor: "Taylor",
};

function humanize(value: string) {
  return value
    .replaceAll("_", " ")
    .replaceAll(".", " · ")
    .replace(/\b[a-z]/g, (letter) => letter.toUpperCase());
}

export function humanizeSchemaKeys(value: string) {
  return value.replace(
    /\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b/g,
    (field) => humanize(field),
  );
}

interface MarkdownAstNode {
  type: string;
  value?: string;
  children?: MarkdownAstNode[];
}

function remarkHumanizeSchemaKeys() {
  return (tree: MarkdownAstNode) => {
    function visit(node: MarkdownAstNode) {
      if (node.type === "code" || node.type === "inlineCode") return;
      if (node.type === "text" && node.value) {
        node.value = humanizeSchemaKeys(node.value);
      }
      node.children?.forEach(visit);
    }
    visit(tree);
  };
}

export function formatEvidenceCitations(markdown: string) {
  return markdown.replace(
    REPORT_EVIDENCE_CITATION,
    (token, kind: string, analysis: string, field: string) => {
      const analysisLabel = ANALYSIS_LABELS[analysis.toLowerCase()] ?? humanize(analysis);
      const label = `Source: ${analysisLabel} · ${humanize(field)}`;
      return `[${label}](${EVIDENCE_LINK_PREFIX}${encodeURIComponent(token)} "Stored ${kind}")`;
    },
  );
}

export function normalizeLatexControlWordSpacing(markdown: string) {
  return markdown.replace(/\$\$([\s\S]*?)\$\$/g, (block) =>
    block.replace(/\\(qquad|quad)(?=[A-Za-z])/g, "\\$1 "),
  );
}

export function Markdown({
  children,
  className,
  evidenceCitations = false,
}: {
  children: string;
  className?: string;
  evidenceCitations?: boolean;
}) {
  const normalized = normalizeLatexControlWordSpacing(children);
  const content = evidenceCitations
    ? formatEvidenceCitations(normalized)
    : normalized;
  const plugins = evidenceCitations
    ? [remarkGfm, remarkMath, remarkHumanizeSchemaKeys]
    : [remarkGfm, remarkMath];
  return (
    <div className={`markdown ${className ?? ""}`}>
      <ReactMarkdown
        remarkPlugins={plugins}
        rehypePlugins={[rehypeKatex]}
        components={{
          a: ({ href, children: linkChildren, ...props }: ComponentProps<"a">) => {
            if (evidenceCitations && href?.startsWith(EVIDENCE_LINK_PREFIX)) {
              let rawToken: string;
              try {
                rawToken = decodeURIComponent(href.slice(EVIDENCE_LINK_PREFIX.length));
              } catch {
                return <span>{linkChildren}</span>;
              }
              const [, kind, analysis, field] = [...rawToken.matchAll(REPORT_EVIDENCE_CITATION)][0] ?? [];
              if (kind && analysis && field) return (
                <a
                  className="evidence-citation"
                  title={`${props.title ?? "Stored evidence"}: ${rawToken}`}
                  data-evidence={rawToken}
                  href={`#${reportEvidenceAnchor(kind as ReportEvidenceKind, analysis, field)}`}
                >
                  {linkChildren}
                </a>
              );
            }
            if (evidenceCitations) return <span>{linkChildren}</span>;
            return <a href={href} target="_blank" rel="noreferrer" {...props}>{linkChildren}</a>;
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
