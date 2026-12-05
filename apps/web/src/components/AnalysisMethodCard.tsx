import type { AnalysisCatalogEntry } from "@uncertaintycat/contracts";
import { ChevronDown, Info, SlidersHorizontal } from "lucide-react";
import { type ReactNode, useRef } from "react";

export function AnalysisMethodCard({ analysis, reason, selected, expanded, hasSettings, summary, errors, onSelect, onExpand, children }: {
  analysis: AnalysisCatalogEntry;
  reason: string | undefined;
  selected: boolean;
  expanded: boolean;
  hasSettings: boolean;
  summary: string | undefined;
  errors: string[] | undefined;
  onSelect: (selected: boolean) => void;
  onExpand: () => void;
  children?: ReactNode;
}) {
  const id = `analysis-card-${analysis.key}`;
  const disclosure = useRef<HTMLButtonElement>(null);
  const heading = (
    <span className="method-copy">
      <strong id={`${id}-name`}>{analysis.name}</strong>
      <span className="method-description" id={`${id}-description`}>{analysis.description}</span>
    </span>
  );
  const showSettings = selected && (hasSettings || analysis.assumptions.length > 0);
  return (
    <article id={id} aria-labelledby={`${id}-name`} className={`analysis-card${selected ? " selected" : ""}${reason ? " unavailable" : ""}`}
      onKeyDown={(event) => {
        if (expanded && event.key === "Escape") {
          event.stopPropagation();
          onExpand();
          disclosure.current?.focus();
        }
      }}>
      {reason ? (
        <button ref={disclosure} type="button" className="method-select method-unavailable"
          aria-controls={`${id}-details`} aria-expanded={expanded}
          aria-label={`Why ${analysis.name} is unavailable`} onClick={onExpand}>
          <Info aria-hidden="true" />
          {heading}
          <span className="method-why">Why unavailable <ChevronDown aria-hidden="true" /></span>
        </button>
      ) : (
        <label className="method-select">
          <input type="checkbox" aria-labelledby={`${id}-name`} aria-describedby={`${id}-description`} checked={selected}
            onChange={(event) => onSelect(event.target.checked)} />
          {heading}
        </label>
      )}
      {selected && (
        <div className="method-footer">
          <span>{summary}</span>
          {showSettings && (
            <button ref={disclosure} type="button" className="method-disclosure"
              aria-label={`${analysis.name} ${hasSettings ? "settings" : "assumptions"}`}
              aria-controls={`${id}-details`} aria-expanded={expanded} onClick={onExpand}>
              <SlidersHorizontal aria-hidden="true" />
              {hasSettings ? "Settings" : "Assumptions"}
              <ChevronDown aria-hidden="true" />
            </button>
          )}
        </div>
      )}
      {selected && !expanded && Boolean(errors?.length) && <p className="method-needs-input">Check this method’s settings.</p>}
      <div id={`${id}-details`} className="method-details" hidden={!expanded}
        role="region" aria-label={reason ? `${analysis.name} availability` : `${analysis.name} settings panel`}>
        {expanded && (reason ? (
          <div className="method-reason" role="status">
            <strong>Unavailable for this model</strong>
            <p>{reason}</p>
          </div>
        ) : (
          <>
            {children}
            {Boolean(errors?.length) && (
              <ul className="method-errors" aria-live="polite">{errors?.map((error) => <li key={error}>{error}</li>)}</ul>
            )}
            {analysis.assumptions.length > 0 && (hasSettings ? (
              <details className="method-assumptions">
                <summary>Method assumptions</summary>
                <p>{analysis.assumptions.join(" ")}</p>
              </details>
            ) : <p className="method-assumptions">{analysis.assumptions.join(" ")}</p>)}
          </>
        ))}
      </div>
    </article>
  );
}
