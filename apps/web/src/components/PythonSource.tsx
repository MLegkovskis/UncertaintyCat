export function PythonSource({
  source,
  label = "Read-only Python model source",
}: {
  source: string;
  label?: string;
}) {
  return (
    <pre className="python-source-view" role="region" aria-label={label} tabIndex={0}><code>{source}</code></pre>
  );
}
