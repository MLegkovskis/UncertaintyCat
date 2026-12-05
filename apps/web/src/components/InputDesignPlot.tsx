import type { TableData } from "@uncertaintycat/contracts";
import type { EChartsOption } from "echarts";
import { lazy, Suspense, useMemo, useState } from "react";

const EChart = lazy(() => import("./EChart").then(({ EChart }) => ({ default: EChart })));

export function InputDesignPlot({ table }: { table: TableData }) {
  const [x, setX] = useState(0);
  const [y, setY] = useState(1);
  const projection = table.columns.length > 1;
  const xName = table.columns[x] ?? "Input";
  const yName = projection ? (table.columns[y] ?? "Input") : "Point number";
  const option = useMemo<EChartsOption>(() => ({
    grid: { left: 44, right: 24, top: 24, bottom: 52, containLabel: true },
    tooltip: { trigger: "item", confine: true },
    xAxis: { type: "value", scale: true, name: xName, nameLocation: "middle", nameGap: 32 },
    yAxis: { type: "value", scale: true, name: yName, nameLocation: "middle", nameGap: 39 },
    series: [{
      name: "Operating points",
      type: "scatter",
      symbolSize: 7,
      itemStyle: { opacity: 0.8 },
      data: table.rows.map((row, index) => [Number(row[x]), projection ? Number(row[y]) : index + 1]),
    }],
  }), [projection, table.rows, x, xName, y, yName]);
  return (
    <section className="plot-panel evidence-visual">
      <div className="block-heading"><h4>Operating points</h4><span>{table.row_count.toLocaleString()} retained</span></div>
      {table.columns.length > 2 && <div className="composer-controls">
        <label><span>Horizontal input</span><select value={x} onChange={(event) => setX(Number(event.target.value))}>
          {table.columns.map((name, index) => <option key={name} value={index} disabled={index === y}>{name}</option>)}
        </select></label>
        <label><span>Vertical input</span><select value={y} onChange={(event) => setY(Number(event.target.value))}>
          {table.columns.map((name, index) => <option key={name} value={index} disabled={index === x}>{name}</option>)}
        </select></label>
      </div>}
      <p className="muted-copy">{projection ? "Projection in physical input coordinates. Stratification is defined by marginal probabilities." : "The input values are shown in generation order."}</p>
      <Suspense fallback={<div className="chart-loading" role="status">Loading design plot…</div>}>
        <EChart option={option} ariaLabel={`${table.row_count} generated operating points showing ${xName} and ${yName}`} height={320} />
      </Suspense>
    </section>
  );
}
