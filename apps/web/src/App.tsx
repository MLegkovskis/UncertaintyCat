import { Component, lazy, Suspense, type ReactNode } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";

import { AuthenticatedRoute } from "./components/AuthenticatedRoute";
import { OperatorRoute } from "./components/OperatorRoute";
import { Shell } from "./components/Shell";

const Studies = lazy(() =>
  import("./pages/Studies").then((module) => ({ default: module.Studies })),
);
const StudyDetail = lazy(() =>
  import("./pages/StudyDetail").then((module) => ({
    default: module.StudyDetail,
  })),
);
const DataLab = lazy(() =>
  import("./pages/DataLab").then((module) => ({ default: module.DataLab })),
);
const DimensionalityReduction = lazy(() =>
  import("./pages/DimensionalityReduction").then((module) => ({
    default: module.DimensionalityReduction,
  })),
);
const CalibrationStudio = lazy(() =>
  import("./pages/CalibrationStudio").then((module) => ({
    default: module.CalibrationStudio,
  })),
);
const SurrogateStudio = lazy(() =>
  import("./pages/SurrogateStudio").then((module) => ({
    default: module.SurrogateStudio,
  })),
);
const Home = lazy(() =>
  import("./pages/Home").then((module) => ({ default: module.Home })),
);
const ReportPage = lazy(() =>
  import("./pages/ReportPage").then((module) => ({
    default: module.ReportPage,
  })),
);
const RunPage = lazy(() =>
  import("./pages/RunPage").then((module) => ({ default: module.RunPage })),
);
const Workspace = lazy(() =>
  import("./pages/Workspace").then((module) => ({ default: module.Workspace })),
);
const OperatorDashboard = lazy(() =>
  import("./pages/OperatorDashboard").then((module) => ({
    default: module.OperatorDashboard,
  })),
);
const OperatorProjectDetail = lazy(() =>
  import("./pages/OperatorProjectDetail").then((module) => ({
    default: module.OperatorProjectDetail,
  })),
);

class PageRecovery extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="page narrow-page">
        <div className="error-banner" role="alert">
          <h1>This page could not load</h1>
          <p>Reload to reopen the page. Saved models and runs are kept in your project.</p>
          <button className="button secondary" type="button" onClick={() => window.location.reload()}>
            Reload page
          </button>
        </div>
      </div>
    );
  }
}

export function App() {
  const location = useLocation();
  const privatePage = (page: ReactNode) => (
    <AuthenticatedRoute>{page}</AuthenticatedRoute>
  );
  return (
    <Shell>
      <PageRecovery key={location.pathname}>
      <Suspense fallback={<div className="route-loading" role="status">Loading workspace…</div>}>
        <Routes>
          <Route path="/" element={<Home />} />
          <Route
            path="/new-analysis"
            element={privatePage(<Navigate to="/studies" replace />)}
          />
          <Route
            path="/workspace"
            element={privatePage(<Navigate to="/studies" replace />)}
          />
          <Route path="/studies" element={privatePage(<Studies />)} />
          <Route
            path="/operator"
            element={privatePage(
              <OperatorRoute>
                <OperatorDashboard />
              </OperatorRoute>,
            )}
          />
          <Route
            path="/operator/projects/:projectId"
            element={privatePage(
              <OperatorRoute>
                <OperatorProjectDetail />
              </OperatorRoute>,
            )}
          />
          <Route
            path="/operator/reports/:reportId"
            element={privatePage(
              <OperatorRoute>
                <ReportPage operator />
              </OperatorRoute>,
            )}
          />
          <Route
            path="/studies/:projectId"
            element={privatePage(<StudyDetail />)}
          />
          <Route
            path="/studies/:projectId/workspace"
            element={privatePage(<Workspace key={`${location.pathname}${location.search}`} />)}
          />
          <Route
            path="/studies/:projectId/dimension-reduction"
            element={privatePage(<DimensionalityReduction />)}
          />
          <Route
            path="/studies/:projectId/calibration"
            element={privatePage(<CalibrationStudio />)}
          />
          <Route
            path="/studies/:projectId/surrogates"
            element={privatePage(<SurrogateStudio />)}
          />
          <Route
            path="/studies/:projectId/data-lab"
            element={privatePage(<DataLab />)}
          />
          <Route
            path="/activity"
            element={privatePage(<Navigate to="/studies" replace />)}
          />
          <Route
            path="/dimension-reduction"
            element={privatePage(<Navigate to="/studies" replace />)}
          />
          <Route
            path="/surrogates"
            element={privatePage(<Navigate to="/studies" replace />)}
          />
          <Route
            path="/data-lab"
            element={privatePage(<Navigate to="/studies" replace />)}
          />
          <Route path="/runs/:runId" element={privatePage(<RunPage />)} />
          <Route
            path="/reports/:reportId"
            element={privatePage(<ReportPage />)}
          />
          <Route
            path="/shared/:token"
            element={privatePage(<ReportPage shared />)}
          />
        </Routes>
      </Suspense>
      </PageRecovery>
    </Shell>
  );
}
