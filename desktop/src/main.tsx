import React from "react"
import ReactDOM from "react-dom/client"
import { HashRouter, Route, Routes } from "react-router-dom"

import "./index.css"
import { AppShell } from "@/components/shell"
import { DashboardPage } from "@/pages/dashboard"
import { ModelLabPage } from "@/pages/model-lab"
import { TrainingPage } from "@/pages/training"
import { AdaptiveLoopPage, BlindSpotPage } from "@/pages/redteam"
import { DatasetsPage, DetectorsPage, SystemPage } from "@/pages/other"
import { RunDetailPage, RunsPage } from "@/pages/runs"
import { DataPickerPage } from "@/pages/data-picker"
import { PipelinePage } from "@/pages/pipeline"
import { AuditPage, ImprovementPage } from "@/pages/audit"
import { CoveragePage } from "@/pages/coverage"
import { ScamEpisodesPage, SimulationsPage } from "@/pages/simulations"

if (localStorage.getItem("fs.theme") === "dark") document.documentElement.classList.add("dark")

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <HashRouter>
      <AppShell>
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/lab" element={<ModelLabPage />} />
          <Route path="/runs" element={<RunsPage />} />
          <Route path="/runs/:id" element={<RunDetailPage />} />
          <Route path="/pipeline" element={<PipelinePage />} />
          <Route path="/audit" element={<AuditPage />} />
          <Route path="/improvement" element={<ImprovementPage />} />
          <Route path="/coverage" element={<CoveragePage />} />
          <Route path="/simulations" element={<SimulationsPage />} />
          <Route path="/picker" element={<DataPickerPage />} />
          <Route path="/train" element={<TrainingPage />} />
          <Route path="/detectors" element={<DetectorsPage />} />
          <Route path="/loop" element={<AdaptiveLoopPage />} />
          <Route path="/blindspots" element={<BlindSpotPage />} />
          <Route path="/episodes" element={<ScamEpisodesPage />} />
          <Route path="/data" element={<DatasetsPage />} />
          <Route path="/system" element={<SystemPage />} />
          <Route path="*" element={<DashboardPage />} />
        </Routes>
      </AppShell>
    </HashRouter>
  </React.StrictMode>,
)
