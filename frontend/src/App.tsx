import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { Layout } from '@/components/layout/Layout'
import { AlgorithmPage } from '@/pages/AlgorithmPage'
import { ComparePage } from '@/pages/ComparePage'
import { DatasetsPage } from '@/pages/DatasetsPage'
import { HomePage } from '@/pages/HomePage'
import { MetricsPage } from '@/pages/MetricsPage'

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<HomePage />} />
          <Route path="algorithms/:slug" element={<AlgorithmPage />} />
          <Route path="compare" element={<ComparePage />} />
          <Route path="datasets" element={<DatasetsPage />} />
          <Route path="metrics" element={<MetricsPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
