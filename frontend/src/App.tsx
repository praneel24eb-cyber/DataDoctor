import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { lazy, Suspense, useState } from 'react'
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { ApiError } from './api/client'
import { KpiRowSkeleton } from './components/Skeleton'
import { DatasetLayout, PlainLayout } from './layouts/DatasetLayout'
import { ModeUrlSync } from './layouts/ModeUrlSync'

const Home = lazy(() => import('./pages/Home'))
const Intake = lazy(() => import('./pages/Intake'))
const Overview = lazy(() => import('./pages/Overview'))
const EmbeddingMap = lazy(() => import('./pages/EmbeddingMap'))
const Routing = lazy(() => import('./pages/Routing'))
const ReviewQueue = lazy(() => import('./pages/ReviewQueue'))
const Inspector = lazy(() => import('./pages/Inspector'))
const Budget = lazy(() => import('./pages/Budget'))
const Hygiene = lazy(() => import('./pages/Hygiene'))
const Decisions = lazy(() => import('./pages/Decisions'))
const ExportPage = lazy(() => import('./pages/ExportPage'))
const Research = lazy(() => import('./pages/Research'))
const Help = lazy(() => import('./pages/Help'))

export function makeQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 15_000,
        refetchOnWindowFocus: false,
        retry: (count, err) => !(err instanceof ApiError && err.status >= 400 && err.status < 500) && count < 2,
      },
    },
  })
}

const fallback = <KpiRowSkeleton />

export function AppRoutes() {
  return (
    <Suspense fallback={fallback}>
      <ModeUrlSync />
      <Routes>
        <Route path="/" element={<PlainLayout><Home /></PlainLayout>} />
        <Route path="/intake" element={<PlainLayout><Intake /></PlainLayout>} />
        <Route path="/research" element={<PlainLayout modeAware><Research /></PlainLayout>} />
        <Route path="/help" element={<PlainLayout><Help /></PlainLayout>} />
        <Route path="/d/:ds" element={<DatasetLayout />}>
          <Route index element={null} />
          <Route path="overview" element={<Overview />} />
          <Route path="map" element={<EmbeddingMap />} />
          <Route path="routing" element={<Routing />} />
          <Route path="queue" element={<ReviewQueue />} />
          <Route path="inspector" element={<Inspector />} />
          <Route path="inspector/:sampleId" element={<Inspector />} />
          <Route path="budget" element={<Budget />} />
          <Route path="hygiene" element={<Hygiene />} />
          <Route path="decisions" element={<Decisions />} />
          <Route path="export" element={<ExportPage />} />
          <Route path="*" element={<Navigate to="overview" replace />} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Suspense>
  )
}

export function App() {
  const [client] = useState(makeQueryClient)
  return (
    <QueryClientProvider client={client}>
      <BrowserRouter>
        <AppRoutes />
      </BrowserRouter>
    </QueryClientProvider>
  )
}
