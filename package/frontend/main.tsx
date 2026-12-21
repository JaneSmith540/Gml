import { createRoot } from 'react-dom/client'
import '@xyflow/react/dist/style.css'
import './canvas.css'
import { App } from './App'
import type { Catalog } from './workflow'

declare const GML_CATALOG: Catalog

const extra: Catalog = JSON.parse(document.querySelector<HTMLMetaElement>('meta[name="gml-pieces"]')?.content ?? '{}')

createRoot(document.getElementById('root')!).render(
  <App catalog={{ ...GML_CATALOG, ...extra }} />,
)
