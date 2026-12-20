import { createRoot } from 'react-dom/client'
import '@xyflow/react/dist/style.css'
import './canvas.css'
import { App } from './App'
import type { Catalog } from './workflow'

declare const GML_CATALOG: Catalog

createRoot(document.getElementById('root')!).render(
  <App catalog={GML_CATALOG} />,
)
