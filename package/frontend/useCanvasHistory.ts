import { useCallback, useState } from 'react'
import { parseWorkflow, type Catalog, type Workflow } from './workflow'

type Frame = { graph: Workflow; selected: string[] }

export function useCanvasHistory(initial: Workflow, catalog: Catalog, warn: (message: string) => void) {
  const [{ steps, cursor }, update] = useState(() => ({
    steps: [{ graph: initial, selected: Object.keys(initial.nodes).slice(0, 1) }], cursor: 0,
  }))

  // 选中拼图只更新当前记录。撤销一次就能同时恢复拼图、连线和选区。
  const select = useCallback((selected: string[]) => {
    update(({ steps, cursor }) => {
      const next = steps.slice()
      next[cursor] = { ...steps[cursor], selected }
      return { steps: next, cursor }
    })
  }, [])

  const apply = useCallback((next: Workflow, selection?: string[]) => {
    try {
      const text = JSON.stringify(next)
      const graph = parseWorkflow(text, catalog)
      update(prev => {
        const current = prev.steps[prev.cursor]
        if (text === JSON.stringify(current.graph)) return prev
        const selected = (selection ?? current.selected).filter(id => Object.hasOwn(graph.nodes, id))
        const frame: Frame = { graph, selected }
        const steps = [...prev.steps.slice(0, prev.cursor + 1), frame].slice(-51)
        return { steps, cursor: steps.length - 1 }
      })
      warn('')
    } catch (e) { warn((e as Error).message) }
  }, [catalog, warn])

  function move(delta: number) {
    update(({ steps, cursor }) => ({
      steps, cursor: Math.max(0, Math.min(steps.length - 1, cursor + delta)),
    }))
    warn('')
  }

  return { ...steps[cursor], select, apply, move, canUndo: cursor > 0, canRedo: cursor < steps.length - 1 }
}
