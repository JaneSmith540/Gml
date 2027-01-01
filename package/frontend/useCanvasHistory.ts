import { useCallback, useState } from 'react'
import { children, parents } from './groups'
import { parseWorkflow, type Catalog, type Workflow } from './workflow'

type Frame = { graph: Workflow; selected: string[]; scope?: string; canvas: number }
type History = { steps: Frame[]; cursor: number }

function append({ steps, cursor }: History, frame: Frame): History {
  const next = [...steps.slice(0, cursor + 1), frame].slice(-51)
  return { steps: next, cursor: next.length - 1 }
}

export function useCanvasHistory(initial: Workflow, catalog: Catalog, warn: (message: string) => void) {
  const [{ steps, cursor }, update] = useState<History>(() => ({
    steps: [{ graph: initial, selected: children(initial).slice(0, 1), canvas: 0 }], cursor: 0,
  }))

  // 选中拼图只更新当前记录。撤销一次就能同时恢复拼图、连线和选区。
  const navigate = useCallback((scope: string | undefined, selected: string[] = []) => {
    update(({ steps, cursor }) => {
      const next = steps.slice()
      next[cursor] = { ...steps[cursor], scope, selected }
      return { steps: next, cursor }
    })
  }, [])

  const scope = steps[cursor].scope
  const select = useCallback((selected: string[]) => navigate(scope, selected), [navigate, scope])

  const apply = useCallback((next: Workflow, selection?: string[], onError = warn) => {
    try {
      const text = JSON.stringify(next)
      const graph = parseWorkflow(text, catalog)
      update(prev => {
        const current = prev.steps[prev.cursor]
        if (text === JSON.stringify(current.graph)) return prev
        // 应用 JSON 后，当前组合可能已移除。返回仍然存在的最近一层。
        let scope = current.scope
        if (scope && !Object.hasOwn(graph.groups ?? {}, scope)) {
          const parent = parents(current.graph)
          do { scope = parent.get(scope) } while (scope && !Object.hasOwn(graph.groups ?? {}, scope))
        }
        const visible = new Set(children(graph, scope))
        const selected = (selection ?? current.selected).filter(id => visible.has(id))
        return append(prev, { graph, selected, scope, canvas: current.canvas })
      })
      warn('')
      return true
    } catch (e) {
      onError((e as Error).message)
      return false
    }
  }, [catalog, warn])

  // 文件已经过校验。导入、撤销导入和重做时都要按对应画布重新适配视野。
  function replace(graph: Workflow) {
    update(prev => append(prev, { graph, selected: [], canvas: prev.steps[prev.cursor].canvas + 1 }))
    warn('')
  }

  function move(delta: number) {
    update(({ steps, cursor }) => ({
      steps, cursor: Math.max(0, Math.min(steps.length - 1, cursor + delta)),
    }))
    warn('')
  }

  return { ...steps[cursor], select, navigate, apply, replace, move, canUndo: cursor > 0, canRedo: cursor < steps.length - 1 }
}
