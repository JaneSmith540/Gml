import { useEffect, useState } from 'react'
import { projectName, send } from './runtime'
import { starter, type Start } from './starter'
import { restoreDraft, type Catalog, type Workflow } from './workflow'

const key = (start: Start) => 'gml.canvas.' + start
export type Draft = { graph: Workflow; writable: boolean; revision?: number; changed?: boolean }

function browserDraft(catalog: Catalog, start: Start): Draft {
  try {
    const saved = localStorage.getItem(key(start))
    return { graph: saved ? restoreDraft(saved, catalog).graph : starter(start), writable: true }
  } catch {
    // 例如暂时缺少某个数据源。先保留无法解析的原稿。
    return { graph: starter(start), writable: false }
  }
}

export function useDraft(catalog: Catalog, start: Start) {
  const [draft, setDraft] = useState(() => projectName ? undefined : browserDraft(catalog, start))
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (!projectName) return
    let active = true
    send<{ graph: Workflow | null; revision: number }>('project/load', { workspace: start })
      .then(({ graph, revision }) => {
        if (!active) return
        const parsed = graph === null ? { graph: starter(start) } : restoreDraft(JSON.stringify(graph), catalog)
        setDraft({ ...parsed, revision, writable: true })
      })
      .catch(e => { if (active) setError(e.message) })
    return () => { active = false }
  }, [catalog, start, attempt])
  return { draft, error, retry() { setError(''); setAttempt(n => n + 1) } }
}

export function useSaveDraft(start: Start, initial: Draft, graph: Workflow) {
  const [saved, setSaved] = useState(initial.writable)
  const [committed, commit] = useState(initial)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const pending = Boolean(projectName && (busy || committed.changed || graph !== committed.graph))

  useEffect(() => {
    if (projectName || !initial.writable) return
    try {
      localStorage.setItem(key(start), JSON.stringify(graph))
      setSaved(true)
    } catch { setSaved(false) }
  }, [start, graph, initial])

  // 一次只发一份草稿。等待期间的多次编辑合并为最新画布，收到修订号后再保存。
  useEffect(() => {
    if (!pending && error) setError('')
    if (!pending || busy || error) return
    setBusy(true)
    send<{ revision: number }>('project/save', { workspace: start, revision: committed.revision, graph })
      .then(({ revision }) => commit({ graph, revision, writable: true }))
      .catch(e => setError(e.message))
      .finally(() => setBusy(false))
  }, [start, graph, committed, pending, busy, error])

  useEffect(() => {
    if (!pending) return
    function protect(event: BeforeUnloadEvent) {
      event.preventDefault()
      event.returnValue = true
    }
    window.addEventListener('beforeunload', protect)
    return () => window.removeEventListener('beforeunload', protect)
  }, [pending])

  const status = pending ? error ? '画布未保存' : '正在保存…'
    : committed.revision ? '已保存到项目' : '项目已打开'
  return { saved, pending, error, status, retry: () => setError('') }
}
