import { useEffect, useMemo, useState } from 'react'
import type { RunResult } from './ResultPanel'
import type { Start } from './starter'
import type { Workflow } from './workflow'

const token = document.querySelector<HTMLMetaElement>('meta[name="gml-token"]')?.content
export const canUpload = Boolean(token && document.querySelector('meta[name="gml-upload"]'))

export async function send<T>(action: string, data: File | object): Promise<T> {
  const headers = new Headers({ 'X-GML-Token': token ?? '' })
  if (data instanceof File) {
    headers.set('Content-Type', 'application/octet-stream')
    headers.set('X-GML-File', encodeURIComponent(data.name))
  } else {
    headers.set('Content-Type', 'application/json')
  }
  let response, body
  try {
    response = await fetch('/api/' + action, {
      method: 'POST', headers, body: data instanceof File ? data : JSON.stringify(data),
    })
    body = await response.json()
  } catch {
    throw Error('无法连接到本机服务，请检查终端中的启动地址并刷新画布。')
  }
  if (!response.ok) {
    const { nodeId, message } = body.error
    throw Error(nodeId ? '拼图 ' + nodeId + ' · ' + message : message)
  }
  return body
}

type State = { signature: string; result?: RunResult; error?: string }

export function useRuntime(workspace: Start, graph: Workflow) {
  const [busy, setBusy] = useState(false)
  const [state, setState] = useState<State>()
  // 只比较影响计算的字段。移动或改名时可以继续翻页。
  const signature = useMemo(() => JSON.stringify(Object.entries(graph.nodes)
    .map(([id, node]) => [id, node.type, node.inputs, node.params])), [graph])
  useEffect(() => {
    if (state && state.signature !== signature) setState(undefined)
  }, [signature, state])

  const current = state?.signature === signature ? state : undefined
  async function request(action: 'run' | 'run-all' | 'page' | 'reset', payload: object) {
    if (busy) return
    setBusy(true)
    try {
      const result = await send<RunResult>(action, payload)
      setState(action === 'reset' ? undefined : { signature, result })
    } catch (e) {
      setState({ signature, error: (e as Error).message })
    } finally {
      setBusy(false)
    }
  }

  return {
    enabled: Boolean(token),
    busy, result: current?.result, error: current?.error,
    close: () => setState(undefined),
    run: (target: string) => request('run', { workspace, graph, target }),
    runAll: () => request('run-all', { workspace, graph }),
    page: (offset: number, fold?: number) => request('page', {
      workspace, runId: current?.result?.runId, target: current?.result?.target, offset, fold,
    }),
    view: (target: string) => request('page', { workspace, runId: current?.result?.runId, target, offset: 0 }),
    reset: () => {
      if (window.confirm('重启会清空所有起点的运行结果。画布和已选文件会保留，确定继续吗？')) {
        void request('reset', {})
      }
    },
  }
}
