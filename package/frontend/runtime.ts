import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { RunResult } from './ResultPanel'
import type { Start } from './starter'
import { objectLabel, type ObjectEntry } from './objectRefs'
import type { ImportanceControls, PermutationResult } from './ObjectPreview'
import type { Workflow } from './workflow'

const token = document.querySelector<HTMLMetaElement>('meta[name="gml-token"]')?.content
export const projectName = document.querySelector<HTMLMetaElement>('meta[name="gml-project"]')?.content
export const canUpload = Boolean(token && document.querySelector('meta[name="gml-upload"]'))

type MissingDetails = {
  algorithm: string; stage: string; fold?: number; columnCount: number
  missingColumns: { name: string; count: number }[]; hint: string
}
class MissingValues extends Error {
  nodeId: string
  details: MissingDetails
  constructor(message: string, nodeId: string, details: MissingDetails) {
    super(message)
    this.nodeId = nodeId
    this.details = details
  }
}

async function post(action: string, data: File | object) {
  const headers = new Headers({ 'X-GML-Token': token ?? '' })
  if (data instanceof File) {
    headers.set('Content-Type', 'application/octet-stream')
    headers.set('X-GML-File', encodeURIComponent(data.name))
  } else {
    headers.set('Content-Type', 'application/json')
  }
  let response
  try {
    response = await fetch('/api/' + action, {
      method: 'POST', headers, body: data instanceof File ? data : JSON.stringify(data),
    })
  } catch {
    throw Error('无法连接到本机服务，请检查终端中的启动地址并刷新画布。')
  }
  if (!response.ok) {
    const failure = (await response.json().catch(() => null))?.error
    if (!failure?.message) throw Error('本机服务未能完成请求，请检查服务状态后重试。')
    if (failure.code === 'MISSING_FEATURE_VALUES' && failure.nodeId && failure.details?.missingColumns) {
      throw new MissingValues(failure.message, failure.nodeId, failure.details)
    }
    throw Error(failure.nodeId ? '拼图 ' + failure.nodeId + ' · ' + failure.message : failure.message)
  }
  return response
}

export async function send<T>(action: string, data: File | object): Promise<T> {
  return (await post(action, data)).json()
}

export type ArtifactKind = 'model' | 'preprocessor' | 'report'
export type SaveChoice = { kind: 'data' | 'csv'; table: string; fold?: number } | { kind: ArtifactKind }
  | { kind: 'profile' | 'profile-csv'; table: string; fold?: number; columns: string[]; metrics: string[] }

async function deliver(response: Response, filename: string) {
  if (response.headers.get('Content-Type')?.startsWith('application/json')) {
    const { folder, files } = await response.json()
    return `已保存到 ${folder} · ${files.join('、')}`
  }
  const url = URL.createObjectURL(await response.blob())
  const link = document.createElement('a')
  link.href = url
  link.download = filename
  link.click()
  setTimeout(() => URL.revokeObjectURL(url), 30000)
  return '已请求下载 ' + filename
}

export async function downloadBundle(graph: Workflow) {
  const response = await post('bundle', { graph })
  if (!response.headers.get('Content-Type')?.startsWith('application/zip')) {
    throw Error('没有收到 ZIP 运行包，请检查本机服务后重试。')
  }
  await deliver(response, 'gml-workflow.zip')
}

type Directory = { objects: ObjectEntry[] }
type State = { signature: string; result?: RunResult; error?: string; missing?: MissingValues }

export function useRuntime(workspace: Start, graph: Workflow) {
  const [busy, setBusy] = useState(false)
  const [state, setState] = useState<State>()
  const [latest, setLatest] = useState<State>()
  const [objects, setObjects] = useState<ObjectEntry[]>([])
  const [objectError, setObjectError] = useState('')
  const revision = useRef(0)
  const refresh = useCallback(async () => {
    if (!token) return
    const current = ++revision.current
    try {
      const directory = await send<Directory>('objects', { workspace })
      if (current === revision.current) {
        setObjects(directory.objects)
        setObjectError('')
      }
    } catch (e) {
      if (current === revision.current) setObjectError((e as Error).message)
    }
  }, [workspace])
  useEffect(() => { void refresh() }, [refresh])

  async function renameObject(id: string, name: string) {
    if (busy) throw Error('请等运行结束后再改名。')
    setBusy(true)
    try {
      const directory = await send<Directory>('rename-object', { workspace, id, name })
      revision.current++
      setObjects(directory.objects)
      setObjectError('')
    } finally {
      setBusy(false)
    }
  }

  // 只比较影响计算的字段。移动或改名时可以继续翻页。
  const signature = useMemo(() => JSON.stringify(Object.entries(graph.nodes)
    .map(([id, node]) => [id, node.type, node.inputs, node.params])), [graph])
  useEffect(() => {
    if (state && state.signature !== signature) setState(undefined)
  }, [signature, state])

  const current = state?.signature === signature ? state : undefined
  const lastRun = latest?.signature === signature ? latest.result : undefined
  // 使用当前预览的模型版本。计算失败时保留模型和已填写的设置，允许直接修正。
  const importance: ImportanceControls = {
    busy,
    sources: useMemo(() => objects.filter(entry => entry.kind === 'data').reverse().map(entry => ({
      id: entry.id, label: objectLabel(entry) + ' · ' + entry.rows + ' 行 · ' + entry.output,
    })), [objects]),
    async calculate(options) {
      if (busy || !current?.result) throw Error('请等模型预览加载完成后再计算。')
      const { runId, target } = current.result
      setBusy(true)
      try {
        return await send<PermutationResult>('importance', { workspace, runId, target, ...options })
      } finally {
        setBusy(false)
      }
    },
  }

  async function save(choice: SaveChoice) {
    if (busy || !current?.result) throw Error('请等运行结束后再保存。')
    const { runId, target } = current.result
    setBusy(true)
    try {
      const ref = { workspace, runId, target }
      const scope = 'table' in choice
        ? choice.table + (choice.fold ? '-fold-' + choice.fold : '') : choice.kind
      const name = `gml-${target}-${scope}`
      if (choice.kind === 'profile' || choice.kind === 'profile-csv') {
        const { kind, ...selection } = choice
        if (kind === 'profile-csv') {
          return await deliver(await post('download', { ...ref, ...selection }), name + '-profile.csv')
        }
        const saved = await send<Directory & { id: string }>('profile-object', { ...ref, ...selection })
        revision.current++
        setObjects(saved.objects)
        setObjectError('')
        const item = saved.objects.find(entry => entry.id === saved.id)!
        return `已存入对象栏 · ${item.name} v${item.version} · ${item.rows} 行`
      }
      if (choice.kind === 'csv') {
        const response = await post('download', { ...ref, table: choice.table, fold: choice.fold })
        return await deliver(response, name + '.csv')
      }
      return await deliver(await post('save', { ...ref, ...choice }), name + '.zip')
    } finally {
      setBusy(false)
    }
  }

  async function request(action: 'run' | 'run-all' | 'page' | 'reset' | 'object-preview', payload: object) {
    if (busy) return
    setBusy(true)
    try {
      const result = await send<RunResult & Partial<Directory>>(action, payload)
      if (result.objects) {
        revision.current++
        setObjects(result.objects)
        setObjectError('')
      }
      const next = action === 'reset' ? undefined : { signature, result }
      if (!result?.objectId) setLatest(next)
      setState(next)
    } catch (e) {
      setState({ signature, error: (e as Error).message, missing: e instanceof MissingValues ? e : undefined })
    } finally {
      setBusy(false)
    }
  }

  return {
    enabled: Boolean(token), objects, objectError, refresh, renameObject,
    inspectObject: (item: ObjectEntry) => request('object-preview', { workspace, kind: item.kind, id: item.id }),
    hasResult: (target: string) => Boolean(lastRun?.targets.includes(target)),
    inspectPiece: (target: string) => {
      if (!lastRun?.targets.includes(target)) return
      if (lastRun.target === target) setState(latest)
      else void request('page', { workspace, runId: lastRun.runId, target, offset: 0 })
    },
    save, importance,
    busy, result: current?.result, error: current?.error, missing: current?.missing,
    close: () => setState(undefined),
    run: (target: string) => request('run', { workspace, graph, target }),
    runAll: () => request('run-all', { workspace, graph }),
    page: (offset: number, fold?: number) => request('page', {
      workspace, runId: current?.result?.runId, target: current?.result?.target, offset, fold,
    }),
    view: (target: string) => request('page', { workspace, runId: current?.result?.runId, target, offset: 0 }),
    reset: () => {
      if (window.confirm('重启会清空运行缓存。对象栏、画布和已选文件会保留，确定继续吗？')) {
        void request('reset', {})
      }
    },
  }
}
