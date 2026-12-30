import { useEffect, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Download, Save, Settings2, X } from 'lucide-react'
import { send, type SaveChoice } from './runtime'
import type { Start } from './starter'
import type { RunResult } from './ResultPanel'
import { display } from './ObjectPreview'
import './column-stats.css'

const standard = ['类型', '空值数', '空值比例', '唯一值数', '最小值', '平均值', '最大值']
const available = [...standard, '中位数', '标准差']
type Settings = { columns?: Set<string>; metrics: string[]; missing: boolean; order: string; distribution: boolean }
export const defaultOverview: Settings = { metrics: standard, missing: false, order: 'original', distribution: true }
type Profile = { name: string; metrics: Record<string, unknown>; bins?: number[]; top?: [unknown, number][] }


function Distribution({ item }: { item: Profile }) {
  if (item.bins) {
    const max = Math.max(...item.bins)
    return <div className="histogram" title={`从最小值到最大值，各区间行数为 ${item.bins.join('、')}`}>
      {item.bins.map((n, i) => <i key={i} style={{ height: n / max * 100 + '%' }} />)}
    </div>
  }
  return item.top?.map(([label, count]) => `${display(label)} × ${count}`).join('、') || '—'
}

type Props = {
  workspace: Start; result: RunResult; table: RunResult['preview']['tables'][number]; indices: number[]
  settings: Settings; configure: (settings: Settings) => void; busy: boolean
  onSave: (choice: SaveChoice) => Promise<string>
}

function Options({ names, settings, configure, close }: Pick<Props, 'settings' | 'configure'> & {
  names: string[]; close: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => { ref.current?.showModal() }, [])
  const [query, search] = useState('')
  const [draft, edit] = useState(settings)
  const chosen = draft.columns ?? new Set(names)
  const visible = names.filter(name => name.toLowerCase().includes(query.trim().toLowerCase()))
  function toggle(items: string[], add: boolean) {
    const columns = new Set(chosen)
    for (const name of items) {
      if (add) columns.add(name)
      else columns.delete(name)
    }
    edit({ ...draft, columns: columns.size === names.length ? undefined : columns })
  }
  return (
    <dialog ref={ref} onClose={close} className="overview-dialog" aria-label="自定义列概览">
      <header>自定义列概览<button aria-label="取消设置" onClick={() => ref.current?.close()}><X /></button></header>
      <div className="overview-options">
        <section>
          <h3>数据列 · 已选 {chosen.size} / {names.length}</h3>
          <input type="search" placeholder="查找数据列" value={query} onChange={e => search(e.target.value)} />
          <div><button onClick={() => toggle(visible, true)}>全选{query && '匹配列'}</button>
            <button onClick={() => toggle(visible, false)}>清除{query && '匹配列'}</button></div>
          <div className="overview-list">
            {visible.map(name => <label key={name}>
              <input type="checkbox" checked={chosen.has(name)} onChange={e => toggle([name], e.target.checked)} />{name}
            </label>)}
            {!visible.length && <small>没有匹配的列</small>}
          </div>
        </section>
        <section>
          <h3>统计指标</h3>
          {available.map(name => <label key={name} title={name === '标准差' ? '样本标准差，至少需要两个有效数值' : undefined}>
            <input type="checkbox" checked={draft.metrics.includes(name)} onChange={e => {
              const metrics = available.filter(key => key === name ? e.target.checked : draft.metrics.includes(key))
              edit({ ...draft, metrics })
            }} />{name}
          </label>)}
          <label><input type="checkbox" checked={draft.distribution}
            onChange={e => edit({ ...draft, distribution: e.target.checked })} />分布图（仅预览）</label>
        </section>
      </div>
      <footer><button onClick={() => { edit(defaultOverview); search('') }}>恢复默认</button>
        <button disabled={!chosen.size || !draft.metrics.length}
          onClick={() => { configure(draft); ref.current?.close() }}>应用设置</button></footer>
    </dialog>
  )
}

function metric(item: Profile, field: string) {
  const value = item.metrics[field]
  if (field === '空值比例' && typeof value === 'number') return (value * 100).toFixed(2) + '%'
  return display(value)
}

export function ColumnStats({ workspace, result, table, indices, settings, configure, onSave, busy }: Props) {
  const { runId, target, limit } = result
  const fold = result.preview.fold ?? undefined
  const { columns, metrics, missing, order, distribution } = settings
  const matches = indices.filter(i => (!columns || columns.has(table.columns[i])) && (!missing || table.profiles[i].nulls))
  if (order === 'missing') matches.sort((a, b) => table.profiles[b].nulls - table.profiles[a].nulls)
  if (order === 'name') matches.sort((a, b) => table.columns[a].localeCompare(table.columns[b], 'zh-CN'))
  const [page, move] = useState(0)
  const [editing, edit] = useState(false)
  const start = page < matches.length ? page : 0
  const names = matches.map(i => table.columns[i])
  const key = JSON.stringify(names.slice(start, start + limit))
  const [records, show] = useState<Profile[]>()
  const [error, warn] = useState('')
  const [notice, inform] = useState('')
  const scope = JSON.stringify([matches, metrics])
  useEffect(() => { move(0); inform('') }, [scope])
  useEffect(() => {
    let live = true
    show(undefined)
    warn('')
    if (key === '[]') return
    const timer = setTimeout(() => {
      send<{ columns: Profile[] }>('column-stats', {
        workspace, runId, target, table: table.key, fold, columns: JSON.parse(key), metrics, distribution,
      }).then(data => { if (live) show(data.columns) })
        .catch(e => { if (live) warn(e.message) })
    }, 140)
    return () => { live = false; clearTimeout(timer) }
  }, [workspace, runId, target, table.key, fold, key, metrics, distribution])
  async function save(kind: 'profile' | 'profile-csv') {
    try {
      inform(await onSave({ kind, table: table.key, fold, columns: names, metrics }))
    } catch (e) { inform((e as Error).message) }
  }
  return <>
    <div className="overview-bar">
      <button onClick={() => edit(true)}><Settings2 />自定义概览</button>
      {editing && <Options names={table.columns} settings={settings} configure={configure} close={() => edit(false)} />}
      <label><input type="checkbox" checked={missing} onChange={e => configure({ ...settings, missing: e.target.checked })} />仅看缺失列</label>
      <select aria-label="概览排序" value={order} onChange={e => configure({ ...settings, order: e.target.value })}>
        <option value="original">原表顺序</option><option value="missing">缺失率从高到低</option><option value="name">按列名排序</option>
      </select>
      <span>{names.length} 列</span>
      <button disabled={busy || !names.length} onClick={() => save('profile')} title="保存全部匹配列的统计结果，作为数据对象供其他拼图使用">
        <Save />存入对象栏</button>
      <button disabled={busy || !names.length} onClick={() => save('profile-csv')}><Download />下载概览 CSV</button>
    </div>
    {notice && <div className="overview-notice" role="status">{notice}
      <button aria-label="关闭概览提示" onClick={() => inform('')}><X /></button></div>}
    {names.length > limit && <div className="result-pages">
      <span>{start + 1}–{Math.min(start + limit, names.length)} / {names.length} 列</span>
      <button aria-label="上一组列" disabled={!start} onClick={() => move(start - limit)}><ChevronLeft /></button>
      <button aria-label="下一组列" disabled={start + limit >= names.length} onClick={() => move(start + limit)}><ChevronRight /></button>
    </div>}
    <div className="result-scroll" key={key}>
      {!names.length ? <p>没有匹配的列，请调整搜索或筛选条件。</p> : error ? <p role="alert">{error}</p> : !records ? <p>正在统计…</p> :
        <table aria-label="列统计">
          <thead><tr><th>列名</th>{metrics.map(field => <th key={field}>{field}</th>)}
            {distribution && <th>分布或常见值</th>}</tr></thead>
          <tbody>{records.map(item => <tr key={item.name}>
            <th scope="row" title={item.name}>{item.name}</th>
            {metrics.map(field => <td key={field} data-null={field === '空值数' && !!item.metrics[field]}
              title={String(item.metrics[field] ?? '—')}>{metric(item, field)}</td>)}
            {distribution && <td><Distribution item={item} /></td>}
          </tr>)}</tbody>
        </table>}
    </div>
  </>
}
