import { useLayoutEffect, useRef, useState } from 'react'
import { ArrowUpFromLine, Cable, Link2, RotateCcw, Settings2, SlidersHorizontal, X } from 'lucide-react'
import { isPublic, type Choice, type Choices } from './groupInterface'
import { title } from './starter'
import type { Catalog, Group, GroupInterface, Workflow } from './workflow'
import './interface-editor.css'

const tabs = [
  { key: 'inputs', label: '输入', Icon: Cable },
  { key: 'outputs', label: '输出', Icon: ArrowUpFromLine },
  { key: 'params', label: '参数', Icon: SlidersHorizontal },
] as const

type Props = {
  group: Group
  choices: Choices
  graph: Workflow
  catalog: Catalog
  save: (settings: GroupInterface | undefined, onError: (message: string) => void) => boolean
  close: () => void
}

export function InterfaceEditor({ group, choices, graph, catalog, save, close }: Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [tab, select] = useState<keyof Choices>(() => tabs.find(t => choices[t.key].length)?.key ?? 'inputs')
  const [draft, edit] = useState<GroupInterface>(group.interface ?? {})
  const [query, search] = useState('')
  const [error, report] = useState('')
  const names = useRef(new Map<string, string>())
  const keyword = query.trim().toLowerCase()
  const rows = choices[tab].map(item => {
    const block = graph.nodes[item.owner]
    const source = title(block, catalog[block.type])
    const label = item.label.startsWith(source + ' · ') ? item.label.slice(source.length + 3) : item.label
    return { item, source, label }
  }).filter(({ item, source }) => !keyword ||
    [source, item.key, item.label, group.interface?.[tab]?.[item.key]].join(' ').toLowerCase().includes(keyword))
  useLayoutEffect(() => {
    const panel = dialog.current!
    panel.showModal()
    return () => panel.close()
  }, [])

  function update(item: Choice, name?: string | null) {
    report('')
    const entries: Record<string, string | null> = { ...draft[tab] }
    if (name === undefined) delete entries[item.key]
    else entries[item.key] = name
    const next = { ...draft, [tab]: entries }
    if (!Object.keys(entries).length) delete next[tab]
    edit(next)
  }

  function toggle(item: Choice, label: string, checked: boolean) {
    if (!checked) {
      const previous = draft[tab]?.[item.key]
      if (typeof previous === 'string') names.current.set(tab + '.' + item.key, previous)
      return update(item, tab === 'params' ? undefined : null)
    }
    const fallback = item.auto ? undefined : Array.from(label).slice(0, 40).join('')
    update(item, names.current.get(tab + '.' + item.key) ?? fallback)
  }

  // 自动显示的端口不必保存名称。公开参数和额外选出的出口要保留显式绑定。
  function submit() {
    const result = structuredClone(draft)
    for (const { key } of tabs) {
      const entries = result[key]
      if (!entries) continue
      for (const item of choices[key]) {
        const name = entries[item.key]
        if (typeof name !== 'string') continue
        if (!name.trim() && item.auto) delete entries[item.key]
        else entries[item.key] = name.trim() || Array.from(item.label).slice(0, 40).join('')
      }
      if (!Object.keys(entries).length) delete result[key]
    }
    if (save(Object.keys(result).length ? result : undefined, report)) close()
  }

  return <dialog ref={dialog} className="interface-editor" aria-label="设置公开项" onCancel={close}
    onKeyDown={event => event.stopPropagation()}>
    <header>
      <Settings2 /><h2>设置公开项</h2><span title={group.name}>{group.name}</span>
      <button onClick={close} aria-label="关闭公开项设置"><X /></button>
    </header>
    <nav aria-label="公开项类别">
      {tabs.map(({ key, label, Icon }) => <button key={key} aria-pressed={key === tab} aria-label={label}
        onClick={() => { select(key); search('') }}>
        <Icon />{label}<span>{choices[key].filter(item => isPublic(item, draft[key]?.[item.key])).length}</span>
      </button>)}
    </nav>
    <p>{tab === 'params' ? '勾选后可以在组合侧栏直接调整，内部拼图会同步更新。'
      : '勾选要显示在组合外的端口。已接线的端口需先断开才能隐藏。'}</p>
    {choices[tab].length > 6 && <div className="interface-search">
      <input type="search" value={query} placeholder="搜索拼图、字段或对外名称" aria-label="搜索公开项"
        onChange={event => search(event.target.value)} />
    </div>}
    {!!rows.length && <div className="interface-columns"><span>内部来源</span><span>对外名称</span></div>}
    <div className="interface-table" key={tab + keyword}>
      {!rows.length && <p>{keyword ? '没有匹配的公开项。' : '当前没有可公开的' + tabs.find(t => t.key === tab)!.label + '。'}</p>}
      {rows.map(({ item, source, label }) => {
        const name = draft[tab]?.[item.key]
        const checked = isPublic(item, name)
        const description = source + ' · ' + label
        return <div className="interface-row" key={item.key}>
          <label title={description + ' (' + item.key + ')'}>
            <input type="checkbox" aria-label={'公开 ' + description} checked={checked} disabled={item.connected}
              onChange={e => toggle(item, label, e.target.checked)} />
            <span>{label}<small>{source} · {item.owner}</small></span>
            {item.connected && <Link2 aria-label="已接线" />}
          </label>
          <input aria-label={description + ' 的对外名称'} maxLength={40} disabled={!checked}
            placeholder={checked ? item.label : '未公开'} value={checked ? name ?? '' : ''}
            onChange={e => update(item, e.target.value)} />
        </div>
      })}
    </div>
    {error && <p role="alert">{error}</p>}
    <footer>
      <button onClick={() => { names.current.clear(); report(''); edit({}) }} title="恢复全部输入、输出和参数的默认公开方式"><RotateCcw />恢复默认</button>
      <button onClick={close}>取消</button>
      <button className="apply-interface" onClick={submit}>应用</button>
    </footer>
  </dialog>
}
