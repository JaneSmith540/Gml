import { useId, useRef, useState } from 'react'
import { Download, Ellipsis, Package, Save, X } from 'lucide-react'
import type { ArtifactKind, SaveChoice } from './runtime'

const destination = document.querySelector('meta[name="gml-output"]') ? '工件写入输出目录' : '工件保存为 ZIP'
const labels = {
  model: { action: '保存模型', scope: '训练好的模型' },
  preprocessor: { action: '保存预处理器', scope: '预处理规则' },
  report: { action: '保存评估结果', scope: '整体指标和全部分折得分' },
}

type Props = {
  kind: ArtifactKind | null
  table?: { key: string; label: string; total: number }
  fold?: number
  busy: boolean
  children?: React.ReactNode
  onSave: (choice: SaveChoice) => Promise<string>
}

export function ResultActions({ kind, table, fold, busy, onSave, children }: Props) {
  const [notice, show] = useState<{ text: string; failed?: boolean }>()
  const id = useId()
  const menu = useRef<HTMLDivElement>(null)
  async function save(choice: SaveChoice) {
    show({ text: choice.kind === 'csv' ? '正在生成 CSV…' : '正在保存…' })
    try {
      show({ text: await onSave(choice) })
    } catch (error) {
      show({ text: (error as Error).message, failed: true })
    }
  }
  const scope = table && [table.label, fold && `第 ${fold} 折`, `全部 ${table.total} 行`].filter(Boolean).join(' · ')
  return <>
    {notice && <div className="result-notice">
      <span role={notice.failed ? 'alert' : 'status'}>{notice.text}</span>
      <button disabled={busy} aria-label="关闭保存提示" onClick={() => show(undefined)}><X /></button>
    </div>}
    {table && <button aria-label="更多预览操作" popoverTarget={id} onClick={event => {
      const box = event.currentTarget.getBoundingClientRect()
      const style = menu.current!.style
      style.right = Math.max(8, innerWidth - box.right) + 'px'
      const above = box.bottom + 215 > innerHeight && box.top > 215
      style.top = above ? 'auto' : box.bottom + 5 + 'px'
      style.bottom = above ? innerHeight - box.top + 5 + 'px' : 'auto'
    }}><Ellipsis /></button>}
    <div className={table ? 'result-more' : 'result-actions'} ref={menu} id={id}
      popover={table ? 'auto' : undefined} onClick={event => {
        if (table && (event.target as Element).closest('button')) event.currentTarget.hidePopover()
      }}>
      {kind && <button disabled={busy} aria-label={labels[kind].action}
        aria-description={labels[kind].scope + ' · ' + destination} onClick={() => save({ kind })}>
        <Package /><span>{labels[kind].action}</span>
      </button>}
      {table && <button disabled={busy} aria-label="保存数据" aria-description={scope + ' · Parquet · ' + destination}
        onClick={() => save({ kind: 'data', table: table.key, fold })}>
        <Save /><span>保存数据</span>
      </button>}
      {table && <button disabled={busy} aria-label="下载 CSV" aria-description={scope}
        onClick={() => save({ kind: 'csv', table: table.key, fold })}>
        <Download /><span>下载 CSV</span>
      </button>}
      {children}
    </div>
  </>
}
