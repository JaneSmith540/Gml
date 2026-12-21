import { useState } from 'react'
import { Download, Save, X } from 'lucide-react'
import type { ArtifactKind, SaveChoice } from './runtime'

const destination = document.querySelector('meta[name="gml-output"]') ? '工件写入输出目录' : '工件保存为 ZIP'
const labels = {
  model: { action: '保存模型', scope: '模型和预处理规则' },
  preprocessor: { action: '保存预处理器', scope: '预处理规则' },
  report: { action: '保存评估结果', scope: '整体指标和全部分折得分' },
}

type Props = {
  kind: ArtifactKind | null
  table?: { key: string; label: string; total: number }
  fold?: number
  busy: boolean
  onSave: (choice: SaveChoice) => Promise<string>
}

export function ResultActions({ kind, table, fold, busy, onSave }: Props) {
  const [notice, show] = useState<{ text: string; failed?: boolean }>()
  async function save(choice: SaveChoice) {
    show({ text: choice.kind === 'csv' ? '正在生成 CSV…' : '正在保存…' })
    try {
      show({ text: await onSave(choice) })
    } catch (error) {
      show({ text: (error as Error).message, failed: true })
    }
  }
  const scope = table
    ? [table.label, fold && `第 ${fold} 折`, `全部 ${table.total} 行`].filter(Boolean).join(' · ')
    : kind && labels[kind].scope
  return <div className="result-actions">
    {notice ? <>
      <span role={notice.failed ? 'alert' : 'status'}>{notice.text}</span>
      <button disabled={busy} aria-label="关闭保存提示" onClick={() => show(undefined)}><X /></button>
    </> : <span>{kind === 'report' && table ? '评估含全部折，数据按预览保存' : scope} · {destination}</span>}
    {kind && <button disabled={busy} title={labels[kind].scope} onClick={() => save({ kind })}>
      <Save />{labels[kind].action}
    </button>}
    {table && <button disabled={busy} title={'保存为 Parquet · ' + scope}
      onClick={() => save({ kind: 'data', table: table.key, fold })}>
      <Save />保存数据
    </button>}
    {table && <button disabled={busy} title={'下载 CSV · ' + scope}
      onClick={() => save({ kind: 'csv', table: table.key, fold })}>
      <Download />下载 CSV
    </button>}
  </div>
}
