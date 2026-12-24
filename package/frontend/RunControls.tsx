import { useState } from 'react'
import { Play } from 'lucide-react'
import type { Piece } from './workflow'

type Props = { id: string; piece: Piece; busy: boolean; run: (target: string) => void }

export function RunControls({ id, piece, busy, run }: Props) {
  const [target, choose] = useState(id)
  const outputs = Object.entries(piece.outputLabels)
  const named = outputs.length > 1 || (outputs.length === 1 && outputs[0][0] !== 'output')
  return <div className="run-controls">
    {named && <select aria-label="运行目标" title="选择要查看的输出" value={target}
      disabled={busy} onChange={e => choose(e.target.value)}>
      <option value={id}>拼图概览</option>
      {outputs.map(([name, label]) =>
        <option key={name} value={id + '.' + name}>{label}</option>)}
    </select>}
    <button aria-label="运行至此" disabled={busy} onClick={event => {
      const field = event.currentTarget.closest('aside')?.querySelector<HTMLElement>('[aria-invalid=true], .choose-file:disabled')
      if (field) {
        for (let parent = field.parentElement; parent; parent = parent.parentElement) {
          if (parent instanceof HTMLDetailsElement) parent.open = true
        }
        field.scrollIntoView({ block: 'nearest' })
        field.focus()
        return
      }
      run(target)
    }}>
      <Play />{busy ? '请稍候…' : '运行至此'}
    </button>
  </div>
}
