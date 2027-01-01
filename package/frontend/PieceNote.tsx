import { useLayoutEffect, useRef, useState, type CSSProperties } from 'react'
import { useInternalNode, useStore, useViewport } from '@xyflow/react'
import { Check, ChevronDown, ChevronUp, MessageSquareText, Pencil, Trash2 } from 'lucide-react'
import type { Block } from './workflow'
import './piece-note.css'

export function NoteButton({ name, open }: { name: string; open: () => void }) {
  return <button className="note-pin nodrag nopan" title="查看便条" aria-label={'查看便条 ' + name}
    onDoubleClick={e => e.stopPropagation()} onClick={e => { e.stopPropagation(); open() }}>
    <MessageSquareText />
  </button>
}

type Props = {
  id: string
  name: string
  comments: Block['comments']
  save: (comments: Block['comments']) => boolean
  close: () => void
}

// 便条在画布上独立定位，不参与拼图的尺寸测量和连线路径计算。
function useNotePosition(id: string) {
  const node = useInternalNode(id)
  const { x, y, zoom } = useViewport()
  const width = useStore(state => state.width)
  const height = useStore(state => state.height)
  if (!node?.measured.width || !node.measured.height) return
  const point = node.internals.positionAbsolute
  const center = x + (point.x + node.measured.width / 2) * zoom
  const top = y + point.y * zoom - 24 * zoom - 16
  const bottom = y + (point.y + node.measured.height) * zoom + 16
  const size = Math.min(296, width - 16)
  const left = Math.max(8, Math.min(center - size / 2, width - size - 8))
  const above = top - (left < 328 ? 72 : 0)
  const below = above < 220 && height - bottom > above
  const room = below ? height - bottom : above
  return {
    below, lines: Math.max(2, Math.min(8, Math.floor((room - 100) / 23))),
    style: {
      left, width: size, ...(below ? { top: bottom } : { bottom: 'calc(100% - ' + top + 'px)' }),
      '--tip': Math.max(18, Math.min(center - left, size - 18)) + 'px',
    } satisfies CSSProperties & { '--tip': string },
  }
}

export function PieceNote({ id, name, comments, save, close }: Props) {
  const position = useNotePosition(id)
  const text = comments?.before?.map(line => line.replace(/^# ?/, '')).join('\n') ?? ''
  const [draft, setDraft] = useState<string | undefined>(comments?.before?.length ? undefined : '')
  const editing = draft !== undefined
  const [expanded, expand] = useState(false)
  const area = useRef<HTMLTextAreaElement>(null)
  const scroll = useRef(0)
  const [long, setLong] = useState(false)
  const lines = position?.lines ?? 8

  useLayoutEffect(() => {
    const field = area.current
    if (!field) return
    if (editing) field.focus({ preventScroll: true })
    else if (!expanded) field.scrollTop = 0
    // 用相同的行宽判断正文是否放得下，展开时避免滚动条挤压文字导致重新换行。
    const measure = () => setLong(field.scrollHeight > field.clientHeight + 1)
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(field)
    return () => observer.disconnect()
  }, [editing, expanded, text, position?.style.width])

  function finish() {
    if (draft === undefined) return true
    if (!draft.trim() && !comments?.before?.length) {
      close()
      return true
    }
    if (draft !== text) {
      const before = draft.split('\n').map((line, i) => {
        const original = comments?.before?.[i]
        return original?.replace(/^# ?/, '') === line ? original : '# ' + line
      })
      if (!save({ ...comments, before })) return false
    }
    setDraft(undefined)
    return true
  }

  function toggle() {
    const field = area.current!
    if (expanded) scroll.current = field.scrollTop
    field.scrollTop = expanded ? 0 : scroll.current
    expand(!expanded)
  }

  if (!position) return null
  return <section className={'piece-note' + (position.below ? ' below' : '')} style={position.style}
    aria-label={name + '的便条'}
    onBlur={event => {
      if (!event.currentTarget.contains(event.relatedTarget)) finish()
    }}
    onKeyDown={event => {
      if (event.nativeEvent.isComposing) return
      if (event.key === 'Escape') {
        event.stopPropagation()
        if (editing) {
          if (comments?.before?.length) setDraft(undefined)
          else close()
        } else if (expanded) toggle()
        else close()
      }
      if (editing && event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
        event.preventDefault()
        finish()
      }
    }}>
    <button className="note-title" aria-label="折叠便条" onClick={() => { if (finish()) close() }}>
      <MessageSquareText /><strong>{name}</strong><ChevronDown />
    </button>
    <textarea ref={area} aria-label="便条正文" placeholder="写下这一步的说明…" readOnly={!editing}
      style={{ height: 23 * (expanded ? lines : Math.min(editing ? 5 : 3, lines)) }}
      className={editing || expanded ? 'reading' : long ? 'excerpt' : ''}
      value={draft ?? text} onChange={event => setDraft(event.target.value)}
      onDoubleClick={() => { if (!editing) setDraft(text) }} />
    <footer>
      {editing ? <button onClick={finish}><Check />完成</button>
        : <button onClick={() => setDraft(text)}><Pencil />编辑</button>}
      {!editing && <button aria-label="删除便条" title="删除便条"
        onClick={() => save(comments?.inline ? { inline: comments.inline } : undefined)}><Trash2 /></button>}
      {!editing && (long || expanded) && <button className="note-toggle" aria-expanded={expanded} onClick={toggle}>
        {expanded ? '收起' : '展开'}<ChevronUp />
      </button>}
    </footer>
  </section>
}
