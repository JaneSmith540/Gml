import { useEffect, useRef, useState, type ClipboardEvent, type KeyboardEvent, type PointerEvent } from 'react'

type Point = { row: number; column: number }
type Range = { start: Point; end: Point }

// 多格粘贴到电子表格时，字段里的制表符和换行不能把相邻单元格挤走。
function quote(text: string) {
  return /["\t\r\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text
}

export function useCellSelection(valueAt: (row: number, column: number) => unknown) {
  const [range, setRange] = useState<Range>()
  const [notice, inform] = useState('')
  const active = useRef<Range>(undefined)
  const top = range ? Math.min(range.start.row, range.end.row) : 0
  const left = range ? Math.min(range.start.column, range.end.column) : 0
  const height = range ? Math.abs(range.end.row - range.start.row) + 1 : 0
  const width = range ? Math.abs(range.end.column - range.start.column) + 1 : 0
  useEffect(() => {
    if (!notice) return
    const timer = window.setTimeout(() => inform(''), 2200)
    return () => window.clearTimeout(timer)
  }, [notice])

  function clear() {
    active.current = undefined
    setRange(undefined)
    inform('')
  }

  function select(cell: HTMLTableCellElement, extend: boolean) {
    // 第一列是表内行号，不参与数据复制。原行号属于数据，可单独选中。
    const end = { row: (cell.parentElement as HTMLTableRowElement).sectionRowIndex, column: cell.cellIndex - 1 }
    const next = { start: extend && active.current ? active.current.start : end, end }
    active.current = next
    setRange(next)
    inform('')
    cell.focus({ preventScroll: true })
  }

  function pointer(event: PointerEvent<HTMLTableSectionElement>) {
    const cell = (event.target as HTMLElement).closest('td')
    if (!cell?.hasAttribute('tabindex') || !event.isPrimary) return
    if (event.type === 'pointerdown') {
      if (event.button !== 0 || event.pointerType === 'touch') return
      event.preventDefault()
      select(cell, event.shiftKey)
    } else if (event.type === 'pointerup') {
      if (event.pointerType === 'touch') select(cell, false)
    } else if (event.buttons === 1 && active.current && event.pointerType !== 'touch'
      && event.currentTarget.contains(document.activeElement) && cell !== document.activeElement) {
      select(cell, true)
      cell.scrollIntoView({ block: 'nearest', inline: 'nearest' })
    }
  }

  function keyDown(event: KeyboardEvent<HTMLTableSectionElement>) {
    const cell = (event.target as HTMLElement).closest('td')
    if (!cell) return
    const row = (cell.parentElement as HTMLTableRowElement).sectionRowIndex
    const col = cell.cellIndex
    if (event.key === 'Escape') clear()
    else if (event.key === 'Enter' || event.key === ' ') select(cell, event.shiftKey)
    else if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'].includes(event.key)) {
      const y = row + (event.key === 'ArrowUp' ? -1 : event.key === 'ArrowDown' ? 1 : 0)
      const x = col + (event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0)
      const next = event.currentTarget.rows[y]?.cells[x]
      if (next && x > 0) {
        if (event.shiftKey && !range) select(cell, false)
        select(next, event.shiftKey)
        next.scrollIntoView({ block: 'nearest', inline: 'nearest' })
      }
    } else return
    event.preventDefault()
  }

  function text() {
    return Array.from({ length: height }, (_, i) => Array.from({ length: width }, (_, j) => {
      const raw = String(valueAt(top + i, left + j) ?? '')
      return height === 1 && width === 1 ? raw : quote(raw)
    }).join('\t')).join('\n')
  }

  function copy(event: ClipboardEvent) {
    if (!range) return
    event.preventDefault()
    event.clipboardData.setData('text/plain', text())
    inform('已复制')
  }

  async function write() {
    try {
      await navigator.clipboard.writeText(text())
      if (active.current === range) inform('已复制')
    } catch {
      if (active.current === range) inform('请按 Ctrl+C 复制')
    }
  }

  return {
    clear, write, copy, notice, label: range && (height === 1 && width === 1 ? '复制单元格' : `复制 ${height} 行 × ${width} 列`),
    events: { onPointerDown: pointer, onPointerOver: pointer, onPointerUp: pointer, onKeyDown: keyDown, onCopy: copy },
    cell(row: number, column: number) {
      const tabIndex = row === (range?.end.row ?? 0) && column === (range?.end.column ?? 0) ? 0 : -1
      if (row < top || row >= top + height || column < left || column >= left + width) return { tabIndex }
      return {
        tabIndex, 'data-selected': true,
        'data-top': row === top || undefined, 'data-bottom': row === top + height - 1 || undefined,
        'data-left': column === left || undefined, 'data-right': column === left + width - 1 || undefined,
      }
    },
  }
}
