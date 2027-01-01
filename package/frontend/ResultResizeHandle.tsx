import { useLayoutEffect, useRef, useState } from 'react'

// 切换视图、异步加载列统计时，滚动区和表格都可能替换。模型对比按最宽的一张表计算。
function watchTables(panel: HTMLElement) {
  const resize = new ResizeObserver(measure)
  let area: HTMLElement | null = null
  let tables: HTMLTableElement[] = []
  function measure() {
    if (!area || !tables.length) return
    const width = Math.max(...tables.map(table => table.getBoundingClientRect().width))
    const scrollbar = area.offsetWidth - area.clientWidth
    panel.style.setProperty('--table-width', Math.ceil(width) + scrollbar + 'px')
  }
  function connect() {
    const next = panel.querySelector<HTMLElement>('.result-scroll')
    const grids = Array.from(next?.querySelectorAll('table') ?? [])
    // 搜索结果为空或统计加载中时，保持面板宽度。
    panel.toggleAttribute('data-fit', !!grids.length || !!panel.querySelector('.table-tools, .preview-tabs input'))
    if (next === area && grids.length === tables.length && grids.every((grid, i) => grid === tables[i])) return
    resize.disconnect()
    area = next
    tables = grids
    if (area) resize.observe(area)
    tables.forEach(table => resize.observe(table))
    measure()
  }
  connect()
  const changes = new MutationObserver(connect)
  changes.observe(panel, { childList: true, subtree: true })
  return () => {
    changes.disconnect()
    resize.disconnect()
    panel.removeAttribute('data-fit')
  }
}

// 用当前画布的高度计算拖动范围。关掉预览再打开，仍沿用这次调整。
export function ResultResizeHandle() {
  const handle = useRef<HTMLDivElement>(null)
  const drag = useRef(0)
  const [{ height, max }, measure] = useState({ height: 0, max: 0 })
  useLayoutEffect(() => {
    const panel = handle.current!.parentElement!
    const board = panel.closest<HTMLElement>('.board')!
    const stop = watchTables(panel)
    const observer = new ResizeObserver(() => {
      board.style.setProperty('--board-height', board.clientHeight + 'px')
      // 右侧放得下拼图计数和署名时，让它们留在画布底部。
      panel.toggleAttribute('data-room-right', board.clientWidth - panel.offsetWidth >= 160)
      measure({ height: panel.offsetHeight, max: Math.round(board.clientHeight * 0.8) })
    })
    observer.observe(panel)
    observer.observe(board)
    return () => {
      stop()
      observer.disconnect()
      board.style.removeProperty('--board-height')
    }
  }, [])

  function resize(pixels?: number) {
    const board = handle.current!.closest<HTMLElement>('.board')!
    if (pixels === undefined) board.style.removeProperty('--preview-height')
    else board.style.setProperty('--preview-height', Math.round(pixels) + 'px')
  }

  return <div className="result-resize" ref={handle} role="separator" tabIndex={0}
    aria-label="调整预览高度" aria-orientation="horizontal" aria-valuenow={height}
    aria-valuemin={Math.min(180, max)} aria-valuemax={max} aria-valuetext={height + ' 像素'}
    title="拖动或按上下方向键调整预览高度，双击恢复默认高度"
    onPointerDown={event => {
      if (event.button !== 0 || !event.isPrimary) return
      event.currentTarget.setPointerCapture(event.pointerId)
      drag.current = event.currentTarget.parentElement!.offsetHeight + event.clientY
    }}
    onPointerMove={event => {
      if (event.currentTarget.hasPointerCapture(event.pointerId)) resize(drag.current - event.clientY)
    }}
    onDoubleClick={() => resize()}
    onKeyDown={event => {
      if (event.key === 'ArrowUp') resize(height + 32)
      else if (event.key === 'ArrowDown') resize(height - 32)
      else if (event.key === 'Enter') resize()
      else return
      event.preventDefault()
    }} />
}
