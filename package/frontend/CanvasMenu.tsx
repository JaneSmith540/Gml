import { Fragment, useEffect, useLayoutEffect, useRef, type KeyboardEvent } from 'react'
import { createPortal } from 'react-dom'
import type { LucideIcon } from 'lucide-react'
import './menu.css'

export type MenuItem = {
  label: string
  icon: LucideIcon
  action: () => void
  shortcut?: string
  disabled?: boolean
  danger?: boolean
  divider?: boolean
}

type Props = { x: number; y: number; items: MenuItem[]; onClose: () => void }

export function CanvasMenu({ x, y, items, onClose }: Props) {
  const menu = useRef<HTMLDivElement>(null)
  const previous = useRef<Element | null>(null)

  useLayoutEffect(() => {
    const box = menu.current!
    // 坐标来自浏览器视口，定位不受画布平移和缩放影响。
    box.style.left = Math.max(8, Math.min(x, innerWidth - box.offsetWidth - 8)) + 'px'
    box.style.top = Math.max(8, Math.min(y, innerHeight - box.offsetHeight - 8)) + 'px'
    if (!box.contains(document.activeElement)) previous.current = document.activeElement
    const first = box.querySelector<HTMLButtonElement>('button:enabled') ?? box
    first.focus({ preventScroll: true })
  }, [x, y])

  useEffect(() => {
    const controller = new AbortController()
    const options = { capture: true, signal: controller.signal }
    function outside(event: Event) {
      if (event.target instanceof Node && !menu.current?.contains(event.target)) onClose()
    }
    window.addEventListener('pointerdown', outside, options)
    window.addEventListener('wheel', outside, options)
    window.addEventListener('focusin', outside, options)
    window.addEventListener('resize', onClose, { signal: controller.signal })
    window.addEventListener('blur', onClose, { signal: controller.signal })
    return () => controller.abort()
  }, [onClose])

  function navigate(event: KeyboardEvent<HTMLDivElement>) {
    if (!['Escape', 'ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return
    event.preventDefault()
    event.stopPropagation()
    if (event.key === 'Escape') {
      onClose()
      if (previous.current instanceof HTMLElement) previous.current.focus({ preventScroll: true })
      return
    }
    const buttons = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('button:enabled'))
    if (!buttons.length) return
    const index = buttons.findIndex(button => button === document.activeElement)
    const next = event.key === 'Home' ? 0 : event.key === 'End' ? buttons.length - 1
      : (index + (event.key === 'ArrowDown' ? 1 : -1) + buttons.length) % buttons.length
    buttons[next].focus()
  }

  return createPortal(
    <div ref={menu} className="canvas-menu" role="menu" aria-label="画布操作" tabIndex={-1}
      onKeyDown={navigate} onContextMenu={event => { event.preventDefault(); event.stopPropagation() }}>
      {items.map(({ label, icon: Icon, action, shortcut, disabled, danger, divider }) =>
        <Fragment key={label}>
          {divider && <div role="separator" />}
          <button type="button" role="menuitem" tabIndex={-1} disabled={disabled}
            className={danger ? 'danger' : undefined} onClick={() => { onClose(); action() }}>
            <Icon aria-hidden="true" />{label}
            {shortcut && <kbd aria-hidden="true">{shortcut}</kbd>}
          </button>
        </Fragment>)}
    </div>, document.body)
}
