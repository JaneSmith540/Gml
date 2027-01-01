import { Fragment, useEffect, useLayoutEffect, useRef, type KeyboardEvent } from 'react'
import { createPortal } from 'react-dom'
import type { LucideIcon } from 'lucide-react'
import './menu.css'

export type MenuItem = {
  label: string
  icon: LucideIcon
  action: () => void
  shortcut?: string
  description?: string
  disabled?: boolean
  danger?: boolean
  divider?: boolean
}

type Props = { items: MenuItem[]; onClose: () => void } & (
  | { x: number; y: number; trigger?: undefined }
  | { trigger: HTMLButtonElement; x?: undefined; y?: undefined }
)

export function CanvasMenu({ x, y, items, onClose, trigger }: Props) {
  const menu = useRef<HTMLDivElement>(null)
  const previous = useRef<Element | null>(null)

  useLayoutEffect(() => {
    const box = menu.current!
    // 坐标来自浏览器视口，定位不受画布平移和缩放影响。
    const left = trigger ? trigger.getBoundingClientRect().right - box.offsetWidth : x
    const top = trigger ? trigger.getBoundingClientRect().bottom + 6 : y
    box.style.left = Math.max(8, Math.min(left, innerWidth - box.offsetWidth - 8)) + 'px'
    box.style.top = Math.max(8, Math.min(top, innerHeight - box.offsetHeight - 8)) + 'px'
    if (!box.contains(document.activeElement)) previous.current = document.activeElement
    const first = box.querySelector<HTMLButtonElement>('button:enabled') ?? box
    first.focus({ preventScroll: true })
  }, [x, y, trigger])

  useEffect(() => {
    const controller = new AbortController()
    const options = { capture: true, signal: controller.signal }
    function outside(event: Event) {
      if (event.target instanceof Node && !menu.current?.contains(event.target) && !trigger?.contains(event.target)) onClose()
    }
    window.addEventListener('pointerdown', outside, options)
    window.addEventListener('wheel', outside, options)
    window.addEventListener('focusin', outside, options)
    window.addEventListener('resize', onClose, { signal: controller.signal })
    window.addEventListener('blur', onClose, { signal: controller.signal })
    return () => controller.abort()
  }, [onClose, trigger])

  function navigate(event: KeyboardEvent<HTMLDivElement>) {
    // 顶栏菜单拥有焦点时，Delete 等按键不能操作画布中的选区。
    if (trigger) event.stopPropagation()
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
    <div ref={menu} className="canvas-menu" role="menu" aria-label={trigger?.getAttribute('aria-label') ?? '画布操作'} tabIndex={-1}
      onKeyDown={navigate} onContextMenu={event => { event.preventDefault(); event.stopPropagation() }}>
      {items.map(({ label, icon: Icon, action, shortcut, disabled, danger, divider, description }) =>
        <Fragment key={label}>
          {divider && <div role="separator" />}
          <button type="button" role="menuitem" tabIndex={-1} disabled={disabled}
            aria-label={label} aria-description={description}
            className={danger ? 'danger' : undefined} onClick={() => { onClose(); action() }}>
            <Icon aria-hidden="true" />
            {description ? <span>{label}<small>{description}</small></span> : label}
            {shortcut && <kbd aria-hidden="true">{shortcut}</kbd>}
          </button>
        </Fragment>)}
    </div>, document.body)
}
