import { Group, Ungroup, Layers3, ClipboardPaste, Copy, CopyPlus, MessageSquareText, MousePointer2, Pencil, Play, Plus, Redo2, Scissors, Trash2, Undo2, Unlink } from 'lucide-react'
import { CanvasMenu, type MenuItem } from './CanvasMenu'
import type { Link, Point } from './workflow'

export type MenuLocation = Point & { target: 'piece' | 'pane' | Link }

type Props = {
  location: MenuLocation
  close: () => void
  add: () => void
  selectAll: () => void
  copy: () => void
  cut: () => void
  paste: () => void
  duplicate: () => void
  remove: () => void
  disconnect: (link: Link) => void
  group?: () => void
  enter?: () => void
  ungroup?: () => void
  rename?: () => void
  note?: { label: string; action: () => void }
  run?: () => void
  undo?: () => void
  redo?: () => void
}

export function BoardMenu(props: Props) {
  const { x, y, target } = props.location
  const mod = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl+'
  const items: MenuItem[] = []
  if (target === 'pane') {
    items.push(
      { label: '添加拼图', icon: Plus, action: props.add },
      { label: '粘贴', shortcut: mod + 'V', icon: ClipboardPaste, action: props.paste },
      { label: '全选', shortcut: mod + 'A', icon: MousePointer2, action: props.selectAll },
      { label: '撤销', shortcut: mod + 'Z', icon: Undo2, divider: true,
        disabled: !props.undo, action: () => props.undo?.() },
      { label: '重做', shortcut: mod + 'Shift+Z', icon: Redo2,
        disabled: !props.redo, action: () => props.redo?.() },
    )
  } else if (target === 'piece') {
    if (props.group) items.push({ label: '封装为组合拼图', icon: Group, shortcut: mod + 'G', action: props.group })
    if (props.enter) items.push({ label: '进入子画布', icon: Layers3, action: props.enter })
    if (props.ungroup) items.push({ label: '解除封装', icon: Ungroup, shortcut: mod + 'Shift+G', action: props.ungroup })
    if (props.run) items.push({ label: '运行至此', icon: Play, action: props.run })
    if (props.rename) items.push({ label: '重命名', icon: Pencil, action: props.rename })
    if (props.note) items.push({ ...props.note, icon: MessageSquareText })
    items.push(
      { label: '复制', shortcut: mod + 'C', icon: Copy, divider: items.length > 0, action: props.copy },
      { label: '剪切', shortcut: mod + 'X', icon: Scissors, action: props.cut },
      { label: '创建副本', shortcut: mod + 'D', icon: CopyPlus, action: props.duplicate },
      { label: '删除', shortcut: 'Delete', icon: Trash2, divider: true, danger: true, action: props.remove },
    )
  } else {
    items.push({ label: '断开连线', icon: Unlink, danger: true, action: () => props.disconnect(target) })
  }
  return <CanvasMenu x={x} y={y} items={items} onClose={props.close} />
}
