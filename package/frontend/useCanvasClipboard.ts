import { useEffect, useState } from 'react'
import { copyPieces } from './selection'
import { parseWorkflow, type Catalog, type Workflow } from './workflow'

type Props = {
  enabled: boolean
  graph: Workflow
  selected: string[]
  catalog: Catalog
  insert: (fragment: Workflow) => void
  remove: () => void
  warn: (message: string) => void
}

export function editingText(event: Event) {
  return event.target instanceof Element
    && Boolean(event.target.closest('input,select,textarea,[contenteditable],.gml-result'))
}

export function useCanvasClipboard({ enabled, graph, selected, catalog, insert, remove, warn }: Props) {
  const [status, show] = useState('')
  useEffect(() => {
    if (!status) return
    const timer = setTimeout(() => show(''), 2000)
    return () => clearTimeout(timer)
  }, [status])

  function serialize() {
    const text = JSON.stringify(copyPieces(graph, selected))
    // 补全布局后需要重新检查工作流大小，避免剪下一个无法粘贴的选区。
    parseWorkflow(text, catalog)
    return text
  }

  function receive(text: string) {
    if (!text.trimStart().startsWith('{')) return
    if (new Blob([text]).size > 1024 * 1024) throw Error('剪贴板内容超过 1 MiB，请分批复制拼图。')
    // 先独立校验选区，避免外部引用误连目标画布中的同名拼图。
    const fragment = parseWorkflow(text, catalog)
    if (Object.keys(fragment.nodes).length) {
      show('')
      insert(fragment)
    }
  }

  function copied(cut: boolean) {
    warn('')
    show('已' + (cut ? '剪切' : '复制') + ' ' + selected.length + ' 块拼图')
    if (cut) remove()
  }

  useEffect(() => {
    if (!enabled) return
    function transfer(event: ClipboardEvent) {
      if (event.defaultPrevented || editingText(event) || window.getSelection()?.toString()) return
      if (!event.clipboardData) return
      try {
        if (event.type === 'paste') {
          const text = event.clipboardData.getData('text/plain')
          if (!text.trimStart().startsWith('{')) return
          event.preventDefault()
          receive(text)
        } else if (selected.length) {
          event.preventDefault()
          const text = serialize()
          event.clipboardData.setData('text/plain', text)
          if (event.clipboardData.getData('text/plain') !== text) throw Error('无法写入剪贴板，已保留选区。')
          copied(event.type === 'cut')
        }
      } catch (error) {
        warn((error as Error).message)
      }
    }
    document.addEventListener('copy', transfer)
    document.addEventListener('cut', transfer)
    document.addEventListener('paste', transfer)
    return () => {
      document.removeEventListener('copy', transfer)
      document.removeEventListener('cut', transfer)
      document.removeEventListener('paste', transfer)
    }
  })

  return { status }
}
