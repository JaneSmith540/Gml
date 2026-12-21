import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { copyPieces } from './selection'
import { parseWorkflow, type Catalog, type Point, type Workflow } from './workflow'

type Props = {
  enabled: boolean
  graph: Workflow
  selected: string[]
  catalog: Catalog
  insert: (fragment: Workflow, point?: Point) => void
  remove: () => void
  warn: (message: string) => void
}

export function editingText(event: Event) {
  return event.target instanceof Element
    && Boolean(event.target.closest('input,select,textarea,[contenteditable],.gml-result'))
}

export function useCanvasClipboard({ enabled, graph, selected, catalog, insert, remove, warn }: Props) {
  const [status, show] = useState('')
  // 等待剪贴板权限时用户可能已经改图或切换选区。过期的请求不能删掉新的选区。
  const revision = useRef(0)
  useLayoutEffect(() => () => { revision.current++ }, [enabled, graph, selected])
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

  function receive(text: string, point?: Point) {
    if (!text.trimStart().startsWith('{')) throw Error('剪贴板中没有 GML 拼图。')
    if (new Blob([text]).size > 1024 * 1024) throw Error('剪贴板内容超过 1 MiB，请分批复制拼图。')
    // 先独立校验选区，避免外部引用误连目标画布中的同名拼图。
    const fragment = parseWorkflow(text, catalog)
    if (Object.keys(fragment.nodes).length) {
      show('')
      insert(fragment, point)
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
      revision.current++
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

  async function copy(cut = false) {
    const request = ++revision.current
    try {
      const text = serialize()
      await navigator.clipboard.writeText(text)
      if (revision.current === request) copied(cut)
    } catch (e) {
      if (revision.current !== request) return
      if (e instanceof DOMException || !navigator.clipboard) {
        warn('无法写入剪贴板，已保留选区。请使用 ' + (cut ? 'Ctrl+X' : 'Ctrl+C') + '。')
      } else warn((e as Error).message)
    }
  }

  async function paste(point: Point) {
    const request = ++revision.current
    let text: string
    try {
      text = await navigator.clipboard.readText()
    } catch {
      if (revision.current === request) warn('无法读取剪贴板，请在画布上按 Ctrl+V。')
      return
    }
    if (revision.current !== request) return
    try { receive(text, point) }
    catch (e) { warn((e as Error).message) }
  }

  return { status, copy, paste }
}
