import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Background, BaseEdge, Controls, EdgeToolbar, MarkerType, ReactFlow, getSmoothStepPath,
  useNodesInitialized, useNodesState, useReactFlow, useStore, useStoreApi,
  type Edge, type EdgeProps, type OnConnectEnd,
} from '@xyflow/react'
import { Cable, Scissors } from 'lucide-react'
import { PieceCard, type CardNode } from './PieceCard'
import type { MenuLocation } from './BoardMenu'
import { CanvasMenu } from './CanvasMenu'
import type { CanvasLink, CanvasView } from './canvasView'
import { canvasPorts, inletId, outletId, wireOffsets, type Route } from './canvasPorts'
import { movePieces } from './groups'
import type { Catalog, Point, Workflow } from './workflow'

const types = { piece: PieceCard }
const edgeTypes = { wire: Wire }
const selectionKeys = ['Control', 'Meta', 'Shift']
const clickTolerance = 5

type WireEdge = Edge<{ shift: number }, 'wire'>

function Wire(props: EdgeProps<WireEdge>) {
  const { source, target, sourceX, sourceY, targetX, targetY, style, markerEnd, interactionWidth } = props
  const shift = props.data?.shift ?? 0
  const gap = targetX - sourceX
  const centerY = useStore(({ nodeLookup }) => {
    if (gap > 0) return
    const from = nodeLookup.get(source), to = nodeLookup.get(target)
    if (!from?.measured.height || !to?.measured.height) return
    // 折返线优先从两行之间通过。同一行的拼图从下方绕行，给上方的预览按钮留出空间。
    const a = from.internals.positionAbsolute.y, b = to.internals.positionAbsolute.y
    const bottomA = a + from.measured.height, bottomB = b + to.measured.height
    const upper = Math.min(bottomA, bottomB), lower = Math.max(a, b)
    return (lower - upper >= 40 ? (upper + lower) / 2 : Math.max(bottomA, bottomB) + 24) + shift
  })
  const offset = gap > 0 ? Math.min(24, gap / 2) : 24
  let [path] = getSmoothStepPath({ ...props, offset, borderRadius: 14, centerY })
  if (shift && gap > 0) {
    const dy = targetY - sourceY, length = Math.hypot(gap, dy)
    const x = (sourceX + targetX) / 2 - shift * dy / length
    const y = (sourceY + targetY) / 2 + shift * gap / length
    const span = Math.min(32, gap / 4)
    path = `M${sourceX} ${sourceY} C${sourceX + span} ${sourceY} ${x - span} ${y} ${x} ${y}
      S${targetX - span} ${targetY} ${targetX} ${targetY}`
  }
  return <BaseEdge path={path} style={style} markerEnd={markerEnd} interactionWidth={interactionWidth} />
}

type Props = {
  catalog: Catalog
  graph: Workflow
  view: CanvasView
  enter: (id: string) => void
  inspect: (id: string) => void
  preview: (id: string, name: string) => React.ReactNode
  selected: string[]
  select: (ids: string[]) => void
  wire: (link: CanvasLink, remove?: boolean) => void
  warn: (message: string) => void
  apply: (next: Workflow) => void
  add: (type: string, at: Point) => void
  openMenu: (menu: MenuLocation) => void
}

export function Board({ catalog, graph, view, enter, inspect, preview, selected, select, apply, wire, warn, add, openMenu }: Props) {
  const [nodes, setNodes, onNodesChange] = useNodesState<CardNode>([])
  const [line, setLine] = useState<Point & { id: string; link: CanvasLink; below: boolean }>()
  const [picker, setPicker] = useState<Point & { options: Route[] }>()
  const toggleOnPress = useRef(false)
  const choices = useMemo(() => canvasPorts(view), [view])
  const shifts = useMemo(() => wireOffsets(view.wires), [view])
  const { screenToFlowPosition, fitView, getNodes } = useReactFlow()
  const store = useStoreApi()
  const measured = useNodesInitialized()
  const shown = useRef(0)
  useEffect(() => {
    if (nodes.length < shown.current) shown.current = nodes.length
    if (!measured || nodes.length <= shown.current) return
    const frame = requestAnimationFrame(() => {
      shown.current = nodes.length
      void fitView({ padding: 0.18, maxZoom: 1.15 })
    })
    return () => cancelAnimationFrame(frame)
  }, [measured, nodes.length, fitView])

  useEffect(() => {
    setNodes(previous => {
      // 保留已测量的尺寸，避免第一次点击刷新选区后，卡片短暂从指针下消失。
      const measured = new Map(previous.map(node => [node.id, node.measured]))
      return [...view.cards.values()].map(card => {
        const { id, point } = card
        const piece = catalog[card.type]
        const addInput = piece && Object.keys(piece.multipleInputs).length ? () => {
          const inputCount = card.inputs.length + 1
          apply({ ...graph, nodes: { ...graph.nodes, [id]: { ...graph.nodes[id], inputCount } } })
        } : undefined
        // nokey 让 React Flow 跳过从拼图上开始的框选，避免点选时轻微移动清空原选区。
        return { id, type: 'piece', className: 'nokey', position: point, measured: measured.get(id), selected: selected.includes(id),
          selectable: !card.boundary, draggable: !card.boundary, focusable: !card.boundary,
          data: { card, choices, addInput, preview: piece && !card.boundary && preview(id, card.name) } }
      })
    })
  }, [graph, view, catalog, selected, setNodes, apply, preview, choices])

  useEffect(() => {
    if (selected.length) setLine(undefined)
    // 框选后 React Flow 会留下拖动选区的遮罩。封装成单块后要让双击直接落在拼图上。
    if (selected.length < 2 && store.getState().nodesSelectionActive) {
      store.setState({ nodesSelectionActive: false })
    }
  }, [selected, store])
  useEffect(() => { setLine(undefined); setPicker(undefined) }, [view])
  useEffect(() => {
    if (!line) return
    function removeLine(event: KeyboardEvent) {
      if (event.target instanceof Element && event.target.closest('input,select,textarea,[contenteditable],[role=menu]')) return
      if (event.key === 'Escape') setLine(undefined)
      if (event.key === 'Delete' && line && !event.defaultPrevented) {
        event.preventDefault()
        wire(line.link, true)
      }
    }
    window.addEventListener('keydown', removeLine)
    return () => window.removeEventListener('keydown', removeLine)
  }, [line, wire])
  const edges = useMemo<WireEdge[]>(() => view.wires.map(({ source, target, link }, i) => {
    const focus = line?.link === link || selected.includes(source) || selected.includes(target)
    const color = focus ? 'var(--accent)' : 'var(--wire)'
    return {
      id: String(i), source, target, sourceHandle: outletId, targetHandle: inletId,
      type: 'wire', data: { shift: shifts[i] }, zIndex: line?.link === link ? 1 : 0,
      style: { stroke: color, strokeWidth: focus ? 2.1 : 1.6 },
      markerEnd: { type: MarkerType.ArrowClosed, color }, interactionWidth: 18,
    }
  }), [view, line, selected, shifts])

  function context(event: React.MouseEvent | MouseEvent, target: MenuLocation['target']) {
    event.preventDefault()
    event.stopPropagation()
    setLine(undefined)
    openMenu({ x: event.clientX, y: event.clientY, target })
  }

  // 松手在拼图主体或吸附区域都可以接线，正向和反向拖动共用同一份匹配结果。
  const finishWire: OnConnectEnd = (event, { fromHandle, toHandle, isValid }) => {
    if (!fromHandle) return
    const { clientX: x, clientY: y } = 'changedTouches' in event ? event.changedTouches[0] : event
    const hit = document.elementFromPoint(x, y)
    const node = hit?.closest<HTMLElement>('.react-flow__node')
    const other = node?.dataset.id ?? (isValid ? toHandle?.nodeId : undefined)
    if (!other || other === fromHandle.nodeId || view.cards.get(other)?.boundary) return
    const forward = fromHandle.type === 'source'
    const source = forward ? fromHandle.nodeId : other
    const target = forward ? other : fromHandle.nodeId
    const options = choices(source, target)
    if (!options.length) {
      warn('「' + view.cards.get(target)!.name + '」没有合适的空位。已保留原有连线。')
    } else if (options.length === 1) {
      wire(options[0].link)
    } else {
      setPicker({ x, y, options })
    }
  }

  return <>
    <ReactFlow<CardNode, WireEdge> nodes={nodes} edges={edges} nodeTypes={types} edgeTypes={edgeTypes}
      onNodesChange={onNodesChange} onConnectEnd={finishWire} connectOnClick={false}
      nodeClickDistance={clickTolerance} nodeDragThreshold={clickTolerance}
      onPointerDownCapture={event => {
        // 先松开 Ctrl 时选区遮罩会恢复，仍让按下的拼图收到这次点击。
        toggleOnPress.current = event.button === 0 && (event.ctrlKey || event.metaKey)
        if (toggleOnPress.current && event.target instanceof Element) {
          event.target.closest('.piece-head')?.setPointerCapture(event.pointerId)
        }
      }}
      isValidConnection={({ source, target }) => choices(source, target).length > 0}
      onNodeDragStop={(_, _node, moved) =>
        apply(movePieces(graph, Object.fromEntries(moved.map(item => [item.id, item.position]))))}
      onSelectionStart={() => setLine(undefined)}
      onSelectionEnd={() => select(getNodes().filter(n => n.selected && n.selectable).map(n => n.id))}
      onSelectionContextMenu={event => context(event, 'piece')}
      onNodeDoubleClick={(_, node) => { if (node.data.card.type === 'group') enter(node.id) }}
      onNodeClick={(event, node) => {
        if (node.data.card.boundary) return
        setLine(undefined)
        const toggle = event.ctrlKey || event.metaKey || (event.detail > 0 && toggleOnPress.current)
        if (!toggle) inspect(node.id)
        if (!toggle && selected.length === 1 && selected[0] === node.id) return
        select(toggle ? selected.includes(node.id) ? selected.filter(id => id !== node.id)
          : [...selected, node.id] : [node.id])
      }}
      onPaneClick={() => { select([]); setLine(undefined) }}
      onEdgeClick={(event, edge) => {
        const point = screenToFlowPosition({ x: event.clientX, y: event.clientY })
        // 下方的线把剪刀放在下侧，避免挡住另一条线。
        const top = event.currentTarget.closest('.react-flow')?.getBoundingClientRect().top ?? 0
        const below = shifts[Number(edge.id)] > 0 || event.clientY - top < 44
        select([])
        setLine({ ...point, id: edge.id, link: view.wires[Number(edge.id)].link, below })
      }}
      onNodeContextMenu={(event, node) => {
        if (node.data.card.boundary) return event.preventDefault()
        if (!selected.includes(node.id)) select([node.id])
        context(event, 'piece')
      }}
      onPaneContextMenu={event => context(event, 'pane')}
      onEdgeContextMenu={(event, edge) => context(event, view.wires[Number(edge.id)].link)}
      onDragOver={event => { event.preventDefault(); event.dataTransfer.dropEffect = 'copy' }}
      onDrop={event => {
        event.preventDefault()
        const type = event.dataTransfer.getData('application/gml-piece')
        if (type === 'group' || type.startsWith('definition:') || type.startsWith('mirror:') || Object.hasOwn(catalog, type)) {
          add(type, screenToFlowPosition({ x: event.clientX, y: event.clientY }))
        }
      }}
      selectionKeyCode={selectionKeys} zoomOnDoubleClick={false}
      autoPanOnNodeFocus={false} deleteKeyCode={null} multiSelectionKeyCode={null} selectNodesOnDrag={false}
      ariaLabelConfig={{ 'controls.ariaLabel': '画布视图', 'controls.zoomIn.ariaLabel': '放大',
        'controls.zoomOut.ariaLabel': '缩小', 'controls.fitView.ariaLabel': '显示全部拼图' }}
      minZoom={0.12} maxZoom={2} colorMode="dark">
      <Background gap={22} size={1.1} color="var(--rim)" />
      <Controls showInteractive={false} fitViewOptions={{ padding: 0.18, maxZoom: 1.15 }} />
      {line && <EdgeToolbar edgeId={line.id} x={line.x} y={line.y} isVisible
        className={line.below ? 'cut-wire below' : 'cut-wire'} style={{ pointerEvents: 'none' }}>
        <button className="unlink nodrag nopan" aria-label="断开连线" title="断开连线（Delete）"
          onClick={() => wire(line.link, true)}><Scissors aria-hidden="true" /></button>
      </EdgeToolbar>}
    </ReactFlow>
    {picker && <CanvasMenu x={picker.x} y={picker.y} onClose={() => setPicker(undefined)}
      items={picker.options.map(({ label, link }) => ({ label, icon: Cable, action: () => wire(link) }))} />}
  </>
}
