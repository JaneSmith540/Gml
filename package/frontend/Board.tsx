import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Background, BaseEdge, Controls, MarkerType, ReactFlow, getSmoothStepPath,
  useNodesInitialized, useNodesState, useReactFlow, useStore, useStoreApi,
  type Edge, type EdgeProps, type Connection,
} from '@xyflow/react'
import { PieceCard, type CardNode } from './PieceCard'
import type { MenuLocation } from './BoardMenu'
import { resolveWire, type CanvasView } from './canvasView'
import { movePieces } from './groups'
import type { Catalog, Link, Point, Workflow } from './workflow'

const types = { piece: PieceCard }
const edgeTypes = { wire: Wire }

function Wire(props: EdgeProps) {
  const { source, target, sourceX, targetX, style, markerEnd, interactionWidth } = props
  const gap = targetX - sourceX
  const centerY = useStore(({ nodeLookup }) => {
    if (gap > 0) return
    const from = nodeLookup.get(source), to = nodeLookup.get(target)
    if (!from?.measured.height || !to?.measured.height) return
    // 折返线优先从两行之间通过。同一行的拼图从下方绕行，给上方的预览按钮留出空间。
    const a = from.internals.positionAbsolute.y, b = to.internals.positionAbsolute.y
    const bottomA = a + from.measured.height, bottomB = b + to.measured.height
    const upper = Math.min(bottomA, bottomB), lower = Math.max(a, b)
    return lower - upper >= 40 ? (upper + lower) / 2 : Math.max(bottomA, bottomB) + 24
  })
  const offset = gap > 0 ? Math.min(24, gap / 2) : 24
  const [path] = getSmoothStepPath({ ...props, offset, borderRadius: 14, centerY })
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
  wire: (link: Link, remove?: boolean) => void
  apply: (next: Workflow) => void
  add: (type: string, at: Point) => void
  openMenu: (menu: MenuLocation) => void
}

export function Board({ catalog, graph, view, enter, inspect, preview, selected, select, apply, wire, add, openMenu }: Props) {
  const [nodes, setNodes, onNodesChange] = useNodesState<CardNode>([])
  const [line, setLine] = useState<Link>()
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
        return { id, type: 'piece', position: point, measured: measured.get(id), selected: selected.includes(id),
          selectable: !card.boundary, draggable: !card.boundary, focusable: !card.boundary,
          data: { card, addInput, preview: piece && !card.boundary && preview(id, card.name) } }
      })
    })
  }, [graph, view, catalog, selected, setNodes, apply, preview])

  useEffect(() => {
    if (selected.length) setLine(undefined)
    // 框选后 React Flow 会留下拖动选区的遮罩。封装成单块后要让双击直接落在拼图上。
    if (selected.length < 2 && store.getState().nodesSelectionActive) {
      store.setState({ nodesSelectionActive: false })
    }
  }, [selected, store])
  useEffect(() => setLine(undefined), [view])
  useEffect(() => {
    if (!line) return
    function removeLine(event: KeyboardEvent) {
      if (event.target instanceof Element && event.target.closest('input,select,textarea,[contenteditable],[role=menu]')) return
      if (event.key === 'Escape') setLine(undefined)
      if (event.key === 'Delete' && line && !event.defaultPrevented) {
        event.preventDefault()
        wire(line, true)
      }
    }
    window.addEventListener('keydown', removeLine)
    return () => window.removeEventListener('keydown', removeLine)
  }, [line, wire])
  const edges = useMemo<Edge[]>(() => view.wires.map(({ source, target, sourceHandle, targetHandle, link }, i) => {
    const focus = line === link || selected.includes(source) || selected.includes(target)
    const color = focus ? 'var(--accent)' : 'var(--wire)'
    return {
      id: String(i), source, target, sourceHandle, targetHandle,
      type: 'wire',
      style: { stroke: color, strokeWidth: focus ? 2.1 : 1.6 },
      markerEnd: { type: MarkerType.ArrowClosed, color }, interactionWidth: 18,
    }
  }), [view, line, selected])

  function context(event: React.MouseEvent | MouseEvent, target: MenuLocation['target']) {
    event.preventDefault()
    event.stopPropagation()
    setLine(undefined)
    openMenu({ x: event.clientX, y: event.clientY, target })
  }

  function onConnect({ source, sourceHandle, target, targetHandle }: Connection) {
    if (!sourceHandle || !targetHandle) return
    const link = resolveWire(view, source, sourceHandle, target, targetHandle)
    if (link) wire(link)
  }

  return <>
    <ReactFlow<CardNode> nodes={nodes} edges={edges} nodeTypes={types} edgeTypes={edgeTypes}
      onNodesChange={onNodesChange} onConnect={onConnect}
      onNodeDragStop={(_, _node, moved) =>
        apply(movePieces(graph, Object.fromEntries(moved.map(item => [item.id, item.position]))))}
      onSelectionEnd={() => select(getNodes().filter(n => n.selected && n.selectable).map(n => n.id))}
      onSelectionContextMenu={event => context(event, 'piece')}
      onNodeDoubleClick={(_, node) => { if (node.data.card.type === 'group') enter(node.id) }}
      onNodeClick={(event, node) => {
        if (node.data.card.boundary) return
        setLine(undefined)
        const toggle = event.ctrlKey || event.metaKey
        if (!toggle) inspect(node.id)
        if (!toggle && selected.length === 1 && selected[0] === node.id) return
        select(toggle ? selected.includes(node.id) ? selected.filter(id => id !== node.id)
          : [...selected, node.id] : [node.id])
      }}
      onPaneClick={() => { select([]); setLine(undefined) }}
      onEdgeClick={(_, edge) => { select([]); setLine(view.wires[Number(edge.id)].link) }}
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
      selectionKeyCode="Shift" zoomOnDoubleClick={false}
      autoPanOnNodeFocus={false} deleteKeyCode={null} multiSelectionKeyCode={null} selectNodesOnDrag={false}
      ariaLabelConfig={{ 'controls.ariaLabel': '画布视图', 'controls.zoomIn.ariaLabel': '放大',
        'controls.zoomOut.ariaLabel': '缩小', 'controls.fitView.ariaLabel': '显示全部拼图' }}
      minZoom={0.12} maxZoom={2} colorMode="dark">
      <Background gap={22} size={1.1} color="var(--rim)" />
      <Controls showInteractive={false} fitViewOptions={{ padding: 0.18, maxZoom: 1.15 }} />
    </ReactFlow>
    {line && <button className="unlink" onClick={() => wire(line, true)}>断开 {line.source} → {line.target}</button>}
  </>
}
