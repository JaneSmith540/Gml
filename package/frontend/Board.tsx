import { useEffect, useMemo, useRef, useState } from 'react'
import {
  Background, Controls, MarkerType, ReactFlow, useNodesInitialized, useNodesState, useReactFlow,
  type Edge, type Connection,
} from '@xyflow/react'
import { PieceCard, type CardNode } from './PieceCard'
import type { MenuLocation } from './BoardMenu'
import { position, slots } from './starter'
import type { Catalog, Link, Point, Workflow } from './workflow'

const types = { piece: PieceCard }
type Props = {
  catalog: Catalog
  graph: Workflow
  links: Link[]
  selected: string[]
  select: (ids: string[]) => void
  wire: (link: Link, remove?: boolean) => void
  apply: (next: Workflow) => void
  add: (type: string, at: Point) => void
  openMenu: (menu: MenuLocation) => void
}

export function Board({ catalog, graph, links, selected, select, apply, wire, add, openMenu }: Props) {
  const [nodes, setNodes, onNodesChange] = useNodesState<CardNode>([])
  const [line, setLine] = useState<Link>()
  const { screenToFlowPosition, fitView } = useReactFlow()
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
    const points = Object.fromEntries(Object.keys(graph.nodes).map((id, i) => [id, position(graph, id, i)]))
    setNodes(Object.entries(graph.nodes).map(([id, block]) => {
      const piece = catalog[block.type]
      const parent = links.find(edge => edge.target === id)
      const child = links.find(edge => edge.source === id)
      // 折返的流程让出口朝向下游，避免连线穿过拼图。
      const reverse = child ? points[child.target].x < points[id].x
        : Boolean(parent && points[parent.source].x >= points[id].x)
      const addInput = () => {
        const inputCount = slots(block, piece).length + 1
        apply({ ...graph, nodes: { ...graph.nodes, [id]: { ...block, inputCount } } })
      }
      return { id, type: 'piece', position: points[id], selected: selected.includes(id),
        data: { block, piece, reverse, addInput } }
    }))
  }, [graph, catalog, links, selected, setNodes, apply])

  useEffect(() => {
    if (selected.length) setLine(undefined)
  }, [selected])
  useEffect(() => setLine(undefined), [links])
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
  const edges = useMemo<Edge[]>(() => links.map((item, i) => {
    const { source, target, output, input, index } = item
    const focus = line === item || selected.includes(source) || selected.includes(target)
    const color = focus ? 'var(--accent)' : 'var(--wire)'
    return {
      id: String(i), source, target, sourceHandle: output,
      targetHandle: index === undefined ? input : input + ':' + index,
      type: 'smoothstep', pathOptions: { offset: 24, borderRadius: 14 },
      style: { stroke: color, strokeWidth: focus ? 2.1 : 1.6 },
      markerEnd: { type: MarkerType.ArrowClosed, color }, interactionWidth: 18,
    }
  }), [links, line, selected])

  function context(event: React.MouseEvent | MouseEvent, target: MenuLocation['target']) {
    event.preventDefault()
    event.stopPropagation()
    setLine(undefined)
    openMenu({ x: event.clientX, y: event.clientY, target })
  }

  function onConnect({ source, sourceHandle, target, targetHandle }: Connection) {
    if (!sourceHandle || !targetHandle) return
    const [input, slot] = targetHandle.split(':')
    wire({ source, target, output: sourceHandle, input, index: slot ? Number(slot) : undefined })
  }

  return <>
    <ReactFlow<CardNode> nodes={nodes} edges={edges} nodeTypes={types}
      onNodesChange={onNodesChange} onConnect={onConnect}
      onNodeDragStop={(_, _node, moved) => {
        const layout = { ...graph.layout }
        for (const item of moved) layout[item.id] = item.position
        apply({ ...graph, layout })
      }}
      onNodeClick={(event, node) => {
        setLine(undefined)
        const toggle = event.ctrlKey || event.metaKey
        select(toggle ? selected.includes(node.id) ? selected.filter(id => id !== node.id)
          : [...selected, node.id] : [node.id])
      }}
      onPaneClick={() => { select([]); setLine(undefined) }}
      onEdgeClick={(_, edge) => { select([]); setLine(links[Number(edge.id)]) }}
      onNodeContextMenu={(event, node) => {
        if (!selected.includes(node.id)) select([node.id])
        context(event, 'piece')
      }}
      onPaneContextMenu={event => context(event, 'pane')}
      onEdgeContextMenu={(event, edge) => context(event, links[Number(edge.id)])}
      onDragOver={event => { event.preventDefault(); event.dataTransfer.dropEffect = 'copy' }}
      onDrop={event => {
        event.preventDefault()
        const type = event.dataTransfer.getData('application/gml-piece')
        if (Object.hasOwn(catalog, type)) add(type, screenToFlowPosition({ x: event.clientX, y: event.clientY }))
      }}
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
