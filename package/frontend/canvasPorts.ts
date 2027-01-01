import { resolveWire, type CanvasLink, type CanvasView } from './canvasView.ts'

export type Route = { label: string; link: CanvasLink }
export const inletId = 'in'
export const outletId = 'out'

// 两块拼图之间的独立连线需要错开，玩家才能分别选中它们。
export function wireOffsets(wires: CanvasView['wires']) {
  const groups = new Map<string, number[]>()
  const offsets = wires.map(() => 0)
  wires.forEach(({ source, target }, index) => {
    const key = JSON.stringify([source, target])
    const group = groups.get(key) ?? []
    group.push(index)
    groups.set(key, group)
  })
  for (const group of groups.values()) {
    group.forEach((index, i) => { offsets[index] = (i - (group.length - 1) / 2) * 24 })
  }
  return offsets
}

// 画布只有一个入口和一个出口。拖线、吸附和松手共用同一份匹配结果。
export function canvasPorts(view: CanvasView) {
  const routes = new Map<string, Route[]>()
  return function choices(source: string, target: string) {
    const from = view.cards.get(source), to = view.cards.get(target)
    if (!from || !to || source === target || from.boundary || to.boundary) return []
    const key = JSON.stringify([source, target])
    const cached = routes.get(key)
    if (cached) return cached

    const options: Route[] = []
    for (const out of from.outputs) {
      // 按声明顺序使用第一个兼容的空位，不要求玩家挑选训练数据或验证数据。
      for (const into of to.inputs) {
        const link = resolveWire(view, source, out.id, target, into.id)
        if (!link) continue
        options.push({ label: out.label, link })
        break
      }
    }
    routes.set(key, options)
    return options
  }
}
