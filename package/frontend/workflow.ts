import { decodeDraft, validateDraft, validateCalls, validateModelOutputs } from './graphValidation.ts'
import { descendants, removeMembers } from './groups.ts'
import { positions } from './placement.ts'
import { canConnect, connectionError, type PortContract } from './ports.ts'

export type Param = {
  label: string
  kind: string
  default?: unknown
  options?: string[]
  optionLabels?: Record<string, string>
  help?: string
}

export type Piece = {
  label: string
  description: string
  category: string
  contract: PortContract
  inputLabels: Record<string, string>
  outputLabels: Record<string, string>
  optionalInputs: string[]
  multipleInputs: Record<string, number>
  params: Record<string, Param>
}
export type Catalog = Record<string, Piece>
export type Point = { x: number; y: number }
// 引用格式为「拼图 ID.字段名」。未设置的端口自动显示，null 表示隐藏。
export type GroupInterface = {
  inputs?: Record<string, string | null>
  outputs?: Record<string, string | null>
  params?: Record<string, string>
}
// 调用保留展开后的拼图。bindings 从定义中的 ID 指向本次调用中的 ID。
export type GroupCall = { definition: string; version: number; bindings: Record<string, string> }
export type Definition = { name: string; versions: Workflow[] }
export type Group = Point & {
  name: string
  members: string[]
  interface?: GroupInterface
  modelOutput?: string
  call?: GroupCall
}
type Inputs = Record<string, string | string[]>
type Comments = { before?: string[]; inline?: string }
export type Block = {
  type: string
  comments?: Comments
  name?: string
  inputs?: Inputs
  params?: Record<string, unknown>
  inputCount?: number
}
export type Workflow = {
  schemaVersion: 1
  comments?: Comments & { after?: string[] }
  nodes: Record<string, Block>
  layout?: Record<string, Point>
  groups?: Record<string, Group>
  definitions?: Record<string, Definition>
}
export type Link = {
  source: string
  output: string
  target: string
  input: string
  index?: number
}

/** 草稿可以保留空入口。已有的连线要能在画布中唯一定位。 */
export function parseWorkflow(text: string, catalog: Catalog): Workflow {
  return checkWorkflow(decodeDraft(text), catalog)
}

// 只清理自动保存的画布。手动导入和粘贴仍按当前拼图库严格校验。
export function restoreDraft(text: string, catalog: Catalog) {
  const saved = decodeDraft(text) as Workflow
  let changed = false
  function clean(graph: Workflow) {
    const ids = Object.keys(graph.nodes).filter(id => graph.nodes[id].type === 'table.Profile@1')
    if (!ids.length) return graph
    changed = true
    return removeBlocks(graph, ids)
  }
  const graph = clean(saved)
  for (const definition of Object.values(graph.definitions ?? {})) {
    definition.versions = definition.versions.map(clean)
  }
  return { graph: checkWorkflow(graph, catalog), changed }
}

function checkWorkflow(value: unknown, catalog: Catalog): Workflow {
  function checkSteps(graph: Workflow) {
    const edges = links(graph, catalog)
    checkCycles(edges)
    validateModelOutputs(graph, edges)
  }

  const graph = validateDraft(value, catalog)
  checkSteps(graph)
  const definitions = graph.definitions ?? {}
  const dependencies: Dependency[] = []
  for (const [id, { versions }] of Object.entries(definitions)) {
    for (const [index, snapshot] of versions.entries()) {
      try {
        checkSteps(snapshot)
        for (const source of validateCalls(snapshot, definitions)) dependencies.push({ source, target: id })
      } catch (error) {
        throw Error('definitions.' + id + ' 第 ' + (index + 1) + ' 版，' + (error as Error).message)
      }
    }
  }
  checkCycles(dependencies, definitions)
  validateCalls(graph, definitions)
  return graph
}

type Dependency = Pick<Link, 'source' | 'target'>

function checkCycles(edges: Dependency[], definitions?: Record<string, Definition>) {
  const parents = new Map<string, string[]>()
  for (const { source, target } of edges) {
    if (!parents.has(target)) parents.set(target, [])
    parents.get(target)!.push(source)
  }
  const visiting = new Set<string>()
  function visit(id: string) {
    if (visiting.has(id)) {
      if (!definitions) throw Error(`「${id}」的连线形成循环，请断开其中一条。`)
      const path = [...visiting, id]
      const cycle = path.slice(path.indexOf(id)).map(key => definitions[key].name)
      throw Error('组合定义形成循环，请检查 ' + cycle.join(' → ') + ' 的调用关系。')
    }
    visiting.add(id)
    parents.get(id)?.forEach(visit)
    visiting.delete(id)
    parents.delete(id)
  }
  for (const id of parents.keys()) visit(id)
}

/** 将输入引用展开成画布连线，数组下标对应多输入端口的连接顺序。 */
export function links(graph: Workflow, catalog: Catalog): Link[] {
  const edges: Link[] = []
  for (const [target, node] of Object.entries(graph.nodes)) {
    const piece = catalog[node.type]
    for (const [input, value] of Object.entries(node.inputs ?? {})) {
      const path = `${target}.${input}`
      if (!Object.hasOwn(piece.contract.inputs, input)) throw Error(`找不到入口「${path}」。`)
      const multiple = Object.hasOwn(piece.multipleInputs, input)
      if (multiple !== Array.isArray(value)) {
        throw Error(`「${path}」需要${multiple ? '一组上游引用，请用数组填写' : '单个上游引用'}。`)
      }
      const refs = Array.isArray(value) ? value : [value]
      refs.forEach((ref, index) => {
        if (typeof ref !== 'string') throw Error(`「${path}」需要上游拼图 ID。`)
        const [source, name, extra] = ref.split('.')
        if (!Object.hasOwn(graph.nodes, source)) throw Error(`「${path}」引用的拼图「${source}」不存在。`)
        const type = graph.nodes[source].type
        const contract = catalog[type].contract
        if (extra !== undefined || name === 'output') {
          throw Error(`「${ref}」的出口写法有误。单出口只填拼图 ID，多出口填写 ID.出口名。`)
        }
        let output = name ?? contract.defaultOutput ?? 'output'
        // 预测验证集与执行器一样，直接取本次训练的预测表。
        if (node.type === 'table.Predict@1' && input === 'data' && type === 'table.Fit@1' && output === 'fitted') {
          output = 'predictions'
        }
        const error = connectionError(contract, output, piece.contract, input)
        if (error) throw Error(`「${ref}」无法接到「${path}」。${error}`)
        const link = { source, output, target, input }
        edges.push(multiple ? { ...link, index } : link)
      })
    }
  }
  return edges
}

/** 只在接法唯一时自动接线。自定义拼图的类型仅供参考，多输入的顺序由用户决定。 */
export function uniqueConnection(from: Piece, to: Piece, onlyInput?: string) {
  if (from.contract.advisory || to.contract.advisory) return
  let match: { output: string; input: string } | undefined
  for (const input of Object.keys(to.contract.inputs)) {
    // 验证数据要手动指定，不能把当前选中的表当作验证集。
    if (onlyInput && input !== onlyInput) continue
    for (const output of Object.keys(from.contract.outputs)) {
      if (!canConnect(from.contract, output, to.contract, input)) continue
      if (match || Object.hasOwn(to.multipleInputs, input)) return
      match = { output, input }
    }
  }
  return match
}

function withInputs(graph: Workflow, id: string, inputs: Inputs): Workflow {
  const node = { ...graph.nodes[id], inputs }
  return { ...graph, nodes: { ...graph.nodes, [id]: node } }
}

/** 单入口替换连线。多入口允许替换已有位置，空位置按接入顺序追加。 */
export function connect(graph: Workflow, catalog: Catalog, link: Link): Workflow {
  const { source, output, target, input, index } = link
  if (!Object.hasOwn(graph.nodes, source) || !Object.hasOwn(graph.nodes, target)) {
    throw Error('连线两端的拼图必须在画布上。')
  }
  const node = graph.nodes[target]
  const piece = catalog[node.type]
  const from = catalog[graph.nodes[source].type]
  const ref = output === 'output' ? source : `${source}.${output}`
  const error = connectionError(from.contract, output, piece.contract, input)
  if (error) throw Error(`「${ref}」无法接到「${target}.${input}」。${error}`)
  const inputs = { ...node.inputs }
  if (Object.hasOwn(piece.multipleInputs, input)) {
    if (index !== undefined && (!Number.isInteger(index) || index < 0)) {
      throw Error('请选择有效的输入位置。')
    }
    const previous = inputs[input]
    const refs = Array.isArray(previous) ? [...previous] : []
    // 公开项按位置绑定，跳过空位会把连线接到另一个名称甚至已隐藏的入口上。
    if (index !== undefined && index > refs.length && Object.values(graph.groups ?? {}).some(group =>
      Object.keys(group.interface?.inputs ?? {}).some(key => key.startsWith(target + '.' + input + ':')))) {
      throw Error(`请先连接第 ${refs.length + 1} 个输入。若已隐藏，请在组合拼图的「设置公开项」中勾选它。`)
    }
    refs[Math.min(index ?? refs.length, refs.length)] = ref
    inputs[input] = refs
  } else {
    inputs[input] = ref
  }
  const next = withInputs(graph, target, inputs)
  checkCycles(links(next, catalog))
  return next
}

export function disconnect(graph: Workflow, link: Link): Workflow {
  const { source, output, target, input, index } = link
  const inputs = { ...graph.nodes[target]?.inputs }
  const previous = inputs[input]
  if (!previous) return graph
  const refs = Array.isArray(previous) ? [...previous] : [previous]
  const matches = (ref: string) => ref === source || ref === `${source}.${output}`
    || (output === 'predictions' && ref === `${source}.fitted`)
  const at = index !== undefined && refs[index] && matches(refs[index]) ? index : refs.findIndex(matches)
  if (at < 0) return graph
  refs.splice(at, 1)
  if (refs.length) inputs[input] = refs
  else delete inputs[input]
  return withInputs(graph, target, inputs)
}

export function removeBlocks(graph: Workflow, ids: string[]): Workflow {
  const removed = descendants(graph, ids)
  const keep = (ref: string) => !removed.has(ref.split('.')[0])
  const nodes = { ...graph.nodes }
  // 子画布的隐式位置也按整张图的索引计算，删除时固定位置，避免其他层的成员跳动。
  const layout = graph.groups ? positions(graph) : graph.layout && { ...graph.layout }
  for (const id of removed) {
    delete nodes[id]
    if (layout) delete layout[id]
  }
  for (const [id, node] of Object.entries(nodes)) {
    if (!node.inputs) continue
    const inputs: Inputs = {}
    for (const [port, ref] of Object.entries(node.inputs)) {
      if (Array.isArray(ref)) {
        const remaining = ref.filter(keep)
        if (remaining.length) inputs[port] = remaining
      } else if (keep(ref)) inputs[port] = ref
    }
    nodes[id] = { ...node, inputs }
  }
  return removeMembers(layout ? { ...graph, nodes, layout } : { ...graph, nodes }, removed)
}
