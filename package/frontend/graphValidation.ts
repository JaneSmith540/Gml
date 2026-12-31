import { mirrorKind } from './objectRefs.ts'
import { children, descendants, parents } from './groups.ts'
import { outputConnections } from './groupInterface.ts'
import type { Catalog, Definition, Link, Workflow } from './workflow.ts'

function record(value: unknown, path: string, keys?: string[]): asserts value is Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw Error(path + ' 需要 JSON 对象。')
  }
  if (keys) {
    const extra = Object.keys(value).find(key => !keys.includes(key))
    if (extra !== undefined) throw Error(path + ' 有未知字段「' + extra + '」。')
  }
}

function validateComments(value: unknown, id?: string) {
  const path = id ? id + '.comments' : 'comments'
  record(value, path, id ? ['before', 'inline'] : ['before', 'inline', 'after'])
  for (const [key, item] of Object.entries(value)) {
    const lines = key === 'inline' ? [item] : item
    if (!Array.isArray(lines) || lines.some(line =>
      typeof line !== 'string' || !line.startsWith('#') || /[\r\n\0]/.test(line))) {
      throw Error(path + '.' + key + ' 的每条注释须以 # 开头且只占一行，inline 使用文本，其余使用列表。')
    }
    if (!id && key === 'before') {
      for (const line of lines.slice(0, 2)) {
        const codec = /coding[:=][ \t]*([-_.a-zA-Z0-9]+)/.exec(line)?.[1]
        if (codec && !['utf8', 'utf-8', 'utf-8-sig'].includes(codec.toLowerCase().replaceAll('_', '-'))) {
          throw Error('请使用 UTF-8 编码声明。')
        }
      }
    }
  }
}

function validateId(id: string, kind = '拼图') {
  if (!/^[\p{L}\p{N}_-]{1,64}$/u.test(id) || ['__proto__', 'prototype', 'constructor'].includes(id)) {
    throw Error(kind + ' ID「' + id + '」无效，请使用 1 到 64 个字母、汉字、数字、下划线或短横线。')
  }
}

function validateName(name: unknown, path: string) {
  if (typeof name !== 'string' || !name.trim() || [...name].length > 40 || /[\p{C}\p{Z}]/u.test(name.replaceAll(' ', ''))) {
    throw Error(path + ' 需要 1 到 40 个可显示字符。')
  }
}

function validateNodes(nodes: unknown, catalog: Catalog): asserts nodes is Workflow['nodes'] {
  record(nodes, 'nodes')
  if (Object.keys(nodes).length > 256) throw Error('工作流最多包含 256 块拼图。')
  for (const [id, node] of Object.entries(nodes)) {
    validateId(id)
    record(node, id, ['type', 'name', 'inputs', 'params', 'inputCount', 'comments'])
    if ('comments' in node) validateComments(node.comments, id)
    if (typeof node.type !== 'string' || !Object.hasOwn(catalog, node.type)) {
      throw Error('拼图「' + id + '」的 type 不在拼图库中，请检查名称和已安装的依赖。')
    }
    if ('params' in node) record(node.params, id + '.params')
    if ('inputs' in node) record(node.inputs, id + '.inputs')
    if (mirrorKind(node.type)) {
      record(node.params, id + '.params', ['object_id'])
      const key = node.params.object_id
      if (typeof key !== 'string' || !/^[a-f0-9]{32}$/.test(key)) {
        throw Error('镜像「' + id + '」的对象 ID 无效，请从对象栏重新添加。')
      }
    }
    if ('name' in node) validateName(node.name, id + '.name')
    if ('inputCount' in node && (typeof node.inputCount !== 'number'
      || !Number.isSafeInteger(node.inputCount) || node.inputCount < 0)) {
      throw Error(id + '.inputCount 需要非负整数。')
    }
  }
}

function validatePosition(point: Record<string, unknown>, path: string) {
  for (const axis of ['x', 'y']) {
    const n = point[axis]
    if (typeof n !== 'number' || !Number.isFinite(n) || Math.abs(n) > 1_000_000) {
      throw Error('请将 ' + path + '.' + axis + ' 设为 -1000000 到 1000000 之间的数字。')
    }
  }
}

function validateLayout(layout: unknown, nodes: object) {
  record(layout, 'layout')
  for (const [id, point] of Object.entries(layout)) {
    if (!Object.hasOwn(nodes, id)) throw Error('layout 引用了不存在的拼图「' + id + '」。')
    record(point, 'layout.' + id, ['x', 'y'])
    validatePosition(point, 'layout.' + id)
  }
}

function validateInterface(value: unknown, id: string, parent: Map<string, string>, nodes: Workflow['nodes'], catalog: Catalog) {
  const path = 'groups.' + id + '.interface'
  record(value, path, ['inputs', 'outputs', 'params'])
  for (const [kind, entries] of Object.entries(value)) {
    record(entries, path + '.' + kind)
    for (const [ref, label] of Object.entries(entries)) {
      const field = path + '.' + kind + '.' + ref
      const parts = /^([^.]+)\.(\p{XID_Start}\p{XID_Continue}*)(?::(0|[1-9][0-9]*))?$/u.exec(ref)
      if (!parts) throw Error(field + ' 需要填写拼图 ID 和字段名，例如 fit.algorithm。')
      const [, owner, key, index] = parts
      let scope = parent.get(owner)
      while (scope && scope !== id) scope = parent.get(scope)
      if (!scope || !Object.hasOwn(nodes, owner)) throw Error(field + ' 只能引用组合内部的普通拼图。')
      const piece = catalog[nodes[owner].type]
      const fields = kind === 'inputs' ? piece.inputLabels : kind === 'outputs' ? piece.outputLabels : piece.params
      if (!Object.hasOwn(fields, key)) throw Error(field + ' 引用了不存在的端口或参数。')
      const multiple = kind === 'inputs' && Object.hasOwn(piece.multipleInputs, key)
      if (multiple ? !Number.isSafeInteger(Number(index)) : index !== undefined) {
        throw Error(field + ' 只有多输入端口需要序号，请从 0 开始填写，例如 merge.tables:0。')
      }
      if (kind === 'params' || label !== null) validateName(label, field)
    }
  }
}

function validateGroups(groups: unknown, nodes: Workflow['nodes'], catalog: Catalog) {
  record(groups, 'groups')
  if (Object.keys(groups).length > 256) throw Error('工作流最多包含 256 个组合拼图。')
  const parent = new Map<string, string>()
  const interfaces = new Map<string, unknown>()
  for (const [id, group] of Object.entries(groups)) {
    validateId(id)
    if (Object.hasOwn(nodes, id)) throw Error('组合拼图「' + id + '」和普通拼图不能共用 ID。')
    const path = 'groups.' + id
    record(group, path, ['name', 'members', 'x', 'y', 'interface', 'modelOutput', 'call'])
    if ('interface' in group) interfaces.set(id, group.interface)
    validateName(group.name, path + '.name')
    validatePosition(group, path)
    if (!Array.isArray(group.members)) throw Error(path + '.members 需要拼图 ID 数组。')
    for (const member of group.members) {
      if (typeof member !== 'string' || !(Object.hasOwn(nodes, member) || Object.hasOwn(groups, member))) {
        throw Error(path + '.members 只能填写已有拼图的 ID。')
      }
      if (parent.has(member)) throw Error('「' + member + '」重复出现，每块拼图只能属于一个组合。')
      parent.set(member, id)
    }
  }
  // 组合关系与计算依赖分别校验。跨越多个组合的连线不改变拼图的归属。
  for (const id of Object.keys(groups)) {
    const path = new Set<string>()
    let key: string | undefined = id
    while (key) {
      if (path.has(key)) throw Error('组合拼图「' + key + '」形成循环，请检查成员。')
      path.add(key)
      key = parent.get(key)
    }
  }
  // 确认组合没有循环后，再沿父级检查每个接口是否属于本组合。
  for (const [id, value] of interfaces) validateInterface(value, id, parent, nodes, catalog)
}

function validateBody(graph: unknown, catalog: Catalog, snapshot = false): Workflow {
  const fields = ['schemaVersion', 'nodes', 'layout', 'groups']
  if (!snapshot) fields.push('comments', 'definitions')
  record(graph, '工作流', fields)
  if ('comments' in graph) validateComments(graph.comments)
  if (graph.schemaVersion !== 1) throw Error('工作流需要 schemaVersion 为 1。')
  validateNodes(graph.nodes, catalog)
  if ('layout' in graph) validateLayout(graph.layout, graph.nodes)
  if ('groups' in graph) validateGroups(graph.groups, graph.nodes, catalog)
  return graph as Workflow
}

// 先检查所有版本的内容，再解析调用。这样定义可以引用排在后面的其他定义。
function validateDefinitions(value: unknown, catalog: Catalog) {
  record(value, 'definitions')
  for (const [id, definition] of Object.entries(value)) {
    validateId(id, '定义')
    const path = 'definitions.' + id
    record(definition, path, ['name', 'versions'])
    validateName(definition.name, path + '.name')
    if (!Array.isArray(definition.versions) || !definition.versions.length) {
      throw Error(path + '.versions 至少需要一个定义版本。')
    }
    for (const [index, version] of definition.versions.entries()) {
      try {
        const graph = validateBody(version, catalog, true)
        const roots = children(graph)
        if (roots.length !== 1 || !Object.hasOwn(graph.groups ?? {}, roots[0])) {
          throw Error('请将所有拼图放在同一个根组合中。')
        }
        if ('call' in graph.groups![roots[0]]) throw Error('定义的根组合不能带有 call 字段。')
      } catch (error) {
        throw Error(path + ' 第 ' + (index + 1) + ' 版，' + (error as Error).message)
      }
    }
  }
}

export function validateModelOutputs(graph: Workflow, links: Link[]) {
  const models = Object.entries(graph.groups ?? {}).filter(([, group]) => 'modelOutput' in group)
  if (!models.length) return
  const parent = parents(graph)
  const connections = outputConnections(links, parent)
  for (const [id, group] of models) {
    const ref = group.modelOutput
    const owner = typeof ref === 'string' ? ref.split('.')[0] : ''
    if (ref !== owner + '.fitted' || graph.nodes[owner]?.type !== 'table.Fit@1') {
      throw Error('groups.' + id + '.modelOutput 需要组内训练好的模型，例如 fit.fitted。')
    }
    const outside = connections.get(ref)
    let layer = parent.get(owner)
    while (layer) {
      const current = graph.groups![layer]
      const alias = current.interface?.outputs?.[ref]
      if (alias === null || (!alias && outside && !outside.has(layer) && current.modelOutput !== ref)) {
        throw Error('请在「' + current.name + '」中公开模型出口，或取消「' + group.name + '」的自定义模型出口。')
      }
      if (layer === id) break
      layer = parent.get(layer)
    }
    if (!layer) throw Error('groups.' + id + '.modelOutput 只能指定组内训练好的模型。')
  }
}

export function validateCalls(graph: Workflow, definitions: Record<string, Definition>) {
  const calls = new Set<string>()
  const parent = parents(graph)
  for (const [id, group] of Object.entries(graph.groups ?? {})) {
    if (!('call' in group)) continue
    const path = 'groups.' + id + '.call'
    record(group.call, path, ['definition', 'version', 'bindings'])
    const { definition, version, bindings } = group.call
    if (typeof definition !== 'string' || !Object.hasOwn(definitions, definition)) {
      throw Error(path + '.definition 需要已有的定义 ID。')
    }
    const { name, versions } = definitions[definition]
    if (!Number.isInteger(version) || version < 1 || version > versions.length) {
      throw Error(path + '.version 需要「' + name + '」已有的版本号，请从 1 开始填写。')
    }
    for (let key = parent.get(id); key; key = parent.get(key)) {
      if (graph.groups![key].call?.definition === definition) {
        throw Error('「' + name + '」不能嵌套调用自己，请检查组合拼图「' + id + '」。')
      }
    }
    const snapshot = versions[version - 1]
    const [root] = children(snapshot)
    record(bindings, path + '.bindings')
    if (bindings[root] !== id) throw Error(path + '.bindings 需要将根组合「' + root + '」对应到「' + id + '」。')
    // 允许用户在实例中增删成员，但保留的映射必须一一对应，且不能跨出当前组合。
    const available = descendants(graph, [id])
    for (const [source, target] of Object.entries(bindings)) {
      const node = Object.hasOwn(snapshot.nodes, source)
      if ((!node && !Object.hasOwn(snapshot.groups!, source)) || typeof target !== 'string' || !available.delete(target)
        || node !== Object.hasOwn(graph.nodes, target)) {
        throw Error(path + '.bindings.' + source + ' 需要对应组内同类拼图，不能重复引用。')
      }
    }
    calls.add(definition)
  }
  return calls
}

// 在语法检查后扫描字符串和对象边界，防止 JSON.parse 静默覆盖重复字段。
function checkUniqueKeys(text: string) {
  const scopes: Set<string>[] = []
  for (const [token] of text.matchAll(/"(?:\\.|[^"\\])*"\s*:?|[{}]/g)) {
    if (token === '{') scopes.push(new Set())
    else if (token === '}') scopes.pop()
    else if (token.endsWith(':')) {
      const name = JSON.parse(token.slice(0, -1))
      const fields = scopes[scopes.length - 1]
      if (fields.has(name)) throw Error('同一对象内重复填写了字段「' + name + '」。')
      fields.add(name)
    }
  }
}

export function decodeDraft(text: string): unknown {
  let graph: unknown
  try {
    graph = JSON.parse(text.replace(/^\uFEFF/, ''), (_, value) => {
      if (typeof value === 'number' && !Number.isFinite(value)) throw Error()
      return value
    })
  } catch {
    throw Error('无法读取工作流 JSON，请检查括号、引号、逗号和数字。')
  }
  checkUniqueKeys(text)
  if (new TextEncoder().encode(JSON.stringify(graph)).length > 256 * 1024) {
    throw Error('工作流超过 256 KB，请拆分后再导入。')
  }
  return graph
}

/** 与 Python 协议保持相同的草稿结构。拼图参数的业务条件由执行器检查。 */
export function validateDraft(graph: unknown, catalog: Catalog): Workflow {
  const draft = validateBody(graph, catalog)
  if ('definitions' in draft) validateDefinitions(draft.definitions, catalog)
  return draft
}
