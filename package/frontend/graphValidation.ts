import type { Catalog, Workflow } from './workflow.ts'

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

function validateId(id: string) {
  if (!/^[\p{L}\p{N}_-]{1,64}$/u.test(id) || ['__proto__', 'prototype', 'constructor'].includes(id)) {
    throw Error('拼图 ID「' + id + '」无效，请使用 1 到 64 个字母、汉字、数字、下划线或短横线。')
  }
}

function validateName(name: unknown, path: string) {
  if (typeof name !== 'string' || !name.trim() || [...name].length > 40 || /[\p{C}\p{Z}]/u.test(name.replaceAll(' ', ''))) {
    throw Error(path + '.name 需要 1 到 40 个可显示字符。')
  }
}

function validateNodes(nodes: unknown, catalog: Catalog) {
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
    if ('name' in node) validateName(node.name, id)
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

function validateGroups(groups: unknown, nodes: object) {
  record(groups, 'groups')
  if (Object.keys(groups).length > 256) throw Error('工作流最多包含 256 个组合拼图。')
  const parent = new Map<string, string>()
  for (const [id, group] of Object.entries(groups)) {
    validateId(id)
    if (Object.hasOwn(nodes, id)) throw Error('组合拼图「' + id + '」和普通拼图不能共用 ID。')
    const path = 'groups.' + id
    record(group, path, ['name', 'members', 'x', 'y'])
    validateName(group.name, path)
    validatePosition(group, path)
    if (!Array.isArray(group.members) || !group.members.length) {
      throw Error(path + '.members 需要至少一个拼图 ID。')
    }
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

/** 与 Python 协议保持相同的草稿结构。拼图参数的业务条件由执行器检查。 */
export function readDraft(text: string, catalog: Catalog): Workflow {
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
  record(graph, '工作流', ['schemaVersion', 'nodes', 'layout', 'comments', 'groups'])
  if ('comments' in graph) validateComments(graph.comments)
  if (graph.schemaVersion !== 1) throw Error('工作流需要 schemaVersion 为 1。')
  validateNodes(graph.nodes, catalog)
  if ('layout' in graph) validateLayout(graph.layout, graph.nodes as object)
  if ('groups' in graph) validateGroups(graph.groups, graph.nodes as object)
  if (new TextEncoder().encode(JSON.stringify(graph)).length > 256 * 1024) {
    throw Error('工作流超过 256 KB，请拆分后再导入。')
  }
  return graph as Workflow
}
