/** 工作流只记录连线。画布从后端声明读取端口要求和输出信息。 */
export type Port =
  | { kind: 'Data'; format: string; modalities?: string[] }
  | { kind: 'Model'; capabilities: string[]; role?: string; state?: 'definition' | 'ready'; provider?: string }

export type PortContract = {
  inputs: Record<string, Port[]>
  outputs: Record<string, Port>
  defaultOutput?: string
  advisory?: boolean
}

export type PortCatalog = Record<string, PortContract>

function accepts(required: Port, provided: Port, advisorySource = false): boolean {
  if (required.kind === 'Data') {
    if (provided.kind !== 'Data' || required.format !== provided.format) return false
    if (!required.modalities?.length) return true
    if (!provided.modalities?.length) return advisorySource
    // 数据模态必须整组匹配，模型能力则允许超出要求。
    const actual = new Set(provided.modalities)
    return actual.size === new Set(required.modalities).size && required.modalities.every(name => actual.has(name))
  }
  if (provided.kind !== 'Model') return false
  for (const field of ['role', 'state', 'provider'] as const) {
    // 旧自定义拼图只声明能力，不因缺少扩展信息而产生警告。
    if (advisorySource && provided[field] === undefined) continue
    if (required[field] !== undefined && required[field] !== provided[field]) return false
  }
  return required.capabilities.every(name => provided.capabilities.includes(name))
}

const roles: Record<string, string> = {
  estimator: '预测器', transformer: '预处理器', layer: '网络层', loss: '损失函数', optimizer: '优化器',
}
const modalities: Record<string, string> = {
  tabular: '表格', time_series: '时间序列', text: '文本', image: '图像', audio: '音频', video: '视频', document: '文档',
}

function portName(port: Port) {
  if (port.kind === 'Data') {
    const content = port.modalities?.map(id => Object.hasOwn(modalities, id) ? modalities[id] : id)
    return content?.length ? port.format + '（' + content.join('、') + '）' : port.format
  }
  const role = port.role && Object.hasOwn(roles, port.role) ? roles[port.role] : port.role ?? '模型'
  const state = port.state === 'definition' ? '定义' : port.state === 'ready' ? '已就绪' : ''
  return [role, state, port.provider, ...port.capabilities].filter(Boolean).join(' · ')
}

function mismatch(provided: Port, options: Port[]) {
  return '上游声明为 ' + portName(provided) + '，这里需要 ' + options.map(portName).join(' 或 ') + '。'
}

/** 省略出口名时使用声明的默认出口。多个可选类型中，满足一个即可连线。 */
export function canConnect(source: PortContract, output: string | undefined, target: PortContract, input: string) {
  const name = output ?? source.defaultOutput ?? 'output'
  if (!Object.hasOwn(source.outputs, name) || !Object.hasOwn(target.inputs, input)) return false
  if (source.advisory || target.advisory) return true
  return target.inputs[input].some(required => accepts(required, source.outputs[name]))
}

/** 筛选候选出口只判断能否连接。实际接线或导入时再给出原因。 */
export function connectionError(source: PortContract, output: string, target: PortContract, input: string) {
  if (canConnect(source, output, target, input)) return
  if (!Object.hasOwn(source.outputs, output) || !Object.hasOwn(target.inputs, input)) return '请核对出口和入口名称。'
  return mismatch(source.outputs[output], target.inputs[input])
}

function isAny(port: Port) {
  return port.kind === 'Data' && port.format === 'Any'
}

export function connectionWarning(source: PortContract, output: string, target: PortContract, input: string) {
  if (!source.advisory && !target.advisory) return
  if (!Object.hasOwn(source.outputs, output) || !Object.hasOwn(target.inputs, input)) return
  const provided = source.outputs[output]
  const options = target.inputs[input]
  if (isAny(provided) || options.some(p => isAny(p) || accepts(p, provided, source.advisory))) return
  return mismatch(provided, options) + '仍可运行，请确认代码能处理该对象。'
}
