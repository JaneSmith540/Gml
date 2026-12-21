/** 工作流只记录连线。画布从后端声明读取端口类型和模型能力。 */
export type Port =
  | { kind: 'Data'; format: string }
  | { kind: 'Model'; capabilities: string[] }

export type PortContract = {
  inputs: Record<string, Port[]>
  outputs: Record<string, Port>
  defaultOutput?: string
  advisory?: boolean
}

export type PortCatalog = Record<string, PortContract>

function accepts(required: Port, provided: Port): boolean {
  if (required.kind === 'Data') {
    return provided.kind === 'Data' && required.format === provided.format
  }
  return provided.kind === 'Model'
    && required.capabilities.every(name => provided.capabilities.includes(name))
}

/** 省略出口名时使用声明的默认出口。多个可选类型中，满足一个即可连线。 */
export function canConnect(
  source: PortContract,
  output: string | undefined,
  target: PortContract,
  input: string,
): boolean {
  const name = output ?? source.defaultOutput ?? 'output'
  const provided = Object.hasOwn(source.outputs, name) ? source.outputs[name] : undefined
  const options = Object.hasOwn(target.inputs, input) ? target.inputs[input] : undefined
  if (!provided || !options) return false
  return !!source.advisory || !!target.advisory || options.some(required => accepts(required, provided))
}

function portName(port: Port) {
  return port.kind === 'Data' ? port.format : 'Model:' + port.capabilities.join(',')
}

export function connectionWarning(source: PortContract, output: string, target: PortContract, input: string) {
  if (!source.advisory && !target.advisory) return
  const provided = source.outputs[output]
  const options = target.inputs[input]
  if (!provided || !options || portName(provided) === 'Any') return
  if (options.some(p => portName(p) === 'Any' || accepts(p, provided))) return
  return '上游声明为 ' + portName(provided) + '，这里需要 ' + options.map(portName).join(' 或 ') + '。仍可运行，请确认代码能处理该对象。'
}
