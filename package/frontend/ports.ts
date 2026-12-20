/** 工作流只记录连线。画布从后端声明读取端口类型和模型能力。 */
export type Port =
  | { kind: 'Data'; format: string }
  | { kind: 'Model'; capabilities: string[] }

export type PortContract = {
  inputs: Record<string, Port[]>
  outputs: Record<string, Port>
  defaultOutput?: string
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
  return options.some(required => accepts(required, provided))
}
