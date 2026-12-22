import { CodeXml, Download, FileCode2, FolderOpen, Plus, Puzzle, Trash2, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import './designer.css'

type Port = { name: string; label: string; type: string }
type Param = { name: string; label: string; kind: string; value: string; min: string }
type Draft = {
  id: string; version: string; label: string; description: string
  inputs: Port[]; outputs: Port[]; params: Param[]; requirements: string; body: string
}

const example: Draft = {
  id: 'AddRowIndex', version: '1', label: '添加行号', description: '按原表顺序添加一列「行号」。',
  inputs: [{ name: 'data', label: '数据表', type: 'Table' }],
  outputs: [{ name: 'output', label: '结果表', type: 'Table' }],
  params: [{ name: 'start', label: '起始行号', kind: 'int', value: '1', min: '0' }],
  requirements: '', body: 'return data.with_row_index("行号", offset=start)',
}

const types = ['Table', 'Prepared', 'Report', 'Scalar', 'Matrix', 'SparseMatrix', 'Tensor', 'Any', 'Model:predict', 'Model:transform']
const reserved = new Set(('False None True and as assert async await break class continue def del elif else except '
  + 'finally for from global if import in is lambda nonlocal not or pass raise return try while with yield '
  + 'constructor prototype').split(' '))

function validName(value: string) {
  return typeof value === 'string' && /^[A-Za-z][A-Za-z0-9_]{0,47}$/.test(value) && !reserved.has(value)
}

function dependencies(value: string) {
  return value.split(/[,，]/).map(name => name.trim()).filter(Boolean)
}

function problem(draft: Draft) {
  const { id, version, label, description, inputs, outputs, params, requirements, body } = draft
  if (!validName(id)) return '请用英文字母开头的标识，最多 48 个字母、数字或下划线，避开保留字。'
  if (!/^[1-9]\d*$/.test(version) || !Number.isSafeInteger(Number(version))) return '版本号请填写正整数。'
  if (!label.trim() || !description.trim()) return '请填写拼图名称和说明。'
  if (!outputs.length) return '请至少保留一个输出。'
  for (const group of [[...inputs, ...params], outputs]) {
    if (group.some(item => !validName(item.name))) return '变量名须以英文字母开头，最多 48 个字母、数字或下划线，避开保留字。'
    if (group.some(item => !item.label.trim())) return '请补全端口和参数的显示名。'
    if (new Set(group.map(item => item.name)).size !== group.length) return '输入和参数的变量名不能重复，各输出的变量名也不能重复。'
  }
  if (outputs.length > 1 && outputs.some(item => item.name === 'output')) return 'output 只用于单个输出，请换一个变量名。'
  for (const { type } of [...inputs, ...outputs]) {
    if (!type.trim() || type !== type.trim()) return '请填写端口类型，去掉首尾空格。'
    if (type.startsWith('Model:') && !/^Model:\p{ID_Start}\p{ID_Continue}*(?:,\p{ID_Start}\p{ID_Continue}*)*$/u.test(type)) {
      return '请在 Model: 后填写方法名，例如 Model:predict 或 Model:predict,transform。'
    }
  }
  for (const { kind, label, value, min } of params) {
    if (kind === 'text') continue
    if (kind !== 'int' && kind !== 'float') return '请选择参数类型。'
    const valid = (n: string) => n.trim() && Number.isFinite(Number(n)) && (kind === 'float' || Number.isSafeInteger(Number(n)))
    if (!valid(value) || (min && !valid(min))) return '请为「' + label + '」填写有效的' + (kind === 'int' ? '整数。' : '数字。')
    if (min && Number(value) < Number(min)) return '「' + label + '」的默认值不能小于下限。'
  }
  if (dependencies(requirements).some(dep => !/^[a-z\d](?:[a-z\d._-]*[a-z\d])?(?:==[a-z\d][a-z\d.+_-]*)?$/i.test(dep))) {
    return '请填写包名或固定版本，例如 numpy、numpy==2.2.0。多个包用逗号分隔。'
  }
  if (!body.trim()) return '请填写 Python 函数体。'
}

function signature(draft: Draft) {
  return 'def execute(' + [...draft.inputs, ...draft.params].map(item => item.name).join(', ') + '):'
}

function source(draft: Draft) {
  const ports = (items: Port[]) => Object.fromEntries(items.map(({ name, label, type }) => [name, { label, type }]))
  const piece = {
    id: draft.id, version: Number(draft.version), label: draft.label, description: draft.description,
    inputs: ports(draft.inputs), outputs: ports(draft.outputs),
    params: Object.fromEntries(draft.params.map(({ name, label, kind, value, min }) => [name, {
      label, kind, default: kind === 'text' ? value : Number(value),
      ...((kind !== 'text' && min) ? { min: Number(min) } : {}),
    }])),
    requirements: dependencies(draft.requirements),
  }
  const body = draft.body.split('\n').map(line => line ? '    ' + line : '').join('\n')
  return 'PIECE = ' + JSON.stringify(piece, null, 4) + '\n\n' + signature(draft) + '\n' + body + '\n'
}

// 只读取声明和函数体。重新生成后逐字核对，避免编辑时悄悄丢掉文件里的额外代码。
function parseFile(text: string): Draft {
  const content = text.replace(/\r\n/g, '\n')
  const parts = /^PIECE = (\{[\s\S]*?\n\})\n\ndef execute\([^\n]*\):\n([\s\S]*)\n$/.exec(content)
  if (!parts) throw Error()
  const spec = JSON.parse(parts[1])
  const ports = (items: Record<string, Omit<Port, 'name'>>) =>
    Object.entries(items).map(([name, { label, type }]) => ({ name, label, type }))
  const params: Record<string, { label: string; kind: string; default: number | string; min?: number }> = spec.params
  const parsed: Draft = {
    id: spec.id, version: String(spec.version), label: spec.label, description: spec.description,
    inputs: ports(spec.inputs), outputs: ports(spec.outputs), requirements: spec.requirements.join(', '),
    params: Object.entries(params).map(([name, p]) => ({
      name, label: p.label, kind: p.kind, value: String(p.default), min: String(p.min ?? ''),
    })),
    body: parts[2].replace(/^    /gm, ''),
  }
  if (problem(parsed) || source(parsed) !== content) throw Error()
  return { ...parsed, version: String(spec.version + 1) }
}

function Ports({ title, items, change }: { title: string; items: Port[]; change: (items: Port[]) => void }) {
  function add() {
    const output = title === '输出'
    const list = items.map(p => output && p.name === 'output' ? { ...p, name: 'output1' } : p)
    let index = list.length + 1
    const base = output ? 'output' : 'data'
    while (list.some(p => p.name === base + index)) index++
    change([...list, { name: list.length ? base + index : base, label: title + ' ' + index, type: 'Table' }])
  }
  return <section>
    <h3>{title}<button onClick={add} aria-label={'添加' + title}><Plus />添加</button></h3>
    {items.map((p, i) => {
      const name = title + ' ' + (i + 1)
      const edit = (patch: Partial<Port>) => change(items.map((item, n) => n === i ? { ...item, ...patch } : item))
      return <div className="pd-fields" key={i}>
        <label>变量名<input aria-label={name + ' 变量名'} value={p.name} onChange={e => edit({ name: e.target.value })} /></label>
        <label>显示名<input aria-label={name + ' 显示名'} value={p.label} onChange={e => edit({ label: e.target.value })} /></label>
        <label>类型<input aria-label={name + ' 类型'} list="pd-types" value={p.type} onChange={e => edit({ type: e.target.value })} /></label>
        <button disabled={title === '输出' && items.length === 1} aria-label={'删除' + name}
          onClick={() => change(items.filter((_, n) => n !== i))}><Trash2 /></button>
      </div>
    })}
  </section>
}

function Params({ items, change }: { items: Param[]; change: (items: Param[]) => void }) {
  function add() {
    let index = items.length + 1
    while (items.some(p => p.name === 'param' + index)) index++
    change([...items, { name: 'param' + index, label: '参数 ' + index, kind: 'int', value: '1', min: '' }])
  }
  return <section>
    <h3>参数<small>可选</small><button onClick={add} aria-label="添加参数"><Plus />添加</button></h3>
    {items.map((p, i) => {
      const name = '参数 ' + (i + 1)
      const edit = (patch: Partial<Param>) => change(items.map((item, n) => n === i ? { ...item, ...patch } : item))
      return <div className="pd-fields pd-param" key={i}>
        <label>变量名<input aria-label={name + ' 变量名'} value={p.name} onChange={e => edit({ name: e.target.value })} /></label>
        <label>显示名<input aria-label={name + ' 显示名'} value={p.label} onChange={e => edit({ label: e.target.value })} /></label>
        <label>类型<select aria-label={name + ' 类型'} value={p.kind} onChange={e => edit({ kind: e.target.value })}>
          <option value="int">整数</option><option value="float">小数</option><option value="text">文本</option>
        </select></label>
        <label>默认值<input aria-label={name + ' 默认值'} value={p.value} onChange={e => edit({ value: e.target.value })} /></label>
        <label>下限<input aria-label={name + ' 下限'} disabled={p.kind === 'text'} value={p.kind === 'text' ? '' : p.min}
          placeholder="无" onChange={e => edit({ min: e.target.value })} /></label>
        <button aria-label={'删除' + name} onClick={() => change(items.filter((_, n) => n !== i))}><Trash2 /></button>
      </div>
    })}
  </section>
}

export function PieceDesigner({ onClose }: { onClose: () => void }) {
  const modal = useRef<HTMLDialogElement>(null)
  const file = useRef<HTMLInputElement>(null)
  const [draft, setDraft] = useState(example)
  const [saved, setSaved] = useState(example)
  const [opened, setOpened] = useState<Draft>()
  const [error, showError] = useState('')
  const [reading, setReading] = useState(false)
  const invalid = problem(draft) || (opened && opened.id === draft.id && Number(draft.version) < Number(opened.version)
    ? '请用更大的版本号，保留原拼图。' : '')
  const filename = draft.id + '_v' + draft.version + '.py'
  const dirty = draft !== saved

  useEffect(() => {
    const dialog = modal.current!
    dialog.showModal()
    return () => dialog.close()
  }, [])

  useEffect(() => {
    if (!dirty) return
    const warn = (event: BeforeUnloadEvent) => event.preventDefault()
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [dirty])

  function edit(patch: Partial<Draft>) {
    showError('')
    setDraft({ ...draft, ...patch })
  }

  async function open(input: HTMLInputElement) {
    const selected = input.files?.[0]
    input.value = ''
    if (!selected || (dirty && !confirm('用文件替换还没下载的拼图草稿？'))) return
    setReading(true)
    try {
      const text = new TextDecoder('utf-8', { fatal: true }).decode(await selected.arrayBuffer())
      const next = parseFile(text)
      setOpened(next)
      setDraft(next)
      setSaved(next)
      showError('')
    } catch {
      showError('无法读取拼图。请选择从此编辑器下载的 .py 文件，草稿已保留。')
    } finally {
      setReading(false)
    }
  }

  function download() {
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([source(draft)], { type: 'text/x-python' }))
    link.download = filename
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 1000)
    setSaved(draft)
    showError('')
  }

  function close() {
    if (!dirty || confirm('关闭并放弃还没下载的拼图草稿？')) onClose()
  }

  return createPortal(<dialog className="piece-designer" ref={modal} aria-labelledby="pd-title"
    onKeyDown={e => e.stopPropagation()} onCancel={e => { e.preventDefault(); close() }}>
    <header>
      <Puzzle /><h2 id="pd-title">自定义拼图</h2>
      <input hidden type="file" ref={file} accept=".py" onChange={e => void open(e.currentTarget)} />
      <button disabled={reading} onClick={() => file.current?.click()}><FolderOpen />打开 .py</button>
      <button disabled={!!invalid || reading} className="pd-download" onClick={download}><Download />下载 .py</button>
      <button className="pd-close" aria-label="关闭拼图编辑器" onClick={close}><X /></button>
    </header>
    <fieldset disabled={reading}>
      <div className="pd-form">
        <section>
          <div className="pd-fields pd-identity">
            <label>拼图名称<input value={draft.label} onChange={e => edit({ label: e.target.value })} /></label>
            <label>标识<input value={draft.id} onChange={e => edit({ id: e.target.value })} /></label>
            <label>版本号<input type="number" min={1} value={draft.version} onChange={e => edit({ version: e.target.value })} /></label>
          </div>
          <label>说明<input value={draft.description} onChange={e => edit({ description: e.target.value })} /></label>
        </section>
        <datalist id="pd-types">{types.map(type => <option key={type} value={type} />)}</datalist>
        <Ports title="输入" items={draft.inputs} change={inputs => edit({ inputs })} />
        <Ports title="输出" items={draft.outputs} change={outputs => edit({ outputs })} />
        <small>类型可以直接填写，例如 Image。Table 对应 Polars 数据表。</small>
        <Params items={draft.params} change={params => edit({ params })} />
        <label>依赖包（可选）<input value={draft.requirements} placeholder="例如 numpy, pandas==2.2.3"
          onChange={e => edit({ requirements: e.target.value })} /></label>
        <small>这里只记录依赖，不会自动安装。</small>
      </div>
      <div className="pd-code">
        <h3><CodeXml />Python 函数体</h3>
        <code>{signature(draft)}</code>
        <textarea spellCheck={false} aria-label="Python 函数体" value={draft.body} wrap="off"
          onChange={e => edit({ body: e.target.value })} />
        <small>{draft.outputs[0]?.name === 'output' ? '直接返回结果。' :
          '请按输出变量名返回字典，例如 return {' + draft.outputs.map(p => '"' + p.name + '": ' + p.name).join(', ') + '}。'}
          在函数内导入依赖，首行无需缩进。</small>
        <h3><FileCode2 />源码预览<small>{filename}</small></h3>
        <pre aria-label="拼图源码">{invalid ? '补全拼图设置后即可预览。' : source(draft)}</pre>
      </div>
    </fieldset>
    <footer>
      {error || invalid ? <span role="alert">{error || invalid}</span>
        : <span role="status">{opened && '打开文件时已自动递增版本。'}浏览器只编辑源码。将可信文件放入 <code>--pieces-dir</code> 指定的目录，重启服务并刷新画布。</span>}
    </footer>
  </dialog>, document.body)
}
