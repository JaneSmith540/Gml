import { useEffect, useRef, useState } from 'react'
import { FileUp } from 'lucide-react'
import { projectName, send } from './runtime'

type Props = { id: string; name: string; save: (value: string) => void }

export function FilePicker({ id, name, save }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const [busy, setBusy] = useState(false)
  const [error, warn] = useState('')
  // 文件传输期间可以修改其他参数。离开当前拼图后不再写回选择。
  const commit = useRef<typeof save | undefined>(save)
  useEffect(() => {
    commit.current = save
    return () => { commit.current = undefined }
  }, [save])

  async function choose(file: File) {
    if (file.size > 128 * 1024 ** 2) {
      warn('文件超过 128 MB，请通过 --data-dir 指定目录。')
      return
    }
    warn('')
    setBusy(true)
    try {
      const stored = await send<{ file: string }>('file', file)
      commit.current?.(stored.file)
    } catch (e) {
      warn((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return <>
    <input hidden ref={input} id={id} type="file" accept=".csv,.tsv,.parquet,.jsonl,.zip"
      onChange={event => {
        const file = event.target.files?.[0]
        if (file) void choose(file)
        event.target.value = ''
      }} />
    <button className="choose-file" disabled={busy} onClick={() => input.current?.click()}>
      <FileUp />{busy ? '正在读取文件…' : '选择本机文件'}
    </button>
    {name && <small className="chosen-file" title={name}>{name.replace(/^[0-9a-f]{12}-/, '')}</small>}
    {(!name || name.toLowerCase().endsWith('.zip')) && <small>
      图片 ZIP 支持 JPEG 和 PNG。分类时用文件夹名表示类别。图文联合分类还需在根目录放入 texts.csv，表头为 <code>文件名,文本</code>，按相对路径（如 <code>鞋/01.png</code>）匹配图片。
      回归时把图片和 labels.csv 放在根目录，表头为 <code>文件名,目标值</code>。无标签预测时把图片放在根目录，图文模型还需提供对应的 texts.csv。
    </small>}
    {error && <small role="alert">{error}</small>}
    <small>{projectName ? '文件会复制到项目中，重新打开时仍可使用。' : '文件只复制到本机服务。停止服务后需要重新选择。'}</small>
  </>
}
