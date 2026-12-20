import { useState } from 'react'
import { Search, X } from 'lucide-react'
import type { Catalog } from './workflow'
import { PieceIcon } from './PieceCard'

export function Library({ catalog, add, close }: {
  catalog: Catalog, add: (type: string) => void, close: () => void
}) {
  const [query, search] = useState('')
  const entries = Object.entries(catalog).filter(([type, piece]) =>
    [type, piece.label, piece.category, piece.description].join(' ').toLowerCase().includes(query.toLowerCase().trim()))
  return <aside className="library" aria-label="拼图库">
    <div className="row"><strong>拼图库</strong><small>拖到画布或点击添加</small>
      <button onClick={close} aria-label="关闭拼图库"><X /></button>
    </div>
    <label className="search"><Search size={16} />
      <input autoFocus placeholder="搜索拼图或功能" value={query} onChange={e => search(e.target.value)} />
    </label>
    {!entries.length && <p>未找到匹配的拼图</p>}
    {Array.from(new Set(entries.map(([, piece]) => piece.category))).map(category =>
      <section key={category}><h2>{category}</h2>
        {entries.filter(([, piece]) => piece.category === category).map(([type, piece]) =>
          <button key={type} draggable onClick={() => add(type)} onDragStart={e => {
            e.dataTransfer.setData('application/gml-piece', type)
            e.dataTransfer.effectAllowed = 'copy'
          }}>
            <PieceIcon type={type} />
            <span>{piece.label}<small>{piece.description}</small></span>
          </button>)}
      </section>)}
  </aside>
}
