import assert from 'node:assert/strict'
import test from 'node:test'
import { copyPieces, pastePieces } from './selection.ts'
import { parseWorkflow, removeBlocks } from './workflow.ts'

const catalog = { 'dataset.File@1': {} }
const graph = {
  schemaVersion: 1,
  comments: { before: ['# 工作流'], after: ['# 完成'] },
  nodes: { raw: { type: 'dataset.File@1', comments: { before: ['# 说明'], inline: '# 数据' } } },
}

test('复制拼图只带走自己的注释，删除原件不影响副本', () => {
  const original = parseWorkflow(JSON.stringify(graph), catalog)
  const fragment = copyPieces(original, ['raw'])
  assert.equal(fragment.comments, undefined)
  const pasted = pastePieces(original, fragment)
  const result = removeBlocks(pasted.graph, ['raw'])
  assert.deepEqual(result.comments, graph.comments)
  assert.deepEqual(result.nodes.raw2.comments, graph.nodes.raw.comments)
  assert.notEqual(result.nodes.raw2.comments, original.nodes.raw.comments)
})

test('注释字段不能插入代码或修改脚本编码', () => {
  for (const comments of [
    { inline: 'print(1)' }, { inline: '#\rprint(1)' }, { before: '# 说明' },
    { after: ['#\nprint(1)'] }, { before: ['# 说明', '# coding: utf-7'] },
  ]) {
    assert.throws(() => parseWorkflow(JSON.stringify({ ...graph, comments }), catalog))
  }
  const raw = { ...graph.nodes.raw, comments: { after: ['# 结束'] } }
  assert.throws(() => parseWorkflow(JSON.stringify({ ...graph, nodes: { raw } }), catalog))
})
