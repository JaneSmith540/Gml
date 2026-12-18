const test = require('node:test');
const assert = require('node:assert/strict');
const { enforceSubmission } = require('./submission-policy.cjs');

// 只记录模拟请求。每次读取都可以返回不同快照，模拟排队时用户继续编辑。
async function run(eventName, snapshots, parents = [], comments = []) {
  const writes = [];
  const repo = { owner: 'demo', repo: 'Gml' };
  const context = {
    eventName, repo, serverUrl: 'https://github.com',
    payload: {
      repository: { id: 100, default_branch: 'main' },
      [eventName === 'issues' ? 'issue' : 'pull_request']: { number: 7 },
    },
  };
  const get = async () => ({ data: snapshots.length > 1 ? snapshots.shift() : snapshots[0] });
  const record = key => async args => {
    writes.push({ key, ...args });
    return { data: { id: 99, body: args.body } };
  };
  const github = {
    paginate: async () => comments,
    rest: {
      issues: { get, update: record('issue'), createComment: record('comment'), updateComment: record('edit') },
      pulls: { get, update: record('pr'), list: async () => ({ data: parents }) },
    },
  };
  await enforceSubmission({ github, context, core: { info() {}, warning() {} } });
  return writes;
}

const invalid = { state: 'open', title: '[Feature] 显示每折得分', body: '' };
const valid = { ...invalid, body: '### 使用场景与问题\n希望比较每一折的表现。' };
const pr = {
  state: 'open', draft: true, base: { ref: 'codex/first' }, head: { ref: 'codex/second' },
  title: 'feat: 列出各折得分', body: '## 背景\n需要比较\n## 变更\n显示得分\n## 验证\n三折得分相符',
};

test('不合格 Issue 留言后关闭，合规 Issue 不打扰', async () => {
  const writes = await run('issues', [invalid]);
  assert.deepEqual(writes.map(w => w.key), ['comment', 'issue']);
  assert.match(writes[0].body, /使用场景与问题/);
  assert.equal(writes[1].issue_number, 7);
  assert.equal(writes[1].state, 'closed');
  assert.equal(writes[1].state_reason, 'not_planned');
  assert.deepEqual(await run('issues', [valid]), []);
});

test('连续 PR 的上一个分支必须在本仓库有对应的 PR', async () => {
  const parent = id => ({ number: 6, state: 'open', head: { ref: 'codex/first', repo: { id } } });
  const writes = await run('pull_request_target', [pr], [parent(200)]);
  assert.deepEqual(writes.map(w => w.key), ['comment', 'pr']);
  assert.equal(writes[1].pull_number, 7);
  assert.equal(writes[1].state, 'closed');
  assert.deepEqual(await run('pull_request_target', [pr], [parent(100)]), []);
});

test('前序 PR 合并后到切换目标前，只有原来的提交可以继续作为目标', async () => {
  const item = { ...pr, base: { ref: 'codex/first', sha: 'abc' } };
  const previous = { number: 6, state: 'closed', merged_at: '2026-12-01',
    head: { ref: 'codex/first', sha: 'abc', repo: { id: 100 } } };
  assert.deepEqual(await run('pull_request_target', [item], [previous]), []);
  const moved = { ...item, base: { ref: 'codex/first', sha: 'def' } };
  assert.equal((await run('pull_request_target', [moved], [previous])).at(-1).state, 'closed');
  const notMerged = { ...previous, merged_at: null };
  assert.equal((await run('pull_request_target', [item], [notMerged])).at(-1).state, 'closed');
});

test('关闭前二次读取，放过已修正的内容和已合并的 PR', async () => {
  const writes = await run('issues', [invalid, valid]);
  assert.deepEqual(writes.map(w => w.key), ['comment', 'edit']);
  assert.equal(writes[1].comment_id, 99);
  assert.match(writes[1].body, /已通过/);
  const merged = await run('pull_request_target', [pr, { ...pr, merged: true }]);
  assert.deepEqual(merged.map(w => w.key), ['comment']);
});

test('只更新机器人的反馈，不自动重开已经关闭的条目', async () => {
  const [feedback] = await run('issues', [invalid]);
  const comments = [
    { user: { login: 'someone', type: 'User' }, body: feedback.body, id: 11 },
    { user: { login: 'github-actions[bot]', type: 'Bot' }, body: feedback.body, id: 12 },
  ];
  const writes = await run('issues', [{ ...valid, state: 'closed' }], [], comments);
  assert.deepEqual(writes.map(w => w.key), ['edit']);
  assert.equal(writes[0].comment_id, 12);
});
