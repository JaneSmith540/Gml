const test = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const { validateIssue, validatePullRequest } = require('./submission-policy.cjs');

const template = name => readFileSync(join(__dirname, '..', name), 'utf8').replaceAll('\r\n', '\n');
const bug = {
  title: '[Bug] 画布刷新后丢失连线',
  body: '### GML 版本或提交\n14fc989\n### 运行环境\nWindows 11\n### 问题描述\n刷新后连线消失。',
};
const feature = {
  title: '[Feature] Compare validation folds',
  body: '### 使用场景与问题\nI want to compare fold scores in one chart.',
};
const pr = {
  title: 'fix(画布): 保留刷新前的连线',
  body: '## 背景\n刷新后连线消失。\n## 变更\n恢复已保存的连线。\n## 验证\n刷新后连线仍在。',
  base: { ref: 'main' }, head: { ref: 'codex/restore' },
};

test('Issue 表单的必填项与检查规则一致，选填项可省略', () => {
  for (const [name, item] of [['bug', bug], ['feature', feature]]) {
    const form = template('ISSUE_TEMPLATE/' + name + '.yml');
    const labels = form.split(/^  - type: /m).filter(field => /^ +required: true$/m.test(field))
      .map(field => field.match(/^ +label: (.+)$/m)[1]);
    assert.deepEqual(labels, [...item.body.matchAll(/^### (.+)$/gm)].map(m => m[1]));
    assert.ok(item.title.startsWith(form.match(/^title: "(.+)"$/m)[1]));
    assert.deepEqual(validateIssue(item), []);
    for (const label of labels) {
      const body = item.body.replace('### ' + label, '### 其他');
      assert.ok(validateIssue({ ...item, body }).length, label);
    }
  }
});

test('拒绝无分类、错误分类和缺少说明的 Issue 标题', () => {
  for (const title of ['发现问题', '[Question] 怎么接线', '[Bug]', '[Bug] ...']) {
    assert.ok(validateIssue({ ...bug, title }).length, title);
  }
});

test('PR 模板每节都要填写，草稿也检查', () => {
  const empty = template('PULL_REQUEST_TEMPLATE.md');
  assert.deepEqual(empty.match(/^## .+$/gm), pr.body.match(/^## .+$/gm));
  assert.deepEqual(validatePullRequest({ ...pr, draft: true }, 'main'), []);
  assert.ok(validatePullRequest({ ...pr, draft: true, body: empty }, 'main').length);
  for (const heading of ['背景', '变更', '验证']) {
    const body = pr.body.replace('## ' + heading, '## 其他');
    assert.ok(validatePullRequest({ ...pr, body }, 'main').length, heading);
  }
});

test('空白、注释和占位符不能充当说明', () => {
  const request = { ...feature, body: '### 使用场景与问题\n请在此处显示验证分数，方便比较。' };
  assert.deepEqual(validateIssue(request), []);
  for (const value of [' ', '<!-- 说明 -->', '_No response_', 'TODO', '待填写']) {
    assert.ok(validateIssue({ ...feature, body: '### 使用场景与问题\n' + value }).length, value);
    const body = pr.body.replace('刷新后连线仍在。', value);
    assert.ok(validatePullRequest({ ...pr, body }, 'main').length, value);
  }
});

test('忽略注释和代码块内的伪造标题', () => {
  for (const [open, close] of [['<!--', '-->'], ['```md', '```'], ['~~~', '~~~']]) {
    const wrap = text => [open, text, close].join('\n');
    assert.ok(validateIssue({ ...bug, body: wrap(bug.body) }).length);
    assert.ok(validatePullRequest({ ...pr, body: wrap(pr.body) }, 'main').length);
  }
});

test('PR 标题允许省略范围，支持不兼容变更标记', () => {
  for (const type of ['feat', 'fix', 'docs', 'test', 'refactor', 'chore']) {
    for (const title of [type + ': 更新示例', type + '(graph)!: Change port names']) {
      assert.deepEqual(validatePullRequest({ ...pr, title }, 'main'), [], title);
    }
  }
  for (const title of ['修复', 'update: 修复', 'fix: ', 'fix(): 修复', 'fix:TODO']) {
    assert.ok(validatePullRequest({ ...pr, title }, 'main').length, title);
  }
});

test('检查来源分支，仅允许默认分支或已经核实的前序 PR 分支作为目标', () => {
  for (const prefix of ['feature', 'fix', 'docs', 'chore', 'test', 'refactor', 'codex']) {
    const head = { ref: prefix + '/restore' };
    assert.deepEqual(validatePullRequest({ ...pr, head }, 'main'), []);
  }
  for (const ref of ['main', 'tmp/restore', 'codex/', 'fix/has space']) {
    assert.ok(validatePullRequest({ ...pr, head: { ref } }, 'main').length, ref);
  }
  const next = { ...pr, base: { ref: 'codex/first' } };
  assert.ok(validatePullRequest(next, 'main').length);
  assert.deepEqual(validatePullRequest(next, 'main', true), []);
});
