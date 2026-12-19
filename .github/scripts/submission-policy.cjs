'use strict';

// 参照 JaneSmith540/portalyze 的提交检查（Apache-2.0），为 GML 增加连续 PR 支持。
const MARKER = '<!-- gml-submission-policy -->';
const BRANCH = /^(?:feature|fix|docs|chore|test|refactor|codex)\/[^\s/]\S*$/u;
const TITLE = /^(?:feat|fix|docs|test|refactor|chore)(?:\(([^()\r\n]+)\))?!?:[ \t]+(.+)$/u;

function filled(text) {
  const value = String(text ?? '')
    .replace(/<!--[\s\S]*?(?:-->|$)/g, '')
    .replace(/^\s*[-*+]\s+\[ \].*$/gm, '')
    .replace(/^ {0,3}(?:`{3,}|~{3,}|#{1,6}\s).*$/gm, '')
    .replace(/[\p{P}\p{S}\s]+/gu, ' ').trim();
  return /[\p{L}\p{N}]/u.test(value) &&
    !/^(?:no response|n a|todo|tbd|待补充|待填写|未填写|请(?:在此)?填写(?:具体内容|简短说明)?|简短说明)$/iu.test(value);
}

// GitHub 表单使用三级标题，PR 模板使用二级标题。忽略注释和代码中的伪标题。
function missingSections(body, level, names) {
  const found = new Set();
  let current, fence;
  const lines = String(body ?? '').replace(/<!--[\s\S]*?(?:-->|$)/g, '').split(/\r?\n/);
  for (const line of lines) {
    const marker = line.match(/^ {0,3}(`{3,}|~{3,})(.*)$/);
    if (fence) {
      if (marker && marker[1].startsWith(fence) && !marker[2].trim()) fence = null;
    } else if (marker) {
      fence = marker[1];
    } else {
      const heading = line.match(/^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$/);
      if (heading && heading[1].length <= level) {
        current = heading[1].length === level ? heading[2].trim() : null;
        continue;
      }
    }
    if (current && filled(line)) found.add(current);
  }
  return names.filter(name => !found.has(name)).map(name => `请填写「${name}」的实际内容。`);
}

function validateIssue(item) {
  const match = String(item.title ?? '').trim().match(/^\[(Bug|Feature)\]\s*(.*)$/iu);
  if (!match || !filled(match[2])) return ['请在标题开头使用 [Bug] 或 [Feature]，并写明具体问题。'];
  const names = match[1].toLowerCase() === 'bug'
    ? ['GML 版本或提交', '运行环境', '问题描述'] : ['使用场景与问题'];
  return missingSections(item.body, 3, names);
}

function validatePullRequest(item, defaultBranch, stacked = false) {
  const errors = [];
  if (!defaultBranch || (item.base?.ref !== defaultBranch && !stacked)) {
    errors.push('目标分支应为默认分支，或本仓库中前一个 PR 的来源分支。');
  }
  if (!BRANCH.test(item.head?.ref ?? '')) {
    errors.push('请从 feature/、fix/、docs/、chore/、test/、refactor/ 或 codex/ 开头的任务分支新建 PR。');
  }
  const match = String(item.title ?? '').trim().match(TITLE);
  if (!match || (match[1] !== undefined && !match[1].trim()) || !filled(match[2])) {
    errors.push('请按贡献指南填写标题，例如 fix(画布): 保留刷新前的连线。');
  }
  return errors.concat(missingSections(item.body, 2, ['背景', '变更', '验证']));
}

async function enforceSubmission({ github, context, core }) {
  const { owner, repo } = context.repo;
  const { issues, pulls } = github.rest;
  const isPR = context.eventName === 'pull_request_target';
  const main = context.payload.repository.default_branch;
  const number = (isPR ? context.payload.pull_request : context.payload.issue).number;
  const issue = { owner, repo, issue_number: number };
  const pr = { owner, repo, pull_number: number };
  const read = async () => (await (isPR ? pulls.get(pr) : issues.get(issue))).data;
  if (!main) throw new Error('无法确定默认分支，已停止检查。');

  async function check(item) {
    if (!isPR) return validateIssue(item);
    const base = item.base.ref;
    if (base === main) return validatePullRequest(item, main);
    const parents = await pulls.list({ owner, repo, state: 'all', head: `${owner}:${base}` });
    // 前一个 PR 已合并、下一个尚未改目标时，要求目标仍是前一个 PR 的最终提交。
    const stacked = parents.data.some(parent => parent.number !== number &&
      parent.head.repo?.id === context.payload.repository.id && parent.head.ref === base &&
      (parent.state === 'open' || (parent.merged_at && parent.head.sha === item.base.sha)));
    return validatePullRequest(item, main, stacked);
  }

  // 只复用机器人自己的评论。格式合规的新提交不额外留言。
  const comments = await github.paginate(issues.listComments, { ...issue, per_page: 100 });
  let note = comments.find(c => c.user?.login === 'github-actions[bot]' &&
    c.user.type === 'Bot' && c.body?.startsWith(MARKER));

  async function explain(errors) {
    if (!errors.length && !note) return;
    const link = `${context.serverUrl}/${owner}/${repo}/blob/${encodeURIComponent(main)}/CONTRIBUTING.md`;
    const body = [MARKER, errors.length ? '### 格式检查未通过' : '### 格式检查已通过', '',
      ...errors.map(message => `- ${message}`), '',
      errors.length ? '格式不合格的提交会自动关闭。请按提示修正后手动重新打开。'
        : '已修正格式。若提交已关闭，请手动重新打开以继续讨论。',
      '', `[查看贡献指南](${link})`].join('\n');
    if (!note) {
      note = (await issues.createComment({ ...issue, body })).data;
    } else if (note.body !== body) {
      await issues.updateComment({ owner, repo, comment_id: note.id, body });
      note.body = body;
    }
  }

  // 排队期间用户可能已经修改了内容。关闭前重新读取，发现变化就重新判断。
  for (let attempt = 0; attempt < 3; attempt++) {
    const item = await read();
    if (item.merged || item.merged_at || (!isPR && item.pull_request)) return;
    const errors = await check(item);
    await explain(errors);
    if (!errors.length || item.state !== 'open') return;
    const latest = await read();
    if (latest.merged || latest.merged_at || latest.state !== 'open') return;
    if (item.title !== latest.title || item.body !== latest.body ||
        item.base?.ref !== latest.base?.ref || item.head?.ref !== latest.head?.ref) continue;
    if (isPR) await pulls.update({ ...pr, state: 'closed' });
    else await issues.update({ ...issue, state: 'closed', state_reason: 'not_planned' });
    core.info(`已关闭格式不合格的 #${number}。`);
    return;
  }
  core.warning('提交仍在编辑，本次未关闭。下一次编辑事件会重新检查。');
}

module.exports = { validateIssue, validatePullRequest, enforceSubmission };
