// 回放对账：从 index.html 提取内嵌 Earthwork 引擎与算法数据，
// 逐场景逐算法重放全部动作并断言：动作全被接受、首次 complete 恰在最后一个
// 被接受动作、方量守恒、载荷不超限、末态清零、成绩一致；末尾附负例测试。
import {readFileSync} from 'node:fs';

const html = readFileSync(new URL('./index.html', import.meta.url), 'utf8');
const sim = html.match(/<script id="simulation"[^>]*>([\s\S]*?)<\/script>/);
const data = html.match(/<script id="algorithm-data"[^>]*>([\s\S]*?)<\/script>/);
if (!sim || !data) throw new Error('找不到内嵌脚本');
const Earthwork = new Function(`${sim[1]}\n;return Earthwork;`)();
const {scenarios} = JSON.parse(data[1]);

const EPS = 1e-9;
let failures = 0;

function verify(scenario, key, plan) {
  const problems = [];
  const terrain = {n: scenario.size, seed: scenario.seed, roughness: scenario.roughness,
    heights: Float64Array.from(scenario.heights), mean: scenario.target};
  const run = Earthwork.start(terrain, scenario.target, scenario.capacity, false);
  run.dispatch = true;
  const total = [...run.grid].reduce((s, v) => s + v, 0) + run.load;
  let completedAt = -1;
  let rejectedAt = -1;
  for (let i = 0; i < plan.actions.length; i++) {
    const action = plan.actions[i];
    if (Earthwork.complete(run) && completedAt < 0) completedAt = i - 1; // 动作执行前已完成
    const sumBefore = [...run.grid].reduce((s, v) => s + v, 0) + run.load;
    const positionBefore = run.position;
    const changed = Earthwork.act(run, ...action);
    if (changed === null) { rejectedAt = i; break; }
    const sumAfter = [...run.grid].reduce((s, v) => s + v, 0) + run.load;
    if (Math.abs(sumBefore - sumAfter) > 1e-6) problems.push(`动作 ${i}: 方量不守恒`);
    if (run.load > run.capacity + EPS) problems.push(`动作 ${i}: 载荷 ${run.load} 超容量 ${run.capacity}`);
    const n = scenario.size;
    if (action[0] === 'move' && Math.abs(run.position % n - positionBefore % n)
        + Math.abs(Math.floor(run.position / n) - Math.floor(positionBefore / n)) !== 1)
      problems.push(`动作 ${i}: 位置异常`);
  }
  if (rejectedAt >= 0) problems.push(`动作 ${rejectedAt} 被引擎拒绝`);
  if (completedAt >= 0 && completedAt !== plan.actions.length - 1)
    problems.push(`首次 complete 在动作 ${completedAt}，末动作序号 ${plan.actions.length - 1}`);
  if (!Earthwork.complete(run)) problems.push('回放结束未达标');
  for (const [i, value] of run.grid.entries())
    if (Math.abs(value) > EPS) { problems.push(`格 ${i} 残余 ${value}`); break; }
  const expected = plan.score;
  const actualSteps = run.steps, actualEmpty = run.empty, actualWork = run.work;
  if (actualSteps !== expected.steps) problems.push(`步数 ${actualSteps} ≠ ${expected.steps}`);
  if (actualEmpty !== expected.empty) problems.push(`空驶 ${actualEmpty} ≠ ${expected.empty}`);
  if (Math.abs(actualWork - expected.work) > 1e-6) problems.push(`搬运功 ${actualWork} ≠ ${expected.work}`);
  const tag = problems.length ? 'FAIL' : 'PASS';
  if (problems.length) failures++;
  console.log(`[${tag}] ${scenario.label} / ${key}: 动作 ${plan.actions.length}, `
    + `steps ${actualSteps}, empty ${actualEmpty}, work ${actualWork.toFixed(3)}`
    + (problems.length ? '\n  - ' + problems.join('\n  - ') : ''));
  return !problems.length;
}

for (const scenario of scenarios)
  for (const [key, plan] of Object.entries(scenario.algorithms)) verify(scenario, key, plan);

// 负例 1：末尾多一个非法动作（超额 transfer）→ 引擎必须拒绝且不改变状态
const real = scenarios.at(-1);
const plan = real.algorithms.slot ?? Object.values(real.algorithms)[0];
const terrain = {n: real.size, seed: real.seed, roughness: real.roughness,
  heights: Float64Array.from(real.heights), mean: real.target};
const run = Earthwork.start(terrain, real.target, real.capacity, false);
run.dispatch = true;
for (const action of plan.actions) Earthwork.act(run, ...action);
const stateBefore = {load: run.load, pos: run.position, cut: run.cut, fill: run.fill};
const rejected = Earthwork.act(run, 'transfer', 1.0) === null;
const unchanged = run.load === stateBefore.load && run.position === stateBefore.pos
  && run.cut === stateBefore.cut && run.fill === stateBefore.fill;
console.log(`[negative] 末尾超额 transfer 被拒绝且状态不变: ${rejected && unchanged ? 'PASS' : 'FAIL'}`);
if (!(rejected && unchanged)) failures++;

// 负例 2：越界 move 被拒绝
const run2 = Earthwork.start(terrain, real.target, real.capacity, false);
run2.dispatch = true;
const outOfBounds = Earthwork.act(run2, 'move', 0, -1) === null;   // 从 (0,0) 向上越界
console.log(`[negative] 越界 move 被拒绝: ${outOfBounds ? 'PASS' : 'FAIL'}`);
if (!outOfBounds) failures++;

console.log(failures ? `\n${failures} 项失败` : '\n全部对账通过');
process.exit(failures ? 1 : 0);
