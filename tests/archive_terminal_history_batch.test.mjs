import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,mkdir,readFile,readdir,realpath,rm,writeFile} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {archiveBatch} from '../scripts/archive_terminal_history_batch.mjs';
import {validateScope} from '../scripts/capture_terminal_history.mjs';
import {createHash} from 'node:crypto';

const now=new Date('2026-11-04T04:30:00Z');
const one={symbol:'ESPORTSUSDT',strategy_id:'415407780',end_time_lima:'2026-10-31 22:25:03'};
const two={...one,strategy_id:'415407781',end_time_lima:'2026-10-31 22:25:04'};
function payload(target=one) {
  const end=target===one?1793503503035:1793503504035;
  return {text:`${target.symbol}\nFutures Grid\nExpired\nTime Ended\n${target.end_time_lima}\nTime Created\n2026-10-31 21:23:29\nStrategy Number\n${target.strategy_id}`,
    links:[`https://www.binance.com/en/my/orders/trading-bots/orderhistory/um?bookTime=1793499809452&endTime=${end}&strategyId=${target.strategy_id}`],
    captured_at_utc:'2026-11-04T04:00:00Z'};
}
async function isolated(fn) {
  const parent=await realpath(os.tmpdir()),root=await realpath(await mkdtemp(path.join(parent,'terminal-batch-')));
  try {return await fn(root);} finally {assert.equal(path.dirname(root),parent);await rm(root,{recursive:true,force:true});}
}
async function fixture(root,targets=[one,two]) {
  const scope={workbook_sha256:'a'.repeat(64),targets};
  const scopePath=path.join(root,'scope.json'),batchPath=path.join(root,'data','manual_input','.terminal_browser_staging','test-run','batch.json');
  await mkdir(path.dirname(batchPath),{recursive:true});
  await writeFile(scopePath,JSON.stringify(scope));
  const batch={schema:'terminal_browser_collected_batch_v1',scopeFingerprint:validateScope(scope),
    status:'collected_batch',captures:[{target:one,payload:payload()}]};
  await writeFile(batchPath,JSON.stringify(batch));
  return {scope,batch,options:{projectRoot:root,scopePath,batchPath,progressOutput:path.join(root,'progress1.json'),now}};
}
async function updateBatch(f,batch=f.batch) {await writeFile(f.options.batchPath,JSON.stringify(batch));}

test('archives only validated batch and emits partial scope progress',async()=>isolated(async root=>{
  const f=await fixture(root),result=await archiveBatch(f.options);
  assert.equal(result.archive_state,'partial_scope_archived');
  assert.equal(result.financial_admission,false);
  assert.deepEqual(Object.keys(result.captures),[one.strategy_id]);
  assert.equal(JSON.parse(await readFile(f.options.batchPath,'utf8')).status,'collected_batch');
}));
test('forged target cannot substitute a same-symbol candidate',async()=>isolated(async root=>{
  const f=await fixture(root);f.batch.captures[0].target={...one,strategy_id:two.strategy_id};await updateBatch(f);
  await assert.rejects(archiveBatch(f.options),/authoritative scope/);
  assert.deepEqual(await readdir(path.join(root,'data','manual_input')),['.terminal_browser_staging']);
}));
test('duplicate IDs are rejected before any new source publication',async()=>isolated(async root=>{
  const f=await fixture(root);f.batch.captures.push(f.batch.captures[0]);await updateBatch(f);
  await assert.rejects(archiveBatch(f.options),/duplicate strategy/);
  assert.deepEqual(await readdir(path.join(root,'data','manual_input')),['.terminal_browser_staging']);
}));
test('later invalid payload prevents earlier valid source writes',async()=>isolated(async root=>{
  const f=await fixture(root);f.batch.captures.push({target:two,payload:{...payload(two),text:'bad'}});await updateBatch(f);
  await assert.rejects(archiveBatch(f.options),/terminal_required/);
  assert.deepEqual(await readdir(path.join(root,'data','manual_input')),['.terminal_browser_staging']);
}));
test('failure preserves staging and immutable source; identical retry resumes safely',async()=>isolated(async root=>{
  const f=await fixture(root);
  await writeFile(f.options.progressOutput,'occupied');
  await assert.rejects(archiveBatch(f.options),/EEXIST/);
  assert.equal(await readFile(f.options.progressOutput,'utf8'),'occupied');
  assert.equal(JSON.parse(await readFile(f.options.batchPath,'utf8')).captures.length,1);
  const result=await archiveBatch({...f.options,progressOutput:path.join(root,'progress2.json')});
  assert.equal(Object.keys(result.captures).length,1);
  assert.equal((await readdir(path.dirname(result.captures[one.strategy_id].capturePath))).some(name=>name.startsWith('.tmp-')),false);
  assert.equal((await readdir(root)).some(name=>name.startsWith('.terminal-progress-')),false);
}));
test('previous verified progress merges with new batch and establishes scope coverage',async()=>isolated(async root=>{
  const f=await fixture(root),first=await archiveBatch(f.options);
  f.batch.captures=[{target:two,payload:payload(two)}];await updateBatch(f);
  const result=await archiveBatch({...f.options,previousProgress:f.options.progressOutput,progressOutput:path.join(root,'progress2.json')});
  assert.equal(result.archive_state,'scope_archived');
  assert.equal(result.financial_admission,false);
  assert.deepEqual(result.captures[one.strategy_id],first.captures[one.strategy_id]);
}));
test('altered previous source prevents progress merge',async()=>isolated(async root=>{
  const f=await fixture(root),first=await archiveBatch(f.options);
  await writeFile(first.captures[one.strategy_id].capturePath,'tampered');
  await assert.rejects(archiveBatch({...f.options,previousProgress:f.options.progressOutput,progressOutput:path.join(root,'progress2.json')}),/source hash mismatch/);
}));
test('altered previous receipt prevents progress merge',async()=>isolated(async root=>{
  const f=await fixture(root),first=await archiveBatch(f.options),record=first.captures[one.strategy_id];
  const receipt=JSON.parse(await readFile(record.receiptPath,'utf8'));receipt.native_start_ms++;
  await writeFile(record.receiptPath,JSON.stringify(receipt));
  await assert.rejects(archiveBatch({...f.options,previousProgress:f.options.progressOutput,progressOutput:path.join(root,'progress2.json')}),/receipt mismatch/);
}));
test('changed source revision cannot replace previous captured identity',async()=>isolated(async root=>{
  const f=await fixture(root);await archiveBatch(f.options);
  f.batch.captures[0].payload.text+='\nAdditional observation';await updateBatch(f);
  await assert.rejects(archiveBatch({...f.options,previousProgress:f.options.progressOutput,progressOutput:path.join(root,'progress2.json')}),/conflicts with previous/);
}));
test('valid partial collection survives a UI failure without claiming full scope',async()=>isolated(async root=>{
  const f=await fixture(root);f.batch.status='capture_failed';f.batch.completedIds=f.scope.targets.map(t=>t.strategy_id);await updateBatch(f);
  const result=await archiveBatch(f.options);
  assert.equal(result.archive_state,'partial_scope_archived');
}));
test('batch staging location and fingerprint are mandatory',async()=>isolated(async root=>{
  const f=await fixture(root),other=path.join(root,'outside-staging.json');
  await writeFile(other,JSON.stringify(f.batch));
  await assert.rejects(archiveBatch({...f.options,batchPath:other}),/owned terminal staging/);
  f.batch.scopeFingerprint='b'.repeat(64);await updateBatch(f);
  await assert.rejects(archiveBatch(f.options),/schema or scope/);
}));
test('a previous record outside canonical archive cannot be reused',async()=>isolated(async root=>{
  const f=await fixture(root),first=await archiveBatch(f.options),record=first.captures[one.strategy_id];
  const copy=path.join(root,'copy.json');await writeFile(copy,await readFile(record.capturePath));
  first.captures[one.strategy_id].capturePath=copy;await writeFile(f.options.progressOutput,JSON.stringify(first));
  await assert.rejects(archiveBatch({...f.options,previousProgress:f.options.progressOutput,progressOutput:path.join(root,'progress2.json')}),/archive path mismatch/);
}));
test('optional actual Brave batch archives in an isolated project without touching sources',async t=>{
  const scopeSource=process.env.TERMINAL_TEST_SCOPE_SOURCE,batchSource=process.env.TERMINAL_TEST_BATCH_SOURCE;
  if(!scopeSource || !batchSource) {t.skip('actual Brave batch not supplied');return;}
  const sha=bytes=>createHash('sha256').update(bytes).digest('hex');
  const scopeBytes=await readFile(scopeSource),batchBytes=await readFile(batchSource);
  await isolated(async root=>{
    const scopePath=path.join(root,'scope.json'),batchPath=path.join(root,'data','manual_input','.terminal_browser_staging','actual-batch','batch.json');
    await mkdir(path.dirname(batchPath),{recursive:true});
    await writeFile(scopePath,scopeBytes);await writeFile(batchPath,batchBytes);
    const result=await archiveBatch({projectRoot:root,scopePath,batchPath,progressOutput:path.join(root,'verified.json')});
    const batch=JSON.parse(batchBytes.toString('utf8'));
    assert.equal(Object.keys(result.captures).length,batch.captures.length);
    assert.equal(result.financial_admission,false);
    for(const item of batch.captures) {
      const archived=JSON.parse(await readFile(result.captures[item.target.strategy_id].capturePath,'utf8'));
      assert.deepEqual(archived,item.payload);
    }
  });
  assert.equal(sha(await readFile(scopeSource)),sha(scopeBytes));
  assert.equal(sha(await readFile(batchSource)),sha(batchBytes));
});
