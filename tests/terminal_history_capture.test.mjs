import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, readFile, readdir, realpath, rm, symlink, unlink, writeFile } from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import vm from 'node:vm';
import { validateCapture, archiveCapture } from '../scripts/terminal_history_capture.mjs';

const now = new Date('2026-11-04T04:30:00.000Z');
const expected = {symbol:'ESPORTSUSDT',strategy_id:'415407780',end_time_lima:'2026-10-31 22:25:03'};
const text = `ESPORTSUSDT\nPerp\nFutures Grid\nExpired\nCross\nNeutral 10x\nCopy\nTime Ended\n2026-10-31 22:25:03\nDuration\n1h 1m\nPNL\nTotal Profit (USDT)\n-61.48 (-15.36%)\nInvested Margin (USDT)\n400.00\nStrategy Number\n415407780\nTime Created\n2026-10-31 21:23:29`;
const native = '/en/my/orders/trading-bots/orderhistory/um?bookTime=1793499809452&endTime=1793503503035&strategyId=415407780';
const payload = {text,links:[`https://www.binance.com${native}`],captured_at_utc:'2026-11-04T04:00:00.000Z'};
const check = (value=payload, target=expected) => validateCapture(value,target,{now});
async function isolated(fn) {
  const tempRoot=await realpath(os.tmpdir());
  const root=await realpath(await mkdtemp(path.join(tempRoot,'terminal-capture-')));
  try { return await fn(root); }
  finally {
    assert.equal(path.dirname(root),tempRoot);
    await rm(root,{recursive:true,force:true});
  }
}

test('terminal identity and native millisecond lifetime are preserved',()=>{
  const result=check();
  assert.equal(result.strategy_id,'415407780');
  assert.equal(result.native_start_ms,1793499809452);
  assert.equal(result.native_end_ms,1793503503035);
  assert.equal(result.training_eligible,false);
  assert.equal(result.disposition,'captured_terminal_unvalidated');
});
test('browser runtime plain JSON objects and clocks can cross realms',()=>{
  const context=vm.createContext({json:JSON.stringify(payload),clock:now.toISOString()});
  const foreign=vm.runInContext('({payload:JSON.parse(json),now:new Date(clock)})',context);
  assert.equal(validateCapture(foreign.payload,expected,{now:foreign.now}).strategy_id,expected.strategy_id);
  const withNested={...foreign.payload,metadata:vm.runInContext('({items:[{observed:true}]})',context)};
  assert.equal(validateCapture(withNested,expected,{now}).strategy_id,expected.strategy_id);
});
test('class instances and fake clocks still fail JSON/clock validation',()=>{
  class Extra { constructor() { this.observed=true; } }
  assert.throws(()=>check({...payload,metadata:new Extra()}),/capture_schema/);
  assert.throws(()=>validateCapture(payload,expected,{now:{getTime:()=>now.getTime()}}),/capture_timestamp/);
});
test('relative Binance history links and repeated identical links accepted',()=>{
  assert.equal(check({...payload,links:[native,native]}).strategy_id,expected.strategy_id);
});
for (const status of ['Running','Working','Active']) test(`active ${status} rejected before archival`,()=>{
  assert.throws(()=>check({...payload,text:text.replace('Expired',status)}),/terminal_required/);
});
test('unrelated terminal word cannot promote active header',()=>{
  assert.throws(()=>check({...payload,text:text.replace('Expired','Working')+'\nExpired'}),/terminal_required/);
});
test('multiple headers, statuses and identities rejected',()=>{
  for(const suffix of ['\nFutures Grid','\nStrategy Number\n415407780','\nStrategy Number\n415407781'])
    assert.throws(()=>check({...payload,text:text+suffix}),/identity_ambiguous/);
  assert.throws(()=>check({...payload,text:text.replace('Expired','Expired\nCanceled')}),/terminal_required/);
});
test('expected symbol, strategy and end mismatch rejected',()=>{
  for(const target of [{...expected,symbol:'BTCUSDT'},{...expected,strategy_id:'415407781'},
    {...expected,end_time_lima:'2026-10-31 22:25:04'}]) assert.throws(()=>check(payload,target),/capture_identity/);
});
test('unsafe expected identities rejected',()=>{
  for(const strategy_id of [true,123.5,'../x','0','1e9']) assert.throws(()=>check(payload,{...expected,strategy_id}),/identity_invalid/);
  assert.throws(()=>check(payload,{...expected,symbol:'../ESPORTSUSDT'}),/identity_invalid/);
});
test('non-Binance links, userinfo, wrong route and conflicting identities rejected',()=>{
  for(const link of [`https://evil.test${native}`,`https://x@www.binance.com${native}`,
    `//www.binance.com${native}`,native.replace('/orderhistory/um','/elsewhere'),
    native.replace('415407780','415407781'),native+'&strategyId=415407780'])
    assert.throws(()=>check({...payload,links:[link]}),/capture_(link|identity)/);
});
test('missing and malformed schemas rejected',()=>{
  for(const value of [null,[],{}, {...payload,links:[]},{...payload,text:null}, {...payload,links:[42]}])
    assert.throws(()=>check(value),/capture_(schema|link)/);
});
test('nonfinite metadata, sparse arrays and cycles are rejected before serialization',()=>{
  const cyclic={...payload}; cyclic.extra=cyclic;
  for(const value of [{...payload,extra:NaN},{...payload,extra:[,1]},cyclic,{...payload,links:Array(1)}])
    assert.throws(()=>check(value),/capture_schema/);
});
test('timestamp duplicates, malformed dates and native lifetime conflicts rejected',()=>{
  for(const altered of [text+'\nTime Created\n2026-10-31 21:23:29',
    text.replace('2026-10-31 21:23:29','2026-02-31 21:23:29'),
    text.replace('2026-10-31 21:23:29','2026-10-31 21:23:30')])
    assert.throws(()=>check({...payload,text:altered}),/capture_lifetime/);
  assert.throws(()=>check({...payload,links:[native.replace('1793503503035','1793499809000')]}),/capture_lifetime/);
});
test('capture time is required, aware, real, nonfuture and after native milliseconds',()=>{
  for(const captured_at_utc of [undefined,'2026-11-04T04:00:00','2026-11-05T00:00:00Z',
    '2026-11-01T03:25:03.000Z','2026-02-31T00:00:00Z','bad'])
    assert.throws(()=>check({...payload,captured_at_utc}),/capture_timestamp/);
});
test('capture structure does not claim financial or training admission',()=>{
  const result=check({...payload,text:text.replace('-61.48 (-15.36%)','bad')});
  assert.equal(result.financial_validation,'not_performed_requires_python_terminal_admission');
  assert.equal(result.training_eligible,false);
});
test('archive uses Lima ingestion date and preserves exact source text',async()=>isolated(async root=>{
  const result=await archiveCapture(root,payload,expected,{now});
  assert.match(result.capturePath,/manual_input[\\/]2026-11-03[\\/]ESPORTSUSDT_415407780[\\/][a-f0-9]{64}[\\/]capture.json$/);
  assert.equal(JSON.parse(await readFile(result.capturePath,'utf8')).text,text);
  assert.equal(JSON.parse(await readFile(result.receiptPath,'utf8')).training_eligible,false);
}));
test('identical normalized payload is idempotent and distinct text retained',async()=>isolated(async root=>{
  const a=await archiveCapture(root,payload,expected,{now});
  const b=await archiveCapture(root,{captured_at_utc:payload.captured_at_utc,links:payload.links,text},expected,{now});
  assert.equal(a.capturePath,b.capturePath);
  assert.equal(b.alreadyArchived,true);
  const c=await archiveCapture(root,{...payload,text:text+'\nAdditional observation'},expected,{now});
  assert.notEqual(a.capturePath,c.capturePath);
  assert.equal(JSON.parse(await readFile(a.capturePath,'utf8')).text,text);
}));
test('dry run and rejected active captures create no files',async()=>isolated(async root=>{
  const result=await archiveCapture(root,payload,expected,{now,dryRun:true});
  assert.equal(result.dryRun,true);
  await assert.rejects(archiveCapture(root,{...payload,text:text.replace('Expired','Working')},expected,{now}),/terminal_required/);
  assert.deepEqual(await readdir(root),[]);
}));
test('archive failure is actionable and leaves no temporary files',async()=>isolated(async root=>{
  await writeFile(path.join(root,'data'),'block-directory');
  await assert.rejects(archiveCapture(root,payload,expected,{now}),/archive/);
  assert.deepEqual(await readdir(root),['data']);
}));
test('immutable corruption rejected rather than overwritten',async()=>isolated(async root=>{
  const a=await archiveCapture(root,payload,expected,{now});
  await writeFile(a.capturePath,'corruption');
  await assert.rejects(archiveCapture(root,payload,expected,{now}),/archive_conflict/);
  assert.equal(await readFile(a.capturePath,'utf8'),'corruption');
  assert.equal((await readdir(path.dirname(a.capturePath))).some(name=>name.startsWith('.tmp-')),false);
}));
test('concurrent same-source archives retain one verified source and receipt',async()=>isolated(async root=>{
  const results=await Promise.all(Array.from({length:8},()=>archiveCapture(root,payload,expected,{now})));
  assert.equal(new Set(results.map(result=>result.capturePath)).size,1);
  assert.deepEqual((await readdir(path.dirname(results[0].capturePath))).sort(),['capture.json','validation_receipt.json']);
  assert.equal(JSON.parse(await readFile(results[0].capturePath,'utf8')).text,text);
}));
test('receipt conflict fails without destroying source; interrupted receipt can be restored',async()=>isolated(async root=>{
  const result=await archiveCapture(root,payload,expected,{now});
  const original=await readFile(result.capturePath);
  await writeFile(result.receiptPath,'corrupt receipt');
  await assert.rejects(archiveCapture(root,payload,expected,{now}),/archive_conflict/);
  assert.deepEqual(await readFile(result.capturePath),original);
  await unlink(result.receiptPath);
  const restored=await archiveCapture(root,payload,expected,{now});
  assert.equal(restored.alreadyArchived,true);
  assert.equal(JSON.parse(await readFile(result.receiptPath,'utf8')).source_sha256,result.sourceSha256);
}));
test('archive refuses a linked data directory instead of writing beyond configured root',async()=>isolated(async root=>{
  const project=path.join(root,'project'),external=path.join(root,'external');
  await mkdir(project); await mkdir(external);
  await symlink(external,path.join(project,'data'),'junction');
  await assert.rejects(archiveCapture(project,payload,expected,{now}),/archive_path/);
  assert.deepEqual(await readdir(external),[]);
}));
