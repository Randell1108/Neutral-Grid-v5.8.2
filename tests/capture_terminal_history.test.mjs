import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,rm,readFile,writeFile,realpath} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import {captureBatch,collectBatch,validateScope} from '../scripts/capture_terminal_history.mjs';

const target={symbol:'ESPORTSUSDT',strategy_id:'415407780',end_time_lima:'2026-10-31 22:25:03'};
const scope={workbook_sha256:'a'.repeat(64),targets:[target]};
const text=`ESPORTSUSDT\nPerp\nFutures Grid\nExpired\nCross\nNeutral 10x\nCopy\nTime Ended\n2026-10-31 22:25:03\nDuration\n1h 1m\nPNL\nTotal Profit (USDT)\n-61.48 (-15.36%)\nInvested Margin (USDT)\n400.00\nStrategy Number\n415407780\nTime Created\n2026-10-31 21:23:29`;
const payload={text,links:['https://www.binance.com/en/my/orders/trading-bots/orderhistory/um?bookTime=1793499809452&endTime=1793503503035&strategyId=415407780']};

async function isolated(fn) {
  const root=await mkdtemp(path.join(os.tmpdir(),'terminal-runner-'));
  try{return await fn(root);} finally {
    assert.equal(await realpath(path.dirname(root)),await realpath(os.tmpdir()));
    await rm(root,{recursive:true,force:true});
  }
}

function fakeTab(options={}) {
  const events=[];
  let opened=options.opened??true,position=0,scrolled=false,measureCount=0,rowReads=0;
  const dialog={
    count:async()=>opened?1:0,isVisible:async()=>opened,
    evaluate:async()=>{events.push('capture-read');return options.rawRealm?options.payload:structuredClone(options.payload||payload);},
    waitFor:async({state})=>{
      events.push(`wait-${state}`);
      if(state==='visible') {if(options.openFails)throw new Error('drawer load timeout');opened=true;}
      else if(options.closeFails) throw new Error('drawer close timeout');
    },
    getByText:(id)=>({waitFor:async()=>{events.push(`wait-id-${id}`);if(options.wrongId)throw new Error('identity timeout');}}),
    locator:()=>({count:async()=>1,click:async()=>{events.push('close');if(!options.closeFails)opened=false;}}),
  };
  const details={count:async()=>options.ambiguousDetails?2:1,
    click:async()=>{events.push('playwright-open');if(options.forbidPlaywright)throw new Error('unreliable Playwright click');events.push('open');},
    evaluate:async(_fn,expected)=>{
      events.push('measure');measureCount++;
      return {symbol:options.wrongMeasuredRow?'BTCUSDT':expected.symbol,end_time_lima:expected.end_time_lima,
        x:options.invalidGeometry?NaN:100+(options.movedHit&&measureCount>1?1:0),y:200,
        hit:!options.obscured && !(options.transientHit && measureCount<=options.transientHit)
          && !(options.lateHitFailure && measureCount===2),visible:true,enabled:true};
    }};
  const row={filter:({hasText})=>{events.push(`row-filter:${hasText}`);return row;},
    count:async()=>options.ambiguousRow||options.duplicateOverscan||options.overscanFirst?2:1,
    nth:index=>{events.push(`row-index:${index}`);return row;},
    evaluateAll:async(_fn,expected)=>{
      rowReads++;events.push('row-snapshot');
      const base={index:0,symbol:expected.symbol,end_time_lima:expected.end_time_lima,fully_visible:true,
        top:200,bottom:256,left:0,right:1095};
      if(options.movedResolvedRow&&rowReads>1) {base.top++;base.bottom++;}
      if(options.noVisibleExact) return [{...base,fully_visible:false}];
      if(options.overscanFirst) return [{...base,fully_visible:false},{...base,index:1}];
      if(options.duplicateOverscan||options.ambiguousRow||options.duplicateBecameVisible)
        return [base,{...base,index:1,top:480,bottom:536,
          fully_visible:!!options.ambiguousRow||!!options.duplicateBecameVisible&&rowReads>1}];
      return [base];
    },locator:()=>details,evaluate:async()=>!options.movedRow};
  const table={count:async()=>1,getByRole:()=>row,evaluate:async()=>({
    rows:options.renderedRows?options.renderedRows(scrolled):options.empty||options.revealAfterScroll&&!scrolled?[]:[{...target,fully_visible:true,position:'visible'}],
    scroll:{top:100,bottom:500,left:0,right:1000,position,height:400,total:2000,viewport:800},
  })};
  return {events,
    getScreenshot:async()=>{events.push('screenshot');if(options.cancelAt==='screenshot')throw new DOMException('cancelled','AbortError');return new Uint8Array();},
    click:async(point)=>{events.push('open',`coordinate:${point.join(',')}`);if(options.cancelAt==='click')throw new DOMException('cancelled','AbortError');},
    getAXState:async()=>{events.push('observe');if(options.cancelObservation)throw new DOMException('cancelled','AbortError');return '';},
    scroll:async(_point,direction)=>{events.push('scroll',`scroll-${direction}`);if(!options.stall)position+=direction==='up'?-200:200;scrolled=true;},
    playwright:{getByRole:(role)=>role==='dialog'?dialog:role==='tab'?{
      getAttribute:async()=>options.wrongTab?'false':'true',
    }:table},
  };
}

test('scope rejects duplicate identity and ambiguous visible lookup',()=>{
  assert.equal(validateScope(scope).length,64);
  for(const other of [target,{...target,strategy_id:'42'},{...target,symbol:'../USDT'}])
    assert.throws(()=>validateScope({...scope,targets:[target,other]}));
});

test('existing exact scoped drawer archives before closing and completes only scope',()=>isolated(async root=>{
  const tab=fakeTab();let callback;
  const result=await captureBatch(tab,scope,{projectRoot:root,onProgress:async state=>{callback=state;tab.events.push('persist');}});
  assert.equal(result.status,'captured_scope');assert.equal(result.capturedThisBatch,1);
  assert.equal(result.remaining.length,0);assert.ok(callback.captures[target.strategy_id]);
  assert.ok(tab.events.indexOf('persist')<tab.events.indexOf('close'));
  const record=result.progress.captures[target.strategy_id];
  assert.equal(JSON.parse(await readFile(record.capturePath,'utf8')).text,text);
}));

test('new drawer waits for arrival and exact identity before reading',()=>isolated(async root=>{
  const tab=fakeTab({opened:false});const result=await captureBatch(tab,scope,{projectRoot:root});
  assert.equal(result.status,'captured_scope');
  assert.ok(tab.events.indexOf('wait-visible')>tab.events.indexOf('open'));
  assert.ok(tab.events.indexOf('capture-read')>tab.events.indexOf(`wait-id-${target.strategy_id}`));
  assert.equal(tab.events.filter(x=>x==='open').length,1);
}));

for(const variant of ['openFails','wrongId','ambiguousRow','ambiguousDetails','wrongTab'])
  test(`${variant} never archives or repeats uncertain click`,()=>isolated(async root=>{
    const tab=fakeTab({opened:false,[variant]:true});
    const result=await captureBatch(tab,scope,{projectRoot:root});
    assert.equal(result.status,'capture_failed');assert.equal(result.capturedThisBatch,0);
    assert.equal(Object.keys(result.progress.captures).length,0);
    assert.ok(tab.events.filter(x=>x==='open').length<=1);
  }));

test('unknown open drawer is not archived or closed',()=>isolated(async root=>{
  const tab=fakeTab({payload:{...payload,text:text.replace('415407780','415407781')}});
  const result=await captureBatch(tab,scope,{projectRoot:root});
  assert.equal(result.status,'capture_failed');assert.equal(result.capturedThisBatch,0);
  assert.ok(!tab.events.includes('close'));
}));

test('delayed table reveal follows observed scroll',()=>isolated(async root=>{
  const tab=fakeTab({opened:false,revealAfterScroll:true});
  const result=await captureBatch(tab,scope,{projectRoot:root});
  assert.equal(result.status,'captured_scope');assert.equal(tab.events.filter(x=>x==='scroll').length,1);
}));

test('stalled history never declares missing targets captured',()=>isolated(async root=>{
  const tab=fakeTab({opened:false,empty:true,stall:true});
  const result=await captureBatch(tab,scope,{projectRoot:root});
  assert.equal(result.status,'history_stalled');assert.deepEqual(result.remaining,[target.strategy_id]);
  assert.equal(tab.events.filter(x=>x==='scroll').length,3);
}));

test('bounded scroll batch remains incomplete',()=>isolated(async root=>{
  const tab=fakeTab({opened:false,empty:true});
  const result=await captureBatch(tab,scope,{projectRoot:root,maxSteps:2});
  assert.equal(result.status,'batch_limit');assert.equal(result.remaining.length,1);
  assert.equal(tab.events.filter(x=>x==='scroll').length,2);
}));

test('resume rehashes evidence and does not reopen or rearchive',()=>isolated(async root=>{
  const first=await captureBatch(fakeTab(),scope,{projectRoot:root});
  const tab=fakeTab();
  const resumed=await captureBatch(tab,scope,{projectRoot:root,progress:first.progress});
  assert.equal(resumed.status,'captured_scope');assert.equal(resumed.capturedThisBatch,0);
  assert.deepEqual(tab.events,[]);
  const record=first.progress.captures[target.strategy_id];
  await writeFile(record.capturePath,'{}');
  await assert.rejects(captureBatch(tab,scope,{projectRoot:root,progress:first.progress}),/hash|changed/);
}));

test('resume rejects altered receipt and changed scope',()=>isolated(async root=>{
  const first=await captureBatch(fakeTab(),scope,{projectRoot:root});
  await assert.rejects(captureBatch(fakeTab(),{...scope,workbook_sha256:'b'.repeat(64)},
    {projectRoot:root,progress:first.progress}),/scope mismatch/);
  const record=first.progress.captures[target.strategy_id];
  const receipt=JSON.parse(await readFile(record.receiptPath,'utf8'));receipt.training_eligible=true;
  await writeFile(record.receiptPath,JSON.stringify(receipt));
  await assert.rejects(captureBatch(fakeTab(),scope,{projectRoot:root,progress:first.progress}),/receipt/);
}));

for (const [field,value] of Object.entries({schema_version:'wrong',text_sha256:'0'.repeat(64),
  native_start_ms:0,native_end_ms:0,captured_at_utc:'1900-01-01T00:00:00.000Z',
  status:'working',financial_validation:'approved',ingestion_date_lima:'1900-01-01'}))
  test(`resume rejects inconsistent receipt ${field}`,()=>isolated(async root=>{
    const first=await captureBatch(fakeTab(),scope,{projectRoot:root});
    const record=first.progress.captures[target.strategy_id];
    const receipt=JSON.parse(await readFile(record.receiptPath,'utf8'));receipt[field]=value;
    await writeFile(record.receiptPath,JSON.stringify(receipt));
    await assert.rejects(captureBatch(fakeTab(),scope,{projectRoot:root,progress:first.progress}),/receipt|archive/);
  }));

test('progress persistence failure stops with committed archive recoverable',()=>isolated(async root=>{
  const tab=fakeTab();
  const result=await captureBatch(tab,scope,{projectRoot:root,onProgress:async()=>{throw new Error('disk full');}});
  assert.equal(result.status,'capture_failed');assert.equal(result.capturedThisBatch,1);
  assert.ok(result.progress.captures[target.strategy_id]);assert.ok(!tab.events.includes('close'));
}));

test('close failure preserves committed evidence without second click',()=>isolated(async root=>{
  const tab=fakeTab({closeFails:true});
  const result=await captureBatch(tab,scope,{projectRoot:root});
  assert.equal(result.status,'capture_failed');assert.equal(result.capturedThisBatch,1);
  assert.equal(tab.events.filter(x=>x==='close').length,1);
}));

test('collector needs no filesystem root and never claims archival',async()=>{
  const result=await collectBatch(fakeTab(),scope);
  assert.equal(result.status,'collected_batch');assert.equal(result.captures.length,1);
  assert.equal(result.captures[0].payload.text,text);
  assert.equal(result.captures[0].target.strategy_id,target.strategy_id);
  assert.equal(result.progress,undefined);
  assert.equal(result.captures[0].capturePath,undefined);
});

test('collector all-completed hints do not prove scope completion',async()=>{
  const tab=fakeTab();
  const result=await collectBatch(tab,scope,{completedIds:[target.strategy_id]});
  assert.equal(result.status,'collected_batch');assert.equal(result.captures.length,0);
  assert.equal(result.remaining.length,0);assert.deepEqual(tab.events,[]);
});

test('collector keeps verified partial payload when closing later fails',async()=>{
  const result=await collectBatch(fakeTab({closeFails:true}),scope);
  assert.equal(result.status,'capture_failed');assert.equal(result.captures.length,1);
  assert.equal(result.captures[0].payload.text,text);
  assert.match(result.issues[0].message,/close timeout/);
});

test('collector rejects duplicate, unknown and nonstring completion hints',async()=>{
  for(const completedIds of [[target.strategy_id,target.strategy_id],['42'],[415407780],null])
    await assert.rejects(collectBatch(fakeTab(),scope,{completedIds}),/completed-ID/);
});

test('collector accepts cross-realm scope, payload and option arrays',async()=>{
  const remote=vm.runInNewContext(`(${JSON.stringify({scope,payload,options:{completedIds:[]}})})`);
  const result=await collectBatch(fakeTab({payload:remote.payload,rawRealm:true}),remote.scope,remote.options);
  assert.equal(result.status,'collected_batch');assert.equal(result.captures.length,1);
  assert.equal(result.captures[0].payload.text,text);
});

test('collector never returns wrong-identity payloads',async()=>{
  const result=await collectBatch(fakeTab({payload:{...payload,text:text.replace('415407780','415407781')}}),scope);
  assert.equal(result.status,'capture_failed');assert.equal(result.captures.length,0);
});

test('fully visible target wins over earlier overscanned target',async()=>{
  const other={...target,symbol:'CVXUSDT',strategy_id:'415214343'};
  const two={...scope,targets:[other,target]};
  const tab=fakeTab({opened:false,renderedRows:()=>[
    {...other,fully_visible:false,position:'above'}, {...target,fully_visible:true,position:'visible'},
  ]});
  const result=await collectBatch(tab,two,{maxCaptures:1});
  assert.equal(result.status,'collected_batch');assert.equal(result.captures[0].target.strategy_id,target.strategy_id);
  assert.ok(!tab.events.includes('row-filter:CVXUSDT Perp'));
  assert.ok(tab.events.includes('row-filter:ESPORTSUSDT Perp'));
});

for(const position of ['above','below']) test(`overscanned ${position} row is scrolled and reread before click`,async()=>{
  const tab=fakeTab({opened:false,renderedRows:scrolled=>[
    {...target,fully_visible:scrolled,position:scrolled?'visible':position},
  ]});
  const result=await collectBatch(tab,scope);
  assert.equal(result.status,'collected_batch');assert.equal(result.captures.length,1);
  assert.ok(tab.events.indexOf('scroll')<tab.events.indexOf('open'));
  assert.ok(tab.events.includes(position==='above'?'scroll-up':'scroll-down'));
});

test('stalled overscanned row is never clicked',async()=>{
  const tab=fakeTab({opened:false,stall:true,renderedRows:()=>[{...target,fully_visible:false,position:'below'}]});
  const result=await collectBatch(tab,scope);
  assert.equal(result.status,'history_stalled');assert.equal(result.captures.length,0);
  assert.ok(!tab.events.includes('open'));
});

test('row movement before click fails closed with expected target context',async()=>{
  const tab=fakeTab({opened:false,movedRow:true});
  const result=await collectBatch(tab,scope);
  assert.equal(result.status,'capture_failed');assert.equal(result.captures.length,0);
  assert.ok(!tab.events.includes('open'));
  assert.equal(result.issues[0].strategy_id,target.strategy_id);
  assert.equal(result.issues[0].symbol,target.symbol);
  assert.equal(result.issues[0].stage,'verify_visible_row');
});

test('drawer timeout records expected identity and await stage',async()=>{
  const result=await collectBatch(fakeTab({opened:false,openFails:true}),scope);
  assert.equal(result.issues[0].strategy_id,target.strategy_id);
  assert.equal(result.issues[0].symbol,target.symbol);
  assert.equal(result.issues[0].stage,'await_drawer');
  assert.match(result.issues[0].message,/drawer load timeout/);
});

test('details dispatch uses verified browser coordinates after screenshot and reread',async()=>{
  const tab=fakeTab({opened:false,forbidPlaywright:true});
  const result=await collectBatch(tab,scope);
  assert.equal(result.status,'collected_batch');assert.equal(result.captures.length,1);
  assert.ok(!tab.events.includes('playwright-open'));
  assert.ok(tab.events.includes('coordinate:100,200'));
  assert.deepEqual(tab.events.filter(event=>['measure','screenshot','open'].includes(event)),['measure','screenshot','measure','open']);
});

for(const variant of ['movedHit','obscured','invalidGeometry','wrongMeasuredRow'])
  test(`${variant} detail target fails closed without browser click`,async()=>{
    const tab=fakeTab({opened:false,[variant]:true});
    const result=await collectBatch(tab,scope);
    assert.equal(result.status,'capture_failed');assert.equal(result.captures.length,0);
    assert.ok(!tab.events.includes('open'));
    assert.equal(result.issues[0].strategy_id,target.strategy_id);
  });

for(const cancelAt of ['screenshot','click']) test(`cancellation at ${cancelAt} stops without retry`,async()=>{
  const tab=fakeTab({opened:false,cancelAt});
  const result=await collectBatch(tab,scope);
  assert.equal(result.status,'capture_failed');assert.equal(result.captures.length,0);
  assert.equal(tab.events.filter(event=>event==='open').length,cancelAt==='click'?1:0);
  assert.ok(!tab.events.includes('wait-visible'));
  assert.match(result.issues[0].message,/cancelled/);
});

for(const transientHit of [1,2]) test(`read-only recovery tolerates ${transientHit} transient hit failures`,async()=>{
  const tab=fakeTab({opened:false,transientHit});const result=await collectBatch(tab,scope);
  assert.equal(result.status,'collected_batch');assert.equal(result.captures.length,1);
  assert.equal(tab.events.filter(x=>x==='measure').length,transientHit+2);
  assert.equal(tab.events.filter(x=>x==='open').length,1);
});

test('persistent hit failure is bounded without any browser input',async()=>{
  const tab=fakeTab({opened:false,obscured:true});const result=await collectBatch(tab,scope);
  assert.equal(result.status,'capture_failed');assert.equal(tab.events.filter(x=>x==='measure').length,3);
  assert.ok(!tab.events.includes('open'));assert.ok(!tab.events.includes('screenshot'));
});

test('read recovery never retries wrong ownership despite unavailable hit',async()=>{
  const tab=fakeTab({opened:false,wrongMeasuredRow:true,transientHit:2});const result=await collectBatch(tab,scope);
  assert.equal(result.status,'capture_failed');assert.equal(tab.events.filter(x=>x==='measure').length,1);
  assert.ok(!tab.events.includes('open'));
});

test('hit loss after screenshot fails without recovery or click',async()=>{
  const tab=fakeTab({opened:false,lateHitFailure:true});const result=await collectBatch(tab,scope);
  assert.equal(result.status,'capture_failed');assert.equal(tab.events.filter(x=>x==='measure').length,2);
  assert.ok(!tab.events.includes('open'));
});

test('cancellation during read-only hit recovery stops further actions',async()=>{
  const tab=fakeTab({opened:false,transientHit:2,cancelObservation:true});const result=await collectBatch(tab,scope);
  assert.equal(result.status,'capture_failed');assert.equal(tab.events.filter(x=>x==='measure').length,1);
  assert.ok(!tab.events.includes('open'));assert.match(result.issues[0].message,/cancelled/);
});

test('collector checkpoints each payload once before next UI action',async()=>{
  const tab=fakeTab();let calls=0;
  const result=await collectBatch(tab,scope,{onCapture:async record=>{
    calls++;assert.equal(record.target.strategy_id,target.strategy_id);assert.equal(record.payload.text,text);
    tab.events.push('capture-checkpoint');
  }});
  assert.equal(result.status,'collected_batch');assert.equal(calls,1);
  assert.ok(tab.events.indexOf('capture-checkpoint')>tab.events.indexOf('capture-read'));
  assert.ok(tab.events.indexOf('capture-checkpoint')<tab.events.indexOf('close'));
});

for(const cancel of [false,true]) test(`collector retains payload when checkpoint ${cancel?'cancels':'fails'}`,async()=>{
  const tab=fakeTab();let calls=0;
  const result=await collectBatch(tab,scope,{onCapture:async()=>{
    calls++;if(cancel)throw new DOMException('cancelled','AbortError');throw new Error('staging disk failure');
  }});
  assert.equal(result.status,'capture_failed');assert.equal(result.captures.length,1);assert.equal(calls,1);
  assert.equal(result.captures[0].payload.text,text);assert.equal(result.issues[0].stage,'checkpoint');
  assert.ok(!tab.events.includes('close'));assert.ok(!tab.events.includes('open'));
});

test('collector callback cannot mutate retained capture or original scope',async()=>{
  const result=await collectBatch(fakeTab(),scope,{onCapture:async record=>{
    record.payload.text='changed';record.payload.links.length=0;record.target.strategy_id='42';
  }});
  assert.equal(result.status,'collected_batch');assert.equal(result.captures[0].payload.text,text);
  assert.equal(result.captures[0].payload.links.length,1);
  assert.equal(result.captures[0].target.strategy_id,target.strategy_id);
  assert.equal(scope.targets[0].strategy_id,'415407780');
});

test('collector never checkpoints skipped or invalid identities',async()=>{
  let calls=0;const onCapture=async()=>{calls++;};
  await collectBatch(fakeTab(),scope,{completedIds:[target.strategy_id],onCapture});
  await collectBatch(fakeTab({payload:{...payload,text:text.replace('415407780','415407781')}}),scope,{onCapture});
  assert.equal(calls,0);
});

test('collector validates checkpoint callback before browser use',async()=>{
  const tab=fakeTab();
  await assert.rejects(collectBatch(tab,scope,{onCapture:null}),/callback/);
  assert.deepEqual(tab.events,[]);
});

for(const option of ['duplicateOverscan','overscanFirst']) test(`unique visible match tolerates ${option}`,async()=>{
  const tab=fakeTab({opened:false,[option]:true});
  const result=await collectBatch(tab,scope);
  assert.equal(result.status,'collected_batch');assert.equal(result.captures.length,1);
  assert.ok(tab.events.includes(`row-index:${option==='overscanFirst'?1:0}`));
  assert.equal(tab.events.filter(event=>event==='open').length,1);
});

for(const option of ['ambiguousRow','noVisibleExact','movedResolvedRow','duplicateBecameVisible'])
  test(`${option} exact-row resolution rejects dispatch`,async()=>{
    const tab=fakeTab({opened:false,[option]:true});
    const result=await collectBatch(tab,scope);
    assert.equal(result.status,'capture_failed');assert.equal(result.captures.length,0);
    assert.ok(!tab.events.includes('open'));
    assert.equal(result.issues[0].strategy_id,target.strategy_id);
  });
