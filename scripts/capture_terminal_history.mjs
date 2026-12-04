// Invoke only inside the supported Brave browser runtime with a claimed tab.
// This module reads rendered UI through documented APIs; it never calls Binance
// endpoints, reads browser internals, or writes outcomes into the workbook.
import {createHash} from 'node:crypto';
import path from 'node:path';
import {validateCapture, archiveCapture, verifyArchivedCapture} from './terminal_history_capture.mjs';

const READ = {timeoutMs:10000};
const DETAIL = 'button:has(path[d^="M19.1 5A1.1 1.1"])';
const CLOSE = 'svg:has(path[d^="M4.863 17.863L10.726 12 4.863 6.137"])';
const hash = value => createHash('sha256').update(value).digest('hex');
const key = row => JSON.stringify([row.symbol,row.end_time_lima]);

export function validateScope(scope) {
  if (!scope || !/^[a-f0-9]{64}$/.test(scope.workbook_sha256)
      || !Array.isArray(scope.targets) || !scope.targets.length) throw new Error('invalid terminal scope');
  const ids=new Set(),keys=new Set();
  for (const row of scope.targets) {
    if (!row || typeof row.strategy_id!=='string' || !/^[1-9]\d*$/.test(row.strategy_id)
        || !/^[A-Z0-9]+USDT$/.test(row.symbol)
        || !/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(row.end_time_lima)
        || ids.has(row.strategy_id) || keys.has(key(row))) throw new Error('ambiguous terminal target');
    ids.add(row.strategy_id);keys.add(key(row));
  }
  return hash(JSON.stringify({workbook_sha256:scope.workbook_sha256,targets:scope.targets}));
}

async function verifyProgress(root, scope, progress) {
  const fingerprint=validateScope(scope);
  if (!progress) return {schema:'terminal_scope_capture_v1',scopeFingerprint:fingerprint,captures:{}};
  if (progress.schema!=='terminal_scope_capture_v1' || progress.scopeFingerprint!==fingerprint
      || !progress.captures || Array.isArray(progress.captures)) throw new Error('capture progress scope mismatch');
  const targets=new Map(scope.targets.map(row=>[row.strategy_id,row]));
  for (const [sid,record] of Object.entries(progress.captures)) {
    if (!targets.has(sid)) throw new Error('invalid resumed capture record');
    await verifyArchivedCapture(root,record,targets.get(sid));
  }
  return structuredClone(progress);
}

async function view(tab) {
  if (await tab.playwright.getByRole('tab',{name:'History',exact:true}).getAttribute('aria-selected',READ)!=='true') {
    throw new Error('terminal History tab is not selected');
  }
  const table=tab.playwright.getByRole('table',{name:'Virtual Table',exact:true});
  if (await table.count()!==1) throw new Error('history table is ambiguous');
  return table.evaluate(e=>{
    const scroller=e.querySelector('.bn-virtual-table');
    if (!scroller) throw new Error('history scroller unavailable');
    const rect=scroller.getBoundingClientRect();
    return {rows:[...e.querySelectorAll('[role="row"]')].flatMap(r=>{
      const c=[...r.querySelectorAll('[role="cell"]')];
      if (!c.length) return [];
      const match=(c[0].textContent||'').match(/^([A-Z0-9]+USDT)\s+Perp/);
      const box=r.getBoundingClientRect();
      const top=Math.max(0,rect.top),bottom=Math.min(rect.bottom,e.ownerDocument.defaultView.innerHeight);
      const fully_visible=box.height>0 && box.top>=top && box.bottom<=bottom;
      return [{symbol:match?.[1]||'',end_time_lima:(c[1]?.textContent||'').trim(),fully_visible,
        position:fully_visible?'visible':box.top<top?'above':'below'}];
    }),scroll:{top:rect.top,bottom:rect.bottom,left:rect.left,right:rect.right,
      position:scroller.scrollTop,height:scroller.clientHeight,total:scroller.scrollHeight,
      viewport:e.ownerDocument.defaultView.innerHeight}};
  },undefined,READ);
}

async function close(tab,dialog) {
  const control=dialog.locator(CLOSE);
  if (await control.count()!==1) throw new Error('ambiguous terminal drawer close control');
  await control.click(READ);
  await dialog.waitFor({state:'hidden',timeoutMs:20000});
  await tab.getAXState({emit:false});
}

async function readCapture(dialog) {
  const payload=await dialog.evaluate(e=>({text:e.innerText,
    links:[...e.querySelectorAll('a[href]')].map(a=>a.href)}),undefined,READ);
  payload.captured_at_utc=new Date().toISOString();
  return payload;
}

async function uniqueVisibleRow(matches,target) {
  const observations=await matches.evaluateAll((elements,expected)=>elements.map((e,index)=>{
    const scroller=e.closest('[role="table"]')?.querySelector('.bn-virtual-table');
    if(!scroller) return {index,fully_visible:false};
    const cells=[...e.querySelectorAll('[role="cell"]')];
    const symbol=(cells[0]?.textContent||'').match(/^([A-Z0-9]+USDT)\s+Perp/)?.[1]||'';
    const end_time_lima=(cells[1]?.textContent||'').trim();
    const box=e.getBoundingClientRect(),clip=scroller.getBoundingClientRect();
    return {index,symbol,end_time_lima,top:box.top,bottom:box.bottom,left:box.left,right:box.right,
      fully_visible:symbol===expected.symbol && end_time_lima===expected.end_time_lima
        && box.height>0 && box.width>0 && box.top>=Math.max(0,clip.top)
        && box.bottom<=Math.min(clip.bottom,e.ownerDocument.defaultView.innerHeight)};
  }),target,READ);
  const visible=observations.filter(row=>row.fully_visible===true && row.symbol===target.symbol
    && row.end_time_lima===target.end_time_lima);
  if(visible.length!==1) throw new Error('history target must have exactly one fully visible matching row');
  const selected=visible[0];
  if(!Number.isSafeInteger(selected.index) || selected.index<0
      || ![selected.top,selected.bottom,selected.left,selected.right].every(Number.isFinite)) {
    throw new Error('history target row geometry is invalid');
  }
  return selected;
}

class DetailsHitUnavailable extends Error {}

async function measureDetails(details,target) {
  const measured=await details.evaluate((e,expected)=>{
    const row=e.closest('[role="row"]');
    const table=e.closest('[role="table"]');
    const scroller=table?.querySelector('.bn-virtual-table');
    if(!row || !scroller) return {visible:false};
    const cells=[...row.querySelectorAll('[role="cell"]')];
    const symbol=(cells[0]?.textContent||'').match(/^([A-Z0-9]+USDT)\s+Perp/)?.[1]||'';
    const end_time_lima=(cells[1]?.textContent||'').trim();
    const box=e.getBoundingClientRect(),rowBox=row.getBoundingClientRect(),clip=scroller.getBoundingClientRect();
    const viewport=e.ownerDocument.defaultView;
    const x=Math.round(box.left+box.width/2),y=Math.round(box.top+box.height/2);
    const hit=e.ownerDocument.elementFromPoint(x,y);
    const top=Math.max(0,clip.top),bottom=Math.min(clip.bottom,viewport.innerHeight);
    const left=Math.max(0,clip.left),right=Math.min(clip.right,viewport.innerWidth);
    return {symbol,end_time_lima,x,y,hit:e===hit||e.contains(hit),
      enabled:e.tagName==='BUTTON' && !e.disabled && e.getAttribute('aria-disabled')!=='true',
      visible:box.width>0 && box.height>0 && rowBox.top>=top && rowBox.bottom<=bottom
        && box.top>=top && box.bottom<=bottom && box.left>=left && box.right<=right
        && symbol===expected.symbol && end_time_lima===expected.end_time_lima};
  },target,READ);
  if(!Number.isSafeInteger(measured.x) || !Number.isSafeInteger(measured.y)
      || measured.x<0 || measured.y<0 || measured.visible!==true || measured.enabled!==true
      || measured.symbol!==target.symbol || measured.end_time_lima!==target.end_time_lima) {
    throw new Error('terminal details control is obscured, outside viewport or bound to another row');
  }
  if(measured.hit!==true) throw new DetailsHitUnavailable('terminal details hit is unavailable');
  return measured;
}

async function readSafeDetails(details,target,tab) {
  for(let attempt=0;attempt<3;attempt++) {
    try { return await measureDetails(details,target); }
    catch(error) {
      // Only reobserve a failed hit test with otherwise verified ownership and
      // geometry. No input, implicit wait-click or guessed overlay dismissal.
      if(!(error instanceof DetailsHitUnavailable) || attempt===2) throw error;
      await tab.getAXState({emit:false});
    }
  }
  throw new Error('details observation budget exhausted');
}

function validateBatchLimits(maxCaptures,maxSteps) {
  if (!Number.isSafeInteger(maxCaptures) || maxCaptures<1
      || !Number.isSafeInteger(maxSteps) || maxSteps<1) throw new Error('invalid capture batch options');
}

async function runBrowserBatch(tab,scope,{maxCaptures,maxSteps,onProgress,commitStage='archive'},state,commit) {
  const targetsById=new Map(scope.targets.map(row=>[row.strategy_id,row]));
  const targetsByKey=new Map(scope.targets.map(row=>[key(row),row]));
  let capturedThisBatch=0,steps=0,stalls=0;
  let context={stage:'inspect_dialog',strategy_id:null,symbol:null};
  const issues=[];
  const result=status=>({status,capturedThisBatch,remaining:scope.targets.filter(row=>!state.captures[row.strategy_id]).map(row=>row.strategy_id),progress:state,issues});
  try {
    while (capturedThisBatch<maxCaptures && steps++<maxSteps) {
      if (Object.keys(state.captures).length===scope.targets.length) return result('captured_scope');
      context={stage:'inspect_dialog',strategy_id:null,symbol:null};
      const dialog=tab.playwright.getByRole('dialog',{name:'drawer',exact:true});
      const count=await dialog.count();
      if (count>1) throw new Error('ambiguous terminal drawers');
      let target,payload;
      if (count===1 && await dialog.isVisible()) {
        context.stage='read_capture';
        payload=await readCapture(dialog);
        const ids=[...payload.text.matchAll(/Strategy Number\s+(\d+)/g)];
        if (ids.length!==1 || !targetsById.has(ids[0][1])) throw new Error('open drawer is outside exact requested scope');
        target=targetsById.get(ids[0][1]);
        context.strategy_id=target.strategy_id;context.symbol=target.symbol;
        validateCapture(payload,target);
        if (state.captures[target.strategy_id]) {context.stage='close';await close(tab,dialog);continue;}
      } else {
        context.stage='read_history';
        const before=await view(tab);
        const pending=before.rows.filter(row=>targetsByKey.has(key(row)) && !state.captures[targetsByKey.get(key(row)).strategy_id]);
        const available=pending.filter(row=>row.fully_visible===true).map(row=>targetsByKey.get(key(row)));
        if (!available.length) {
          const s=before.scroll;
          if (![s.top,s.bottom,s.left,s.right,s.position,s.height,s.total,s.viewport].every(Number.isFinite)
              || s.height<=0 || s.viewport<=0 || s.bottom<=80 || s.top>=s.viewport-40) throw new Error('history scroll geometry unavailable');
          const x=(s.left+s.right)/2,y=Math.max(90,Math.min(s.viewport-50,(s.top+s.bottom)/2));
          const direction=pending.some(row=>row.position==='above')?'up':'down';
          context.stage='scroll_history';
          await tab.scroll([Math.round(x),Math.round(y)],direction,Math.max(0.1,s.height/(2*s.viewport)));
          await tab.getAXState({emit:false});
          context.stage='read_history';
          const after=await view(tab);
          if (Math.abs(after.scroll.position-s.position)<=1 && after.scroll.total<=s.total
              && JSON.stringify(after.rows)===JSON.stringify(before.rows)) stalls++; else stalls=0;
          if (stalls>=3) return result('history_stalled');
          continue;
        }
        target=available[0];
        context.strategy_id=target.strategy_id;context.symbol=target.symbol;
        context.stage='verify_visible_row';
        const matchingRows=tab.playwright.getByRole('table',{name:'Virtual Table',exact:true}).getByRole('row')
          .filter({hasText:`${target.symbol} Perp`}).filter({hasText:target.end_time_lima});
        // Virtualized history can render an identical clipped overscan row.
        // Select by unique full visibility, never by arbitrary source order.
        const selectedRow=await uniqueVisibleRow(matchingRows,target);
        const row=matchingRows.nth(selectedRow.index);
        const stillVisible=await row.evaluate(e=>{
          const scroller=e.closest('[role="table"]').querySelector('.bn-virtual-table');
          if(!scroller) return false;
          const box=e.getBoundingClientRect(),clip=scroller.getBoundingClientRect();
          return box.height>0 && box.top>=Math.max(0,clip.top)
            && box.bottom<=Math.min(clip.bottom,e.ownerDocument.defaultView.innerHeight);
        },undefined,READ);
        if(stillVisible!==true) throw new Error('terminal target moved outside visible history viewport');
        const details=row.locator(DETAIL);
        if (await details.count()!==1) throw new Error('terminal details control is ambiguous');
        context.stage='measure_details';
        const beforeClick=await readSafeDetails(details,target,tab);
        context.stage='observe_details';
        await tab.getScreenshot({emit:false});
        context.stage='verify_visible_row';
        const currentRow=await uniqueVisibleRow(matchingRows,target);
        if(['index','top','bottom','left','right'].some(field=>currentRow[field]!==selectedRow[field])) {
          throw new Error('terminal target row changed after screenshot; no click sent');
        }
        context.stage='verify_details_hit';
        const afterScreenshot=await measureDetails(details,target);
        if(beforeClick.x!==afterScreenshot.x || beforeClick.y!==afterScreenshot.y) {
          throw new Error('terminal details control moved after screenshot; no click sent');
        }
        context.stage='open_details';
        // The observed virtualized fixed action cell can consume a Playwright
        // click as an auto-scroll/hover without opening a drawer. Dispatch one
        // supported browser-coordinate click only after a fresh hit-test proof.
        await tab.click([afterScreenshot.x,afterScreenshot.y]);
        await tab.getAXState({emit:false});
        // A returned click is not evidence that asynchronous drawer data arrived.
        context.stage='await_drawer';
        await dialog.waitFor({state:'visible',timeoutMs:20000});
        context.stage='await_identity';
        await dialog.getByText(target.strategy_id,{exact:true}).waitFor({state:'visible',timeoutMs:20000});
        await tab.getAXState({emit:false});
        context.stage='read_capture';
        payload=await readCapture(dialog);
        validateCapture(payload,target);
      }
      context.stage=commitStage;
      state.captures[target.strategy_id]=await commit(payload,target);
      capturedThisBatch++;
      // Commit/checkpoint before the next UI action. Collection-only mode keeps
      // this evidence in memory; it must never present it as durably archived.
      context.stage='checkpoint';
      await onProgress(structuredClone(state));
      context.stage='close';
      await close(tab,dialog);
    }
    return result(Object.keys(state.captures).length===scope.targets.length?'captured_scope':'batch_limit');
  } catch (error) {
    issues.push({code:'terminal_capture_failed',...context,message:error instanceof Error?error.message:String(error)});
    return result('capture_failed');
  }
}

export async function captureBatch(tab, scope, {
  projectRoot, maxCaptures=5, maxSteps=40, progress=null, onProgress=async()=>{},
}={}) {
  if (typeof projectRoot!=='string' || !path.isAbsolute(projectRoot)) throw new Error('invalid capture batch options');
  validateBatchLimits(maxCaptures,maxSteps);
  const state=await verifyProgress(projectRoot,scope,progress);
  return runBrowserBatch(tab,scope,{maxCaptures,maxSteps,onProgress},state,async(payload,target)=>{
    const archived=await archiveCapture(projectRoot,payload,target);
    return {capturePath:archived.capturePath,receiptPath:archived.receiptPath,sourceSha256:archived.sourceSha256};
  });
}

export async function collectBatch(tab,scope,{
  maxCaptures=5,maxSteps=40,completedIds=[],onCapture=async()=>{},
}={}) {
  validateBatchLimits(maxCaptures,maxSteps);
  if(typeof onCapture!=='function') throw new Error('capture callback must be a function');
  const scopeFingerprint=validateScope(scope);
  const ids=new Set(scope.targets.map(target=>target.strategy_id));
  if (!Array.isArray(completedIds) || new Set(completedIds).size!==completedIds.length
      || completedIds.some(id=>typeof id!=='string' || !ids.has(id))) throw new Error('invalid completed-ID hints');
  // These caller hints avoid duplicate UI work; they do not prove archival or
  // scope completion. The external archive validator must verify all receipts.
  const state={captures:Object.fromEntries(completedIds.map(id=>[id,{skip_hint:true}]))};
  const captures=[];
  const result=await runBrowserBatch(tab,scope,{maxCaptures,maxSteps,
    // A separate clone prevents caller checkpoint code from mutating retained
    // evidence. Await the callback before any subsequent browser input.
    onProgress:async()=>onCapture(structuredClone(captures.at(-1))),commitStage:'collect_payload'},state,
    async(payload,target)=>{
      captures.push({payload:structuredClone(payload),target:structuredClone(target)});
      return {collected_only:true};
    });
  return {schema:'terminal_browser_collected_batch_v1',scopeFingerprint,
    status:['captured_scope','batch_limit'].includes(result.status)?'collected_batch':result.status,
    captures,collectedThisBatch:captures.length,remaining:result.remaining,
    completedIds:[...completedIds],issues:result.issues};
}
