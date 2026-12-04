// Capture validation only. Python terminal admission remains authoritative for
// financial values, geometry, source reconciliation and workbook publication.
import { createHash, randomUUID } from 'node:crypto';
import { link, lstat, mkdir, open, readFile, realpath, unlink } from 'node:fs/promises';
import path from 'node:path';

const HISTORY_PATH = '/en/my/orders/trading-bots/orderhistory/um';
const TERMINAL = new Set(['expired','canceled','cancelled','ended']);

export class CaptureError extends Error {
  constructor(code, message, options) {
    super(`${code}: ${message}`,options);
    this.name='CaptureError';
    this.code=code;
  }
}
function fail(code,message) { throw new CaptureError(code,message); }
function strategyKey(value) {
  if (typeof value==='number' && Number.isSafeInteger(value) && value>0) return String(value);
  if (typeof value!=='string' || !/^[0-9]{1,128}$/.test(value.trim()) || BigInt(value.trim())<=0n)
    fail('identity_invalid','strategy ID must be an exact positive decimal integer');
  return BigInt(value.trim()).toString();
}
function symbolKey(value) {
  if (typeof value!=='string' || !/^[A-Z0-9]{1,24}USDT$/.test(value))
    fail('identity_invalid','invalid USDT symbol');
  return value;
}
function localComponentsMs(raw,code) {
  const match=/^(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,3}))?$/.exec(raw);
  if (!match) fail(code,'invalid explicit timestamp');
  const [year,month,day,hour,minute,second]=match.slice(1,7).map(Number);
  const millis=Number((match[7]||'').padEnd(3,'0'));
  const stamp=new Date(0);
  stamp.setUTCFullYear(year,month-1,day);
  stamp.setUTCHours(hour,minute,second,millis);
  if (stamp.getUTCFullYear()!==year || stamp.getUTCMonth()!==month-1 || stamp.getUTCDate()!==day
      || stamp.getUTCHours()!==hour || stamp.getUTCMinutes()!==minute || stamp.getUTCSeconds()!==second)
    fail(code,'timestamp has impossible calendar components');
  return stamp.getTime();
}
function captureTime(raw) {
  if (typeof raw!=='string') fail('capture_timestamp','aware capture timestamp is required');
  const match=/^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?)(Z|[+-]\d{2}:\d{2})$/.exec(raw);
  if (!match) fail('capture_timestamp','capture timestamp requires explicit timezone');
  const base=localComponentsMs(match[1],'capture_timestamp');
  const zone=match[2];
  let offset=0;
  if (zone!=='Z') {
    const hours=Number(zone.slice(1,3)), minutes=Number(zone.slice(4,6));
    if (hours>23 || minutes>59) fail('capture_timestamp','invalid timezone offset');
    offset=(hours*60+minutes)*60000*(zone[0]==='+'?1:-1);
  }
  return base-offset;
}
function oneUITime(lines,labels) {
  const values=[];
  for(let i=0;i<lines.length;i++) {
    const match=labels.exec(lines[i]);
    if (match) values.push(match[1] || lines[i+1] || '');
  }
  if (values.length!==1 || !/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(values[0]))
    fail('capture_lifetime','exactly one explicit UI lifetime timestamp required');
  return {text:values[0],ms:localComponentsMs(values[0],'capture_lifetime')+5*3600000};
}
function stableJSON(value,seen=new Set()) {
  if(value===null || typeof value==='string' || typeof value==='boolean') return JSON.stringify(value);
  if(typeof value==='number' && Number.isFinite(value)) return JSON.stringify(value);
  if(typeof value!=='object' || seen.has(value)) fail('capture_schema','source must be finite JSON without cycles');
  const prototype=Object.getPrototypeOf(value);
  // Browser-runtime objects may originate in a different VM realm. Prototype
  // identity against this module's Object.prototype would reject genuine JSON.
  if(!Array.isArray(value) && !(prototype===null ||
      Object.prototype.toString.call(value)==='[object Object]' && Object.getPrototypeOf(prototype)===null))
    fail('capture_schema','source objects must be plain JSON objects');
  seen.add(value);
  try {
    if(Array.isArray(value)) return '['+Array.from(value).map(item=>stableJSON(item,seen)).join(',')+']';
    return '{'+Object.keys(value).sort().map(key=>JSON.stringify(key)+':'+stableJSON(value[key],seen)).join(',')+'}';
  } finally { seen.delete(value); }
}

export function validateCapture(payload,expected,{now=new Date()}={}) {
  if(!payload || Array.isArray(payload) || typeof payload!=='object' || typeof payload.text!=='string'
      || !Array.isArray(payload.links) || Array.from(payload.links).some(link=>typeof link!=='string'))
    fail('capture_schema','capture requires text and string links');
  if(!expected || typeof expected!=='object') fail('identity_invalid','explicit expected bot identity required');
  const expectedSymbol=symbolKey(expected.symbol), expectedId=strategyKey(expected.strategy_id);
  let nowMs;
  try { nowMs=Date.prototype.getTime.call(now); }
  catch { fail('capture_timestamp','valid validation clock required'); }
  if(!Number.isFinite(nowMs)) fail('capture_timestamp','valid validation clock required');
  const lines=payload.text.split(/\r?\n/).map(line=>line.trim()).filter(Boolean);
  if(lines.filter(line=>/^Futures Grid$/i.test(line)).length>1)
    fail('identity_ambiguous','multiple bot headers');
  const header=[];
  for(const line of lines.slice(0,20)) {
    if(/^(?:Time Created|Time Ended|Ended on|PNL|Duration)\b/i.test(line)) break;
    header.push(line);
  }
  const statuses=header.map(line=>/^(?:Status\s*:\s*)?(Expired|Canceled|Cancelled|Ended|Working|Running|Active)$/i.exec(line))
    .filter(Boolean).map(match=>match[1].toLowerCase());
  if(statuses.length!==1 || !TERMINAL.has(statuses[0])) fail('terminal_required','one explicit terminal lifecycle header required');
  const symbols=new Set([...lines.slice(0,15).join('\n').matchAll(/(?<![A-Za-z0-9])([A-Z0-9]{1,24}USDT)(?![A-Za-z0-9])/g)].map(match=>match[1]));
  const ids=[...payload.text.matchAll(/^\s*Strategy\s*(?:ID|Number)\s*[:\s]+([^\s]+)/gim)];
  if(symbols.size!==1 || ids.length!==1) fail('identity_ambiguous','one symbol and strategy declaration required');
  const symbol=symbolKey([...symbols][0]), strategy_id=strategyKey(ids[0][1]);
  if(symbol!==expectedSymbol || strategy_id!==expectedId) fail('capture_identity','drawer differs from expected bot');
  const start=oneUITime(lines,/^(?:Time Created|Created on|Created at)\s*:?[ \t]*(.*)$/i);
  const end=oneUITime(lines,/^(?:Time Ended|End Time|Ended on|Ended Time)\s*:?[ \t]*(.*)$/i);
  if(expected.end_time_lima!==undefined && expected.end_time_lima!==end.text)
    fail('capture_identity','drawer end time differs from selected row');
  let nativeStart, nativeEnd;
  const lifetimes=new Set();
  for(const raw of payload.links) {
    if(!raw.includes('strategyId=')) continue;
    let link;
    try { link=new URL(raw,'https://www.binance.com'); }
    catch(error) { throw new CaptureError('capture_link','malformed native history link',{cause:error}); }
    if(!(raw.startsWith('/') && !raw.startsWith('//') || raw.startsWith('https://'))
        || link.protocol!=='https:' || !['www.binance.com','binance.com'].includes(link.host)
        || link.username || link.password || link.pathname!==HISTORY_PATH)
      fail('capture_link','expected native Binance HTTPS history route');
    const query=link.searchParams;
    if(['strategyId','bookTime','endTime'].some(key=>query.getAll(key).length!==1))
      fail('capture_link','native link has missing or ambiguous identity/timestamps');
    if(strategyKey(query.get('strategyId'))!==strategy_id) fail('capture_identity','native link strategy differs');
    const stamps=['bookTime','endTime'].map(key=>{
      const rawStamp=query.get(key);
      if(!/^[0-9]{1,16}$/.test(rawStamp) || !Number.isSafeInteger(Number(rawStamp)))
        fail('capture_lifetime','native timestamp requires exact integer milliseconds');
      return Number(rawStamp);
    });
    if(Math.floor(stamps[0]/1000)!==start.ms/1000 || Math.floor(stamps[1]/1000)!==end.ms/1000
        || stamps[1]<stamps[0]) fail('capture_lifetime','native link and UI lifetime disagree');
    [nativeStart,nativeEnd]=stamps;
    lifetimes.add(stamps.join(':'));
  }
  if(lifetimes.size!==1) fail('capture_link','one unambiguous native lifetime required');
  const captured=captureTime(payload.captured_at_utc);
  if(captured>nowMs || captured<nativeEnd) fail('capture_timestamp','capture must follow terminal end and not be future');
  stableJSON(payload); // Reject silent JSON coercion before any persistence.
  return {symbol,strategy_id,status:statuses[0].replace('canceled','cancelled'),
    native_start_ms:nativeStart,native_end_ms:nativeEnd,captured_at_utc:new Date(captured).toISOString(),
    disposition:'captured_terminal_unvalidated',training_eligible:false,
    financial_validation:'not_performed_requires_python_terminal_admission'};
}

async function safeDirectory(base,parts) {
  let current=base;
  for(const part of parts) {
    current=path.join(current,part);
    await mkdir(current).catch(error=>{if(error.code!=='EEXIST') throw error;});
    const stat=await lstat(current);
    if(!stat.isDirectory() || stat.isSymbolicLink() || path.resolve(await realpath(current))!==path.resolve(current))
      fail('archive_path','archive directory is not a direct child of the configured root');
  }
  return current;
}
async function existingBytes(target,bytes) {
  let stat;
  try { stat=await lstat(target); }
  catch(error) { if(error.code==='ENOENT') return false; throw error; }
  if(!stat.isFile() || stat.isSymbolicLink()) fail('archive_path','archive target is not a regular immutable file');
  if(!(await readFile(target)).equals(bytes)) fail('archive_conflict',`immutable file differs: ${target}`);
  return true;
}
async function immutableFile(target,bytes) {
  if(await existingBytes(target,bytes)) return true;
  const temporary=path.join(path.dirname(target),`.tmp-${randomUUID()}`);
  try {
    const handle=await open(temporary,'wx');
    try { await handle.writeFile(bytes); await handle.sync(); }
    finally { await handle.close(); }
    try { await link(temporary,target); }
    catch(error) { if(error.code!=='EEXIST') throw error; }
    if(!await existingBytes(target,bytes)) fail('archive_verification','published file missing');
  } finally { await unlink(temporary).catch(error=>{if(error.code!=='ENOENT') throw error;}); }
  return false;
}

export async function archiveCapture(projectRoot,payload,expected,{dryRun=false,now=new Date()}={}) {
  const validated=validateCapture(payload,expected,{now});
  if(typeof projectRoot!=='string' || !path.isAbsolute(projectRoot)) fail('archive_path','absolute configured project root required');
  if(typeof dryRun!=='boolean') fail('archive_path','dryRun must be boolean');
  const body=Buffer.from(stableJSON(payload)+'\n','utf8');
  const sourceSha256=createHash('sha256').update(body).digest('hex');
  const date=new Intl.DateTimeFormat('en-CA',{timeZone:'America/Lima',year:'numeric',month:'2-digit',day:'2-digit'}).format(now);
  const parts=['data','manual_input',date,`${validated.symbol}_${validated.strategy_id}`,sourceSha256];
  const receipt={schema_version:'terminal_browser_capture_receipt_v1',...validated,source_sha256:sourceSha256,
    text_sha256:createHash('sha256').update(payload.text,'utf8').digest('hex'),ingestion_date_lima:date};
  let directory=path.join(path.resolve(projectRoot),...parts);
  if(dryRun) return {dryRun:true,sourceSha256,capturePath:path.join(directory,'capture.json'),
    receiptPath:path.join(directory,'validation_receipt.json'),receipt,alreadyArchived:false};
  try {
    const root=await realpath(projectRoot);
    directory=await safeDirectory(root,parts);
    const capturePath=path.join(directory,'capture.json'), receiptPath=path.join(directory,'validation_receipt.json');
    const alreadyArchived=await immutableFile(capturePath,body);
    await immutableFile(receiptPath,Buffer.from(stableJSON(receipt)+'\n','utf8'));
    return {dryRun:false,sourceSha256,capturePath,receiptPath,receipt,alreadyArchived};
  } catch(error) {
    if(error instanceof CaptureError) throw error;
    throw new CaptureError('archive_failure','terminal capture could not be durably archived',{cause:error});
  }
}

// Resume authority comes from the immutable source plus the complete capture
// receipt, never a remembered count or a caller-supplied completed-ID hint.
export async function verifyArchivedCapture(projectRoot,record,expected,{now=new Date()}={}) {
  if(typeof projectRoot!=='string' || !path.isAbsolute(projectRoot)
      || !record || typeof record.capturePath!=='string' || !path.isAbsolute(record.capturePath)
      || typeof record.receiptPath!=='string' || !path.isAbsolute(record.receiptPath)
      || !/^[a-f0-9]{64}$/.test(record.sourceSha256)) fail('archive_verification','invalid resumed capture record');
  const root=await realpath(projectRoot),base=await realpath(path.join(root,'data','manual_input'));
  const archiveRelative=path.relative(root,base);
  if(archiveRelative!==path.join('data','manual_input')) fail('archive_path','manual archive root must not traverse a link');
  const capturePath=await realpath(record.capturePath),receiptPath=await realpath(record.receiptPath);
  const relative=path.relative(base,capturePath),parts=relative.split(path.sep);
  const sid=strategyKey(expected?.strategy_id),symbol=symbolKey(expected?.symbol);
  if(!relative || relative.startsWith('..') || path.isAbsolute(relative) || parts.length!==4
      || !/^\d{4}-\d{2}-\d{2}$/.test(parts[0]) || parts[1]!==`${symbol}_${sid}`
      || parts[2]!==record.sourceSha256 || parts[3]!=='capture.json'
      || receiptPath!==path.join(path.dirname(capturePath),'validation_receipt.json'))
    fail('archive_verification','previous archive path mismatch');
  const source=await readFile(capturePath),receiptBytes=await readFile(receiptPath);
  const digest=bytes=>createHash('sha256').update(bytes).digest('hex');
  if(digest(source)!==record.sourceSha256) fail('archive_verification','previous source hash mismatch');
  const payload=JSON.parse(source.toString('utf8')),validated=validateCapture(payload,expected,{now});
  const receipt=JSON.parse(receiptBytes.toString('utf8'));
  if(receipt.schema_version!=='terminal_browser_capture_receipt_v1'
      || receipt.source_sha256!==record.sourceSha256 || receipt.ingestion_date_lima!==parts[0]
      || receipt.text_sha256!==digest(Buffer.from(payload.text,'utf8'))
      || Object.entries(validated).some(([key,value])=>receipt[key]!==value))
    fail('archive_verification','previous receipt mismatch');
  return {capturePath,receiptPath,sourceSha256:record.sourceSha256,receiptSha256:digest(receiptBytes)};
}
