// Run in the local Node CLI, not the browser runtime. All browser work has
// already produced a scoped, read-only collection; this stage only archives it.
import {createHash,randomUUID} from 'node:crypto';
import {link,lstat,mkdir,open,readFile,realpath,unlink} from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {validateScope} from './capture_terminal_history.mjs';
import {archiveCapture,verifyArchivedCapture} from './terminal_history_capture.mjs';

const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const fail = message => {throw new Error(`terminal_batch_archive: ${message}`);};
function inside(base,target) {
  const relative=path.relative(base,target);
  return relative && !relative.startsWith('..') && !path.isAbsolute(relative);
}
async function readInput(root,file,label) {
  if(typeof file!=='string' || !path.isAbsolute(file)) fail(`${label} requires absolute path`);
  const resolved=await realpath(file);
  if(!inside(root,resolved) || !(await lstat(resolved)).isFile()) fail(`${label} outside project or not a file`);
  const bytes=await readFile(resolved);
  return {path:resolved,sha256:hash(bytes),value:JSON.parse(bytes.toString('utf8'))};
}
async function freshProgress(root,destination,bytes,verifyInputs) {
  if(typeof destination!=='string' || !path.isAbsolute(destination) || !inside(root,path.resolve(destination)))
    fail('progress output must be a fresh project file');
  const relative=path.relative(root,path.resolve(destination)).split(path.sep);
  let directory=root;
  for(const part of relative.slice(0,-1)) {
    directory=path.join(directory,part);
    await mkdir(directory).catch(error=>{if(error.code!=='EEXIST') throw error;});
    const stat=await lstat(directory);
    if(!stat.isDirectory() || stat.isSymbolicLink() || await realpath(directory)!==directory)
      fail('progress parent must not traverse a link');
  }
  const temporary=path.join(directory,`.terminal-progress-${randomUUID()}.tmp`);
  try {
    const handle=await open(temporary,'wx');
    try {await handle.writeFile(bytes);await handle.sync();} finally {await handle.close();}
    await verifyInputs();
    await link(temporary,destination); // Atomic create-only: never replace prior progress.
    if(!(await readFile(destination)).equals(bytes)) fail('progress verification failed');
  } finally {await unlink(temporary).catch(error=>{if(error.code!=='ENOENT')throw error;});}
}

export async function archiveBatch({projectRoot,scopePath,batchPath,progressOutput,previousProgress=null,now=new Date()}) {
  if(typeof projectRoot!=='string' || !path.isAbsolute(projectRoot)) fail('absolute project root required');
  const root=await realpath(projectRoot);
  const scopeInput=await readInput(root,scopePath,'scope'),batchInput=await readInput(root,batchPath,'batch');
  const scope=scopeInput.value,batch=batchInput.value,scopeFingerprint=validateScope(scope);
  const staging=path.join(root,'data','manual_input','.terminal_browser_staging');
  const batchRelative=path.relative(staging,batchInput.path).split(path.sep);
  if(!inside(staging,batchInput.path) || batchRelative.length!==2) fail('batch must be in its owned terminal staging directory');
  if(batch.schema!=='terminal_browser_collected_batch_v1' || batch.scopeFingerprint!==scopeFingerprint
      || !['collected_batch','capture_failed','history_stalled'].includes(batch.status)
      || !Array.isArray(batch.captures)) fail('invalid collected batch schema or scope');
  const targets=new Map(scope.targets.map(target=>[target.strategy_id,target]));
  let progress={schema:'terminal_scope_capture_v1',scopeFingerprint,captures:{}};
  const inputs=[scopeInput,batchInput];
  if(previousProgress) {
    const previous=await readInput(root,previousProgress,'previous progress');inputs.push(previous);
    if(previous.value.schema!==progress.schema || previous.value.scopeFingerprint!==scopeFingerprint
        || !previous.value.captures || Array.isArray(previous.value.captures) || typeof previous.value.captures!=='object')
      fail('previous progress scope mismatch');
    progress={...progress,captures:{...previous.value.captures}};
  }
  const records=[];
  for(const [sid,record] of Object.entries(progress.captures)) {
    if(!targets.has(sid)) fail('previous strategy outside scope');
    records.push(await verifyArchivedCapture(root,record,targets.get(sid),{now}));
  }
  const seen=new Set(),validated=[];
  for(const item of batch.captures) {
    const target=item?.target,canonical=targets.get(target?.strategy_id);
    if(!canonical || target.symbol!==canonical.symbol || target.end_time_lima!==canonical.end_time_lima)
      fail('batch target differs from authoritative scope');
    if(seen.has(canonical.strategy_id)) fail('duplicate strategy within collected batch');
    seen.add(canonical.strategy_id);
    const preview=await archiveCapture(root,item.payload,canonical,{now,dryRun:true});
    const previous=progress.captures[canonical.strategy_id];
    if(previous && previous.sourceSha256!==preview.sourceSha256) fail('batch conflicts with previous capture');
    validated.push({payload:item.payload,target:canonical});
  }
  // No new source is archived until every supplied capture and prior record is valid.
  for(const item of validated) {
    const sid=item.target.strategy_id;
    if(progress.captures[sid]) continue;
    const result=await archiveCapture(root,item.payload,item.target,{now});
    const record={capturePath:result.capturePath,receiptPath:result.receiptPath,sourceSha256:result.sourceSha256};
    progress.captures[sid]=record;
    records.push(await verifyArchivedCapture(root,record,item.target,{now}));
  }
  const verifyInputs=async()=>{
    for(const input of inputs) if(hash(await readFile(input.path))!==input.sha256) fail('input changed before progress publication');
    for(const record of records) {
      if(hash(await readFile(record.capturePath))!==record.sourceSha256
          || hash(await readFile(record.receiptPath))!==record.receiptSha256) fail('archive changed before progress publication');
    }
  };
  const summary={...progress,archive_state:Object.keys(progress.captures).length===targets.size?'scope_archived':'partial_scope_archived',
    financial_admission:false,source_batch_sha256:batchInput.sha256,source_scope_sha256:scopeInput.sha256};
  await freshProgress(root,progressOutput,Buffer.from(JSON.stringify(summary,null,2)+'\n','utf8'),verifyInputs);
  return summary;
}

async function main() {
  const args=process.argv.slice(2),options={};
  const keys={'--project-root':'projectRoot','--scope':'scopePath','--batch':'batchPath',
    '--progress-output':'progressOutput','--previous-progress':'previousProgress'};
  for(let i=0;i<args.length;i+=2) {
    if(!keys[args[i]] || !args[i+1] || options[keys[args[i]]]) fail('unknown, missing or repeated CLI argument');
    options[keys[args[i]]]=args[i+1];
  }
  const result=await archiveBatch(options);
  console.log(JSON.stringify({status:result.archive_state,captured:Object.keys(result.captures).length,
    financial_admission:false,progress_output:options.progressOutput}));
}
if(process.argv[1] && import.meta.url===pathToFileURL(path.resolve(process.argv[1])).href) {
  main().catch(error=>{console.error(error.stack||String(error));process.exitCode=1;});
}
