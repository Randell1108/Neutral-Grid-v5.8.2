// Invoke captureForVerdict only in one active documented browser-tool execution.
// The caller identifies Brave and claims its authenticated tab through that tool.
// Await the returned promise through capture and the optional Python consumer.
import { createHash, randomUUID } from 'node:crypto';
import { spawn } from 'node:child_process';
import { open, readFile, realpath, rename, unlink } from 'node:fs/promises';
import { realpathSync } from 'node:fs';
import { platform } from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const REQUEST_SCHEMA = 'neutralgrid_live_verdict_request_v1';
const RECEIPT_SCHEMA = 'neutralgrid_live_verdict_capture_receipt_v1';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const digest = bytes => createHash('sha256').update(bytes).digest('hex');
const CAPTURE_CODES = new Set(['capture_helper_changed', 'capture_return_invalid', 'capture_return_path_mismatch']);

// Match the existing drawer helper's observed Windows runtime compatibility.
// Both branches resolve through the OS so junction containment remains provable.
export async function canonicalPath(value, {
  asyncRealpath = realpath, nativeRealpath = realpathSync.native, hostPlatform = platform,
} = {}) {
  try { return await asyncRealpath(value); }
  catch (error) {
    if (hostPlatform() !== 'win32' || error?.code !== 'EPERM') throw error;
    return nativeRealpath(value);
  }
}

function requireProof(condition, code) {
  if (!condition) {
    const error = new Error(code);
    error.safeCode = code;
    throw error;
  }
}

function isInside(root, candidate) {
  const relative = path.relative(root, candidate);
  return relative !== '..' && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative);
}

// JSON.parse alone silently accepts repeated keys and overflowing numbers.
// Inspect the grammar before accepting admission metadata from disk.
function strictMetadata(bytes) {
  const source = bytes.toString('utf8').replace(/^\uFEFF/, '');
  let offset = 0;
  const whitespace = () => { while (/\s/.test(source[offset] ?? '') && offset < source.length) offset += 1; };
  const stringToken = () => {
    const match = /^"(?:[^"\\\u0000-\u001f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"/.exec(source.slice(offset));
    requireProof(match, 'capture_metadata_invalid');
    offset += match[0].length;
    return JSON.parse(match[0]);
  };
  const value = () => {
    whitespace();
    if (source[offset] === '"') { stringToken(); return; }
    if (source[offset] === '{' || source[offset] === '[') {
      const object = source[offset++] === '{';
      const end = object ? '}' : ']';
      const keys = new Set();
      whitespace();
      if (source[offset] === end) { offset += 1; return; }
      for (;;) {
        if (object) {
          whitespace();
          const key = stringToken();
          requireProof(!keys.has(key), 'capture_metadata_duplicate_key');
          keys.add(key);
          whitespace();
          requireProof(source[offset++] === ':', 'capture_metadata_invalid');
        }
        value();
        whitespace();
        const separator = source[offset++];
        if (separator === end) break;
        requireProof(separator === ',', 'capture_metadata_invalid');
      }
      return;
    }
    const match = /^(?:true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)/.exec(source.slice(offset));
    requireProof(match, 'capture_metadata_invalid');
    const parsed = JSON.parse(match[0]);
    requireProof(typeof parsed !== 'number' || Number.isFinite(parsed), 'capture_metadata_nonfinite');
    offset += match[0].length;
  };
  value();
  whitespace();
  requireProof(offset === source.length, 'capture_metadata_invalid');
  const parsed = JSON.parse(source);
  requireProof(parsed && typeof parsed === 'object' && !Array.isArray(parsed), 'capture_metadata_invalid');
  return parsed;
}

async function externalCaptureAuthorization(request, requestFile, requestBytes, runDirectory, workspace, clock) {
  const exactRead = async file => {
    requireProof(await canonicalPath(file) === file, 'capture_authorization_path_mismatch');
    const bytes = await readFile(file);
    return { bytes, value: strictMetadata(bytes) };
  };
  const authorization = (await exactRead(path.join(runDirectory, 'capture_authorization.json'))).value;
  requireProof(authorization.schema_version === 'neutralgrid_live_capture_authorization_v1'
    && authorization.attempt_id === request.attempt_id
    && authorization.request_sha256 === digest(requestBytes)
    && authorization.helper_sha256 === request.helper_sha256, 'capture_authorization_identity_invalid');
  const prepared = Date.parse(request.prepared_at_utc);
  const authorized = Date.parse(authorization.authorized_at_utc);
  const now = clock();
  requireProof(Number.isFinite(prepared) && Number.isFinite(authorized) && Number.isFinite(now)
    && authorized >= prepared && now - authorized >= -5000 && now - authorized <= 60000,
  'capture_authorization_expired_or_future');
  const eligible = authorization.eligibility;
  const checked = Date.parse(eligible?.checked_at_utc);
  const eligibleAt = Date.parse(eligible?.eligible_at_utc);
  requireProof(eligible?.status === 'eligible' && Number.isFinite(checked) && Number.isFinite(eligibleAt)
    && checked >= prepared && checked <= authorized && authorized - checked <= 60000
    && eligibleAt <= checked, 'capture_authorization_eligibility_invalid');
  for (const statePath of [path.join(runDirectory, 'state.json'),
    path.join(workspace, 'outputs/audits/live_data_scanner_verdict/manifest.json')]) {
    const state = (await exactRead(statePath)).value;
    requireProof(state.schema_version === 'neutralgrid_live_verdict_state_v1'
      && state.phase === 'capture_authorized' && state.attempt_id === request.attempt_id
      && state.request_sha256 === digest(requestBytes) && typeof state.request_path === 'string'
      && await canonicalPath(state.request_path) === requestFile
      && state.capture_authorized_at_utc === authorization.authorized_at_utc,
    'capture_authorization_state_mismatch');
  }
  const operator = await exactRead(path.join(workspace, 'outputs/runtime/collection_operator_stop.json'));
  requireProof(digest(operator.bytes) === authorization.operator_state_sha256,
    'capture_authorization_operator_changed');
  requireProof(operator.value.operator_stop_current === false && operator.value.fetch_authorized === true
    && operator.value.snapshot_l2_advisory_authorized === true
    && operator.value.all_previous_commands_terminal === true, 'capture_current_eligibility_blocked');
  for (const field of ['acquisition_blocked_by_uncertain_browser_attempt',
    'acquisition_blocked_by_required_source_failure']) {
    const blocker = operator.value[field];
    requireProof(blocker === undefined || blocker === false || (blocker && typeof blocker === 'object'
      && !Array.isArray(blocker) && blocker.blocked === false), 'capture_current_eligibility_blocked');
  }
  // Disk validation consumes time; enforce the handoff age again at its end.
  const finalNow = clock();
  requireProof(Number.isFinite(finalNow) && finalNow - authorized >= -5000
    && finalNow - authorized <= 60000, 'capture_authorization_expired_or_future');
}

async function atomicReceipt(target, value) {
  const temporary = `${target}.${randomUUID()}.tmp`;
  const file = await open(temporary, 'wx');
  try {
    await file.writeFile(`${JSON.stringify(value, null, 2)}\n`, 'utf8');
    await file.sync();
  } finally {
    await file.close();
  }
  try {
    await rename(temporary, target);
  } finally {
    await unlink(temporary).catch(error => {
      if (error.code !== 'ENOENT') throw error;
    });
  }
}

async function newReceipt(target, value) {
  const file = await open(target, 'wx');
  try {
    await file.writeFile(`${JSON.stringify(value, null, 2)}\n`, 'utf8');
    await file.sync();
  } finally {
    await file.close();
  }
}

async function pythonCommand(request, requestPath, command) {
  const executable = await canonicalPath(request.python_executable);
  const expected = await canonicalPath(path.join(ROOT, '.venv', 'Scripts', 'python.exe'));
  requireProof(executable === expected && isInside(await canonicalPath(ROOT), executable),
    'consumer_executable_mismatch');
  return new Promise(resolve => {
    const stdoutHash = createHash('sha256');
    const stderrHash = createHash('sha256');
    const chunks = [];
    let length = 0;
    let spawnFailed = false;
    const child = spawn(executable, ['-B', path.join(ROOT, 'live_data_scanner_verdict.py'),
      command, '--request', requestPath], { cwd: ROOT, shell: false, windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'] });
    child.stdout.on('data', chunk => {
      stdoutHash.update(chunk);
      length += chunk.length;
      if (length <= 1024 * 1024) chunks.push(chunk);
    });
    child.stderr.on('data', chunk => stderrHash.update(chunk));
    child.on('error', () => { spawnFailed = true; });
    child.on('close', (code, signal) => {
      let result = null;
      if (length <= 1024 * 1024) {
        try { result = JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch { /* Classified below. */ }
      }
      resolve({ exit_code: code, signal, spawn_failed: spawnFailed, result,
        stdout_sha256: stdoutHash.digest('hex'), stderr_sha256: stderrHash.digest('hex') });
    });
  });
}

async function reportReference(result, runDirectory) {
  requireProof(typeof result?.report_path === 'string' && /^[0-9a-f]{64}$/.test(result.report_sha256),
    'consumer_report_contract_invalid');
  const reportPath = await canonicalPath(result.report_path);
  requireProof(reportPath === path.join(runDirectory, 'report.md')
    && digest(await readFile(reportPath)) === result.report_sha256, 'consumer_report_identity_invalid');
  return { report_path: reportPath, report_sha256: result.report_sha256 };
}

async function blockedSummary(result, runDirectory) {
  requireProof(result?.status === 'blocked' && /^[A-Za-z0-9_]{1,160}$/.test(result.error_code)
    && Array.isArray(result.verdicts) && result.verdicts.length === 0
    && result.training_eligible === false && result.observational_only === true,
  'consumer_blocked_contract_invalid');
  return { status: 'blocked', error_code: result.error_code, verdicts: [],
    ...await reportReference(result, runDirectory), training_eligible: false, observational_only: true };
}

function publicationFreshness(result, nowMs) {
  const elapsed = (nowMs - Date.parse(result.as_of_utc)) / 1000;
  const sourceAge = result.oldest_source_age_seconds + Math.max(0, elapsed);
  requireProof(Number.isFinite(nowMs) && Number.isFinite(elapsed) && elapsed >= -5
    && Number.isFinite(sourceAge) && sourceAge >= -5 && sourceAge <= 900,
  'consumer_publication_stale_or_future');
  return { publication_checked_at_utc: new Date(nowMs).toISOString(),
    publication_source_age_seconds: sourceAge };
}

function stalePublication(summary) {
  return { status: 'blocked', error_code: 'consumer_publication_stale_or_future', verdicts: [],
    historical_report_path: summary.report_path, historical_report_sha256: summary.report_sha256,
    as_of_utc: summary.as_of_utc, training_eligible: false, observational_only: true };
}

async function validatedSummary(result, runDirectory, clock) {
  requireProof(result?.status === 'validated' && Array.isArray(result.verdicts)
    && result.verdicts.length > 0 && result.training_eligible === false && result.observational_only === true
    && result.private_events === 'PRIVATE EVENTS NOT ATTACHED TO SCANNER', 'consumer_output_contract_invalid');
  const report = await reportReference(result, runDirectory);
  const verdicts = result.verdicts.map(row => {
    requireProof(row && /^[A-Z0-9]+USDT$/.test(row.symbol)
      && /^[1-9][0-9]*$/.test(row.strategy_id) && ['CONTINUE', 'ADJUST', 'END'].includes(row.verdict)
      && Array.isArray(row.reasons) && row.reasons.every(reason => typeof reason === 'string'),
    'consumer_verdict_contract_invalid');
    const summary = { symbol: row.symbol, strategy_id: row.strategy_id, verdict: row.verdict,
      reasons: row.reasons };
    for (const field of ['suggested_grid_lower', 'suggested_grid_upper']) {
      requireProof(row[field] === null || row[field] === undefined || Number.isFinite(row[field]),
        'consumer_range_contract_invalid');
      summary[field] = row[field] ?? null;
    }
    return summary;
  });
  requireProof(typeof result.as_of_utc === 'string' && Number.isFinite(Date.parse(result.as_of_utc))
    && Number.isFinite(result.oldest_source_age_seconds) && result.oldest_source_age_seconds >= -5
    && result.oldest_source_age_seconds <= 900, 'consumer_freshness_contract_invalid');
  const summary = { status: 'validated', as_of_utc: result.as_of_utc,
    oldest_source_age_seconds: result.oldest_source_age_seconds, verdicts,
    ...report,
    private_events: result.private_events, training_eligible: result.training_eligible,
    observational_only: result.observational_only };
  try { return { ...summary, ...publicationFreshness(summary, clock()) }; }
  catch { return stalePublication(summary); }
}

// The factory isolates process execution in offline tests. Request files cannot
// select dependencies, executable arguments, browser APIs or capture functions.
export function createCaptureForVerdict({ runCommand = pythonCommand, clock = Date.now } = {}) {
  return async function capture(tab, { requestPath, runAfterCapture = true, externalAuthorization = false } = {}) {
    requireProof(typeof externalAuthorization === 'boolean'
      && (!externalAuthorization || runAfterCapture === false), 'capture_external_mode_invalid');
    const workspace = await canonicalPath(ROOT);
    const requestFile = await canonicalPath(requestPath);
    requireProof(isInside(workspace, requestFile), 'request_path_escaped');
    const requestBytes = await readFile(requestFile);
    let request;
    try { request = strictMetadata(requestBytes); }
    catch { throw new Error('request_metadata_invalid'); }
    requireProof(request?.schema_version === REQUEST_SCHEMA, 'request_schema_invalid');
    requireProof(typeof request.attempt_id === 'string' && /^[0-9a-f]{32}$/.test(request.attempt_id),
      'request_attempt_invalid');
    const runDirectory = await canonicalPath(path.join(workspace, 'outputs', 'audits',
      'live_data_scanner_verdict', 'runs', request.attempt_id));
    requireProof(isInside(workspace, runDirectory)
      && requestFile === path.join(runDirectory, 'request.json'), 'request_run_path_mismatch');
    requireProof(await canonicalPath(request.workspace_root) === workspace, 'request_workspace_mismatch');
    const receiptPath = path.join(runDirectory, 'capture_receipt.json');
    requireProof(typeof request.receipt_path === 'string'
      && path.basename(request.receipt_path) === 'capture_receipt.json'
      && await canonicalPath(path.dirname(request.receipt_path)) === runDirectory,
    'request_receipt_path_mismatch');
    requireProof(request.acquisition_budget_ms === 600000
      && Number.isSafeInteger(request.browser_timeout_ms) && request.browser_timeout_ms >= 660000,
    'request_capture_budget_invalid');
    requireProof(request.browser_family === 'brave' && typeof request.browser_id === 'string'
      && request.browser_id.length > 0 && typeof request.tab_id === 'string' && request.tab_id.length > 0,
    'request_browser_identity_missing');
    const helperPath = await canonicalPath(path.join(workspace, 'scripts', 'capture_recurring_drawers.mjs'));
    requireProof(isInside(workspace, helperPath), 'capture_helper_path_escaped');
    const helperHash = digest(await readFile(helperPath));
    requireProof(request.helper_sha256 === helperHash, 'capture_helper_changed');
    if (externalAuthorization) {
      await externalCaptureAuthorization(request, requestFile, requestBytes, runDirectory, workspace, clock);
    } else {
      const eligibility = await runCommand(request, requestFile, 'check-capture');
      requireProof(eligibility.exit_code === 0 && eligibility.result?.status === 'eligible',
        'capture_current_eligibility_blocked');
    }
    requireProof(digest(await readFile(requestFile)) === digest(requestBytes), 'capture_request_changed');
    const receipt = {
      schema_version: RECEIPT_SCHEMA, attempt_id: request.attempt_id,
      request_sha256: digest(requestBytes), helper_sha256: helperHash,
      browser_family: request.browser_family, browser_id: request.browser_id, tab_id: request.tab_id,
      browser_identity_basis: 'caller_documented_inventory_attestation',
      status: 'started', terminal: false, started_at_utc: new Date().toISOString(),
    };
    await newReceipt(receiptPath, receipt);
    let returned;
    try {
      const helperUrl = pathToFileURL(helperPath);
      helperUrl.searchParams.set('sha256', helperHash);
      const helper = await import(helperUrl.href);
      requireProof(digest(await readFile(helperPath)) === helperHash, 'capture_helper_changed');
      returned = await helper.captureDrawers(tab, { workspaceRoot: workspace });
      receipt.returned = returned;
      requireProof(returned?.status === 'complete' && typeof returned.runId === 'string'
        && /^recurring_[0-9]+_[0-9a-f]{8}$/.test(returned.runId), 'capture_return_invalid');
      const bundlePath = await canonicalPath(returned.bundlePath);
      requireProof(bundlePath === path.join(workspace, 'outputs', 'runtime', 'brave_plugin_capture',
        returned.runId, 'capture_bundle.json'), 'capture_return_path_mismatch');
      receipt.bundle_sha256 = digest(await readFile(bundlePath));
      receipt.status = 'complete';
      receipt.terminal = true;
      receipt.completed_at_utc = new Date().toISOString();
      await atomicReceipt(receiptPath, receipt);
    } catch (error) {
      receipt.status = 'blocked';
      receipt.terminal = true;
      receipt.completed_at_utc = new Date().toISOString();
      receipt.failure_code = CAPTURE_CODES.has(error?.safeCode) ? error.safeCode : 'capture_helper_rejected';
      receipt.failure_class = error?.constructor?.name === 'TypeError' ? 'TypeError' : 'Error';
      await atomicReceipt(receiptPath, receipt);
    }
    if (!runAfterCapture) {
      if (receipt.status !== 'complete') {
        return { status: 'blocked', capture_receipt_path: receiptPath, failure_code: receipt.failure_code };
      }
      return { status: 'capture_complete', capture_receipt_path: receiptPath, returned };
    }
    const command = receipt.status === 'complete' ? 'run' : 'close';
    const consumerPath = path.join(runDirectory, 'consumer_launch_receipt.json');
    const consumerReceipt = { attempt_id: request.attempt_id, status: 'started', terminal: false,
      command, started_at_utc: new Date().toISOString() };
    await newReceipt(consumerPath, consumerReceipt);
    let consumer;
    try {
      consumer = await runCommand(request, requestFile, command);
    } catch {
      // Process dispatch failure does not prove that a child never started.
      consumerReceipt.status = 'unknown';
      consumerReceipt.failure_code = 'consumer_dispatch_outcome_unknown';
      await atomicReceipt(consumerPath, consumerReceipt);
      return { status: 'blocked', capture_receipt_path: receiptPath,
        consumer_receipt_path: consumerPath, failure_code: consumerReceipt.failure_code };
    }
    let summary;
    const normalExit = consumer.signal == null && consumer.spawn_failed !== true;
    if (normalExit && command === 'run' && consumer.exit_code === 0) {
      try { summary = await validatedSummary(consumer.result, runDirectory, clock); }
      catch { consumerReceipt.failure_code = 'consumer_output_contract_invalid'; }
    } else if (normalExit && consumer.exit_code === 2) {
      try { summary = await blockedSummary(consumer.result, runDirectory); }
      catch { consumerReceipt.failure_code = 'consumer_output_contract_invalid'; }
    }
    consumerReceipt.status = summary?.status === 'validated' ? 'complete' : 'blocked';
    consumerReceipt.terminal = true;
    consumerReceipt.completed_at_utc = new Date().toISOString();
    consumerReceipt.exit_code = consumer.exit_code;
    consumerReceipt.signal = consumer.signal ?? null;
    consumerReceipt.stdout_sha256 = consumer.stdout_sha256;
    consumerReceipt.stderr_sha256 = consumer.stderr_sha256;
    await atomicReceipt(consumerPath, consumerReceipt);
    if (summary?.status === 'validated') {
      try { summary = { ...summary, ...publicationFreshness(summary, clock()) }; }
      catch {
        summary = stalePublication(summary);
        consumerReceipt.status = 'blocked';
        consumerReceipt.failure_code = 'consumer_publication_stale_or_future';
        await atomicReceipt(consumerPath, consumerReceipt);
      }
    }
    return { status: consumerReceipt.status, ...summary, capture_receipt_path: receiptPath,
      ...(receipt.failure_code ? { capture_failure_code: receipt.failure_code } : {}),
      consumer_receipt_path: consumerPath, consumer_exit_code: consumer.exit_code };
  };
}

export const captureForVerdict = createCaptureForVerdict();
