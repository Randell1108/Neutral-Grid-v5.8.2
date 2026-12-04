import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { copyFile, mkdir, mkdtemp, readFile, rename, rm, symlink, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import test from 'node:test';
import { canonicalPath } from '../scripts/capture_live_verdict.mjs';

const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const runId = 'recurring_20261104220000000_1234abcd';

async function fixture(t, mode = 'success', forceAsyncEperm = false) {
  const root = await mkdtemp(path.join(os.tmpdir(), 'neutralgrid-capture-verdict-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(path.join(root, 'scripts'));
  await copyFile(new URL('../scripts/capture_live_verdict.mjs', import.meta.url),
    path.join(root, 'scripts/capture_live_verdict.mjs'));
  if (forceAsyncEperm) {
    const modulePath = path.join(root, 'scripts/capture_live_verdict.mjs');
    const source = await readFile(modulePath, 'utf8');
    const declaration = "import { open, readFile, realpath, rename, unlink } from 'node:fs/promises';";
    assert.equal(source.includes(declaration), true);
    await writeFile(modulePath, source.replace(declaration,
      "import { open, readFile, rename, unlink } from 'node:fs/promises';\n"
      + "const realpath = async () => {const error = new Error('isolated async EPERM');error.code='EPERM';throw error;};"));
  }
  const helperPath = path.join(root, 'scripts/capture_recurring_drawers.mjs');
  const helper = `import fs from 'node:fs/promises';
    import path from 'node:path';
    export async function captureDrawers(tab,{workspaceRoot}) {
      tab.calls += 1;
      const started=JSON.parse(await fs.readFile(tab.receipt,'utf8'));
      if(started.status!=='started'||started.terminal!==false) throw Error('receipt must precede capture');
      if(${JSON.stringify(mode)}==='failure') throw Error('TOP_SECRET_TRANSPORT_PAYLOAD');
      if(${JSON.stringify(mode)}==='null_failure') throw null;
      if(${JSON.stringify(mode)}==='unsafe_code') {const error=Error('private');error.safeCode='TOP_SECRET';throw error;}
      const directory=path.join(workspaceRoot,'outputs/runtime/brave_plugin_capture',${JSON.stringify(runId)});
      await fs.mkdir(directory,{recursive:true});
      const bundlePath=path.join(directory,'capture_bundle.json');
      await fs.writeFile(bundlePath,JSON.stringify({status:'complete'}));
      return {status:'complete',bundlePath,runId:${JSON.stringify(runId)},symbols:['ONUSDT','ONUSDT']};
    }`;
  await writeFile(helperPath, helper);
  const directory = path.join(root, 'outputs/audits/live_data_scanner_verdict/runs', 'a'.repeat(32));
  await mkdir(directory, { recursive: true });
  const requestPath = path.join(directory, 'request.json');
  const receipt = path.join(directory, 'capture_receipt.json');
  const request = { schema_version: 'neutralgrid_live_verdict_request_v1', attempt_id: 'a'.repeat(32),
    workspace_root: root, prepared_at_utc: new Date().toISOString(), receipt_path: receipt,
    helper_sha256: hash(await readFile(helperPath)), acquisition_budget_ms: 600000,
    browser_timeout_ms: 660000, browser_family: 'brave', browser_id: '3', tab_id: '123',
    python_executable: path.join(root, '.venv/Scripts/python.exe') };
  await writeFile(requestPath, JSON.stringify(request));
  const module = await import(pathToFileURL(path.join(root, 'scripts/capture_live_verdict.mjs')).href);
  return { root, requestPath, receipt, request, module, tab: { calls: 0, receipt }, directory };
}

async function externalFixture(t) {
  const f = await fixture(t);
  const now = Date.now();
  const timestamp = new Date(now).toISOString();
  const operatorPath = path.join(f.root, 'outputs/runtime/collection_operator_stop.json');
  await mkdir(path.dirname(operatorPath), { recursive: true });
  const operator = { operator_stop_current: false, fetch_authorized: true,
    snapshot_l2_advisory_authorized: true, all_previous_commands_terminal: true,
    acquisition_blocked_by_uncertain_browser_attempt: { blocked: false },
    acquisition_blocked_by_required_source_failure: { blocked: false } };
  await writeFile(operatorPath, JSON.stringify(operator));
  const state = { schema_version: 'neutralgrid_live_verdict_state_v1', phase: 'capture_authorized',
    attempt_id: f.request.attempt_id, request_path: f.requestPath,
    request_sha256: hash(await readFile(f.requestPath)), capture_authorized_at_utc: timestamp };
  const statePaths = [path.join(f.directory, 'state.json'),
    path.join(f.root, 'outputs/audits/live_data_scanner_verdict/manifest.json')];
  for (const statePath of statePaths) await writeFile(statePath, JSON.stringify(state));
  const authorizationPath = path.join(f.directory, 'capture_authorization.json');
  const authorization = { schema_version: 'neutralgrid_live_capture_authorization_v1',
    attempt_id: f.request.attempt_id, request_sha256: state.request_sha256,
    helper_sha256: f.request.helper_sha256, authorized_at_utc: timestamp,
    operator_state_sha256: hash(await readFile(operatorPath)),
    eligibility: { status: 'eligible', checked_at_utc: timestamp, eligible_at_utc: timestamp } };
  await writeFile(authorizationPath, JSON.stringify(authorization));
  let processCalls = 0;
  const capture = f.module.createCaptureForVerdict({ clock: () => now,
    runCommand: async () => { processCalls += 1; throw Error('external mode must not spawn'); } });
  return { ...f, now, operatorPath, operator, statePaths, state, authorizationPath, authorization,
    capture, processCalls: () => processCalls,
    options: { requestPath: f.requestPath, runAfterCapture: false, externalAuthorization: true } };
}

test('external authorization captures once with exact receipt and zero subprocesses', async t => {
  const f = await externalFixture(t);
  const result = await f.capture(f.tab, f.options);
  assert.equal(result.status, 'capture_complete');
  assert.equal(f.tab.calls, 1);
  assert.equal(f.processCalls(), 0);
  const receipt = JSON.parse(await readFile(f.receipt, 'utf8'));
  assert.equal(receipt.terminal, true);
  assert.equal(receipt.attempt_id, f.request.attempt_id);
  assert.equal(receipt.request_sha256, f.authorization.request_sha256);
  assert.deepEqual(receipt.returned, result.returned);
  // Same-symbol captures are retained verbatim; exact native-ID validation is
  // performed on the returned bundle by the unchanged Python admission gate.
  assert.deepEqual(result.returned.symbols, ['ONUSDT', 'ONUSDT']);
  await assert.rejects(f.capture(f.tab, f.options), { code: 'EEXIST' });
  assert.equal(f.tab.calls, 1);
  assert.equal(f.processCalls(), 0);
});

test('external mode cannot implicitly launch a consumer', async t => {
  const f = await externalFixture(t);
  await assert.rejects(f.capture(f.tab, { ...f.options, runAfterCapture: true }), /external_mode_invalid/);
  assert.equal(f.processCalls(), 0);
  assert.equal(f.tab.calls, 0);
});

for (const mutation of ['attempt_id', 'request_sha256', 'helper_sha256', 'expired', 'future',
  'operator_changed', 'operator_stop', 'blocker', 'phase', 'manifest_id', 'state_hash',
  'duplicate', 'nonfinite', 'request_changed', 'eligibility']) {
  test(`external authorization rejects ${mutation} before browser input`, async t => {
    const f = await externalFixture(t);
    if (['attempt_id', 'request_sha256', 'helper_sha256'].includes(mutation)) f.authorization[mutation] = 'b'.repeat(64);
    if (mutation === 'expired') f.authorization.authorized_at_utc = new Date(f.now - 60001).toISOString();
    if (mutation === 'future') f.authorization.authorized_at_utc = new Date(f.now + 5001).toISOString();
    if (mutation === 'eligibility') f.authorization.eligibility.status = 'blocked';
    if (['operator_changed', 'operator_stop', 'blocker'].includes(mutation)) {
      if (mutation === 'blocker') f.operator.acquisition_blocked_by_required_source_failure.blocked = true;
      else f.operator.operator_stop_current = true;
      await writeFile(f.operatorPath, JSON.stringify(f.operator));
      if (mutation !== 'operator_changed') f.authorization.operator_state_sha256 = hash(await readFile(f.operatorPath));
    }
    if (['phase', 'manifest_id', 'state_hash'].includes(mutation)) {
      if (mutation === 'phase') f.state.phase = 'closed';
      if (mutation === 'manifest_id') f.state.attempt_id = 'b'.repeat(32);
      if (mutation === 'state_hash') f.state.request_sha256 = 'b'.repeat(64);
      await writeFile(f.statePaths[mutation === 'manifest_id' ? 1 : 0], JSON.stringify(f.state));
    }
    let authorizationText = JSON.stringify(f.authorization);
    if (mutation === 'duplicate') authorizationText = authorizationText.replace('"attempt_id":', '"attempt_id":"other","attempt_id":');
    if (mutation === 'nonfinite') authorizationText = authorizationText.replace(/}$/, ',"overflow":1e999}');
    await writeFile(f.authorizationPath, authorizationText);
    if (mutation === 'request_changed') await writeFile(f.requestPath, `${JSON.stringify(f.request)}\n`);
    await assert.rejects(f.capture(f.tab, f.options));
    assert.equal(f.tab.calls, 0);
    assert.equal(f.processCalls(), 0);
    await assert.rejects(readFile(f.receipt), { code: 'ENOENT' });
  });
}

test('external authorization is rechecked for expiry after disk validation', async t => {
  const f = await externalFixture(t);
  let clockCalls = 0;
  const capture = f.module.createCaptureForVerdict({ clock: () => f.now + (clockCalls++ ? 60001 : 0),
    runCommand: async () => { throw Error('must not spawn'); } });
  await assert.rejects(capture(f.tab, f.options), /expired_or_future/);
  assert.equal(f.tab.calls, 0);
});

test('external authorization cannot follow a redirected evidence file', async t => {
  const f = await externalFixture(t);
  const redirected = path.join(f.directory, 'other_authorization.json');
  await rename(f.authorizationPath, redirected);
  // Directory junctions work without symbolic-link privilege on Windows.
  const redirectDirectory = path.join(f.directory, 'redirect');
  const realDirectory = path.join(f.directory, 'real');
  await mkdir(realDirectory);
  await rename(redirected, path.join(realDirectory, 'capture_authorization.json'));
  await symlink(realDirectory, redirectDirectory, process.platform === 'win32' ? 'junction' : 'dir');
  // Substitute only the fixed authorization filename inside the isolated copy;
  // the production equality guard must reject its canonical redirected path.
  const modulePath = path.join(f.root, 'scripts/capture_live_verdict.mjs');
  const source = await readFile(modulePath, 'utf8');
  await writeFile(modulePath, source.replace("path.join(runDirectory, 'capture_authorization.json')",
    "path.join(runDirectory, 'redirect', 'capture_authorization.json')"));
  const modified = await import(`${pathToFileURL(modulePath).href}?redirect-test`);
  const capture = modified.createCaptureForVerdict({ clock: () => f.now,
    runCommand: async () => { throw Error('must not spawn'); } });
  await assert.rejects(capture(f.tab, f.options), /authorization_path_mismatch/);
  assert.equal(f.tab.calls, 0);
});

test('one awaited capture retains exact return and starts receipt before helper', async t => {
  const f = await fixture(t);
  const calls = [];
  const capture = f.module.createCaptureForVerdict({ runCommand: async (_request, _path, command) => {
    calls.push(command);
    assert.equal(command, 'check-capture');
    await assert.rejects(readFile(f.receipt), { code: 'ENOENT' });
    return { exit_code: 0, result: { status: 'eligible' } };
  } });
  const result = await capture(f.tab, { requestPath: f.requestPath, runAfterCapture: false });
  assert.equal(result.status, 'capture_complete');
  assert.equal(f.tab.calls, 1);
  const receipt = JSON.parse(await readFile(f.receipt, 'utf8'));
  assert.equal(receipt.status, 'complete');
  assert.equal(receipt.terminal, true);
  assert.deepEqual(receipt.returned, result.returned);
  assert.equal(receipt.request_sha256, hash(await readFile(f.requestPath)));
  assert.equal(receipt.bundle_sha256, hash(await readFile(receipt.returned.bundlePath)));
  assert.deepEqual(calls, ['check-capture']);
});

test('fresh eligibility failure prevents receipt creation and browser input', async t => {
  const f = await fixture(t);
  const capture = f.module.createCaptureForVerdict({ runCommand: async () => ({
    exit_code: 2, result: { status: 'blocked' },
  }) });
  await assert.rejects(capture(f.tab, { requestPath: f.requestPath }), /eligibility_blocked/);
  assert.equal(f.tab.calls, 0);
  await assert.rejects(readFile(f.receipt), { code: 'ENOENT' });
});

test('helper rejection is terminal, redacted and never automatically retried', async t => {
  const f = await fixture(t, 'failure');
  const capture = f.module.createCaptureForVerdict({ runCommand: async () => ({
    exit_code: 0, result: { status: 'eligible' },
  }) });
  const result = await capture(f.tab, { requestPath: f.requestPath, runAfterCapture: false });
  assert.equal(result.status, 'blocked');
  assert.equal(f.tab.calls, 1);
  const text = await readFile(f.receipt, 'utf8');
  assert.equal(JSON.parse(text).terminal, true);
  assert.equal(text.includes('TOP_SECRET'), false);
  assert.equal(JSON.stringify(result).includes('TOP_SECRET'), false);
});

test('an existing started receipt prevents a second capture', async t => {
  const f = await fixture(t);
  await writeFile(f.receipt, JSON.stringify({ status: 'started' }));
  const capture = f.module.createCaptureForVerdict({ runCommand: async () => ({
    exit_code: 0, result: { status: 'eligible' },
  }) });
  await assert.rejects(capture(f.tab, { requestPath: f.requestPath }), { code: 'EEXIST' });
  assert.equal(f.tab.calls, 0);
  assert.deepEqual(JSON.parse(await readFile(f.receipt, 'utf8')), { status: 'started' });
});

test('consumer runs only after persisted successful capture and is awaited to terminal close', async t => {
  const f = await fixture(t);
  const calls = [];
  const capture = f.module.createCaptureForVerdict({ runCommand: async (_request, _path, command) => {
    calls.push(command);
    if (command === 'check-capture') return { exit_code: 0, result: { status: 'eligible' } };
    assert.equal(JSON.parse(await readFile(f.receipt, 'utf8')).status, 'complete');
    assert.equal(JSON.parse(await readFile(path.join(f.directory, 'consumer_launch_receipt.json'), 'utf8')).status, 'started');
    const reportPath = path.join(f.directory, 'report.md');
    await writeFile(reportPath, 'Isolated validated report');
    return { exit_code: 0, stdout_sha256: 'a'.repeat(64), stderr_sha256: 'b'.repeat(64),
      result: { status: 'validated', report_path: reportPath, report_sha256: hash(await readFile(reportPath)),
        as_of_utc: new Date().toISOString(), oldest_source_age_seconds: 2,
        training_eligible: false, observational_only: true, private_events: 'PRIVATE EVENTS NOT ATTACHED TO SCANNER',
        verdicts: [{ symbol: 'ONUSDT', strategy_id: '100', verdict: 'CONTINUE', reasons: [] }] } };
  } });
  const result = await capture(f.tab, { requestPath: f.requestPath });
  assert.deepEqual(calls, ['check-capture', 'run']);
  assert.equal(result.status, 'validated');
  assert.equal(result.verdicts[0].strategy_id, '100');
  const consumer = JSON.parse(await readFile(result.consumer_receipt_path, 'utf8'));
  assert.equal(consumer.terminal, true);
  assert.equal(consumer.exit_code, 0);
});

test('uncertain consumer dispatch preserves unknown without replaying capture', async t => {
  const f = await fixture(t);
  const capture = f.module.createCaptureForVerdict({ runCommand: async (_request, _path, command) => {
    if (command === 'check-capture') return { exit_code: 0, result: { status: 'eligible' } };
    throw Error('TOP_SECRET_CHILD_ERROR');
  } });
  const result = await capture(f.tab, { requestPath: f.requestPath });
  const consumer = JSON.parse(await readFile(result.consumer_receipt_path, 'utf8'));
  assert.equal(consumer.status, 'unknown');
  assert.equal(consumer.terminal, false);
  assert.equal(f.tab.calls, 1);
  assert.equal(JSON.stringify(consumer).includes('TOP_SECRET'), false);
});

test('zero child exit with invalid result cannot publish success', async t => {
  const f = await fixture(t);
  const capture = f.module.createCaptureForVerdict({ runCommand: async (_request, _path, command) => ({
    exit_code: 0, result: command === 'check-capture' ? { status: 'eligible' } : { status: 'unverified' },
  }) });
  const result = await capture(f.tab, { requestPath: f.requestPath });
  assert.equal(result.status, 'blocked');
  const consumer = JSON.parse(await readFile(result.consumer_receipt_path, 'utf8'));
  assert.equal(consumer.failure_code, 'consumer_output_contract_invalid');
  assert.equal(consumer.terminal, true);
});

for (const mode of ['null_failure', 'unsafe_code']) {
  test(`unexpected ${mode} remains a redacted terminal rejection`, async t => {
    const f = await fixture(t, mode);
    const capture = f.module.createCaptureForVerdict({ runCommand: async () => ({
      exit_code: 0, result: { status: 'eligible' },
    }) });
    const result = await capture(f.tab, { requestPath: f.requestPath, runAfterCapture: false });
    assert.equal(result.failure_code, 'capture_helper_rejected');
    assert.equal((await readFile(f.receipt, 'utf8')).includes('TOP_SECRET'), false);
  });
}

test('terminal capture rejection awaits close and returns its verified blocked report', async t => {
  const f = await fixture(t, 'failure');
  const calls = [];
  const capture = f.module.createCaptureForVerdict({ runCommand: async (_request, _path, command) => {
    calls.push(command);
    if (command === 'check-capture') return { exit_code: 0, result: { status: 'eligible' } };
    assert.equal(command, 'close');
    const captureReceipt = JSON.parse(await readFile(f.receipt, 'utf8'));
    assert.equal(captureReceipt.terminal, true);
    assert.equal(captureReceipt.status, 'blocked');
    const reportPath = path.join(f.directory, 'report.md');
    await writeFile(reportPath, 'Blocked capture report');
    return { exit_code: 2, result: { status: 'blocked', error_code: 'closed_without_evaluation',
      verdicts: [], training_eligible: false, observational_only: true,
      report_path: reportPath, report_sha256: hash(await readFile(reportPath)) } };
  } });
  const result = await capture(f.tab, { requestPath: f.requestPath });
  assert.deepEqual(calls, ['check-capture', 'close']);
  assert.equal(result.status, 'blocked');
  assert.equal(result.error_code, 'closed_without_evaluation');
  assert.equal(result.capture_failure_code, 'capture_helper_rejected');
  assert.equal(result.report_sha256, hash(await readFile(result.report_path)));
  const launch = JSON.parse(await readFile(result.consumer_receipt_path, 'utf8'));
  assert.equal(launch.command, 'close');
  assert.equal(launch.exit_code, 2);
  assert.equal(launch.terminal, true);
});

test('signalled consumer never publishes a validated result', async t => {
  const f = await fixture(t);
  const capture = f.module.createCaptureForVerdict({ runCommand: async (_request, _path, command) => {
    if (command === 'check-capture') return { exit_code: 0, result: { status: 'eligible' } };
    return { exit_code: null, signal: 'SIGTERM', result: { status: 'validated' } };
  } });
  const result = await capture(f.tab, { requestPath: f.requestPath });
  assert.equal(result.status, 'blocked');
  assert.equal(result.verdicts, undefined);
  const launch = JSON.parse(await readFile(result.consumer_receipt_path, 'utf8'));
  assert.equal(launch.exit_code, null);
  assert.equal(launch.signal, 'SIGTERM');
  assert.equal(launch.terminal, true);
});

for (const scenario of ['already_stale', 'future_as_of', 'expires_during_receipt', 'elapsed_age_current']) {
  test(`publication freshness includes elapsed delivery time for ${scenario}`, async t => {
    const f = await fixture(t);
    const epoch = Date.parse('2026-11-04T22:00:00Z');
    let clockCalls = 0;
    const clock = () => {
      clockCalls += 1;
      return scenario === 'expires_during_receipt' && clockCalls > 1 ? epoch + 2000 : epoch;
    };
    const capture = f.module.createCaptureForVerdict({ clock,
      runCommand: async (_request, _path, command) => {
        if (command === 'check-capture') return { exit_code: 0, result: { status: 'eligible' } };
        const reportPath = path.join(f.directory, 'report.md');
        await writeFile(reportPath, 'Historical evidence remains immutable');
        const asOf = scenario === 'already_stale' ? epoch - 10000
          : scenario === 'future_as_of' ? epoch + 6000
            : scenario === 'elapsed_age_current' ? epoch - 1000 : epoch;
        return { exit_code: 0, result: { status: 'validated', report_path: reportPath,
          report_sha256: hash(await readFile(reportPath)), as_of_utc: new Date(asOf).toISOString(),
          oldest_source_age_seconds: scenario === 'already_stale' ? 895 : 899,
          training_eligible: false, observational_only: true, private_events: 'PRIVATE EVENTS NOT ATTACHED TO SCANNER',
          verdicts: [{ symbol: 'ONUSDT', strategy_id: '100', verdict: 'CONTINUE', reasons: [] }] } };
      } });
    const result = await capture(f.tab, { requestPath: f.requestPath });
    if (scenario === 'elapsed_age_current') {
      assert.equal(result.status, 'validated');
      assert.equal(result.oldest_source_age_seconds, 899);
      assert.equal(result.publication_source_age_seconds, 900);
      assert.equal(result.publication_checked_at_utc, new Date(epoch).toISOString());
    } else {
      assert.equal(result.status, 'blocked');
      assert.equal(result.error_code, 'consumer_publication_stale_or_future');
      assert.deepEqual(result.verdicts, []);
      assert.equal(await readFile(result.historical_report_path, 'utf8'), 'Historical evidence remains immutable');
      const launch = JSON.parse(await readFile(result.consumer_receipt_path, 'utf8'));
      assert.equal(launch.status, 'blocked');
      assert.equal(launch.terminal, true);
    }
    assert.equal(clockCalls, scenario === 'already_stale' || scenario === 'future_as_of' ? 1 : 2);
  });
}

for (const mutation of ['helper_hash', 'receipt_path', 'browser', 'budget']) {
  test(`invalid ${mutation} blocks before process or browser dispatch`, async t => {
    const f = await fixture(t);
    if (mutation === 'helper_hash') f.request.helper_sha256 = '0'.repeat(64);
    if (mutation === 'receipt_path') f.request.receipt_path = path.join(f.root, 'escaped.json');
    if (mutation === 'browser') f.request.browser_family = 'unknown';
    if (mutation === 'budget') f.request.acquisition_budget_ms = 900000;
    await writeFile(f.requestPath, JSON.stringify(f.request));
    const capture = f.module.createCaptureForVerdict({ runCommand: async () => assert.fail('no process dispatch') });
    await assert.rejects(capture(f.tab, { requestPath: f.requestPath }));
    assert.equal(f.tab.calls, 0);
  });
}

test('successful async canonicalization never invokes native fallback', async () => {
  const calls = [];
  const result = await canonicalPath('input', {
    asyncRealpath: async value => { calls.push(value); return 'os-resolved'; },
    nativeRealpath: () => assert.fail('native fallback must not run'),
    hostPlatform: () => 'win32',
  });
  assert.equal(result, 'os-resolved');
  assert.deepEqual(calls, ['input']);
});

test('Windows async EPERM resolves the same input through native realpath', async () => {
  const failure = Object.assign(new Error('isolated'), { code: 'EPERM' });
  const result = await canonicalPath('exact-input', {
    asyncRealpath: async () => { throw failure; },
    nativeRealpath: value => { assert.equal(value, 'exact-input'); return 'native-os-resolved'; },
    hostPlatform: () => 'win32',
  });
  assert.equal(result, 'native-os-resolved');
});

for (const [host, code] of [['linux', 'EPERM'], ['darwin', 'EPERM'], ['win32', 'EACCES'], ['win32', 'ENOENT']]) {
  test(`${host} ${code} retains its original rejection without native fallback`, async () => {
    const failure = Object.assign(new Error('isolated'), { code });
    await assert.rejects(canonicalPath('input', {
      asyncRealpath: async () => { throw failure; },
      nativeRealpath: () => assert.fail('fallback must not run'),
      hostPlatform: () => host,
    }), error => error === failure);
  });
}

test('native fallback failure remains a rejection', async () => {
  const nativeFailure = Object.assign(new Error('isolated native denial'), { code: 'EPERM' });
  await assert.rejects(canonicalPath('input', {
    asyncRealpath: async () => { throw Object.assign(new Error('async'), { code: 'EPERM' }); },
    nativeRealpath: () => { throw nativeFailure; },
    hostPlatform: () => 'win32',
  }), error => error === nativeFailure);
});

test('Windows fallback preserves started receipt, exact result and byte hashes', {
  skip: os.platform() !== 'win32',
}, async t => {
  const f = await fixture(t, 'success', true);
  const capture = f.module.createCaptureForVerdict({ runCommand: async () => ({
    exit_code: 0, result: { status: 'eligible' },
  }) });
  const result = await capture(f.tab, { requestPath: f.requestPath, runAfterCapture: false });
  const receipt = JSON.parse(await readFile(f.receipt, 'utf8'));
  assert.equal(result.status, 'capture_complete');
  assert.equal(f.tab.calls, 1);
  assert.deepEqual(receipt.returned, result.returned);
  assert.equal(receipt.terminal, true);
  assert.equal(receipt.request_sha256, hash(await readFile(f.requestPath)));
  assert.equal(receipt.bundle_sha256, hash(await readFile(receipt.returned.bundlePath)));
});

test('Windows fallback rejects a request directory junction escaping the workspace', {
  skip: os.platform() !== 'win32',
}, async t => {
  const f = await fixture(t, 'success', true);
  const outside = await mkdtemp(path.join(os.tmpdir(), 'neutralgrid-verdict-junction-target-'));
  t.after(() => rm(outside, { recursive: true, force: true }));
  const externalRun = path.join(outside, 'external-run');
  await rename(f.directory, externalRun);
  await symlink(externalRun, f.directory, 'junction');
  const capture = f.module.createCaptureForVerdict({ runCommand: async () => assert.fail('no process dispatch') });
  await assert.rejects(capture(f.tab, { requestPath: f.requestPath }), /request_path_escaped/);
  assert.equal(f.tab.calls, 0);
  await assert.rejects(readFile(path.join(externalRun, 'capture_receipt.json')), { code: 'ENOENT' });
});
