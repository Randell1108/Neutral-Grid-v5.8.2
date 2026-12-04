import test from 'node:test';
import assert from 'node:assert/strict';
import { adaptCaptureTab } from '../scripts/capture_recurring_drawers.mjs';

const directMethods = ['click', 'drag', 'scroll', 'getScreenshot', 'getAXState'];
const axMethods = ['click', 'drag', 'scroll', 'get'];

class PrivateAX {
  #events;
  #results;

  constructor(events, results) {
    this.#events = events;
    this.#results = results;
    Object.freeze(this);
  }

  click(...args) {
    this.#events.push({method: 'click', args});
    return this.#results.click;
  }

  drag(...args) {
    this.#events.push({method: 'drag', args});
    return this.#results.drag;
  }

  scroll(...args) {
    this.#events.push({method: 'scroll', args});
    return this.#results.scroll;
  }

  get(...args) {
    this.#events.push({method: 'get', args});
    return this.#results[args[0]];
  }
}

class PrivateTab {
  #events;
  #url;

  constructor(events, ax, playwright, url) {
    this.#events = events;
    this.#url = url;
    this.ax = ax;
    this.playwright = playwright;
    Object.freeze(this);
  }

  url() {
    this.#events.push({method: 'url', args: []});
    return this.#url;
  }
}

test('complete legacy capture inputs preserve the original tab', () => {
  const events = [];
  const tab = Object.freeze({
    ...Object.fromEntries(directMethods.map(name => [name, () => events.push(name)])),
    ax: Object.freeze({get: () => events.push('partial-ax')}),
    playwright: Object.freeze({}),
    url: () => events.push('url'),
  });

  assert.equal(adaptCaptureTab(tab), tab);
  assert.deepEqual(events, []);
});

test('modern AX adapter preserves private receivers, arguments and returned objects', async () => {
  const events = [];
  const results = Object.fromEntries(['click', 'drag', 'scroll', 'screenshot', 'state']
    .map(name => [name, Object.freeze({name})]));
  const playwright = Object.freeze({marker: 'unchanged-playwright'});
  const url = Object.freeze({marker: 'original-url-result'});
  const ax = new PrivateAX(events, results);
  const tab = new PrivateTab(events, ax, playwright, url);
  const adapted = adaptCaptureTab(tab);
  const point = Object.freeze([12, 34]);
  const from = Object.freeze([20, 30]);
  const to = Object.freeze([40, 50]);

  assert.equal(adapted.playwright, playwright);
  assert.deepEqual(events, [], 'adaptation must perform no browser action');
  assert.equal(await adapted.url(), url);
  assert.equal(await adapted.click(point), results.click);
  assert.equal(await adapted.drag(from, to), results.drag);
  assert.equal(await adapted.scroll(point, 'down', 0.75), results.scroll);
  assert.equal(await adapted.getScreenshot({emit: false}), results.screenshot);
  assert.equal(await adapted.getAXState(), results.state);
  assert.deepEqual(events, [
    {method: 'url', args: []},
    {method: 'click', args: [point]},
    {method: 'drag', args: [from, to]},
    {method: 'scroll', args: [point, 'down', 0.75]},
    {method: 'get', args: ['screenshot']},
    {method: 'get', args: ['state']},
  ]);
  assert.equal(events[1].args[0], point);
  assert.equal(events[2].args[0], from);
  assert.equal(events[2].args[1], to);
  assert.equal(events[3].args[0], point);
  assert.equal(tab.ax, ax);
  assert.equal(tab.playwright, playwright);
  assert.deepEqual(Object.keys(tab), ['ax', 'playwright']);
});

test('AX screenshot observations preserve caller input order without display calls', async () => {
  const events = [];
  const tab = new PrivateTab(events, new PrivateAX(events, {}), Object.freeze({}), 'https://example.invalid');
  const adapted = adaptCaptureTab(tab);
  const point = [100, 200];

  await adapted.getScreenshot({emit: false});
  await adapted.scroll(point, 'up', 0.5);
  await adapted.getScreenshot({emit: false});
  await adapted.getAXState();
  await adapted.click(point);
  await adapted.getScreenshot({emit: false});

  assert.deepEqual(events, [
    {method: 'get', args: ['screenshot']},
    {method: 'scroll', args: [point, 'up', 0.5]},
    {method: 'get', args: ['screenshot']},
    {method: 'get', args: ['state']},
    {method: 'click', args: [point]},
    {method: 'get', args: ['screenshot']},
  ]);
});

test('modern adapter forwards original promises without wrapping them', async () => {
  const events = [];
  const results = Object.fromEntries(['click', 'drag', 'scroll', 'screenshot', 'state']
    .map(name => [name, Promise.resolve(name)]));
  const url = Promise.resolve('https://example.invalid');
  const adapted = adaptCaptureTab(new PrivateTab(events, new PrivateAX(events, results), {}, url));

  assert.equal(adapted.url(), url);
  assert.equal(adapted.click([1, 2]), results.click);
  assert.equal(adapted.drag([1, 2], [3, 4]), results.drag);
  assert.equal(adapted.scroll([1, 2], 'down', 1), results.scroll);
  assert.equal(adapted.getScreenshot({emit: false}), results.screenshot);
  assert.equal(adapted.getAXState(), results.state);
  await Promise.all([url, ...Object.values(results)]);
});

test('screenshot options fail closed before AX dispatch and default to observation only', () => {
  const events = [];
  const adapted = adaptCaptureTab(new PrivateTab(events, new PrivateAX(events, {}), {}, 'https://example.invalid'));

  for (const options of [{emit: true}, {}, null, {emit: false, format: 'png'}]) {
    assert.throws(() => adapted.getScreenshot(options));
  }
  assert.deepEqual(events, []);
  adapted.getScreenshot();
  assert.deepEqual(events, [{method: 'get', args: ['screenshot']}]);
});

test('partial AX interfaces fail before any browser effect', () => {
  for (const missing of axMethods) {
    const effects = [];
    const ax = Object.fromEntries(axMethods.map(name => [name, () => effects.push(name)]));
    delete ax[missing];
    const tab = Object.freeze({
      ax: Object.freeze(ax),
      playwright: Object.freeze({}),
      url: () => effects.push('url'),
      click: () => effects.push('partial-legacy-click'),
    });

    assert.throws(() => adaptCaptureTab(tab), undefined, missing);
    assert.deepEqual(effects, []);
  }
  for (const tab of [null, undefined, {}, {ax: {}}, {ax: {click: true, drag() {}, scroll() {}, get() {}}}]) {
    assert.throws(() => adaptCaptureTab(tab));
  }
});

test('adapter propagates exact AX errors once without retrying', async () => {
  const calls = [];
  const errors = Object.fromEntries(axMethods.map(name => [name, new Error(`failed ${name}`)]));
  const ax = Object.freeze(Object.fromEntries(axMethods.map(name => [name, (...args) => {
    calls.push({name, args});
    return Promise.reject(errors[name]);
  }])));
  const adapted = adaptCaptureTab(Object.freeze({ax, playwright: Object.freeze({}), url() {}}));
  const operations = [
    ['click', () => adapted.click([1, 2])],
    ['drag', () => adapted.drag([1, 2], [3, 4])],
    ['scroll', () => adapted.scroll([1, 2], 'down', 1)],
    ['get', () => adapted.getScreenshot({emit: false})],
    ['get', () => adapted.getAXState()],
  ];

  for (const [name, operation] of operations) {
    const previousCalls = calls.length;
    await assert.rejects(operation, error => error === errors[name]);
    assert.equal(calls.length, previousCalls + 1);
  }
});

test('adapter propagates synchronous failures without retrying or falling back', async () => {
  const expected = new Error('input dispatch failed');
  const calls = [];
  const tab = Object.freeze({
    ax: Object.freeze({
      click() { calls.push('ax-click'); throw expected; },
      drag() {}, scroll() {}, get() {},
    }),
    playwright: Object.freeze({}),
    url() {},
    click() { calls.push('legacy-click'); },
  });

  const adapted = adaptCaptureTab(tab);
  await assert.rejects(async () => adapted.click([1, 2]), error => error === expected);
  assert.deepEqual(calls, ['ax-click']);
});
