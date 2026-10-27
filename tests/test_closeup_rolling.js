const assert = require("node:assert/strict");
const {test} = require("node:test");
const {rollingCloseupType} = require("../src/bcrs_vision/detector_web/closeup-rolling.js");

const can = p => ({plastic_bottle: (1 - p) / 2, metal_can: p, other: (1 - p) / 2});
const feed = samples => {
  let state = {history: []};
  for (const [at, probabilities] of samples) state = rollingCloseupType(state.history, {probabilities, at}, at);
  return state;
};

test("three 0.9 can samples show Metal can at 0.9", () => {
  const state = feed([[0, can(.9)], [150, can(.9)], [300, can(.9)]]);
  assert.equal(state.label, "metal_can");
  assert.ok(Math.abs(state.confidence - .9) < 1e-9);
});

test("samples older than the 2 second window are dropped", () => {
  const bottle = {plastic_bottle: .95, metal_can: .03, other: .02};
  const state = feed([[0, can(.95)], [100, can(.95)], [2500, bottle]]);
  assert.equal(state.history.length, 1);
  assert.equal(state.label, "plastic_bottle");
});

test("frames where other wins never show a type", () => {
  const other = {plastic_bottle: .03, metal_can: .02, other: .95};
  const state = feed([[0, other], [100, other], [200, other]]);
  assert.equal(state.label, null);
  assert.equal(state.confidence, null);
});

test("a mean below 0.8 shows no type", () => {
  assert.equal(feed([[0, can(.85)], [100, can(.7)]]).label, null);
});

// Shared fixture with tests/test_closeup_type.py::test_python_and_js_rolling_agree
test("shared fixture mean matches the Python helper", () => {
  const state = feed([[0, can(.9)], [500, can(.8)], [1000, can(.7)], [3000, can(.95)], [3500, can(.85)]]);
  assert.ok(Math.abs(state.history.reduce((s, o) => s + o.probabilities.metal_can, 0) / state.history.length - .9) < 1e-9);
});

const {closeupReadout} = require("../src/bcrs_vision/detector_web/closeup-rolling.js");

test("readout clears 2 seconds after the last sample even with no new result", () => {
  const state = feed([[0, can(.9)], [100, can(.9)]]);
  assert.equal(closeupReadout(state.history, 1000).label, "metal_can");
  const later = closeupReadout(state.history, 2500);
  assert.equal(later.label, null);
  assert.equal(later.history.length, 0);
});
