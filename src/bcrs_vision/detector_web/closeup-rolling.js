"use strict";

// Average the close-up classifier over roughly the last 2 seconds of analysed
// frames. Only plastic bottle or metal can is ever shown, and only when its
// mean calibrated probability reaches the threshold; "other" never becomes a type.
function closeupReadout(history, nowMs, windowMs = 2000, threshold = 0.8) {
  const kept = history.filter(o => nowMs - o.at <= windowMs);
  let label = null, confidence = null;
  if (kept.length) {
    const mean = type => kept.reduce((sum, o) => sum + (o.probabilities[type] || 0), 0) / kept.length;
    for (const type of ["plastic_bottle", "metal_can"]) {
      const value = mean(type);
      if (value >= threshold && (confidence === null || value > confidence)) { label = type; confidence = value; }
    }
  }
  return {history: kept, label, confidence};
}

function rollingCloseupType(history, observation, nowMs, windowMs = 2000, threshold = 0.8) {
  return closeupReadout([...history, observation], nowMs, windowMs, threshold);
}

if (typeof module !== "undefined") module.exports = {rollingCloseupType, closeupReadout};
