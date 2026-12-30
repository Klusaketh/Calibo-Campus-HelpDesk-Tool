"use strict";
// Model constants and routing patterns are local files, so no API key is needed.
const words = new Map(MODEL.words.map((word, i) => [word, i]));
// Offline inference uses the exported network in the same label order as Keras.
function tokens(text) {
  return text.replace(/[A-Z]/g, c => c.toLowerCase())
             .replace(/[\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e]/g, "")
             .match(/\S+/g) || [];
}
function dense(input, matrix, bias) {
  const result = bias.slice();
  for (let i = 0; i < input.length; i++) {
    const row = matrix[i];
    for (let j = 0; j < result.length; j++) result[j] += input[i] * row[j];
  }
  return result;
}
function gru(text) {
  const [embedding, kernel, recurrent, bias, output, intercept] = MODEL.weights;
  const size = recurrent.length, state = Array(size).fill(0);
  const ids = tokens(text).slice(0, MODEL.length).map(word => words.get(word) ?? 1);
  for (const id of ids) {
    const x = dense(embedding[id], kernel, bias[0]);
    const h = dense(state, recurrent, bias[1]);
    // Update and reset gates, then the candidate state. Padding is masked.
    for (let j = 0; j < size; j++) {
      const z = 1 / (1 + Math.exp(-x[j] - h[j]));
      const r = 1 / (1 + Math.exp(-x[j+size] - h[j+size]));
      const candidate = Math.tanh(x[j+2*size] + r*h[j+2*size]);
      state[j] = z*state[j] + (1-z)*candidate;
    }
  }
  return [dense(state, output, intercept), ids.some(id => id > 1)];
}
function linear(text) {
  const freq = new Map();
  for (const word of text.toLowerCase().match(/[a-z0-9]+/g) || []) {
    const i = words.get(word);
    if (i !== undefined) freq.set(i, (freq.get(i) || 0) + 1);
  }
  const active = [...freq].map(([i,n]) => [i, (1+Math.log(n))*MODEL.idf[i]]);
  const norm = Math.hypot(...active.map(pair => pair[1])) || 1;
  return [MODEL.coef.map((row,j) => active.reduce((s,[i,v]) => s+row[i]*v/norm, MODEL.intercept[j])), freq.size > 0];
}
function matches(pattern, text) {
  return new RegExp("\\b(?:" + pattern + ")\\b").test(text);
}
function maintenanceType(text) {
  text = text.replace(new RegExp("\\b(?:" + RULES.maintenance.location + ")\\b", "g"), "lab");
  const hit = key => matches(RULES.maintenance[key], text);
  if (hit("devicePart") && !hit("fixtures")) return "";
  if (hit("obvious") || ((hit("fixtures") || hit("generic")) && hit("fault"))) {
    return hit("otherIssue") ? "mixedRepair" : "facilities";
  }
  return "";
}
function identify(message) {
  const text = message.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
  if (!/[a-z]/.test(text)) return ["unclear", []];
  const repair = maintenanceType(text);
  if (repair) return [repair, []];
  const formIssue = matches(RULES.formProblem, text);
  if (matches(RULES.feedback,text) && !formIssue &&
      (matches(RULES.offering,text) || !matches(RULES.work,text))) return ["feedback", []];
  if (matches(RULES.admin,text) && !matches("python library|library package|install a library|library error",text))
    return ["outside", []];
  let topics = Object.keys(RULES.topics).filter(k => matches(RULES.topics[k],text));
  if (formIssue && !topics.includes("Technical")) topics.push("Technical");
  if (topics.includes("Assessment") && matches(RULES.examTime,text) &&
      !matches("grades?|marks?|scores?|results?|deadline|submissions?|due|answers?|retake|attempts?",text)) {
    topics = topics.filter(k => k !== "Assessment");
    if (!topics.includes("Schedule")) topics.push("Schedule");
  }
  if (topics.includes("Schedule") && (topics.includes("Assessment") || topics.includes("Attendance")) &&
      !matches("timetables?|schedule|reschedule|time table|venue|what time|class timing|room number",text)) {
    topics = topics.filter(k => k !== "Schedule");
  }
  if (!topics.length) topics = Object.keys(RULES.support).filter(k => matches(RULES.support[k],text));
  if (!topics.length) return ["unclear", []];
  return [topics.length > 1 ? "mixed" : "", topics];
}
function predict(text) {
  if (!text.trim()) return {error:"Please enter a student message first."};
  let [reason,topics] = identify(text);
  if (reason === "facilities") {
    return {category:"Facilities", probabilities:[], reason,
            route:RULES.maintenance.team, topics:["Facilities"]};
  }
  if (!topics.length) return {category:null, probabilities:[], topics, reason, route:"Manual review"};
  const [logits,known] = MODEL.kind === "GRU" ? gru(text) : linear(text);
  const top = Math.max(...logits);
  const weights = logits.map(x => Math.exp(x-top));
  const total = weights.reduce((a,b) => a+b, 0);
  const probabilities = weights.map(w => w/total);
  const category = MODEL.labels[logits.indexOf(top)];
  if (!reason && tokens(text).length > 40) reason = "long";
  if (!reason) {
    if (topics[0] !== category) reason = "conflict";
    else if (!known || Math.max(...probabilities) < MODEL.threshold) reason = "low";
  }
  return {category,known,probabilities,topics,reason,route:reason ? "Manual review" : MODEL.teams[category]};
}
