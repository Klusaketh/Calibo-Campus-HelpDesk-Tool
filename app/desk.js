"use strict";
const $ = id => document.getElementById(id);
const query = $("query");
const buttons = Array.from(document.querySelectorAll(".examples button"));
const examples = [...MODEL.examples, "I’d like to give feedback about our training sessions."];
const embedded = window.parent !== window && new URLSearchParams(location.search).has("streamlitUrl");
// The component frame resizes to its contents. Use the actual browser height
// to keep laptop spacing independent of the frame's initial height.
function setDensity() {
  let height = window.innerHeight;
  if (embedded) {
    try { height = window.parent.innerHeight; } catch { height = 820; }
  }
  document.documentElement.classList.toggle("laptop", height<=780);
  document.documentElement.classList.toggle("short", height<=690);
}
window.addEventListener("resize",setDensity);
if (embedded) {
  try { window.parent.addEventListener("resize",setDensity); } catch { /* isolated frame */ }
}
setDensity();
const recent = [];
const teamNotes = {
  Assessment: "Include the assignment or quiz name and any deadline. This team handles extensions, grading questions and quiz attempts.",
  Attendance: "Include the class date and session time so the coordinator can check the attendance record or leave request.",
  Schedule: "Include the course and batch so the coordinator can confirm the correct time, room or session link.",
  Technical: "Include the app name and any error message. Never include your password or a one-time code."
};
const special = {
  facilities: ["Facilities", "Include the building, room number and the location of the faulty equipment. Describe what happened so the maintenance team can find it."],
  mixedRepair: ["Multiple issues", "This message mentions a building repair and another support topic. Separate the requests so Facilities & Maintenance can handle the repair."],
  feedback: ["General feedback", "A coordinator can direct your comments. Mention the course or service and what you’d like to improve."],
  unclear: ["More detail needed", "We couldn’t identify the issue. Mention the class, assignment or app and describe what happened."],
  outside: ["Other campus request", "This request may need a different campus service. Ask a coordinator to check it before choosing a team."]
};
let pending = null, timer = null, copyTimer = null, current = null, serial = 0;
if (/Mac|iPhone|iPad/.test(navigator.platform)) $("key").textContent = "⌘";
$("modelName").textContent = MODEL.kind === "GRU" ? "GRU, 32 units" : MODEL.kind;

// The Streamlit host responds with an ID. Ignore a late response after edits.
function send(type, data={}) {
  if (embedded) window.parent.postMessage({isStreamlitMessage:true,type:"streamlit:"+type,...data},location.origin);
}
if (embedded) {
  window.addEventListener("message", e => {
    if (e.source !== window.parent || e.origin !== location.origin || e.data?.type !== "streamlit:render") return;
    const answer = e.data.args?.answer;
    if (answer && answer.id === pending) showResult(answer);
  });
  send("componentReady", {apiVersion:1});
  new ResizeObserver(() => send("setFrameHeight", {height:Math.ceil(document.body.getBoundingClientRect().height)+2})).observe(document.body);
}
function stopWait() {
  clearTimeout(timer);
  pending = null;
  $("submit").disabled = false;
  $("actionLabel").textContent = "Analyze Ticket";
}
function resetCopy() {
  clearTimeout(copyTimer);
  $("copyIcon").setAttribute("href","#copy");
  $("copyLabel").textContent = "Copy summary";
}
function reset() {
  stopWait();
  resetCopy();
  current = null;
  $("result").hidden = $("badge").hidden = $("error").hidden = true;
  $("empty").hidden = false;
  $("output").classList.remove("review");
  query.removeAttribute("aria-invalid");
  const count = tokens(query.value).length;
  $("count").textContent = count > 40 ? "The model scores the first 40 words" : count+" / 40 words";
  $("count").classList.toggle("warn",count > 40);
  buttons.forEach((b,i) => b.setAttribute("aria-pressed",String(query.value===examples[i])));
}
function warn(message) {
  reset();
  $("error").hidden = false;
  $("error").textContent = message;
  query.setAttribute("aria-invalid","true");
  query.focus();
}
function percent(p) {
  if (p>0 && p<.0005) return "<0.1%";
  if (p>=.9995 && p<1) return ">99.9%";
  return (p*100).toFixed(1)+"%";
}
function describe(answer) {
  const {reason,category,topics,probabilities}=answer;
  if (special[reason]) return special[reason];
  if (reason==="mixed") {
    const names=topics.map(t=>t.toLowerCase()).join(" and ");
    return ["Multiple issues","The model ranked "+category+" first ("+percent(Math.max(...probabilities))+"). This request covers "+names+". Review each issue separately."];
  }
  if (reason==="long") return ["Long request","The model reads only the first 40 words. Shorten the message or have a coordinator check the full request."];
  if (reason==="conflict") {
    return [topics[0]+" enquiry","The wording points to "+MODEL.teams[topics[0]]+". The model ranked "+category+" first ("+percent(Math.max(...probabilities))+"). Ask a coordinator to confirm."];
  }
  if (reason==="low") {
    return [category,answer.known ? "The highest model score is below 60%. Mention the specific issue or ask a coordinator to confirm the team." : "The model could not recognize the words. Add more detail or ask a coordinator to check the message."];
  }
  return [category,teamNotes[category]];
}
function addHistory(item) {
  const previous = recent.findIndex(e=>e.message===item.message);
  if (previous>=0) recent.splice(previous,1);
  recent.unshift(item);
  if (recent.length>10) recent.pop();
  $("countHistory").hidden=false;
  $("countHistory").textContent=recent.length;
}
function showResult(answer) {
  if (answer.error) return warn(answer.error);
  stopWait();
  resetCopy();
  const {category,probabilities,route,reason}=answer;
  const [title,note]=describe(answer);
  const scored=probabilities.length>0;
  const review=route==="Manual review";
  const rawPrediction = scored && (!reason || reason==="low");
  $("output").classList.toggle("review",review);
  $("badgeIcon").setAttribute("href",review?"#clock":"#check");
  $("status").textContent=review?"Review needed":"Team found";
  $("categoryLabel").textContent=rawPrediction?"Predicted category":"Request type";
  $("category").textContent=title;
  $("ring").hidden=!rawPrediction;
  $("details").hidden=!scored;
  $("editFeedback").hidden=scored;
  const maximum=scored?Math.max(...probabilities):0;
  $("score").textContent=rawPrediction?percent(maximum):"";
  $("ring").style.setProperty("--score",maximum*100+"%");
  $("team").textContent=route;
  $("routeIcon").setAttribute("href",review?"#mix":"#users");
  $("routeLabel").textContent=review?"Next step":"Suggested team";
  $("note").textContent=note;
  $("empty").hidden=true;
  $("result").hidden=$("badge").hidden=false;
  current={message:query.value.trim(),answer,title,note};
  addHistory(current);
  if (innerWidth<=825) $("output").scrollIntoView({block:"nearest",behavior:"instant"});
}
function analyze() {
  if (pending) return;
  const message=query.value.trim();
  if (!message) return warn("Please enter a student message first.");
  if (!/[\p{L}]/u.test(message)) return warn("Please describe the issue in words.");
  if (!embedded) return showResult(predict(message));
  const id=Date.now()+"-"+(++serial);
  pending=id;
  $("submit").disabled=true;
  $("actionLabel").textContent="Analyzing…";
  send("setComponentValue",{value:{message,id},dataType:"json"});
  // If the Streamlit connection drops, the same local model is still available.
  timer=setTimeout(()=>{if (pending===id) showResult(predict(message));},5000);
}
buttons.forEach((b,i)=>b.onclick=()=>{
  query.value=examples[i];
  reset();
  analyze();
});
query.oninput=reset;
query.addEventListener("keydown",e=>{
  if ((e.ctrlKey||e.metaKey) && e.key==="Enter") {
    e.preventDefault();
    if (!e.repeat) analyze();
  }
});
$("clear").onclick=()=>{query.value="";reset();query.focus();};
$("editFeedback").onclick=()=>{
  query.focus();
  query.setSelectionRange(query.value.length,query.value.length);
  query.scrollIntoView({block:"nearest"});
};
$("form").onsubmit=e=>{e.preventDefault();analyze();};

const sections={guideText:"How it works", scores:"All category scores", recent:"Recent tickets", manualCopy:"Copy summary"};
function openDialog(id) {
  for (const k of Object.keys(sections)) $(k).hidden=k!==id;
  $("dialogTitle").textContent=sections[id];
  $("dialog").showModal();
  $("dialog").scrollTop=0;
}
$("guide").onclick=()=>openDialog("guideText");
$("closeDialog").onclick=()=>$("dialog").close();
$("dialog").onclick=e=>{
  if (e.target!==$("dialog")) return;
  const r=$("dialog").getBoundingClientRect();
  if (e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom) $("dialog").close();
};
$("dialog").onclose=()=>{
  $("copyText").value="";
  $("historyList").replaceChildren();
  $("bars").replaceChildren();
};
$("details").onclick=()=>{
  if (!current) return;
  const {probabilities,reason}=current.answer;
  $("scoreInfo").textContent=reason?"These are the model’s original scores. The request still needs staff review.":"The highest score is the model’s prediction.";
  $("bars").replaceChildren();
  probabilities.map((p,i)=>[MODEL.labels[i],p]).sort((a,b)=>b[1]-a[1]).forEach(([name,p])=>{
    const line=document.createElement("div"),label=document.createElement("span"),value=document.createElement("b");
    line.className="line";label.textContent=name;value.textContent=percent(p);
    line.append(label,value);
    const track=document.createElement("div"),fill=document.createElement("div");
    track.className="track";fill.style.width=p*100+"%";track.append(fill);
    $("bars").append(line,track);
  });
  openDialog("scores");
};
function listHistory() {
  $("historyList").replaceChildren();
  $("historyNote").textContent=recent.length?"Select a ticket to reopen it. This list clears on refresh.":"No recent tickets. Analyze a message to see it here.";
  $("clearHistory").hidden=!recent.length;
  recent.forEach(item=>{
    const button=document.createElement("button"),summary=document.createElement("strong"),message=document.createElement("span");
    summary.textContent=item.title+" → "+item.answer.route;
    message.textContent=item.message;
    button.append(summary,message);
    button.onclick=()=>{
      $("dialog").close();
      query.value=item.message;
      reset();
      showResult(item.answer);
    };
    $("historyList").append(button);
  });
}
$("historyButton").onclick=()=>{listHistory();openDialog("recent");};
$("clearHistory").onclick=()=>{recent.length=0;$("countHistory").hidden=true;listHistory();};
$("copyResult").onclick=async()=>{
  if (!current) return;
  const item=current;
  const {answer,message,note,title}=item;
  const lines=["Campus Helpdesk AI",message,"","Request: "+title,"Next step: "+answer.route];
  if (answer.probabilities.length) lines.push("Model prediction: "+answer.category+" ("+percent(Math.max(...answer.probabilities))+")");
  const summary=[...lines,note].join("\n");
  try {
    await navigator.clipboard.writeText(summary);
    if (current!==item) return;
    resetCopy();
    $("copyLabel").textContent="Copied";
    $("copyIcon").setAttribute("href","#check");
    copyTimer=setTimeout(resetCopy,2200);
  } catch {
    if (current!==item) return;
    $("copyText").value=summary;
    openDialog("manualCopy");
    $("copyText").focus();
    $("copyText").select();
  }
};
reset();
