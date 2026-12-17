import {InkPad, thumbnail} from "./ink.js";

const $ = id => document.getElementById(id);
const tabs = document.querySelectorAll("[data-tab]");
const pen = $("penOnly");
const controls = document.querySelectorAll("header, aside, .current, .actions, .saved, #manual");
const drafts = new Map();
const selection = {};
const filters = {};
const pad = new InkPad($("pad"), updateControls, notify);
let lists, samples, current, busy = false, mode = "math", noticeTimer;

function notify(message, error = false) {
  clearTimeout(noticeTimer);
  $("notice").textContent = message;
  $("notice").classList.toggle("error", error);
  $("notice").hidden = false;
  noticeTimer = setTimeout(() => $("notice").hidden = true, error ? 5000 : 2000);
}

async function api(name, body) {
  const options = body ? {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
  } : {};
  let response;
  try { response = await fetch("/api/" + name, options); }
  catch { throw new Error("连接中断，请检查电脑端服务和 Wi-Fi，确认保存结果后再试"); }
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "请求失败，请重试");
  return result;
}

function mathGroup(ch) {
  if (/[α-ω]/u.test(ch)) return "希腊字母";
  if (/[0-9]/.test(ch)) return "数字";
  if (/[A-Z]/.test(ch)) return "大写字母";
  if (/[a-z]/.test(ch)) return "小写字母";
  if ("，。：；（）、“”".includes(ch)) return "中文标点";
  return "运算符与标点";
}

function repairItem(id, flagged = false) {
  return {id, label: "汉字补录", group: flagged ? "待复核" : "手动添加"};
}

function makeLists(inventory) {
  // Shared punctuation has an all-context count. Give it precedence over math-only counts.
  const merged = new Map();
  for (const row of [...inventory.math_symbols, ...inventory.punctuation]) {
    merged.set(row.id, {...row, group: mathGroup(row.id)});
  }
  const groups = ["希腊字母", "数字", "运算符与标点", "大写字母", "小写字母", "中文标点"];
  const math = groups.flatMap(group => {
    const rows = [...merged.values()].filter(row => row.group === group);
    if (["数字", "大写字母", "小写字母"].includes(group)) rows.sort((a, b) => a.id.localeCompare(b.id));
    return rows;
  });
  const refs = inventory.sdt_reference_hanzi.map(row => ({...row, group: row.structure}));
  const flagged = new Set(inventory.qa_flagged_hanzi);
  const repair = [...new Set([...flagged, ...Object.keys(samples.hanzi_override)])]
    .map(id => repairItem(id, flagged.has(id)));
  return {math, refs, repair};
}

function variants(item) {
  if (!item) return [];
  if (mode === "math") return samples.math_symbols[item.id] || [];
  const value = (mode === "refs" ? samples.sdt_refs : samples.hanzi_override)[item.id];
  return value ? [value] : [];
}

function goal() { return mode === "math" ? 3 : 1; }
function done(item) { return variants(item).length >= goal(); }
function visibleItems() {
  return filters[mode] ? lists[mode].filter(item => !done(item)) : lists[mode];
}

function updateControls() {
  const writing = pad.pointer !== null;
  // Block accidental palm taps without dimming the entire library on every pen stroke.
  for (const group of controls) group.inert = writing || busy;
  if (writing) return;
  const count = pad.strokes.length;
  pad.enabled = Boolean(current) && !busy && mode !== "photos";
  $("strokeCount").textContent = `${count} 笔`;
  for (const id of ["save", "advance", "undo", "clear"]) {
    $(id).disabled = !count || !pad.enabled;
  }
  $("shoot").disabled = $("choose").disabled = busy;
  $("prev").disabled = $("next").disabled = !current;
}

function updateCatalog(reveal) {
  $("listTitle").textContent = {math: "符号清单", refs: "SDT 风格参考字", repair: "补录清单"}[mode];
  const all = lists[mode];
  const total = all.length * goal();
  const collected = all.reduce((n, row) => n + Math.min(variants(row).length, goal()), 0);
  const unit = mode === "math" ? "项" : "字";
  $("progress").max = total || 1;
  $("progress").value = collected;
  $("progressText").textContent = `已完成 ${all.filter(done).length} / ${all.length} ${unit}`;
  $("total").textContent = mode === "math" ? `${collected} / ${total} 份` : `${Math.round(collected * 100 / (total || 1))}%`;
  const catalog = $("catalog");
  const oldScroll = catalog.scrollTop;
  catalog.replaceChildren();
  const groups = new Map();
  let selected;
  for (const item of visibleItems()) {
    if (!groups.has(item.group)) {
      const group = document.createElement("section");
      group.className = "group";
      const title = document.createElement("h3");
      title.textContent = item.group;
      const grid = document.createElement("div");
      grid.className = "glyphs";
      group.append(title, grid);
      groups.set(item.group, grid);
      catalog.append(group);
    }
    const button = document.createElement("button");
    button.textContent = item.id;
    const n = variants(item).length;
    button.className = done(item) ? "complete" : n ? "partial" : "";
    button.title = `${item.label} · ${n} / ${goal()} 份`;
    button.setAttribute("aria-label", `${item.id} ${button.title}`);
    if (item === current) {
      button.setAttribute("aria-current", "true");
      selected = button;
    }
    button.onclick = () => {
      select(item);
      if (getComputedStyle($("workspace")).flexDirection === "column") {
        $("writer").scrollIntoView({block: "start"});
      }
    };
    groups.get(item.group).append(button);
  }
  if (!groups.size) catalog.textContent = all.length ? "全部采集完成" : "暂无待复核汉字，可手动添加。";
  catalog.scrollTop = oldScroll;
  if (reveal && selected) {
    const rect = selected.getBoundingClientRect();
    const box = catalog.getBoundingClientRect();
    if (rect.top < box.top || rect.bottom > box.bottom) catalog.scrollTop += rect.top - box.top - 48;
  }
}

function updatePreviews() {
  const saved = variants(current);
  $("savedTitle").textContent = `已存样本  ${saved.length} / ${goal()}`;
  $("variants").replaceChildren();
  for (let i = 0; i < Math.max(goal(), saved.length); i++) {
    const thumb = document.createElement("div");
    thumb.className = "thumb";
    if (saved[i]) {
      thumb.append(thumbnail(saved[i].strokes));
      if (mode === "math") {
        const remove = document.createElement("button");
        remove.className = "remove";
        remove.setAttribute("aria-label", `删除第 ${i + 1} 份样本`);
        remove.innerHTML = '<svg aria-hidden="true"><use href="#cross"/></svg>';
        remove.onclick = () => deleteVariant(saved[i]);
        thumb.append(remove);
      }
    } else {
      thumb.classList.add("empty");
      thumb.textContent = i + 1;
    }
    $("variants").append(thumb);
  }
  $("hint").textContent = {
    math: done(current) ? "已达到 3 份目标" : "每个符号写 3 份",
    refs: "保存时生成 256 × 256 灰度图",
    repair: "保存后优先使用补录笔迹"
  }[mode];
}

function select(item, reveal = false) {
  current = item;
  selection[mode] = item;
  const key = mode + "/" + item?.id;
  if (!drafts.has(key)) drafts.set(key, {strokes: []});
  pad.draft = drafts.get(key);
  $("glyph").textContent = item?.id || "";
  $("label").textContent = !item ? "请先选择或输入一个汉字" :
    (mode === "refs" ? item.structure + "结构" : item.label);
  $("meta").textContent = !item ? "" : mode === "repair" ? item.group :
    `${mode === "math" ? item.group + " · " : ""}文中出现 ${item.count} 次`;
  const all = lists[mode];
  $("position").textContent = item ? `${all.indexOf(item) + 1} / ${all.length}` : "";
  $("manual").hidden = mode !== "repair";
  $("advance").hidden = mode === "repair";
  $("save").classList.toggle("primary", mode === "repair");
  $("save").textContent = mode === "repair" ? "保存补录" : "保存";
  $("guides").hidden = mode !== "math";
  $("rice").toggleAttribute("hidden", mode === "math");
  updateCatalog(reveal);
  updatePreviews();
  updateControls();
  pad.redraw();
}

function step(direction) {
  const all = lists[mode];
  const index = all.indexOf(current);
  for (let i = 1; i <= all.length; i++) {
    const candidate = all[(index + direction * i + all.length) % all.length];
    if (!filters[mode] || !done(candidate)) return select(candidate, true);
  }
  select(current);
}

async function run(action) {
  if (busy || pad.pointer !== null) return;
  busy = true;
  updateControls();
  try { await action(); }
  catch (error) { notify(error.message, true); }
  finally { busy = false; updateControls(); }
}

function switchTab(tab) {
  if (!lists || busy || pad.pointer !== null) return;
  mode = tab;
  tabs.forEach(btn => btn.setAttribute("aria-pressed", String(btn.dataset.tab === tab)));
  $("workspace").hidden = mode === "photos";
  $("photos").hidden = mode !== "photos";
  pen.parentElement.hidden = mode === "photos";
  if (mode === "photos") return run(loadGallery);
  $("unfinished").checked = Boolean(filters[mode]);
  select(selection[mode] || lists[mode].find(item => !done(item)) || lists[mode][0], true);
}

function save(advance) {
  if (!current || !pad.strokes.length) return;
  const id = current.id;
  if (mode !== "math" && done(current) && !confirm(`替换「${id}」已保存的笔迹？`)) return;
  run(async () => {
    const strokes = pad.strokes;
    if (mode === "math") {
      const result = await api("save_symbol", {symbol_id: id, strokes});
      samples.math_symbols[id] = result.variants;
    } else {
      const refs = mode === "refs";
      const result = await api(refs ? "save_sdt_ref" : "save_hanzi_override", {char: id, strokes});
      (refs ? samples.sdt_refs : samples.hanzi_override)[id] = result.sample;
    }
    pad.strokes.length = 0;
    notify(`已保存「${id}」第 ${variants(current).length} 份样本`);
    if (advance || (filters[mode] && done(current))) step(1);
    else select(current);
  });
}

function deleteVariant(sample) {
  if (!confirm(`删除「${current.id}」的这份样本？`)) return;
  run(async () => {
    const result = await api("delete_symbol_variant", {symbol_id: current.id, variant_id: sample.variant_id});
    samples.math_symbols[current.id] = result.variants;
    select(current);
    notify("已删除样本");
  });
}

async function loadGallery() {
  const {photos} = await api("paper_photos");
  $("galleryTitle").textContent = `已上传照片（${photos.length}）`;
  $("gallery").replaceChildren();
  for (const {url, filename} of photos) {
    const figure = document.createElement("figure");
    const link = document.createElement("a");
    const image = document.createElement("img");
    image.src = link.href = url;
    link.target = "_blank";
    link.rel = "noopener";
    image.loading = "lazy";
    image.alt = "查看空白纸原图";
    const caption = document.createElement("figcaption");
    const date = filename.replace(/^(\d{4})(\d\d)(\d\d)T(\d\d)(\d\d)(\d\d).*$/, "$1-$2-$3T$4:$5:$6Z");
    caption.textContent = new Date(date).toLocaleString("zh-CN");
    link.append(image);
    figure.append(link, caption);
    $("gallery").append(figure);
  }
}

function upload(input) {
  const file = input.files[0];
  input.value = "";
  if (!file) return;
  if (file.size > 23 * 1024 * 1024) return notify("照片过大，请选择 23 MB 以内的图片", true);
  run(async () => {
    notify("正在上传照片…");
    const image_base64 = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("无法读取图片，请重新选择"));
      reader.readAsDataURL(file);
    });
    await api("upload_paper_photo", {image_base64});
    notify("照片已保存到电脑");
    await loadGallery();
  });
}

tabs.forEach(button => button.onclick = () => switchTab(button.dataset.tab));
pen.onchange = () => {
  pad.penOnly = pen.checked;
  notify(pen.checked ? "仅接受手写笔输入" : "可用手写笔、手指或鼠标书写");
};
pad.penOnly = pen.checked;
$("prev").onclick = () => step(-1);
$("next").onclick = () => step(1);
$("undo").onclick = () => pad.undo();
$("clear").onclick = () => pad.undo(true);
$("save").onclick = () => save(false);
$("advance").onclick = () => save(true);
$("unfinished").onchange = e => {
  filters[mode] = e.target.checked;
  select(filters[mode] && current && done(current) ? visibleItems()[0] || current : current, true);
};
$("manual").onsubmit = e => {
  e.preventDefault();
  if (busy || pad.pointer !== null) return;
  const id = $("hanzi").value.trim();
  if (!/^\p{Unified_Ideograph}$/u.test(id)) return notify("请输入一个汉字", true);
  let item = lists.repair.find(row => row.id === id);
  if (!item) {
    item = repairItem(id);
    lists.repair.push(item);
  }
  $("hanzi").value = "";
  $("hanzi").blur();
  select(item, true);
};
$("shoot").onclick = () => $("cameraInput").click();
$("choose").onclick = () => $("fileInput").click();
for (const id of ["cameraInput", "fileInput"]) $(id).onchange = () => upload($(id));
window.addEventListener("beforeunload", event => {
  if ([...drafts.values()].some(draft => draft.strokes.length)) {
    event.preventDefault();
    event.returnValue = true;
  }
});

async function init() {
  try {
    const [inventory, existing] = await Promise.all([api("inventory"), api("samples")]);
    samples = existing;
    lists = makeLists(inventory);
    switchTab("math");
    $("loading").hidden = true;
  } catch (error) {
    $("loading").textContent = error.message + "。请检查服务后刷新页面。";
  }
}
init();
