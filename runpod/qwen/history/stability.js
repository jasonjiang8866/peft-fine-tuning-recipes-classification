"use strict";
(() => {
  const el = id => document.getElementById(id);
  const data = JSON.parse(el("records").textContent);
  const labels = ["World", "Sports", "Business", "Sci/Tech"];
  const initial = "fixed_200_test";
  const pageSize = 10;
  const sign = n => n > 0 ? "+" + n : String(n).replace("-", "−");
  // A row contains ID, truth, A/M errors, fixes, regressions, bounds and both prediction strings.
  const net = r => r[4] - r[5];
  const filters = {
    all: () => true, hard: (r,s) => r[2] === s && r[3] === s,
    same: (r,s) => filters.hard(r,s) && new Set(r[8]+r[9]).size === 1,
    easy: r => !r[2] && !r[3], either: r => r[4] + r[5] > 0,
    both: r => r[4] && r[5], fix: r => r[4] && !r[5], reg: r => r[5] && !r[4],
    better: r => net(r) > 0, worse: r => net(r) < 0, tie: r => net(r) === 0
  };
  const sortBy = {
    id: r => r[0], plus: r => -net(r), minus: net, churn: r => -r[4]-r[5], errors: r => -r[2]-r[3]
  };
  for (const [k,v] of Object.entries(data)) el("ep").add(new Option(v.name, k));
  let page = 0, results = [], cell = null, selected = null;
  const current = () => data[el("ep").value];

  function refresh() {
    const group = el("cls").value, id = el("id").value.trim();
    const compare = sortBy[el("order").value], keep = filters[el("kind").value];
    results = current().rows.filter(r => (group === "" || Number(group) === r[1])
      && (!id || String(r[0]) === id) && keep(r, current().seeds.length)
      && (!cell || (cell[0] === r[2] && cell[1] === r[3])));
    results.sort((a,b) => compare(a) - compare(b) || a[0] - b[0]);
    page = 0;
    el("chip").textContent = cell ? "交叉表 · AdamW 错 " + cell[0] + " 次，Muon 错 " + cell[1] + " 次" : "";
    el("count").textContent = "匹配 " + results.length + " / " + current().rows.length + " 条";
    el("export").disabled = !results.length;
    show();
  }

  function detail(r) {
    const target = el("detail");
    target.hidden = !r;
    if (!r) { target.replaceChildren(); return; }
    const seeds = current().seeds;
    const tr = (name, cols) => "<tr><th>" + name + "</th>" + cols.join("") + "</tr>";
    const arm = (name, pred) => tr(name, [...pred].map(v => '<td class="' +
      (Number(v) === r[1] ? "ok" : "miss") + '" title="' + labels[v] + '">' + ["W","S","B","T"][v] + "</td>"));
    const head = tr("种子", seeds.map(n => "<th>" + n + "</th>"));
    const rate = k => (100 * k / seeds.length).toFixed(1) + "%";
    const flips = tr("变化", seeds.map((_,i) => {
      const a = Number(r[8][i]) === r[1], m = Number(r[9][i]) === r[1];
      return a === m ? "<td>·</td>" : m ? '<td class="pos">+</td>' : '<td class="neg">−</td>';
    }));
    target.innerHTML = "<strong>#" + r[0] + "　" + labels[r[1]] + "</strong>" +
      "<p>错误率　AdamW " + rate(r[2]) + "　/　Muon " + rate(r[3]) + "　·　净增 " + sign(net(r)) + " 次</p>" +
      '<div class="scroll"><table><tbody>' + head + arm("AdamW",r[8]) + arm("Muon",r[9]) + flips +
      "</tbody></table></div><p>W 世界　S 体育　B 商业　T 科技</p>" +
      '<p><span class="pos">绿色为正确，+ 表示修正</span>　<span class="neg">橙色为错误，− 表示退化</span>　· 正误相同</p>';
  }

  function show() {
    const total = results.length, first = page * pageSize, rows = results.slice(first, first + pageSize);
    const pages = Math.max(1, Math.ceil(total / pageSize));
    el("prev").disabled = page === 0;
    el("next").disabled = page + 1 >= pages;
    el("range").textContent = total ? "第 " + (first+1) + "–" + (first+rows.length) + " 条" : "当前条件没有匹配项";
    el("page").textContent = (page+1) + " / " + pages;
    const tbody = el("bodyRows");
    tbody.replaceChildren();
    const s = current().seeds.length;
    selected = null;
    rows.forEach(r => {
      const tr = tbody.insertRow();
      const btn = document.createElement("button");
      btn.textContent = r[0];
      btn.setAttribute("aria-label", "查看行号 " + r[0]);
      btn.onclick = () => {
        if (selected) selected.classList.remove("active");
        selected = tr;
        tr.classList.add("active");
        detail(r);
      };
      tr.insertCell().appendChild(btn);
      for (const value of [labels[r[1]], r[2]+"/"+s, r[3]+"/"+s, r[4], r[5], sign(net(r)),
                           "["+sign(r[6])+", "+sign(r[7])+"]"]) tr.insertCell().textContent = value;
      tr.cells[6].className = net(r)>0 ? "pos" : net(r)<0 ? "neg" : "";
      if (!selected) { selected = tr; tr.classList.add("active"); }
    });
    detail(rows[0]);
  }

  function preset(kind, xy = null, endpoint = initial) {
    el("ep").value = endpoint;
    el("cls").value = "";
    el("kind").value = kind;
    el("order").value = "id";
    el("id").value = "";
    cell = xy;
    refresh();
  }
  for (const key of ["ep", "cls", "kind", "order", "id"]) {
    el(key).addEventListener(key === "id" ? "input" : "change", () => {
      if (key === "ep" || key === "kind") cell = null;
      refresh();
    });
  }
  el("reset").onclick = () => preset("all", null, el("ep").value);
  el("persistentLink").onclick = () => preset("hard");
  el("mixedLink").onclick = () => preset("both");
  el("prev").onclick = () => { if (page > 0) { page--; show(); } };
  el("next").onclick = () => { if ((page + 1) * pageSize < results.length) { page++; show(); } };
  document.querySelectorAll("#heat [data-a]").forEach(g => {
    g.addEventListener("click", () => {
      preset("all", [Number(g.dataset.a), Number(g.dataset.m)]);
      el("inspect").scrollIntoView();
    });
  });
  el("export").onclick = () => {
    const columns = ["endpoint","row_id","true_class","adamw_errors","muon_errors","corrected",
      "regressed","net_correct","net_lo","net_hi","seeds","adamw_predictions","muon_predictions"];
    const lines = results.map(r => [el("ep").value,r[0],labels[r[1]],...r.slice(2,6),net(r),r[6],r[7],
      current().seeds.join("|"),[...r[8]].join("|"),[...r[9]].join("|")].join(","));
    const url = URL.createObjectURL(new Blob([columns.join(",")+"\n"+lines.join("\n")+"\n"],
      {type:"text/csv;charset=utf-8"}));
    const a = document.createElement("a");
    a.href = url;
    a.download = el("ep").value + "-rows.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  preset("hard");
})();
