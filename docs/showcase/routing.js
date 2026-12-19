(() => {
  const get = (id) => document.getElementById(id);
  const cohort = get("route-cohort");
  const metric = get("route-loss");
  const block = get("route-block");
  const labels = {all: "All bouts", debut: "New", first_meeting: "First meeting", rematch: "Rematch"};
  const controls = {archive: cohort, loss: metric, block};
  const number = (x) => x.toLocaleString("en-US");
  const signed = (x) => (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(5);
  const cell = (tag, text, name = "") => {
    const el = document.createElement(tag);
    el.textContent = text;
    if (name) el.className = name;
    return el;
  };
  function install(data) {
    let csv;
    function render() {
      const url = new URL(location.href);
      for (const [key, field] of Object.entries(controls)) {
        field.value = url.searchParams.get(key);
        if (!field.value) field.value = field.querySelector("[selected]")?.value || field.options[0].value;
      }
      const group = data.cohorts[cohort.value];
      const index = data.metric_order.indexOf(metric.value);
      const rows = Object.keys(labels).map((key) => {
        const x = group[key];
        return {
          key, n: x.bouts, scores: x[metric.value], gain: x.gain_over_elo[index],
          limits: x.gain_intervals[block.value][index],
        };
      });
      const overall = rows[0];
      const subject = cohort.selectedOptions[0].text;
      const measure = metric.selectedOptions[0].text;
      get("route-lead").textContent = subject + " · " + number(overall.n) + " bouts on " +
        group.all.dates + " dates · " + measure + " gain " + signed(overall.gain);
      const spans = overall.limits[0] <= 0 && overall.limits[1] >= 0;
      const story = cohort.value === "nz"
        ? "The rule lost ground on first meetings and gained on rematches."
        : "The rule gained on both first meetings and rematches.";
      get("route-detail").textContent = story + " The overall 95% interval " +
        (spans ? "includes zero." : "is above zero.");
      get("route-caption").textContent = subject + " · " + measure + " by pre-day history";
      const table = get("route-rows");
      const chart = get("route-chart");
      table.replaceChildren();
      chart.replaceChildren();
      const span = Math.ceil(Math.max(...rows.flatMap((r) => r.limits.map(Math.abs))) * 1050) / 1000 || 0.001;
      get("scale-low").textContent = "−" + span.toFixed(3);
      get("scale-high").textContent = "+" + span.toFixed(3);
      const position = (v) => 50 + 50 * v / span;
      csv = ["archive,metric,block_dates,group,bouts,elo,delayed_blend,rule,gain,low,high"];
      for (const {key, n, scores, gain, limits} of rows) {
        csv.push([cohort.value, metric.value, block.value, key, n, ...scores, gain, ...limits].join(","));
        const row = document.createElement("tr");
        const heading = cell("th", labels[key]);
        heading.scope = "row";
        row.append(heading);
        [number(n), ...scores.map((v) => v.toFixed(5))].forEach((value, i) => {
          const td = cell("td", value);
          td.dataset.name = ["Bouts", "Elo", "Blend", "Rule"][i];
          row.append(td);
        });
        const detail = document.createElement("tr");
        const interval = limits.map(signed).join(" to ");
        const desc = cell("td", "Gain " + signed(gain) + " · 95% interval " + interval, "route-ci");
        desc.setAttribute("aria-label", labels[key] + ". " + desc.textContent);
        desc.colSpan = 5;
        detail.append(desc);
        table.append(row,detail);
        const bar = cell("div", "", "route-bar");
        const name = cell("span", labels[key]);
        name.append(cell("b", signed(gain)));
        const axis = cell("span", "", "route-axis");
        const range = cell("span", "", "route-interval");
        range.style.left = position(limits[0]) + "%";
        range.style.width = position(limits[1]) - position(limits[0]) + "%";
        const point = cell("span", "", "route-point" + (gain < 0 ? " loss" : gain === 0 ? " tie" : ""));
        point.style.left = position(gain) + "%";
        axis.append(range, point);
        bar.append(name, axis);
        chart.append(bar);
      }
    }
    for (const field of Object.values(controls)) {
      field.addEventListener("change", () => {
        const url = new URL(location.href);
        for (const [key, element] of Object.entries(controls)) url.searchParams.set(key, element.value);
        history.pushState(null, "", url);
        render();
      });
    }
    window.addEventListener("popstate", render);
    get("route-export").addEventListener("click", () => {
      const url = URL.createObjectURL(new Blob([csv.join("\r\n") + "\r\n"], {type:"text/csv"}));
      const link = document.createElement("a");
      link.href = url;
      link.download = ["pisteflow",cohort.value,metric.value,block.value].join("-") + ".csv";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
    render();
    get("route-live").hidden = false;
    get("route-fallback").hidden = true;
  }
  fetch("routing.json").then((response) => {
    if (!response.ok) throw new Error("Routing results unavailable");
    return response.json();
  }).then(install).catch(() => {
    get("route-fallback").hidden = false;
  });
})();
