(() => {
  const panel = document.querySelector("#follow-up");
  function comparison(data, selection) {
    const { experience } = selection;
    const r = data.rows.find((x) => x.group === experience);
    const [lo, hi] = r.elo_gain_interval;
    return {
      unit: "Held-out log loss · lower is better",
      rows: [
        ["Pre-day Elo", r.loss.elo_p],
        ["Smoothed win record", r.loss.win_rate_p],
        ["Even odds", r.loss.even],
      ],
      digits: 3,
      context: `${r.bouts.toLocaleString("en-US")} bouts across ${r.dates} dates. Ratings and win counts were frozen at the start of each competition day.`,
      conclusion: `Elo reduced log loss by ${(r.loss.win_rate_p - r.loss.elo_p).toFixed(3)} versus the win-record baseline. A 95% interval resampling whole dates was ${lo.toFixed(3)} to ${hi.toFixed(3)}.`,
    };
  }
  function render(data) {
    const fields = [...panel.querySelectorAll("select")];
    const selection = Object.fromEntries(
      fields.map((s) => [s.dataset.control, s.value]),
    );
    const view = comparison(data, selection);
    panel.querySelector(".case-unit").textContent = view.unit;
    panel.querySelector(".case-result").textContent = view.conclusion;
    panel.querySelector(".case-method").textContent = view.context;
    const scale = Math.max(...view.rows.map(([, x]) => x), 0.001);
    const bars = panel.querySelector(".case-bars");
    bars.replaceChildren(
      ...view.rows.map(([label, value]) => {
        const row = document.createElement("div");
        row.className = "case-row";
        const name = document.createElement("span");
        name.textContent = label;
        const track = document.createElement("span");
        track.className = "case-track";
        track.style.width = (value / scale) * 100 + "%";
        track.setAttribute("aria-hidden", "true");
        const number = document.createElement("b");
        number.textContent = value.toLocaleString("en-US", {
          minimumFractionDigits: view.digits,
          maximumFractionDigits: view.digits,
        });
        row.append(name, track, number);
        return row;
      }),
    );
  }
  fetch("elo-transfer.json")
    .then((response) => {
      if (!response.ok) throw Error("Comparison unavailable");
      return response.json();
    })
    .then((data) => {
      render(data);
      panel.addEventListener("change", () => render(data));
    })
    .catch(() => {
      panel.querySelector(".case-unit").textContent =
        "Open the source results to read this comparison.";
    });
})();
