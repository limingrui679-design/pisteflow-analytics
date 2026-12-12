(async function () {
  const get = id => document.getElementById(id);
  try {
    const response = await fetch("stage-mix.json");
    if (!response.ok) throw Error("stage data missing");
    const {stages, test_bouts} = await response.json();
    const observed = stages.pool.bouts / test_bouts;
    let share = observed;
    const render = () => {
      const metric = get("elo-metric").value;
      const value = model => share * stages.pool[model][metric] +
        (1 - share) * stages.direct_elimination[model][metric];
      const elo = value("elo");
      const chance = value("uninformative_baseline");
      get("elo-result").textContent = elo.toFixed(3);
      get("ref-result").textContent = chance.toFixed(3);
      const max = metric === "log_loss" ? 0.75 : 0.3;
      get("elo-bar").style.width = 100 * elo / max + "%";
      get("ref-bar").style.width = 100 * chance / max + "%";
      get("pool-label").textContent = (100 * share).toFixed(1) + "%";
      get("mix-note").textContent = share === observed
        ? "Observed mix: 12,805 pool and 3,560 elimination bouts."
        : "Reweighted mix using the same observed losses within each stage.";
    };
    get("pool-share").oninput = event => {share = Number(event.target.value) / 100; render();};
    get("elo-metric").onchange = render;
    get("restore-mix").onclick = () => {share = observed; get("pool-share").value = share * 100; render();};
    get("restore-mix").click();
  } catch {
    get("mix-note").textContent = "Open the linked model card to view the stage scores.";
  }
})();
