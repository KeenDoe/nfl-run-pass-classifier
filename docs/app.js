(function () {
  const FEATURE_LABELS = {
    down: "Down",
    ydstogo: "Yards to go",
    yardline_100: "Field position",
    qtr: "Quarter",
    half_seconds_remaining: "Half clock",
    game_seconds_remaining: "Game clock",
    score_differential: "Score differential",
    posteam_timeouts_remaining: "Offense timeouts",
    defteam_timeouts_remaining: "Defense timeouts",
    shotgun: "Shotgun",
    no_huddle: "No-huddle",
    goal_to_go: "Goal to go",
    is_red_zone: "Red zone",
    is_two_minute_warning: "Two-minute window",
    score_diff_per_minute: "Score pressure",
    "posteam_type_away": "Away possession",
    "posteam_type_home": "Home possession",
    posteam_type: "Home / away",
  };

  const state = {
    down: 3,
    ydstogo: 7,
    yardline_100: 45,
    qtr: 4,
    quarter_minutes: 2,
    quarter_seconds: 0,
    score_differential: -3,
    posteam_timeouts_remaining: 2,
    defteam_timeouts_remaining: 3,
    shotgun: true,
    no_huddle: false,
    posteam_type: "home",
  };

  function $(id) {
    return document.getElementById(id);
  }

  function fieldLabel(yardline) {
    if (yardline === 50) return "Midfield";
    if (yardline > 50) return "Own " + (100 - yardline);
    return "Opp " + yardline;
  }

  function prettyFeature(name) {
    if (FEATURE_LABELS[name]) return FEATURE_LABELS[name];
    if (name.indexOf("posteam_type_") === 0) {
      return FEATURE_LABELS[name] || name.replace("posteam_type_", "") + " possession";
    }
    return name.replaceAll("_", " ");
  }

  function bindSlider(id, key, formatter) {
    const el = $(id);
    const chip = $(id + "-value");
    el.value = String(state[key]);
    const sync = function () {
      state[key] = Number(el.value);
      chip.textContent = formatter ? formatter(state[key]) : String(state[key]);
      render();
    };
    el.addEventListener("input", sync);
    chip.textContent = formatter ? formatter(state[key]) : String(state[key]);
  }

  function bindToggle(id, key) {
    const el = $(id);
    const sync = function () {
      state[key] = !state[key];
      el.setAttribute("aria-pressed", state[key] ? "true" : "false");
      render();
    };
    el.setAttribute("aria-pressed", state[key] ? "true" : "false");
    el.addEventListener("click", sync);
  }

  function renderMetrics(metrics) {
    const best = metrics.models[metrics.best_model];
    $("metric-season").textContent = String(metrics.test_season);
    $("metric-n").textContent = metrics.n_test.toLocaleString();
    $("metric-acc").textContent = (best.accuracy * 100).toFixed(1) + "%";
    $("metric-auc").textContent = best.roc_auc.toFixed(3);
    $("best-model-name").textContent = metrics.best_model_label;
    $("train-count").textContent = metrics.n_train.toLocaleString();
    $("test-count").textContent = metrics.n_test.toLocaleString();
    $("season-list").textContent = metrics.train_seasons.join(" + ") + " train · " + metrics.test_season + " test";

    const tbody = $("metrics-body");
    tbody.innerHTML = "";
    const labels = {
      majority_baseline: "Baseline",
      logistic_regression: "Logistic",
      random_forest: "Random forest",
      hist_gradient_boosting: "HistGB",
    };
    Object.keys(metrics.models).forEach(function (name) {
      const row = metrics.models[name];
      const label = labels[name] || name;
      const tr = document.createElement("tr");
      tr.innerHTML =
        "<td>" + (name === metrics.best_model ? "<strong>" + label + "</strong>" : label) + "</td>" +
        "<td>" + row.accuracy.toFixed(3) + "</td>" +
        "<td>" + row.roc_auc.toFixed(3) + "</td>" +
        "<td>" + row.log_loss.toFixed(3) + "</td>" +
        "<td>" + row.brier_score.toFixed(3) + "</td>";
      tbody.appendChild(tr);
    });
  }

  function render() {
    const model = window.MODEL_DATA;
    if (!model || !window.RunPassModel) return;
    const features = window.RunPassModel.engineerFromControls(state);
    const explanation = window.RunPassModel.explainPrediction(features, model, 6);
    const passPct = explanation.pass_probability * 100;
    const runPct = explanation.run_probability * 100;

    $("call-label").textContent = explanation.predicted_call.toUpperCase();
    $("call-wrap").className = "call " + explanation.predicted_call;
    $("run-bar").style.width = runPct.toFixed(2) + "%";
    $("pass-bar").style.width = passPct.toFixed(2) + "%";
    $("run-pct").textContent = "Run " + runPct.toFixed(1) + "%";
    $("pass-pct").textContent = "Pass " + passPct.toFixed(1) + "%";
    $("clock-readout").textContent =
      "Half " + Math.floor(features.half_seconds_remaining / 60) + ":" +
      String(features.half_seconds_remaining % 60).padStart(2, "0") +
      " · Game " + Math.floor(features.game_seconds_remaining / 60) + ":" +
      String(features.game_seconds_remaining % 60).padStart(2, "0");
    $("flag-readout").textContent =
      (features.goal_to_go ? "Goal-to-go · " : "") +
      (features.is_red_zone ? "Red zone · " : "") +
      (features.is_two_minute_warning ? "Two-minute window · " : "") +
      "Score/min " + features.score_diff_per_minute.toFixed(2);

    const maxAbs = Math.max.apply(
      null,
      explanation.top_factors.map(function (f) { return Math.abs(f.contribution); }).concat([0.0001])
    );
    const list = $("factor-list");
    list.innerHTML = "";
    explanation.top_factors.forEach(function (factor) {
      const towardPass = factor.contribution >= 0;
      const item = document.createElement("div");
      item.className = "factor " + (towardPass ? "toward-pass" : "toward-run");
      item.innerHTML =
        "<span>" + prettyFeature(factor.feature) + "</span>" +
        "<span class='dir'>" + (towardPass ? "Pass" : "Run") + " " +
        Math.abs(factor.contribution).toFixed(3) + "</span>" +
        "<div class='track'><div class='fill' style='width:" +
        ((Math.abs(factor.contribution) / maxAbs) * 100).toFixed(1) +
        "%'></div></div>";
      list.appendChild(item);
    });
  }

  function boot() {
    const model = window.MODEL_DATA;
    const metrics = window.METRICS || (model && model.metrics);
    if (!model) {
      $("boot-error").hidden = false;
      return;
    }
    bindSlider("down", "down");
    bindSlider("ydstogo", "ydstogo");
    bindSlider("yardline_100", "yardline_100", fieldLabel);
    bindSlider("quarter_minutes", "quarter_minutes");
    bindSlider("quarter_seconds", "quarter_seconds", function (v) {
      return String(v).padStart(2, "0");
    });
    bindSlider("score_differential", "score_differential", function (v) {
      return (v > 0 ? "+" : "") + v;
    });
    bindSlider("posteam_timeouts_remaining", "posteam_timeouts_remaining");
    bindSlider("defteam_timeouts_remaining", "defteam_timeouts_remaining");

    $("qtr").value = String(state.qtr);
    $("qtr").addEventListener("change", function () {
      state.qtr = Number($("qtr").value);
      render();
    });
    $("posteam_type").value = state.posteam_type;
    $("posteam_type").addEventListener("change", function () {
      state.posteam_type = $("posteam_type").value;
      render();
    });
    bindToggle("shotgun", "shotgun");
    bindToggle("no_huddle", "no_huddle");

    if (metrics) renderMetrics(metrics);
    render();
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
