/* Standalone exported-model inference. Shared by the demo and Node parity checks. */
(function (root) {
  function sigmoid(logit) {
    if (logit >= 0) {
      const z = Math.exp(-logit);
      return 1 / (1 + z);
    }
    const z = Math.exp(logit);
    return z / (1 + z);
  }

  function engineerFromControls(controls) {
    const qtr = Number(controls.qtr);
    const quarterSeconds = Number(controls.quarter_minutes) * 60 + Number(controls.quarter_seconds);
    let halfSeconds;
    let gameSeconds;
    if (qtr === 1) {
      halfSeconds = 900 + quarterSeconds;
      gameSeconds = 2700 + quarterSeconds;
    } else if (qtr === 2) {
      halfSeconds = quarterSeconds;
      gameSeconds = 1800 + quarterSeconds;
    } else if (qtr === 3) {
      halfSeconds = 900 + quarterSeconds;
      gameSeconds = 900 + quarterSeconds;
    } else {
      halfSeconds = quarterSeconds;
      gameSeconds = quarterSeconds;
    }

    const ydstogo = Number(controls.ydstogo);
    const yardline = Number(controls.yardline_100);
    const scoreDiff = Number(controls.score_differential);
    const minutes = Math.max(gameSeconds / 60, 0.5);

    return {
      down: Number(controls.down),
      ydstogo: ydstogo,
      yardline_100: yardline,
      qtr: qtr,
      half_seconds_remaining: halfSeconds,
      game_seconds_remaining: gameSeconds,
      score_differential: scoreDiff,
      posteam_timeouts_remaining: Number(controls.posteam_timeouts_remaining),
      defteam_timeouts_remaining: Number(controls.defteam_timeouts_remaining),
      shotgun: controls.shotgun ? 1 : 0,
      no_huddle: controls.no_huddle ? 1 : 0,
      goal_to_go: ydstogo >= yardline ? 1 : 0,
      is_red_zone: yardline <= 20 ? 1 : 0,
      is_two_minute_warning: (qtr === 2 || qtr === 4) && halfSeconds <= 120 ? 1 : 0,
      score_diff_per_minute: scoreDiff / minutes,
      posteam_type: String(controls.posteam_type || "home").toLowerCase(),
    };
  }

  function vectorize(features, model) {
    const numeric = model.numeric_features.map(function (name, i) {
      const raw = Number(features[name]);
      const scale = Number(model.scaler_scale[i]) || 1;
      return (raw - Number(model.scaler_mean[i])) / scale;
    });
    const catName = model.categorical_features[0];
    const categories = model.onehot_categories[catName];
    const value = String(features[catName]).toLowerCase();
    const onehot = categories.map(function (cat) {
      return value === cat ? 1 : 0;
    });
    return numeric.concat(onehot);
  }

  function predictPassProbability(features, model) {
    const vector = vectorize(features, model);
    let logit = Number(model.intercept);
    for (let i = 0; i < vector.length; i += 1) {
      logit += Number(model.coefficients[i]) * Number(vector[i]);
    }
    return sigmoid(logit);
  }

  function explainPrediction(features, model, topN) {
    const vector = vectorize(features, model);
    const names = model.transformed_feature_names;
    const contribs = names.map(function (name, i) {
      return {
        feature: name,
        contribution: Number(model.coefficients[i]) * Number(vector[i]),
      };
    });
    contribs.sort(function (a, b) {
      return Math.abs(b.contribution) - Math.abs(a.contribution);
    });
    const passProbability = predictPassProbability(features, model);
    return {
      features: features,
      pass_probability: passProbability,
      run_probability: 1 - passProbability,
      predicted_call: passProbability >= 0.5 ? "pass" : "run",
      top_factors: contribs.slice(0, topN || 6),
    };
  }

  const api = {
    engineerFromControls: engineerFromControls,
    vectorize: vectorize,
    predictPassProbability: predictPassProbability,
    explainPrediction: explainPrediction,
  };

  root.RunPassModel = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
