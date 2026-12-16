const elements = {
  1: { symbol: "H", color: "#fbfbf5", radius: 12 },
  6: { symbol: "C", color: "#26332c", radius: 18 },
  7: { symbol: "N", color: "#5d7ddb", radius: 18 },
  8: { symbol: "O", color: "#ef6b57", radius: 18 },
  9: { symbol: "F", color: "#8dcc58", radius: 18 },
};

const canvas = document.querySelector("#molecule-canvas");
const context = canvas.getContext("2d");
const select = document.querySelector("#example-select");
const transformButton = document.querySelector("#transform-button");
let examples = [];
let current = null;
let firstPrediction = null;

function projectedPositions(positions) {
  const xs = positions.map((position) => position[0]);
  const ys = positions.map((position) => position[1]);
  const centerX = (Math.min(...xs) + Math.max(...xs)) / 2;
  const centerY = (Math.min(...ys) + Math.max(...ys)) / 2;
  const extent = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1);
  const scale = Math.min(canvas.width, canvas.height) * 0.67 / extent;
  return positions.map((position) => ({
    x: canvas.width / 2 + (position[0] - centerX) * scale,
    y: canvas.height / 2 + (position[1] - centerY) * scale,
    z: position[2],
  }));
}

function drawMolecule(molecule) {
  context.clearRect(0, 0, canvas.width, canvas.height);
  const points = projectedPositions(molecule.positions);
  const distances = [];
  for (let left = 0; left < points.length; left += 1) {
    for (let right = left + 1; right < points.length; right += 1) {
      const a = molecule.positions[left];
      const b = molecule.positions[right];
      const distance = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
      distances.push({ left, right, distance });
    }
  }
  distances.filter(({ distance }) => distance < 1.75).forEach(({ left, right }) => {
    context.beginPath();
    context.moveTo(points[left].x, points[left].y);
    context.lineTo(points[right].x, points[right].y);
    context.strokeStyle = "rgba(24, 35, 30, .27)";
    context.lineWidth = 5;
    context.stroke();
  });
  points.map((point, index) => ({ point, index })).sort((a, b) => a.point.z - b.point.z).forEach(({ point, index }) => {
    const atom = elements[molecule.atomic_numbers[index]];
    context.beginPath();
    context.arc(point.x, point.y, atom.radius, 0, Math.PI * 2);
    context.fillStyle = atom.color;
    context.fill();
    context.strokeStyle = molecule.atomic_numbers[index] === 1 ? "#aeb7b0" : "rgba(24,35,30,.25)";
    context.lineWidth = 2;
    context.stroke();
    context.fillStyle = molecule.atomic_numbers[index] === 1 ? "#4d5852" : "#ffffff";
    context.font = "700 10px system-ui";
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(atom.symbol, point.x, point.y + 1);
  });
}

async function predict(molecule) {
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ atomic_numbers: molecule.atomic_numbers, positions: molecule.positions }),
  });
  if (!response.ok) throw new Error((await response.json()).error || "Prediction failed");
  return response.json();
}

async function showExample(index) {
  current = structuredClone(examples[index]);
  firstPrediction = null;
  drawMolecule(current);
  document.querySelector("#prediction").textContent = "…";
  document.querySelector("#truth").textContent = current.truth.toFixed(4);
  document.querySelector("#sample-error").textContent = "…";
  document.querySelector("#invariance").textContent = "Try it";
  const result = await predict(current);
  firstPrediction = result.prediction;
  document.querySelector("#prediction").textContent = result.prediction.toFixed(4);
  document.querySelector("#unit").textContent = result.unit;
  document.querySelector("#sample-error").textContent = Math.abs(result.prediction - current.truth).toFixed(4);
}

function rotateAndTranslate(positions) {
  const angle = Math.PI * (0.2 + Math.random() * 1.6);
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  const shift = [1.4, -0.8, 2.1];
  return positions.map(([x, y, z]) => [
    cosine * x - sine * y + shift[0],
    sine * x + cosine * y + shift[1],
    z + shift[2],
  ]);
}

async function transformCurrent() {
  if (!current || firstPrediction === null) return;
  transformButton.disabled = true;
  try {
    current.positions = rotateAndTranslate(current.positions);
    drawMolecule(current);
    const transformed = await predict(current);
    const delta = Math.abs(transformed.prediction - firstPrediction);
    document.querySelector("#invariance").textContent = `Δ ${delta.toExponential(2)}`;
    document.querySelector("#result-note").textContent = delta < 1e-4
      ? "Pass: the picture moved, but the scientific answer stayed the same."
      : "Warning: the answer moved more than the audit threshold.";
  } finally {
    transformButton.disabled = false;
  }
}

async function loadModelCard() {
  const card = await fetch("/api/model-card").then((response) => response.json());
  const test = card.evaluation.held_out_test;
  const audit = card.evaluation.post_selection_audit;
  const nearZero = card.evaluation.near_zero_test;
  const baseline = card.evaluation.element_count_baseline;
  const symmetry = card.evaluation.symmetry_audit;
  document.querySelector("#active-model").textContent = `Active model: ${card.model.family}`;
  document.querySelector("#data-proof").textContent = `${card.dataset.molecules.toLocaleString()} QM9 molecules, split once with seed ${card.dataset.split_seed}.`;
  document.querySelector("#test-proof").textContent = audit
    ? `${card.dataset.splits.test} held-out: ${test.mae.toFixed(4)} MAE. Near-zero cases: ${nearZero.mae.toFixed(4)}. Then ${audit.records.toLocaleString()} later records: ${audit.mae.toFixed(4)}.`
    : `${card.dataset.splits.test} untouched examples. MAE: ${test.mae.toFixed(4)} ${card.target.unit}.`;
  document.querySelector("#baseline-proof").textContent = Number.isFinite(baseline?.mae)
    ? `Atom-count MAE: ${baseline.mae.toFixed(4)} ${card.target.unit} on the same held-out molecules.`
    : "This run has no recorded atom-count comparison.";
  document.querySelector("#symmetry-proof").textContent = `Worst magnitude drift: ${symmetry.prediction_max_abs_error.toExponential(2)} after rotation, reflection and movement. Predicted dipoles cannot be negative.`;
}

async function start() {
  const status = document.querySelector("#status");
  try {
    const health = await fetch("/api/health").then((response) => response.json());
    if (!health.ready) throw new Error(health.setup || health.message);
    status.textContent = "MODEL READY";
    status.classList.add("ready");
    examples = (await fetch("/api/examples").then((response) => response.json())).examples;
    select.innerHTML = examples.map((example, index) => `<option value="${index}">${example.name.split("/").pop()}</option>`).join("");
    await Promise.all([showExample(0), loadModelCard()]);
  } catch (error) {
    status.textContent = "SETUP NEEDED";
    status.classList.add("error");
    document.querySelector("#result-note").textContent = error.message;
    transformButton.disabled = true;
  }
}

select.addEventListener("change", () => showExample(Number(select.value)));
transformButton.addEventListener("click", transformCurrent);
start();
