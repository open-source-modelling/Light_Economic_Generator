// Runs the Python code of the generator in the background, so that the page stays responsive.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const PARAM_FILE = "Param_no_VA.csv";
const MODEL_FILES = ["read_input.py", "term_structure.py", "integral_variance.py", "scenario_table.py", "closed_formulas.py",
                     "hull_white.py", "vasicek.py", "black_scholes.py"];

let python, model;

async function copyToPython(url, path) {
  const response = await fetch(new URL(url, import.meta.url), { cache: "no-cache" });
  if (!response.ok) throw new Error(`${url} was not found`);
  python.FS.writeFile(path, new Uint8Array(await response.arrayBuffer()));
}

async function start() {
  python = await loadPyodide();
  await python.loadPackage(["numpy", "pandas"], { messageCallback: () => {} });
  // The same folders as in the repository, because read_input.py looks for "data" next to "src"
  python.FS.mkdirTree("/leg/src");
  python.FS.mkdirTree("/leg/data");
  await Promise.all([
    ...MODEL_FILES.map(name => copyToPython(`../src/${name}`, `/leg/src/${name}`)),
    copyToPython("run_model.py", "/leg/src/run_model.py"),
    copyToPython(`../data/${PARAM_FILE}`, `/leg/data/${PARAM_FILE}`),
  ]);
  python.runPython(`import sys; sys.path.insert(0, "/leg/src")`);
  model = python.pyimport("run_model");
  const header = python.FS.readFile(`/leg/data/${PARAM_FILE}`, { encoding: "utf8" }).split(/\r?\n/)[0].split(",");
  return header.filter(name => name.endsWith("_Values")).map(name => name.slice(0, -"_Values".length));
}

const started = start();

const actions = {
  start: () => started,
  simulate: parametersCsv => JSON.parse(model.simulate(parametersCsv)),
  writeOutput: () => {
    // Every part becomes a Blob, which the browser can keep outside the memory of Python
    const parts = [], rows = model.scenarios.shape[0];
    for (let row = 0; row < rows; row += model.ROWS_PER_PART) {
      const path = model.write_output(row);
      parts.push(new Blob([python.FS.readFile(path)]));
      python.FS.unlink(path);
      self.postMessage({ progress: Math.min(1, (row + model.ROWS_PER_PART) / rows) });
    }
    return new Blob(parts, { type: "text/csv" });
  },
};

self.onmessage = async ({ data: { action, argument } }) => {
  try {
    await started;
    const result = await actions[action](argument);
    self.postMessage({ result });
  } catch (error) {
    self.postMessage({ error: String(error.message ?? error) });
  }
};
