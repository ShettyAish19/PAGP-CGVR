
from flask import Flask, request, jsonify
from flask_cors import CORS
import subprocess
import os
import json

app = Flask(__name__)
CORS(app)

# Resolve the runner next to this file, so the server works from any working directory.
RUNNER = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "build", "Release", "VisualizationRunner.exe"
)

MAX_SPHERES = 100000


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "ok": os.path.isfile(RUNNER),
        "runner": os.path.basename(RUNNER),
        "runnerFound": os.path.isfile(RUNNER),
        "cpuCores": os.cpu_count(),
    })


@app.route("/collision", methods=["POST"])
def collision():
    data = request.get_json()

    algorithm = data.get("algorithm", "BruteForce")
    mode = data.get("mode", "CPU")
    threads = int(data.get("threads", 4))
    cell_size = float(data.get("cellSize", 2.0))
    spheres = data.get("spheres", [])

    allowed_algorithms = {
        "AUTO",
        "BruteForce",
        "UniformGrid",
        "SpatialHashing",
        "SweepAndPrune"
    }

    if algorithm not in allowed_algorithms:
        return jsonify({"error": "Invalid algorithm"}), 400

    if mode not in ("CPU", "OpenMP"):
        return jsonify({"error": "Invalid execution mode"}), 400

    if len(spheres) > MAX_SPHERES:
        return jsonify({"error": "Too many spheres"}), 400

    if not os.path.isfile(RUNNER):
        return jsonify({"error": "VisualizationRunner.exe not built: " + RUNNER}), 500

    lines = [
        f"{algorithm} {mode} {threads} "
        f"{cell_size} {len(spheres)}"
    ]

    for s in spheres:
        lines.append(
            f"{int(s['id'])} {float(s['x'])} "
            f"{float(s['y'])} {float(s['z'])} "
            f"{float(s['radius'])}"
        )

    try:
        result = subprocess.run(
            [RUNNER],
            input="\n".join(lines) + "\n",
            capture_output=True,
            text=True,
            timeout=15
        )

        if result.returncode != 0:
            return jsonify({
                "error": result.stderr.strip()
            }), 500

        return jsonify(json.loads(result.stdout))

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
