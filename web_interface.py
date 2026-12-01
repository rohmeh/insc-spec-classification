
#!/usr/bin/env python3

"""
Single-file web interface for the insect species recognition pipeline.

Launch:
    python web_interface.py

Open:
    http://127.0.0.1:5000
"""

import io
import os
import threading
import traceback
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr

from flask import (
    Flask,
    jsonify,
    request,
    render_template_string,
    send_from_directory,
)

from huggingface_hub import HfApi

from config.arguments import parse_args
from training.inference import phase_infer


# =============================================================================
# APPLICATION CONFIGURATION
# =============================================================================

app = Flask(__name__)

# Local application only.
HOST = "127.0.0.1"
PORT = 5000

PROJECT_ROOT = Path(__file__).resolve().parent

HF_TOKEN = None

task_lock = threading.Lock()

task_state = {
    "running": False,
    "status": "idle",
    "logs": "",
    "results": [],
    "error": None,
    "output_dir": None,
}


# =============================================================================
# LOG CAPTURE
# =============================================================================

class LogWriter:

    def write(self, message):

        if not message:
            return

        with task_lock:
            task_state["logs"] += message

            # Prevent unlimited browser log accumulation.
            task_state["logs"] = task_state["logs"][-50000:]

    def flush(self):
        pass


# =============================================================================
# BACKGROUND INFERENCE
# =============================================================================

def run_inference(settings, token):

    global task_state

    try:

        with task_lock:
            task_state["running"] = True
            task_state["status"] = "running"
            task_state["logs"] = ""
            task_state["results"] = []
            task_state["error"] = None

        print("\n" + "=" * 70)
        print("INSECT SPECIES RECOGNITION - WEB INFERENCE")
        print("=" * 70)

        # Reuse the existing argument parser and its defaults.
        cfg = parse_args(["--phase", "infer"])

        # -------------------------------------------------------------
        # Apply interface configuration
        # -------------------------------------------------------------

        cfg.hf_token = token

        cfg.inference_input_dir = settings["input_dir"]
        cfg.inference_checkpoint_dir = settings["checkpoint_dir"]
        cfg.inference_output_dir = settings["output_dir"]

        cfg.inference_model = settings["model"]
        cfg.inference_frame_interval = settings["frame_interval"]
        cfg.inference_batch_size = settings["batch_size"]

        cfg.inference_specimen_aggregation = settings["aggregation"]

        cfg.img_size = settings["img_size"]

        cfg.sam_text_prompt = settings["text_prompt"]

        cfg.photo_confidence = settings["photo_confidence"]
        cfg.sam_confidence = settings["video_confidence"]

        cfg.padding_factor = settings["padding_factor"]

        print("\nConfiguration:")
        for key, value in settings.items():
            print(f"  {key}: {value}")

        print("\nStarting inference...\n")

        # -------------------------------------------------------------
        # Run existing inference pipeline
        # -------------------------------------------------------------

        log_writer = LogWriter()

        with redirect_stdout(log_writer), redirect_stderr(log_writer):

            results = phase_infer(cfg)

        with task_lock:
            task_state["results"] = results or []
            task_state["status"] = "completed"
            task_state["running"] = False

        print("\nInference completed successfully.")

    except Exception as e:

        error_message = traceback.format_exc()

        with task_lock:
            task_state["error"] = str(e)
            task_state["status"] = "error"
            task_state["running"] = False
            task_state["logs"] += "\n" + error_message


# =============================================================================
# AUTHENTICATION
# =============================================================================

@app.route("/authenticate", methods=["POST"])
def authenticate():

    global HF_TOKEN

    data = request.get_json(silent=True) or {}

    token = data.get("token", "").strip()

    if not token:
        return jsonify({
            "success": False,
            "message": "Please enter your Hugging Face token."
        }), 400

    try:

        # Validate token against Hugging Face.
        api = HfApi()

        user_info = api.whoami(token=token)

        HF_TOKEN = token

        username = user_info.get("name", "Authenticated user")

        return jsonify({
            "success": True,
            "username": username,
            "message": "Hugging Face authentication successful."
        })

    except Exception as e:

        HF_TOKEN = None

        return jsonify({
            "success": False,
            "message": f"Authentication failed: {e}"
        }), 401


@app.route("/logout", methods=["POST"])
def logout():

    global HF_TOKEN

    HF_TOKEN = None

    return jsonify({
        "success": True,
        "message": "Authentication cleared."
    })


# =============================================================================
# START INFERENCE
# =============================================================================

@app.route("/start", methods=["POST"])
def start_inference():

    if not HF_TOKEN:
        return jsonify({
            "success": False,
            "message": "Authenticate with Hugging Face first."
        }), 401

    with task_lock:

        if task_state["running"]:
            return jsonify({
                "success": False,
                "message": "Inference is already running."
            }), 409

    data = request.get_json(silent=True) or {}

    try:

        settings = {
            "input_dir": str(data.get("input_dir", "Inference-Input")).strip(),
            "checkpoint_dir": str(
                data.get("checkpoint_dir", "CV-Train-Outputs")
            ).strip(),
            "output_dir": str(
                data.get("output_dir", "CV-Inference-Outputs")
            ).strip(),

            "model": data.get("model", "ConvNeXt-Tiny"),

            "frame_interval": int(data.get("frame_interval", 5)),
            "batch_size": int(data.get("batch_size", 32)),
            "img_size": int(data.get("img_size", 308)),

            "aggregation": data.get("aggregation", "majority"),

            "text_prompt": str(
                data.get("text_prompt", "insect")
            ).strip(),

            "photo_confidence": float(
                data.get("photo_confidence", 0.50)
            ),

            "video_confidence": float(
                data.get("video_confidence", 0.80)
            ),

            "padding_factor": float(
                data.get("padding_factor", 0.02)
            ),
        }

        # -------------------------------------------------------------
        # Validate configuration
        # -------------------------------------------------------------

        if not settings["input_dir"]:
            raise ValueError("Input directory cannot be empty.")

        if not settings["checkpoint_dir"]:
            raise ValueError("Checkpoint directory cannot be empty.")

        if not settings["output_dir"]:
            raise ValueError("Output directory cannot be empty.")

        if not Path(settings["input_dir"]).is_dir():
            raise ValueError(
                f"Input directory does not exist: {settings['input_dir']}"
            )

        if not Path(settings["checkpoint_dir"]).is_dir():
            raise ValueError(
                "Checkpoint directory does not exist: "
                f"{settings['checkpoint_dir']}"
            )

        if settings["model"] not in {
            "ResNet-101",
            "ConvNeXt-Tiny",
            "EfficientNetV2-S",
            "Swin-Tiny",
        }:
            raise ValueError("Invalid classification model.")

        if settings["aggregation"] not in {"majority", "weighted"}:
            raise ValueError("Invalid aggregation method.")

        if settings["frame_interval"] < 1:
            raise ValueError("Frame interval must be at least 1.")

        if settings["batch_size"] < 1:
            raise ValueError("Batch size must be at least 1.")

        if settings["img_size"] < 1:
            raise ValueError("Image size must be positive.")

        if not settings["text_prompt"]:
            raise ValueError("SAM3 text prompt cannot be empty.")

        for key in ("photo_confidence", "video_confidence"):
            if not 0 <= settings[key] <= 1:
                raise ValueError(f"{key} must be between 0 and 1.")

        if not 0 <= settings["padding_factor"] <= 1:
            raise ValueError("Padding factor must be between 0 and 1.")

        # Resolve output directory relative to the project root.
        output_dir = Path(settings["output_dir"])

        if not output_dir.is_absolute():
            output_dir = PROJECT_ROOT / output_dir

        settings["output_dir"] = str(output_dir)

        with task_lock:
            task_state["output_dir"] = str(output_dir)

        # -------------------------------------------------------------
        # Run inference in a background thread
        # -------------------------------------------------------------

        worker = threading.Thread(
            target=run_inference,
            args=(settings, HF_TOKEN),
            daemon=True,
        )

        worker.start()

        return jsonify({
            "success": True,
            "message": "Inference started successfully."
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "message": str(e)
        }), 400


# =============================================================================
# TASK STATUS
# =============================================================================

@app.route("/status")
def get_status():

    with task_lock:

        return jsonify({
            "running": task_state["running"],
            "status": task_state["status"],
            "logs": task_state["logs"],
            "results": task_state["results"],
            "error": task_state["error"],
        })


# =============================================================================
# DOWNLOAD RESULTS
# =============================================================================

@app.route("/download/<filename>")
def download_result(filename):

    if filename not in {
        "frame_predictions.csv",
        "specimen_predictions.csv",
    }:
        return "File not available.", 404

    with task_lock:
        output_dir = task_state["output_dir"]
        status = task_state["status"]

    if not output_dir or status != "completed":
        return "Inference results are not ready.", 404

    return send_from_directory(
        output_dir,
        filename,
        as_attachment=True
    )


# =============================================================================
# HTML + CSS + JAVASCRIPT
# =============================================================================

HTML = r"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>INSC-SPEC | Inference</title>

<style>

:root {
    --bg: #f5f7f6;
    --card: #ffffff;
    --text: #202b27;
    --muted: #78837e;
    --green: #237b55;
    --green-light: #e7f3eb;
    --border: #e3e9e5;
    --red: #c74747;
    --orange: #b7791f;
}

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: Inter, "Segoe UI", Arial, sans-serif;
}

.container {
    max-width: 1150px;
    margin: auto;
    padding: 35px 22px;
}

.header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 30px;
}

.header h1 {
    font-size: 25px;
    margin: 0;
    letter-spacing: -0.7px;
}

.header p {
    color: var(--muted);
    font-size: 13px;
    margin-top: 7px;
}

.logo {
    background: var(--green-light);
    color: var(--green);
    padding: 13px;
    border-radius: 12px;
    font-size: 24px;
}

.card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 23px;
    margin-bottom: 19px;
}

.section-title {
    font-size: 16px;
    font-weight: 650;
    margin: 0 0 7px;
}

.section-description {
    font-size: 13px;
    color: var(--muted);
    margin-bottom: 20px;
    line-height: 1.5;
}

.phase-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
}

.phase {
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 17px;
    background: white;
    cursor: pointer;
    text-align: left;
    transition: 0.2s;
}

.phase:hover {
    border-color: var(--green);
}

.phase.active {
    border: 2px solid var(--green);
    background: var(--green-light);
}

.phase strong {
    display: block;
    margin-bottom: 7px;
}

.phase span {
    font-size: 12px;
    color: var(--muted);
}

.status-pill {
    display: inline-block;
    border-radius: 20px;
    padding: 5px 9px;
    font-size: 11px;
    font-weight: 600;
    background: #fff1dc;
    color: var(--orange);
}

.status-success {
    background: var(--green-light);
    color: var(--green);
}

.status-error {
    background: #fce8e8;
    color: var(--red);
}

.grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 17px;
}

.field {
    margin-bottom: 17px;
}

label {
    display: block;
    font-size: 12px;
    font-weight: 650;
    margin-bottom: 7px;
}

input, select {
    width: 100%;
    padding: 11px 12px;
    border: 1px solid var(--border);
    border-radius: 8px;
    font-size: 13px;
    background: white;
    color: var(--text);
    outline: none;
}

input:focus, select:focus {
    border-color: var(--green);
}

input[type="range"] {
    padding: 0;
    accent-color: var(--green);
}

input[type="password"] {
    letter-spacing: 1px;
}

.field-note {
    font-size: 11px;
    color: var(--muted);
    margin-top: 6px;
}

.range-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.range-value {
    font-size: 12px;
    color: var(--green);
    font-weight: 700;
}

.button {
    padding: 12px 19px;
    border: none;
    border-radius: 8px;
    background: var(--green);
    color: white;
    font-size: 13px;
    font-weight: 650;
    cursor: pointer;
}

.button:hover {
    filter: brightness(0.94);
}

.button:disabled {
    opacity: 0.45;
    cursor: not-allowed;
}

.button-secondary {
    background: #eef2ef;
    color: var(--text);
}

.button-danger {
    background: #fce8e8;
    color: var(--red);
}

.full-button {
    width: 100%;
    padding: 15px;
    font-size: 14px;
}

.message {
    padding: 11px 13px;
    border-radius: 8px;
    font-size: 12px;
    margin-top: 12px;
    line-height: 1.5;
}

.message.success {
    background: var(--green-light);
    color: var(--green);
}

.message.error {
    background: #fce8e8;
    color: var(--red);
}

.message.info {
    background: #edf3fa;
    color: #355d85;
}

.hidden {
    display: none !important;
}

.terminal {
    background: #17211d;
    color: #c8d8ce;
    border-radius: 10px;
    padding: 17px;
    height: 300px;
    overflow-y: auto;
    font-family: Consolas, monospace;
    font-size: 11px;
    line-height: 1.65;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.terminal-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
}

.terminal-header span {
    font-size: 12px;
    font-weight: 650;
}

.result-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    margin-top: 10px;
}

.result-table th,
.result-table td {
    text-align: left;
    padding: 12px 9px;
    border-bottom: 1px solid var(--border);
}

.result-table th {
    color: var(--muted);
    font-weight: 650;
}

.result-table td {
    overflow-wrap: anywhere;
}

.result-wrapper {
    overflow-x: auto;
}

.downloads {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 17px;
}

.footer {
    color: var(--muted);
    text-align: center;
    font-size: 11px;
    padding: 15px;
}

@media(max-width: 700px) {

    .grid {
        grid-template-columns: 1fr;
        gap: 0;
    }

    .phase-grid {
        grid-template-columns: 1fr;
    }

    .header h1 {
        font-size: 20px;
    }

    .container {
        padding: 20px 13px;
    }

}

</style>

</head>

<body>

<div class="container">

    <div class="header">

        <div>
            <h1>INSC-SPEC: Specimen-Level Insect Species Recognition</h1>
            <p>Rohan Mehra, Daphné Demazier, Barthélémy Serres, Sébastien Moreau, Gilles Venturini</p>
        </div>

        <div class="logo">✳</div>

    </div>


    <!-- AUTHENTICATION -->

    <div class="card">

        <h2 class="section-title">01 / Hugging Face Authentication</h2>

        <p class="section-description">
            Authenticate to access the SAM3 model.
            Your token is kept in the running Python process and is not
            saved to a configuration file.
        </p>

        <div class="grid">

            <div class="field">

                <label>Hugging Face access token</label>

                <input
                    type="password"
                    id="hfToken"
                    placeholder="hf_..."
                    autocomplete="off"
                >

            </div>

            <div style="display:flex;align-items:end;gap:9px;margin-bottom:17px">

                <button class="button" id="authButton" onclick="authenticate()">
                    Authenticate
                </button>

                <button
                    class="button button-secondary hidden"
                    id="logoutButton"
                    onclick="logout()"
                >
                    Logout
                </button>

            </div>

        </div>

        <div id="authMessage"></div>

    </div>


    <!-- PHASE SELECTION -->

    <div class="card">

        <h2 class="section-title">02 / Pipeline Phase</h2>

        <p class="section-description">
            Select the pipeline phase you want to execute.
        </p>

        <div class="phase-grid">

            <button class="phase" onclick="selectPhase('prep')" id="phasePrep">

                <strong>◈ Data Preparation</strong>

                <span>Dataset preparation and SAM3 cropping</span>

                <br><br>

                <span class="status-pill">Terminal only</span>

            </button>


            <button class="phase" onclick="selectPhase('train')" id="phaseTrain">

                <strong>◉ Model Training</strong>

                <span>Cross-validation and model training</span>

                <br><br>

                <span class="status-pill">Terminal only</span>

            </button>


            <button class="phase active" onclick="selectPhase('infer')" id="phaseInfer">

                <strong>◎ Inference</strong>

                <span>Recognise insect species from photos and videos</span>

                <br><br>

                <span class="status-pill status-success">Available</span>

            </button>

        </div>

        <div id="phaseMessage" class="message info hidden"></div>

    </div>


    <!-- INFERENCE CONFIGURATION -->

    <div id="inferencePanel">

        <div class="card">

            <h2 class="section-title">03 / Inference Configuration</h2>

            <p class="section-description">
                Configure the input specimens, trained checkpoints,
                classification architecture and SAM3 detection settings.
                Default values match your current Python configuration.
            </p>


            <h3 class="section-title" style="font-size:13px;margin-bottom:16px">
                Directories
            </h3>

            <div class="grid">

                <div class="field">
                    <label>Inference input directory</label>
                    <input id="inputDir" value="Inference-Input">
                    <div class="field-note">
                        Root directory containing specimen folders.
                    </div>
                </div>

                <div class="field">
                    <label>Checkpoint directory</label>
                    <input id="checkpointDir" value="CV-Train-Outputs">
                    <div class="field-note">
                        Must contain checkpoints and label_map.json.
                    </div>
                </div>

                <div class="field">
                    <label>Inference output directory</label>
                    <input id="outputDir" value="CV-Inference-Outputs">
                </div>

            </div>


            <hr style="border:0;border-top:1px solid var(--border);margin:10px 0 20px">


            <h3 class="section-title" style="font-size:13px;margin-bottom:16px">
                Classification model
            </h3>

            <div class="grid">

                <div class="field">

                    <label>Architecture</label>

                    <select id="model">

                        <option>ConvNeXt-Tiny</option>
                        <option>ResNet-101</option>
                        <option>EfficientNetV2-S</option>
                        <option>Swin-Tiny</option>

                    </select>

                </div>

                <div class="field">

                    <label>Image size</label>

                    <input
                        type="number"
                        id="imgSize"
                        value="308"
                        min="1"
                    >

                </div>

            </div>


            <hr style="border:0;border-top:1px solid var(--border);margin:10px 0 20px">


            <h3 class="section-title" style="font-size:13px;margin-bottom:16px">
                Video and classification settings
            </h3>

            <div class="grid">

                <div class="field">

                    <div class="range-header">
                        <label>Video frame interval</label>
                        <span class="range-value" id="frameValue">5</span>
                    </div>

                    <input
                        type="range"
                        id="frameInterval"
                        min="1"
                        max="30"
                        value="5"
                        oninput="updateValue('frameInterval','frameValue')"
                    >

                    <div class="field-note">
                        Process one frame every N frames.
                    </div>

                </div>


                <div class="field">

                    <label>Inference batch size</label>

                    <input
                        type="number"
                        id="batchSize"
                        value="32"
                        min="1"
                        max="256"
                    >

                    <div class="field-note">
                        Number of detected crops classified per batch.
                    </div>

                </div>


                <div class="field">

                    <label>Specimen aggregation</label>

                    <select id="aggregation">

                        <option value="majority" selected>Majority voting</option>
                        <option value="weighted">Mean probability (weighted)</option>

                    </select>

                </div>

            </div>


            <hr style="border:0;border-top:1px solid var(--border);margin:10px 0 20px">


            <h3 class="section-title" style="font-size:13px;margin-bottom:16px">
                SAM3 detection settings
            </h3>

            <div class="grid">

                <div class="field">

                    <label>Text prompt</label>

                    <input id="textPrompt" value="insect">

                    <div class="field-note">
                        Example: insect, bee, hoverfly, fly.
                    </div>

                </div>


                <div class="field">

                    <div class="range-header">
                        <label>Photo confidence threshold</label>
                        <span class="range-value" id="photoValue">0.50</span>
                    </div>

                    <input
                        type="range"
                        id="photoConfidence"
                        min="0"
                        max="1"
                        step="0.01"
                        value="0.50"
                        oninput="updateValue('photoConfidence','photoValue',2)"
                    >

                </div>


                <div class="field">

                    <div class="range-header">
                        <label>Video confidence threshold</label>
                        <span class="range-value" id="videoValue">0.80</span>
                    </div>

                    <input
                        type="range"
                        id="videoConfidence"
                        min="0"
                        max="1"
                        step="0.01"
                        value="0.80"
                        oninput="updateValue('videoConfidence','videoValue',2)"
                    >

                </div>


                <div class="field">

                    <label>Crop padding factor</label>

                    <input
                        type="number"
                        id="paddingFactor"
                        value="0.02"
                        min="0"
                        max="1"
                        step="0.01"
                    >

                    <div class="field-note">
                        Proportional padding around the detected insect.
                    </div>

                </div>

            </div>


            <div style="margin-top:10px">

                <button
                    class="button full-button"
                    id="startButton"
                    onclick="startInference()"
                    disabled
                >
                    ▶ &nbsp; START INFERENCE
                </button>

                <div id="startMessage"></div>

            </div>

        </div>


        <!-- EXECUTION -->

        <div class="card">

            <div class="terminal-header">

                <span>04 / Execution Console</span>

                <span id="executionStatus" class="status-pill">
                    Idle
                </span>

            </div>

            <div class="terminal" id="terminal">
Waiting for inference...
            </div>

        </div>


        <!-- RESULTS -->

        <div class="card hidden" id="resultsPanel">

            <h2 class="section-title">05 / Inference Results</h2>

            <p class="section-description">
                Specimen-level classification results.
            </p>

            <div class="result-wrapper">

                <table class="result-table">

                    <thead>
                        <tr>
                            <th>Specimen</th>
                            <th>Predicted species</th>
                            <th>Confidence</th>
                            <th>Frames</th>
                            <th>Status</th>
                        </tr>
                    </thead>

                    <tbody id="resultsBody"></tbody>

                </table>

            </div>

            <div class="downloads">

                <a href="/download/specimen_predictions.csv"
                   class="button"
                   style="text-decoration:none">
                    ↓ Specimen predictions
                </a>

                <a href="/download/frame_predictions.csv"
                   class="button button-secondary"
                   style="text-decoration:none">
                    ↓ Frame predictions
                </a>

            </div>

        </div>

    </div>


    <div class="footer">
        Insect Species Recognition Pipeline · Local Web Interface
    </div>

</div>


<script>

// ================================================================
// GLOBAL STATE
// ================================================================

let authenticated = false;
let polling = null;


// ================================================================
// PHASE SELECTION
// ================================================================

function selectPhase(phase) {

    document.querySelectorAll(".phase").forEach(button => {
        button.classList.remove("active");
    });

    document.getElementById(
        phase === "prep" ? "phasePrep" :
        phase === "train" ? "phaseTrain" :
        "phaseInfer"
    ).classList.add("active");

    const panel = document.getElementById("inferencePanel");
    const message = document.getElementById("phaseMessage");

    if (phase === "infer") {

        panel.classList.remove("hidden");
        message.classList.add("hidden");

    } else {

        panel.classList.add("hidden");
        message.classList.remove("hidden");

        const command = phase === "prep"
            ? "python main.py --phase prep"
            : "python main.py --phase train";

        message.textContent =
            "This phase is currently under development in the web interface. " +
            "Please execute it through your terminal: " + command;

    }

}


// ================================================================
// AUTHENTICATION
// ================================================================

async function authenticate() {

    const token = document.getElementById("hfToken").value.trim();

    const message = document.getElementById("authMessage");
    const button = document.getElementById("authButton");

    if (!token) {

        showMessage(message, "Please enter your Hugging Face token.", "error");
        return;

    }

    button.disabled = true;
    button.textContent = "Authenticating...";

    try {

        const response = await fetch("/authenticate", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({ token })

        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.message);
        }

        authenticated = true;

        document.getElementById("hfToken").value = "";
        document.getElementById("hfToken").placeholder =
            "Token configured successfully";

        document.getElementById("hfToken").disabled = true;

        document.getElementById("logoutButton").classList.remove("hidden");

        showMessage(
            message,
            "Authenticated successfully as " + data.username + ".",
            "success"
        );

        document.getElementById("startButton").disabled = false;

    } catch (error) {

        authenticated = false;

        showMessage(message, error.message, "error");

    } finally {

        button.disabled = false;
        button.textContent = "Authenticate";

    }

}


async function logout() {

    await fetch("/logout", { method: "POST" });

    authenticated = false;

    document.getElementById("hfToken").disabled = false;
    document.getElementById("hfToken").value = "";
    document.getElementById("hfToken").placeholder = "hf_...";

    document.getElementById("logoutButton").classList.add("hidden");

    document.getElementById("startButton").disabled = true;

    showMessage(
        document.getElementById("authMessage"),
        "Authentication cleared.",
        "info"
    );

}


// ================================================================
// RANGE INPUTS
// ================================================================

function updateValue(inputId, outputId, decimals = 0) {

    const value = Number(
        document.getElementById(inputId).value
    );

    document.getElementById(outputId).textContent =
        value.toFixed(decimals);

}


// ================================================================
// MESSAGES
// ================================================================

function showMessage(element, message, type) {

    element.className = "message " + type;
    element.textContent = message;

}


// ================================================================
// CONFIGURATION
// ================================================================

function getSettings() {

    return {

        input_dir:
            document.getElementById("inputDir").value,

        checkpoint_dir:
            document.getElementById("checkpointDir").value,

        output_dir:
            document.getElementById("outputDir").value,

        model:
            document.getElementById("model").value,

        img_size:
            document.getElementById("imgSize").value,

        frame_interval:
            document.getElementById("frameInterval").value,

        batch_size:
            document.getElementById("batchSize").value,

        aggregation:
            document.getElementById("aggregation").value,

        text_prompt:
            document.getElementById("textPrompt").value,

        photo_confidence:
            document.getElementById("photoConfidence").value,

        video_confidence:
            document.getElementById("videoConfidence").value,

        padding_factor:
            document.getElementById("paddingFactor").value

    };

}


// ================================================================
// START INFERENCE
// ================================================================

async function startInference() {

    if (!authenticated) {
        alert("Authenticate with Hugging Face first.");
        return;
    }

    const button = document.getElementById("startButton");

    button.disabled = true;
    button.textContent = "Starting inference...";

    document.getElementById("resultsPanel").classList.add("hidden");

    document.getElementById("terminal").textContent =
        "Initialising inference...\n";

    document.getElementById("executionStatus").textContent =
        "Starting";

    try {

        const response = await fetch("/start", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify(getSettings())

        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(data.message);
        }

        document.getElementById("startMessage").textContent =
            "Inference started.";

        if (polling) clearInterval(polling);

        polling = setInterval(checkStatus, 1000);

    } catch (error) {

        showMessage(
            document.getElementById("startMessage"),
            error.message,
            "error"
        );

        button.disabled = false;
        button.textContent = "▶ START INFERENCE";

    }

}


// ================================================================
// STATUS AND LIVE LOGS
// ================================================================

async function checkStatus() {

    try {

        const response = await fetch("/status");

        const data = await response.json();

        const terminal = document.getElementById("terminal");

        terminal.textContent = data.logs || "Waiting for logs...";

        terminal.scrollTop = terminal.scrollHeight;

        const status = document.getElementById("executionStatus");

        status.textContent = data.status;

        if (data.status === "running") {

            status.className = "status-pill status-success";

        } else if (data.status === "error") {

            status.className = "status-pill status-error";

        } else if (data.status === "completed") {

            status.className = "status-pill status-success";

        }

        if (data.status === "completed") {

            clearInterval(polling);
            polling = null;

            document.getElementById("startButton").disabled = false;
            document.getElementById("startButton").textContent =
                "▶ START INFERENCE";

            displayResults(data.results);

        }

        if (data.status === "error") {

            clearInterval(polling);
            polling = null;

            document.getElementById("startButton").disabled = false;
            document.getElementById("startButton").textContent =
                "▶ START INFERENCE";

            showMessage(
                document.getElementById("startMessage"),
                data.error || "Inference failed.",
                "error"
            );

        }

    } catch (error) {

        console.error("Status polling error:", error);

    }

}


// ================================================================
// DISPLAY RESULTS
// ================================================================

function displayResults(results) {

    const panel = document.getElementById("resultsPanel");
    const body = document.getElementById("resultsBody");

    body.replaceChildren();

    for (const result of results) {

        const row = document.createElement("tr");

        const values = [

            result.Specimen ?? "Unknown",

            result.Predicted_Species ?? "No prediction",

            result.Confidence == null
                ? "N/A"
                : (Number(result.Confidence) * 100).toFixed(2) + "%",

            result.Num_Frames ?? 0,

            result.Status ?? "Unknown"

        ];

        for (const value of values) {

            const cell = document.createElement("td");

            cell.textContent = String(value);

            row.appendChild(cell);

        }

        body.appendChild(row);

    }

    panel.classList.remove("hidden");

}

</script>

</body>
</html>
"""


# =============================================================================
# MAIN PAGE
# =============================================================================

@app.route("/")
def index():
    return render_template_string(HTML)


# =============================================================================
# APPLICATION ENTRY POINT
# =============================================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("INSECT SPECIES RECOGNITION - WEB INTERFACE")
    print("=" * 60)

    print(f"\nProject directory: {PROJECT_ROOT}")

    print(f"\nOpen your browser at:")
    print(f"http://{HOST}:{PORT}")

    print("\nPress CTRL+C to stop the server.")

    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        threaded=True,
        use_reloader=False
    )
