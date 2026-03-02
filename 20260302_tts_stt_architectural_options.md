# TTS & STT Architectural Options (2026-03-02)

## Overview
This document outlines the trade-offs between local (macOS), client-side (Chrome/WASM), and server-side (K8s) implementations for Speech-to-Text (STT) and Text-to-Speech (TTS), specifically looking at ways to leverage M-series hardware and modern browser APIs.

## 1. Option: Native M-Series "Local Worker" (The `voxmlx` Path)
Leverage the M1/M2/M3 chips as specialized worker nodes.

*   **Pros:**
    *   **Performance:** Uses MLX/MPS for near-instant inference.
    *   **Cost:** Uses existing hardware (no cloud GPU costs).
    *   **Status:** Currently working "awesome" in `dev-external/voxmlx`.
*   **Cons:**
    *   **Reliability:** Harder to manage in K8s (requires hybrid cluster or custom agents).
    *   **Scale:** Limited by the number of physical MacBooks available.
*   **Best for:** Internal team tools, development, and high-fidelity local demos.

## 2. Option: Chrome On-Device AI (`Prompt API`)
Use Chrome's built-in Gemini Nano for STT and `chrome.tts` for output.

*   **Pros:**
    *   **Zero Infrastructure:** No server needed.
    *   **Privacy:** Audio never leaves the machine.
    *   **Integration:** Can capture audio directly from web pages (e.g., WhatsApp/Slack).
*   **Cons:**
    *   **Bleeding Edge:** Requires Chrome 130+ and specific flags/Origin Trials.
    *   **Latency:** Gemini Nano is optimized for text; multimodal (audio) is still evolving.
*   **Reference:** `../my-speech-google-chrome/IDEA.md`.

## 3. Option: WebAssembly (WASM) & WebGPU
Ship models like KittenTTS (as ONNX) or Whisper (as Whisper.cpp/WASM) to the browser.

*   **Pros:**
    *   **Universal:** Works on any modern browser.
    *   **Zero Server Cost:** Client hardware does the heavy lifting.
*   **Cons:**
    *   **Heavy Initial Load:** Users must download the model (50MB+).
    *   **Complex Toolchain:** Requires converting Python models to ONNX/WASM.
*   **Best for:** Public-facing web apps where server costs must be minimized.

## 4. Option: Standard K8s (Linux + ONNX)
Run optimized Python workers in standard containers.

*   **Pros:**
    *   **Scalability:** Standard K8s Horizontal Pod Autoscaling (HPA).
    *   **Portability:** Runs on any cloud provider.
*   **Cons:**
    *   **Speed:** CPU-only inference on Linux is significantly slower than M-series Neural Engines.
    *   **Cloud Cost:** High CPU/RAM requirements.
*   **Best for:** Enterprise production environments requiring 99.9% uptime.

## 5. Option: Cloud Managed (Google Gemini Live / Cloud TTS)
Direct API calls to Google.

*   **Pros:**
    *   **Highest Quality:** Neural2 voices and Gemini Live are state-of-the-art.
    *   **Zero Maintenance:** No models to manage.
*   **Cons:**
    *   **Cost:** Perpetual "per-character" or "per-minute" billing.
    *   **Privacy:** Audio sent to Google.
*   **Reference:** `../my-speech-google/src/my_speech_google/google_tts.py`.

## Comparison Table

| Feature | Local (Mac) | Chrome AI | WASM/WebGPU | K8s (Linux) | Cloud API |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Speed** | 🚀 1st | 🏎️ 3rd | 🏎️ 2nd | 🐢 5th | 🏎️ 2nd |
| **Cost (OpEx)**| $0 | $0 | $0 | $$$ | $$ |
| **Effort** | Low (Current) | High (New) | High (Porting) | Med | Low |
| **Stability** | Med | Low (Exp) | Med | High | High |

## Recommendations
1.  **Short-term:** Continue with the **M-Series Local Worker** for internal tools. It provides the best performance/cost ratio for the current team.
2.  **Exploration:** Investigate **Chrome Prompt API** (Option 2) for a seamless browser-based experience without any server-side Python dependencies.
3.  **Production (Scale):** If external scaling is needed, move to **Option 4 (ONNX on K8s)** but expect a drop in "snappiness" compared to the Mac.
