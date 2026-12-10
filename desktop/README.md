# FraudShield desktop (Tauri 2)

The desktop app for FraudShield v2, in Eagle Eye's design system (tokens and
patterns from `Emerson-ind/eagle-eye/app`). Everything runs on this PC: the UI
talks to the local engine (FastAPI) at `http://127.0.0.1:8000`, and the app can
start that engine itself from **System → Start engine**.

## Pages
| Workspace | Page | What it shows |
|---|---|---|
| Overview | Dashboard | datasets on disk, champions, promoted improvements, red-team rounds, what needs attention |
| Blue team | Model Lab | every version per dataset, the improvement chart, and the **ledger**: what the system changed, the measured effect, and why it was or was not promoted |
| Blue team | Training | start a training job or the adaptive loop, live log |
| Blue team | Detectors | v1 per-modality detectors (being moved onto the v2 registry) |
| Red team | Adaptive loop | bandit posterior per attack type, what each round generated |
| Red team | Blind-spot map | recall per attack type on the frozen probe set, per version |
| Investigate | Scam episodes | roadmap P3, not built yet |
| Data | Datasets | the six research datasets and the red-team data; one-click Kaggle download |
| System | System | engine status / start, engine address, Ollama status |

## Run (Windows, PowerShell)
Prerequisites: Node 18+, Rust (rustup), the repo's `.venv` with `backend/requirements.txt` installed.

```powershell
cd D:\GITHUB\red_hat_vs_blue_hat_attack\desktop
npm install
npm run tauri dev        # development window with hot reload
npm run tauri build      # installer: src-tauri\target\release\bundle\nsis\FraudShield_0.2.0_x64-setup.exe
```

The shell finds the repository by walking up from where it runs; an installed
copy outside the repo needs `setx FRAUDSHIELD_REPO D:\GITHUB\red_hat_vs_blue_hat_attack`.
It prefers `.venv\Scripts\python.exe` and logs to `data\generated\engine.log`.

Browser-only alternative: start the engine (`cd backend; uvicorn api.main:app`) and run `npm run dev`, then open http://localhost:5174.
