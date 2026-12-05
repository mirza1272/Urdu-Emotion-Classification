# Podcast Emotion app

Upload one transcribed Urdu podcast episode (CSV with `start_s` and `transcript`) and get the emotion of every clip, the emotion share per 5-minute bin, a clip timeline and a downloadable table.

## Files
- `app.py`, `style.css`, `.streamlit/config.toml`: the app
- `models/`: the model files for the **Model** dropdown: `run1.pt`, `run2.pt`, `run3.pt`. Run 2 and run 3 have exactly the same weights. An optional `plain.pt` (the plain text model from `train_app_model.ipynb`, one folder up) shows up at the top of the dropdown when it is in this folder
- `requirements.txt`: CPU-only packages (tested with Streamlit 1.67, torch 2.15 CPU, transformers 5.25)

## Run locally
```bash
cd app
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Open the link that Streamlit prints (normally http://localhost:8501), choose a model, and upload a CSV with the columns `start_s` and `transcript`. There are ready files in `../test_csvs/`. Press `Ctrl + C` in the terminal to stop.

The first start downloads the E5 language model (about 1.1 GB). If you see "No model file found", the `models` folder is empty. If you see "This model file could not be loaded", a wrong file is in `models`.

## Deploy (Streamlit Community Cloud)
1. Push this folder to a GitHub repository: the code, the files in `models/` and nothing else. **No CSV, audio or labels**, the course data rules forbid it (`.gitignore` blocks CSV and audio).
2. share.streamlit.io, New app, pick the repository, main file `app.py`.
3. The first start downloads the E5 encoder (about 1.1 GB), so it takes a few minutes. After that the model stays cached.

## Test before the viva
Upload an episode that was not used for training, take a screenshot for the report, and check that a CSV without `transcript` shows a clear error.
