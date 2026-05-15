# Project 7: Integrative Industry Synthesis

## Project Description

This project integrates methods and artifacts from Projects 1 through 6 into a single **Weather Intelligence Agent** for the US meteorology and climate domain.

The system is a multi-tool agentic assistant that goes beyond basic weather lookup. Given a US location it can:

- Fetch live NWS alerts, forecasts, and current observations (Project 6)
- Retrieve and summarise the latest Area Forecast Discussion from the local Weather Forecast Office (Project 5)
- Provide historical climate context using Berkeley Earth temperature anomalies and Mauna Loa CO₂ data (Project 1)
- Analyse regional severe-weather risk from the NOAA Storm Events Database (Project 2)
- Fetch a nearby public webcam image and classify the visible cloud type with a ResNet-18 model (Project 4)

The agent uses OpenAI function calling to decide which tools to invoke based on the user's query, following the ReAct-style reasoning pattern established in Project 6. Each tool is implemented as a clean Python class in the `tools/` package; the orchestration and evaluation live in the main notebook.

The formal write-up and citations are in `Reflective_Synthesis_Paper.pdf`.

## How to Run

This project was developed and tested with **Python 3.12**.

1. Clone this repository and `cd` into it.
2. (Recommended) create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Set your API keys as environment variables:

   ```bash
   export OPENAI_API_KEY="your-key-here"
   export WINDY_API_KEY="your-key-here"
   ```

   - OpenAI API key: required for the agent's LLM reasoning
   - Windy Webcams API key: free at https://api.windy.com/keys, required for the cloud-classifier webcam tool

5. Open `integrated_system.ipynb` in Jupyter (or VS Code / Cursor) and run all cells from top to bottom.

The notebook calls the NWS API and Windy Webcams API (lightweight, free) and the OpenAI API (key required). All API calls should complete within seconds.

## Project Structure

```
p7/
├── README.md
├── requirements.txt
├── architecture_diagram.png
├── integrated_system.ipynb          # Main notebook: orchestration, demos, evaluation
├── tools/
│   ├── __init__.py
│   ├── weather_api.py               # Project 6: NWS geocoding, alerts, forecast, observations
│   ├── forecast_discussion.py       # Project 5: Fetch latest real AFD from NWS
│   ├── climate_context.py           # Project 1: Historical temperature and CO₂ trends
│   ├── storm_analysis.py            # Project 2: Regional severe-weather statistics
│   └── cloud_classifier.py          # Project 4: Webcam image cloud-type classification
├── data/
│   └── .gitkeep
└── checkpoints/
    └── .gitkeep
```

## Integration Summary

| Tool Module | Source Project | AI Domain | What It Provides |
|---|---|---|---|
| `weather_api.py` | Project 6 | Agentic AI | Live NWS geocoding, alerts, forecast, observations |
| `forecast_discussion.py` | Project 5 | Generative AI / NLP | Latest real Area Forecast Discussion from the local WFO |
| `climate_context.py` | Project 1 | Data analysis / EDA | Historical temperature anomaly and CO₂ trends |
| `storm_analysis.py` | Project 2 | Statistical analysis | Regional tornado and severe-weather risk statistics |
| `cloud_classifier.py` | Project 4 | Deep learning | Webcam cloud-type classification via ResNet-18 |
