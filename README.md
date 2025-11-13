## Run instructions (generic)

This folder contains Python scripts and data files. Use either a virtual environment or your system Python to run the code.

Required files (keep in this folder):
- `Stocks_data.csv`
- `market_Factor_risk_Free.csv`
- One Python script to run (e.g., `Assignment_XXXX_Codes.py`)
- `requirements.txt`

Typical outputs (created after running the script, if applicable):
- `rolling_3m_returns.csv`
- `cumulative_returns.png`
- `performance_table.csv`
- `var_vs_realized.png`

### Option A: With a virtual environment (recommended)
1) Create and activate the environment
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```
2) Install dependencies
```bash
pip install -r requirements.txt
```
3) Run the script (replace file name with your script)
```bash
python Assignment_2022CSB1093_Codes.py
```
4) Deactivate when done (optional)
```bash
deactivate
```

### Option B: Without a virtual environment
1) Install dependencies for your user account
```bash
pip3 install --user -r requirements.txt
```
2) Run the script (replace file name with your script)
```bash
python3 Assignment_2022CSB1093_Codes.py
```

### Notes
- Keep the CSV files in the same folder as the Python script.
- Use `python`/`pip` or `python3`/`pip3` depending on your system setup.
- If multiple scripts are present, run the one you intend to execute by changing the file name in the command.
