# MedBot

MedBot is an academic simulator for managing hospital inventory through Greek-language commands. A user can ask how much stock is available, locate an item, or request supplies. The dashboard shows the assistant’s response, the tools selected to carry out the request, and the resulting inventory. All examples use synthetic data.

## Run the dashboard on Windows

Use **64-bit Python 3.12**, an internet connection for the initial installation, and a web browser. The dashboard runs on your computer. You can try the **Rule-based** mode without an API key.

1. On the [GitHub repository page](https://github.com/kwstakhc/MedBot), select **Code → Download ZIP**. If you already have the ZIP by email, start with that file.
2. Right-click the ZIP and choose **Extract All**. Open the extracted folder containing `gradio_app.py` and `requirements.txt`. In File Explorer, type `powershell` in the address bar and press Enter. This opens a terminal in the correct folder.
3. Create a virtual environment and install the dependencies. Run each line separately and wait for it to finish.

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. Start the dashboard.

   ```powershell
   .\.venv\Scripts\python.exe gradio_app.py
   ```

5. Keep PowerShell open. In your browser, open the **local URL printed in the terminal**, usually `http://127.0.0.1:7860`. Under **NLU approach (LLM modes use Gemini cloud)**, change the default **Single LLM Agent** to **Rule-based** for your first session.

To stop the server, press **Ctrl+C** in PowerShell. On subsequent visits, open PowerShell in the same folder and repeat steps 4 and 5.

## Try a stock inquiry

Leave the role set to `nurse` and the location set to **Φαρμακείο** (Pharmacy). In the **Συνομιλία** (Chat) tab, enter the following question and select **Αποστολή** (Send).

> Πόσες σύριγγες 5ml έχουμε;

This asks “How many 5 mL syringes do we have?” The reply reports the available quantity. Expand **Σχέδιο και ίχνος εκτέλεσης** (Plan and execution trace) to see the `inventory.check_stock` tool. Open **Απόθεμα** (Inventory) to inspect quantities by batch and location. A stock inquiry leaves the quantities unchanged.

**Verified first run.** With a fresh copy of the public repository on Windows, Python 3.12.3, and Gradio 6.34.0, the dashboard opened locally and this request returned 60 syringes from the initial inventory. The check used Rule-based mode without an API key.

## Choose a processing mode

| Dashboard option | How MedBot handles a command | Requirements |
| --- | --- | --- |
| **Rule-based** | Parses the command locally and executes the matching inventory tools. | Works offline after installation. |
| **Hybrid (Gemini cloud)** | Uses the local parser first and requests a Gemini interpretation when confidence is low. | An internet connection and a Gemini API key for cloud requests. |
| **Single LLM Agent** (default) | Asks Gemini to propose a sequence of tools. MedBot validates the plan before executing it locally. | An internet connection, a Gemini API key, and access to a configured model. |

For either cloud mode, create a plain-text file named exactly `.env` beside `gradio_app.py`. Add the line below, replace the placeholder with your own key, save the file, and restart the dashboard. Keep this file private. Cloud requests include the redacted command and relevant simulation context. [Model configuration](docs/model_configuration.md)

```dotenv
GEMINI_API_KEY=your_api_key_here
```

## Troubleshooting

| What you see | What to do |
| --- | --- |
| PowerShell cannot find `py` or reports that Python 3.12 is unavailable. | Install [Python for Windows](https://www.python.org/downloads/windows/) with the Python launcher, reopen PowerShell, and check that `py -3.12 --version` prints a 3.12 version. |
| Python cannot find `gradio_app.py` or pip cannot find `requirements.txt`. | Open the extracted folder that contains both files, then open PowerShell from its address bar. |
| The browser cannot connect to the dashboard. | Check that the launch command is still running and use the exact local URL it prints. The port may differ if another application is already using 7860. |
| The dashboard opens but the first command reports a Gemini error. | Select **Rule-based** and send the command again. For a cloud session, check the key, model access, and connection. |

## Implementation and evaluation

The Gradio interface passes commands to a planner and a registry of inventory tools. The local executor checks tool arguments and simulation rules before applying a change. Inventory snapshots persist between sessions in `data/medbot.sqlite3`. Set `MEDBOT_DB_PATH` before launch to choose a different database. The simulated roles and authorization controls are intended for academic demonstrations.

To run the regression suite, audit the dataset, or evaluate the annotated scenarios, run the corresponding command from the project folder. These commands are optional for dashboard users.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m src.audit_dataset
.\.venv\Scripts\python.exe -m src.evaluate_agent --output benchmark_agent
```

The evaluator writes `benchmark_agent.csv` and `benchmark_agent.md`. The scenario set is small and intended for development. The optional legacy training experiments use additional packages listed in `requirements-legacy-models.txt`.

- [Architecture and execution flow](docs/architecture.md)
- [Inventory tools and validation](docs/tool_registry.md)
- [Dataset and annotations](docs/dataset.md)
- [Evaluation methodology](docs/experimental_methodology.md)
- [Tests and coverage limits](docs/testing.md)
