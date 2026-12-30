# Calibo Campus Helpdesk AI

Type a fictional student request to see which campus team can help. The app uses a trained GRU to classify assessment, attendance, schedule and technical questions. It flags mixed or unclear requests for manual review and uses separate rules for facilities issues.

## Try it offline

Download and extract this repository, then open [app/index.html](app/index.html) in a browser. Keep the entire `app` folder together. Choose an example or enter your own message and select **Analyze Ticket**. No installation or API key is needed.

| Example message | Suggested route |
| --- | --- |
| Could I get an extension on my assignment? I need two more days. | Assessment Team |
| I was marked absent and my quiz score is missing. | Manual review |
| In my class the fan is not working. | Facilities & Maintenance |

![The helpdesk suggests the Assessment Team for an assignment extension](screenshots/01_Assessment.png)

## Run with Streamlit

From the repository root, use Python 3.12 and run the following commands.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed in the terminal.

## Explore the model

[Model_Training.ipynb](Model_Training.ipynb) compares the GRU with a TF-IDF logistic regression baseline on [240 fictional tickets](data/Student_Helpdesk_Tickets.csv). The GRU scored highest on validation macro F1 and classified 39 of 48 test tickets correctly before routing rules were applied. See [Evaluation.pdf](Evaluation.pdf) for the comparison and [Start Here.txt](Start%20Here.txt) for retraining instructions.

Use fictional messages only. This demo suggests a team and does not submit tickets.
