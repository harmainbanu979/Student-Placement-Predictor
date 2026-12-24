# Student Placement Predictor Website

A beginner-friendly Streamlit + Machine Learning project that estimates a student's placement likelihood from academic, aptitude, coding, communication and experience inputs.

## Features
- Student details input form
- Random Forest classification model
- Estimated placement probability
- Personalised preparation suggestions based on entered scores
- Dataset summary and sample records
- Included CSV dataset for immediate execution

## Important dataset note
`data/placement_data.csv` is a **synthetic illustrative dataset** generated for this academic demo. The displayed model score and prediction are not validated against real placement outcomes and must not be interpreted as a real-world guarantee or hiring decision.

## Requirements
- Python 3.10 or newer
- Internet connection for installing packages (not required after installation)

## Run on Windows (PowerShell)
1. Extract the ZIP file.
2. Open the extracted `student_placement_predictor` folder.
3. Open PowerShell in that folder.
4. Create a virtual environment:

   ```powershell
   python -m venv venv
   ```

5. Activate it:

   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run this for the current terminal only and activate again:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   .\venv\Scripts\Activate.ps1
   ```

6. Install packages:

   ```powershell
   python -m pip install -r requirements.txt
   ```

7. Start the website:

   ```powershell
   streamlit run app.py
   ```

8. Streamlit will show a local URL, usually `http://localhost:8501`. Open it in your browser.

## Project structure
```text
student_placement_predictor/
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── placement_data.csv
```

## Model inputs
- CGPA (out of 10)
- Aptitude score (%)
- Coding score (%)
- Communication score (%)
- Number of projects
- Number of internships
- Number of backlogs
- Number of certifications

## Customisation
Replace `data/placement_data.csv` with a properly collected dataset using the same column names. The `placed` target column must contain 0 (not placed) or 1 (placed). Obtain appropriate consent, remove identifying information, check for bias and evaluate on a representative held-out dataset before reporting performance.
