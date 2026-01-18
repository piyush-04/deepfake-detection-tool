$PythonPath = ".\.venv\Scripts\python.exe"
$env:PYTHONPATH = "C:\tf_install;C:\Users\sourabh\OneDrive\Desktop\multidisciplinary-deepfake-detection-main"

Write-Host "--- Running Preprocessing ---"
& $PythonPath scripts/preprocess_data.py
if ($LASTEXITCODE -ne 0) { Write-Error "Preprocessing failed"; exit $LASTEXITCODE }

Write-Host "--- Running Training ---"
& $PythonPath scripts/train_all_models.py
if ($LASTEXITCODE -ne 0) { Write-Error "Training failed"; exit $LASTEXITCODE }

Write-Host "--- Running Evaluation ---"
& $PythonPath scripts/evaluate_all_models.py
if ($LASTEXITCODE -ne 0) { Write-Error "Evaluation failed"; exit $LASTEXITCODE }
