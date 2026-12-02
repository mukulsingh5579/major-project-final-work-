@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
python train_model.py
python generate_demo_data.py
python -m unittest test_project.py
python -m streamlit run app.py
pause
