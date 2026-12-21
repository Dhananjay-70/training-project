# Heart Disease Prediction (Streamlit)

## Folder structure
```
heart_disease_app/
├── app.py            # Streamlit interface
├── train_model.py    # trains & saves the model
├── requirements.txt
├── data/heart.csv    # dataset
└── model/heart_model.pkl   # created by train_model.py
```

## Run in VS Code
1. File → Open Folder → select `heart_disease_app`
2. Open terminal (Ctrl + `) and create a virtual environment (optional):
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Mac/Linux
   ```
3. Install packages:
   ```
   pip install -r requirements.txt
   ```
4. Train the model (only needed once, already included):
   ```
   python train_model.py
   ```
5. Start the interface:
   ```
   streamlit run app.py
   ```
   The browser opens automatically at http://localhost:8501
