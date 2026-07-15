# Brain Tumor Detection and Classification Using Deep Learning

Student: Naveen Raj M  
Roll No.: AA.SC.P2MCA24070160

## Classes
- glioma
- meningioma
- notumor
- pituitary

## Dataset layout
dataset/Training/<class folders>
dataset/Testing/<class folders>

## Install
pip install -r requirements.txt

## Train
python src/train_transfer_learning.py

## Evaluate
python src/evaluate_model.py

## Run app
streamlit run app/app.py

The trained model is saved as models/brain_tumor_model.keras.

Disclaimer: Academic use only. Not for clinical diagnosis.