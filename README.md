# 🌿 Crop Disease Detector

Streamlit app that identifies plant leaf diseases from a photo.
Model: MobileNetV2 fine-tuned (transfer learning), exported to TensorFlow Lite.

**Crops:** the 14 PlantVillage crops (apple, tomato, potato, corn, grape, etc.) plus **wheat, rice and money plant**.

## Files
- `app.py` - the Streamlit app (reads classes from `labels.txt`, so new classes need no code change)
- `crop_model.tflite` + `labels.txt` - trained model and class names
- `retrain_add_crops.ipynb` - Colab notebook that trains on PlantVillage + extra crop folders
- `requirements.txt` - dependencies

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Adding more crops later
1. Open `retrain_add_crops.ipynb` in Colab (T4 GPU). It downloads the wheat, rice and money plant datasets automatically; edit `SOURCES` / `RULES` to add more.
2. Run all cells (~30-40 min); `crop_model.tflite` and `labels.txt` download at the end.
3. Replace `crop_model.tflite` and `labels.txt` in this repo and push.

## Deploy free on Streamlit Community Cloud
Push to GitHub -> https://share.streamlit.io -> New app -> branch `main`, file `app.py`, Python 3.12.
