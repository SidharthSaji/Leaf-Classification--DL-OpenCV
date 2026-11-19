🍃 Coffee Leaf Classifier

A small learning project exploring transfer learning and OpenCV. A MobileNetV2 model classifies coffee leaf images, and a Streamlit app lets you upload an image, take a photo, or predict live from a webcam.

Dataset: RoCoLe: Robusta Coffee Leaf Images (downloaded automatically in the notebook via kagglehub)

Tech: Python, TensorFlow/Keras, OpenCV, scikit-image, Streamlit

Project files
File	Purpose
Leaf_project.ipynb	Data loading, training and evaluation
app.py	Streamlit app (upload, photo, live webcam)
leaf_classifier.keras	Trained model
class_names.json	Class labels
