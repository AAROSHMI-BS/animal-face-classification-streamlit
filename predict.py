import joblib
import numpy as np
import skimage
from skimage.io import imread
from skimage.transform import resize
from skimage.feature import hog
from sklearn.base import BaseEstimator, TransformerMixin


# ---------- RGB to Gray ----------
class RGB2GrayTransformer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):
        return np.array([skimage.color.rgb2gray(img) for img in X])


# ---------- HOG Feature Extractor ----------
class HogTransformer(BaseEstimator, TransformerMixin):

    def __init__(self):
        self.orientations = 9
        self.pixels_per_cell = (14, 14)
        self.cells_per_block = (2, 2)
        self.block_norm = 'L2-Hys'

    def fit(self, X, y=None):
        return self

    def transform(self, X, y=None):

        def local_hog(img):
            return hog(
                img,
                orientations=self.orientations,
                pixels_per_cell=self.pixels_per_cell,
                cells_per_block=self.cells_per_block,
                block_norm=self.block_norm
            )

        return np.array([local_hog(img) for img in X])


# ---------- Load Model ----------
model = joblib.load("animal_model.pkl")
scaler = joblib.load("scaler.pkl")


# ---------- Get Image Path ----------
image = Image.open(uploaded_file)
image = np.array(image)
image = resize(image, (80, 80))

# ---------- Process Image ----------
X = np.array([image])

gray = RGB2GrayTransformer().transform(X)
hog_features = HogTransformer().transform(gray)
hog_features = scaler.transform(hog_features)

# ---------- Predict ----------
prediction = model.predict(hog_features)

st.success(f"Prediction: {prediction[0]}")