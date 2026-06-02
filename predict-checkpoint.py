import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load Model
model = load_model('models/pneumonia_model.h5')

IMG_SIZE = 224

# Class Labels
classes = ['NORMAL', 'PNEUMONIA']


def predict_xray(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    if prediction[0][0] > 0.5:
        result = classes[1]
    else:
        result = classes[0]

    confidence = float(prediction[0][0])
    return result, confidence


if __name__ == '__main__':
    result, confidence = predict_xray('sample_xray.jpg')

    print('Prediction:', result)
    print('Confidence:', confidence)