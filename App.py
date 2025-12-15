import tensorflow as tf
import matplotlib.pyplot as plt
import streamlit as st
from tensorflow.keras.preprocessing import image# type: ignore 
import numpy as np
import tensorflow.keras as tk
import time

st.title("Lungs Disease Finder 🫁")
st.write("Upload the x-ray picture of Your Lungs and get to know what Disease You might be suffering form ")
uploded_file = st.file_uploader("Choose the File...",type = ['jpg','png','svg','jpeg'])
# used to load the model directly into the cache memory
@st.cache_resource
def load_prediction_model():
    return tk.models.load_model('Covid.h5')

if uploded_file is not None:
    my_bar = st.progress(0,text = "Uploading the Image...")
#loading the model
    
    model = tk.models.load_model('Covid.h5')
    time.sleep(1)
    my_bar.progress(30,text = 'Loading the Model...')

    # #loading the image in input_size = (244,244) and in grayscale
    my_bar.progress(50,text = 'Preprocessing the Image....')
    time.sleep(1)
    img = image.load_img(uploded_file,target_size = (244,244),color_mode = 'grayscale')

    #converting the image into array of images
    my_bar.progress(70,text = 'Analyzing the Image.....')
    time.sleep(0.5)
    img_arr = image.img_to_array(img)
    img_arr = tf.expand_dims(img_arr,0)

    #Predict
    my_bar.progress(90,text = 'Making the Predictions....')
    time.sleep(0.5)
    prediction = model.predict(img_arr)
    score = tf.nn.softmax(prediction[0])

    my_bar.progress(100,text= 'Analysis Complete!!!')
    time.sleep(1)
    #Avaliable predictions
    class_name = ['Covid','Normal','Viral Pneumonia']
    st.success(f"Prediction : {class_name[np.argmax(score)]}")
    st.info(f"Confidence : {100*np.max(score):.2f}%")

