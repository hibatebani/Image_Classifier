import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    decode_predictions,
    preprocess_input,
)


def load_model():
    model = MobileNetV2(weights="imagenet")
    return model

def preprocess_image(image):
    image = image.convert("RGB")
    
    img = np.array(image)
    img = cv2.resize(img,(224,224))
    
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    return img 

def classify_image(model,image):
    try:
        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)
        decoded_predictions = decode_predictions(predictions , top=3 )[0]
        return decoded_predictions
    except Exception as e:
        st.error(f"Error classifying image : {str(e)}")
        return None
    
def main():
    st.set_page_config(page_title="AI image classifier" , layout ="centered")
    st.title("ai image classifier")
    st.write("upload an image and let ai tell you what is in it !")
    
    @st.cache_resource
    def load_cached_model():
        return load_model()
    
    model = load_cached_model()
    uploadedFile = st.file_uploader("choose an image ..." , type=["jpg" , "png","jpeg" ])
    
    if uploadedFile is not None:
        
        image = st.image(
            uploadedFile, caption = "Uploaded image" , use_container_width=True
        )
        
        btn = st.button("classify image ")
        
        if btn:
            with st.spinner("analyzing image ..."):
                image = Image.open(uploadedFile)
                predictions = classify_image(model,image)
                
                if predictions:
                    st.subheader("Predictions")
                    for _, label , score in predictions:
                        st.write(f"**{label}** : {score:.2%}")
                        
                        
if __name__ == "__main__":
    main()