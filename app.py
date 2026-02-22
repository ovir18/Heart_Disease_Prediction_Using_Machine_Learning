import streamlit as st 
import pickle 
import os
from streamlit_option_menu import option_menu
import numpy as np 

# Streamlit Page Configuration
st.set_page_config(page_title="Heart Disease Prediction", layout="wide", page_icon="💖")

working_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(working_dir, 'saved_models', 'heart.pkl')

heart_disease_model = None
try:
    heart_disease_model = pickle.load(open(model_path,'rb'))
except FileNotFoundError:
    st.error(f"Error: Model file not found at {model_path}. Please ensure 'heart.pkl' is inside a 'saved_models' directory.")
except Exception as e:
    st.error(f"An error occurred during model loading: {e}")

with st.sidebar:
    selected = option_menu("Heart Disease Prediction", 
                [
                 'Heart Disease Prediction',
                 'Doctors'
                 ],
                 menu_icon='hospital-fill',
                 icons=['heart', 'person'],
                 default_index=0)


if selected == 'Heart Disease Prediction' and heart_disease_model is not None:
    st.title("Heart Disease Prediction Using Machine Learning")
    st.markdown("Please enter the patient's medical details below to get a prediction.")
    
    col1, col2, col3  = st.columns(3)

    with col1:
        age = st.text_input("Age (e.g. 50)")
    with col2:
        sex = st.text_input("Sex (0 = Female, 1 = Male)")
    with col3:
        cp = st.text_input("Chest Pain Type (0-3)")
    with col1:
        trestbps = st.text_input("Resting Blood Pressure (mm Hg, e.g. 120)")
    with col2:
        chol = st.text_input("Serum Cholestoral (mg/dl, e.g. 233)")
    with col3:
        fbs = st.text_input('Fasting Blood Sugar > 120 mg/dl (0 or 1)')
    with col1:
        restecg = st.text_input('Resting ECG Results (0-2)')

    with col2:
        thalach = st.text_input('Maximum Heart Rate Achieved (e.g. 150)')

    with col3:
        exang = st.text_input('Exercise Induced Angina (0 = No, 1 = Yes)')

    with col1:
        oldpeak = st.text_input('ST depression induced by exercise relative to rest (e.g. 2.3)')

    with col2:
        slope = st.text_input('Slope of the peak exercise ST segment (0-2)')

    with col3:
        ca = st.text_input('Number of major vessels (0-4) colored by flouroscopy')

    with col1:
        thal = st.text_input('Thal: 1=normal; 2=fixed defect; 3=reversable defect') 
        
    heart_disease_result = ""
    
    if st.button("Heart Disease Test Result"):
        try:
            user_input = [float(age), float(sex), float(cp), float(trestbps), float(chol), 
                          float(fbs), float(restecg), float(thalach), float(exang), 
                          float(oldpeak), float(slope), float(ca), float(thal)]
            
            heart_prediction = heart_disease_model.predict(np.array(user_input).reshape(1, -1))

            if heart_prediction[0] == 1:
                heart_disease_result = "The person has Heart Disease"
            else:
                heart_disease_result = "The person does not have Heart Disease"

            st.success(heart_disease_result)

        except ValueError:
            st.error("Please ensure all fields are filled with valid numerical values (সংখ্যা).")
        except Exception as e:
            st.error(f"An unexpected error occurred during prediction: {e}")

# --- Doctors Page ---
elif selected == 'Doctors':
    st.title("Doctors Page")
    st.write("This section can be used to display a list of recommended doctors or resources.")
