import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import io

# Set page config
st.set_page_config(
    page_title="COVID-19 Chest X-ray Classifier",
    page_icon="🩺",
    layout="wide"
)

# Cache the model to avoid reloading
@st.cache_resource
def load_model():
    """Load the trained COVID-19 classification model"""
    try:
        model = tf.keras.models.load_model('covid19_multiclass_model.h5')
        return model
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None

def preprocess_image(image):
    """Preprocess the uploaded image for model prediction"""
    try:
        # Convert PIL Image to numpy array
        img_array = np.array(image)
        
        # Debug: Show image shape
        st.sidebar.write(f"📐 Original image shape: {img_array.shape}")
        
        # Handle different image modes
        if len(img_array.shape) == 2:  # Grayscale image
            # Convert grayscale to RGB
            img_array = np.stack([img_array] * 3, axis=-1)
            st.sidebar.write("🔄 Converted grayscale to RGB")
        elif len(img_array.shape) == 3:
            if img_array.shape[2] == 4:  # RGBA image
                # Remove alpha channel
                img_array = img_array[:, :, :3]
                st.sidebar.write("🔄 Removed alpha channel (RGBA → RGB)")
            elif img_array.shape[2] == 1:  # Single channel
                img_array = np.stack([img_array[:, :, 0]] * 3, axis=-1)
                st.sidebar.write("🔄 Single channel → RGB")
        
        # Resize to 224x224
        img_array = cv2.resize(img_array, (224, 224))
        st.sidebar.write(f"📏 Resized to: {img_array.shape}")
        
        # Normalize pixel values to [0, 1]
        img_array = img_array.astype('float32') / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        st.sidebar.write(f"✅ Final shape for model: {img_array.shape}")
        return img_array
        
    except Exception as e:
        st.error(f"❌ Error preprocessing image: {str(e)}")
        return None

def get_class_name(class_idx):
    """Get human-readable class name"""
    class_names = ["COVID-19", "Normal", "Viral Pneumonia"]
    return class_names[class_idx] if class_idx < len(class_names) else "Unknown"

def display_results(predictions, image):
    """Display prediction results"""
    # Get prediction
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class] * 100
    class_name = get_class_name(predicted_class)
    
    # Create columns for display
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.image(image, caption="Uploaded X-ray", use_column_width=True)
    
    with col2:
        # Diagnosis box with color coding
        if class_name == "COVID-19":
            color = "#EF4444"
            icon = "🦠"
            severity = "High"
        elif class_name == "Viral Pneumonia":
            color = "#F59E0B"
            icon = "🔥"
            severity = "Medium"
        else:  # Normal
            color = "#10B981"
            icon = "✅"
            severity = "Low"
        
        st.markdown(f"""
        <div style='background-color: {color}20; padding: 25px; border-radius: 15px; border-left: 6px solid {color}; margin: 20px 0;'>
            <h2 style='color: {color}; margin-top: 0;'>{icon} Diagnosis: {class_name}</h2>
            <h3 style='color: {color};'>Confidence: {confidence:.2f}%</h3>
            <p><strong>Severity Level:</strong> {severity}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Confidence bars for all classes
        st.subheader("📊 Confidence Breakdown")
        
        for i, conf in enumerate(predictions[0]):
            cls_name = get_class_name(i)
            percentage = conf * 100
            
            # Color coding for each class
            if cls_name == "COVID-19":
                bar_color = "#EF4444"
            elif cls_name == "Viral Pneumonia":
                bar_color = "#F59E0B"
            else:
                bar_color = "#10B981"
            
            # Create progress bar with custom styling
            col_label, col_bar, col_percent = st.columns([2, 5, 1])
            
            with col_label:
                st.write(f"**{cls_name}**")
            
            with col_bar:
                st.markdown(f"""
                <div style="background-color: #E5E7EB; border-radius: 10px; height: 20px; width: 100%; overflow: hidden;">
                    <div style="background-color: {bar_color}; width: {percentage}%; height: 100%; border-radius: 10px;"></div>
                </div>
                """, unsafe_allow_html=True)
            
            with col_percent:
                st.write(f"{percentage:.1f}%")

def main():
    # Title and description
    st.title("🩺 COVID-19 Chest X-ray Classifier")
    st.markdown("""
    This AI model classifies chest X-ray images into three categories:
    **COVID-19**, **Viral Pneumonia**, or **Normal**.
    
    ⚠️ **Disclaimer**: This tool is for educational and demonstration purposes only. 
    Not for clinical diagnosis. Always consult medical professionals for accurate diagnosis.
    """)
    
    # Sidebar for debugging info
    with st.sidebar:
        st.header("🔧 Debug Information")
        st.info("Debug info will appear here during processing")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "📤 Upload a chest X-ray image (JPG, JPEG, PNG)",
        type=['jpg', 'jpeg', 'png']
    )
    
    if uploaded_file is not None:
        # Display and process image
        try:
            # Open image
            image = Image.open(uploaded_file)
            
            # Convert to RGB (removes alpha channel if present)
            if image.mode != 'RGB':
                st.sidebar.write(f"🔄 Converting from {image.mode} to RGB")
                image = image.convert('RGB')
            
            # Display original image
            st.subheader("📷 Uploaded Image")
            st.image(image, caption=f"Uploaded: {uploaded_file.name}", use_column_width=True)
            
            # Process button
            if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
                with st.spinner("Processing image..."):
                    # Load model
                    model = load_model()
                    
                    if model:
                        # Preprocess image
                        processed_image = preprocess_image(image)
                        
                        if processed_image is not None:
                            # Make prediction
                            predictions = model.predict(processed_image, verbose=0)
                            
                            # Display results
                            st.subheader("📋 Analysis Results")
                            display_results(predictions, image)
                            
                            # Show raw probabilities
                            with st.expander("📈 View Detailed Probabilities"):
                                st.write("### Raw Prediction Values:")
                                for i, prob in enumerate(predictions[0]):
                                    st.write(f"**{get_class_name(i)}**: {prob:.4f}")
                                
                                st.write(f"\n**Predicted class**: {get_class_name(np.argmax(predictions[0]))}")
                                st.write(f"**Confidence**: {predictions[0][np.argmax(predictions[0])]*100:.2f}%")
                        
                    else:
                        st.error("❌ Model not loaded. Please check if 'covid19_multiclass_model.h5' exists in the current directory.")
                        
        except Exception as e:
            st.error(f"❌ Error processing image: {str(e)}")
    
    else:
        # Show sample interface when no image is uploaded
        st.info("👈 **Please upload a chest X-ray image to begin analysis.**")
        
        # Add sample images or instructions
        with st.expander("📚 How to use this tool"):
            st.markdown("""
            1. **Upload** a chest X-ray image using the uploader above
            2. **Click** the 'Analyze Image' button
            3. **View** the diagnosis results and confidence levels
            4. **Note**: The model has ~89% accuracy on test data
            
            **Supported Image Formats:**
            - JPG, JPEG, PNG
            
            **Expected Classes:**
            - 🦠 **COVID-19**: Indicates possible COVID-19 infection
            - 🔥 **Viral Pneumonia**: Indicates viral pneumonia infection
            - ✅ **Normal**: No abnormalities detected
            """)
        
        # Add model info
        st.sidebar.header("🤖 Model Information")
        st.sidebar.write("**Model**: Custom CNN")
        st.sidebar.write("**Input Size**: 224×224×3")
        st.sidebar.write("**Classes**: 3 (COVID-19, Normal, Viral Pneumonia)")
        st.sidebar.write("**Accuracy**: ~89%")
        st.sidebar.write("**Framework**: TensorFlow/Keras")

if __name__ == "__main__":
    main()