import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import winsound
import pandas as pd
import datetime
import os

# This must be the FIRST Streamlit command in your script
st.set_page_config(page_title="Posture Tracker", layout="wide", page_icon="🧘")

# Custom CSS styling
st.markdown("""
<style>
    /* Main container */
    .stApp {
        background-color: #f5f7fa;
    }
    
    /* Headers */
    h1 {
        color: #2e3b4e;
        border-bottom: 2px solid #4a8fe7;
        padding-bottom: 10px;
    }
    
    h2 {
        color: #3a5169;
        margin-top: 1.5rem !important;
    }
    
    /* Buttons */
    .stButton>button {
        background-color: #4a8fe7;
        color: white;
        border-radius: 8px;
        padding: 8px 16px;
        border: none;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        background-color: #3a7bd5;
        transform: scale(1.02);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #2e3b4e !important;
    }
    
    .sidebar .sidebar-content {
        color: white;
    }
    
    /* Feedback text area */
    .stTextArea textarea {
        border-radius: 8px;
        border: 1px solid #d1d5db;
        padding: 10px;
    }
    
    /* Admin panel */
    .admin-panel {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-top: 20px;
    }
    
    /* Tips section */
    .tips-section {
        background-color: #e8f4fc;
        border-radius: 10px;
        padding: 20px;
        margin: 15px 0;
    }
    
    /* Webcam feed */
    .webcam-feed {
        border: 3px solid #4a8fe7;
        border-radius: 10px;
        padding: 5px;
        background: #2e3b4e;
    }
    
    /* Status indicators */
    .good-posture {
        color: #28a745;
        font-weight: bold;
    }
    
    .bad-posture {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

def detect_posture(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        h, w, _ = image.shape

        # Get all needed landmarks
        nose = landmarks[mp_pose.PoseLandmark.NOSE]
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW]
        right_elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW]
        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
        left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP]
        right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP]
        left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE]
        right_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE]
        left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE]
        right_ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE]

        # Compute neck position as midpoint of shoulders
        neck_x = (left_shoulder.x + right_shoulder.x) / 2
        neck_y = (left_shoulder.y + right_shoulder.y) / 2

        # Convert all landmarks to pixel coordinates
        def get_coords(landmark):
            return (int(landmark.x * w), int(landmark.y * h))

        nose_coords = get_coords(nose)
        left_shoulder_coords = get_coords(left_shoulder)
        right_shoulder_coords = get_coords(right_shoulder)
        left_elbow_coords = get_coords(left_elbow)
        right_elbow_coords = get_coords(right_elbow)
        left_wrist_coords = get_coords(left_wrist)
        right_wrist_coords = get_coords(right_wrist)
        left_hip_coords = get_coords(left_hip)
        right_hip_coords = get_coords(right_hip)
        left_knee_coords = get_coords(left_knee)
        right_knee_coords = get_coords(right_knee)
        left_ankle_coords = get_coords(left_ankle)
        right_ankle_coords = get_coords(right_ankle)
        neck_coords = (int(neck_x * w), int(neck_y * h))

        # Draw all points and connections
        # Head and shoulders (original points)
        cv2.circle(image, nose_coords, 10, (0, 255, 0), -1)  # Green for head
        cv2.circle(image, left_shoulder_coords, 10, (0, 0, 255), -1)  # Red for shoulders
        cv2.circle(image, right_shoulder_coords, 10, (0, 0, 255), -1)
        cv2.circle(image, neck_coords, 10, (255, 255, 0), -1)  # Blue for neck

        # Arms and hands
        cv2.circle(image, left_elbow_coords, 8, (255, 0, 255), -1)  # Purple for elbows
        cv2.circle(image, right_elbow_coords, 8, (255, 0, 255), -1)
        cv2.circle(image, left_wrist_coords, 8, (255, 255, 255), -1)  # White for wrists
        cv2.circle(image, right_wrist_coords, 8, (255, 255, 255), -1)
        
        # Hips and legs
        cv2.circle(image, left_hip_coords, 10, (0, 255, 255), -1)  # Yellow for hips
        cv2.circle(image, right_hip_coords, 10, (0, 255, 255), -1)
        cv2.circle(image, left_knee_coords, 8, (255, 165, 0), -1)  # Orange for knees
        cv2.circle(image, right_knee_coords, 8, (255, 165, 0), -1)
        cv2.circle(image, left_ankle_coords, 8, (0, 0, 0), -1)  # Black for ankles
        cv2.circle(image, right_ankle_coords, 8, (0, 0, 0), -1)

        # Draw connections between points
        # Upper body connections
        cv2.line(image, nose_coords, neck_coords, (255, 0, 0), 2)
        cv2.line(image, neck_coords, left_shoulder_coords, (255, 0, 0), 2)
        cv2.line(image, neck_coords, right_shoulder_coords, (255, 0, 0), 2)
        cv2.line(image, left_shoulder_coords, left_elbow_coords, (255, 0, 0), 2)
        cv2.line(image, right_shoulder_coords, right_elbow_coords, (255, 0, 0), 2)
        cv2.line(image, left_elbow_coords, left_wrist_coords, (255, 0, 0), 2)
        cv2.line(image, right_elbow_coords, right_wrist_coords, (255, 0, 0), 2)
        
        # Lower body connections
        cv2.line(image, left_shoulder_coords, left_hip_coords, (255, 0, 0), 2)
        cv2.line(image, right_shoulder_coords, right_hip_coords, (255, 0, 0), 2)
        cv2.line(image, left_hip_coords, right_hip_coords, (255, 0, 0), 2)
        cv2.line(image, left_hip_coords, left_knee_coords, (255, 0, 0), 2)
        cv2.line(image, right_hip_coords, right_knee_coords, (255, 0, 0), 2)
        cv2.line(image, left_knee_coords, left_ankle_coords, (255, 0, 0), 2)
        cv2.line(image, right_knee_coords, right_ankle_coords, (255, 0, 0), 2)

        # Posture check (original logic remains the same)
        shoulder_mid_x = (left_shoulder_coords[0] + right_shoulder_coords[0]) // 2
        shoulder_height_diff = abs(left_shoulder_coords[1] - right_shoulder_coords[1])
        head_forward_distance = abs(nose_coords[0] - shoulder_mid_x)
        shoulder_forward_distance = abs(left_shoulder.x - right_shoulder.x) * w

        # Posture classification
        if head_forward_distance > 60 or shoulder_height_diff > 20 or shoulder_forward_distance < 80:  
            posture_status = "Bad Posture"
            posture_color = (0, 0, 255)  
            winsound.Beep(1000, 500)
        else:
            posture_status = "Good Posture"
            posture_color = (0, 255, 0)  

        # Display posture status on the image
        cv2.putText(image, posture_status, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, posture_color, 2, cv2.LINE_AA)

    return image

# Initialize session state
if "run" not in st.session_state:
    st.session_state.run = False
if "view_tips" not in st.session_state:
    st.session_state.view_tips = False
if "admin_mode" not in st.session_state:
    st.session_state.admin_mode = False

# ADMIN PASSWORD (change this to your desired password)
ADMIN_PASSWORD = "admin123"

# Function to save feedback to CSV
def save_feedback(feedback_text):
    feedback_entry = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "feedback": feedback_text
    }
    feedback_df = pd.DataFrame([feedback_entry])
    
    if os.path.exists("feedback.csv"):
        feedback_df.to_csv("feedback.csv", mode='a', header=False, index=False)
    else:
        feedback_df.to_csv("feedback.csv", index=False)

# Function to load feedback from CSV
def load_feedback():
    if os.path.exists("feedback.csv"):
        return pd.read_csv("feedback.csv")
    return pd.DataFrame(columns=["timestamp", "feedback"])

# Main title with icon
st.markdown('<h1 style="display: flex; align-items: center;"><span style="margin-right: 10px;">🧘</span> Posture Tracker</h1>', 
            unsafe_allow_html=True)

# Header with colored accent
st.markdown('<h2 style="color: #2e3b4e; border-left: 5px solid #4a8fe7; padding-left: 10px;">Real-Time Posture Detection</h2>', 
            unsafe_allow_html=True)

# Admin login section in sidebar
with st.sidebar:
    st.markdown('<div style="background-color: #3a5169; padding: 15px; border-radius: 10px; margin-bottom: 20px;">'
                '<h3 style="color: white; margin: 0;">Admin Access</h3></div>', 
                unsafe_allow_html=True)
    
    admin_pass = st.text_input("Enter Admin Password:", type="password", key="admin_pass")
    
    if st.button("Login as Admin", key="admin_login"):
        if admin_pass == ADMIN_PASSWORD:
            st.session_state.admin_mode = True
            st.success("Admin access granted!")
        else:
            st.error("Incorrect password")
    
    if st.session_state.admin_mode:
        if st.button("Exit Admin Mode", key="exit_admin"):
            st.session_state.admin_mode = False
            st.experimental_rerun()

# Tips button with icon
if st.button("💡 View Tips for Better Posture"):
    st.session_state.view_tips = not st.session_state.view_tips

# Start/Stop Webcam button with icon
col1, col2 = st.columns(2)
with col1:
    if st.button("🎥 Start Webcam" if not st.session_state.run else "⏹️ Stop Webcam"):
        st.session_state.run = not st.session_state.run

# Webcam Feed with styled container
if st.session_state.run:
    st.markdown('<div class="webcam-feed">', unsafe_allow_html=True)
    FRAME_WINDOW = st.image([])
    st.markdown('</div>', unsafe_allow_html=True)
    
    cap = cv2.VideoCapture(0)
    while st.session_state.run:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to capture video.")
            break
        frame = detect_posture(frame)
        FRAME_WINDOW.image(frame, channels="BGR")
    cap.release()

# Display tips when button is clicked
if st.session_state.view_tips:
    st.markdown('<div class="tips-section">', unsafe_allow_html=True)
    st.markdown('<h2 style="color: #2e3b4e;">💡 Tips for Better Posture</h2>', unsafe_allow_html=True)
    st.markdown("""
    - 🪑 Keep your back straight
    - 👤 Align your head with your shoulders
    - 🦶 Keep your feet flat on the floor
    - ⏱️ Take breaks every 30 minutes
    - 📏 Adjust your chair height properly
    - 💻 Position your monitor at eye level
    - 🏋️ Keep your shoulders relaxed
    """)
    
    st.markdown('<h2 style="color: #2e3b4e;">⚠️ Problems Due to Sitting Too Long</h2>', unsafe_allow_html=True)
    st.markdown("""
    - 😫 Back pain and poor posture
    - 🍔 Increased risk of obesity
    - ❤️ Higher cardiovascular risk
    - 🧠 Reduced productivity
    - 🔥 Neck and shoulder strain
    - 🩸 Increased diabetes risk
    - 💪 Muscle degeneration
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# Feedback section with styled container
st.markdown('<div style="background-color: #ffffff; padding: 20px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-top: 30px;">'
            '<h2 style="color: #2e3b4e;">📝 Feedback</h2>'
            '<p>Share your experience with our Posture Tracker</p></div>', 
            unsafe_allow_html=True)

feedback = st.text_area("Your feedback:", placeholder="What do you think about our posture tracker?")
if st.button("Submit Feedback", key="feedback_submit"):
    if feedback:
        save_feedback(feedback)
        st.success("✅ Thank you for your feedback!")
    else:
        st.warning("Please enter some feedback before submitting.")

# Admin view (only visible if admin password is entered correctly)
if st.session_state.admin_mode:
    st.markdown('<div class="admin-panel">'
                '<h2 style="color: #2e3b4e; border-bottom: 2px solid #4a8fe7; padding-bottom: 8px;">🔒 Admin Panel - Feedback Records</h2>'
                '</div>', 
                unsafe_allow_html=True)
    
    feedback_df = load_feedback()
    
    if not feedback_df.empty:
        # Display feedback in a styled table
        st.dataframe(feedback_df.style.set_properties(**{
            'background-color': '#f8f9fa',
            'color': '#2e3b4e',
            'border': '1px solid #dee2e6'
        }))
        
        # Download button for feedback
        csv = feedback_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Feedback as CSV",
            data=csv,
            file_name='posture_feedback.csv',
            mime='text/csv',
            key='download_feedback'
        )
        
        # Option to clear feedback
        if st.button("🗑️ Clear All Feedback", key="clear_feedback"):
            os.remove("feedback.csv")
            st.success("All feedback records have been cleared.")
            st.experimental_rerun()
    else:
        st.info("No feedback records found.")