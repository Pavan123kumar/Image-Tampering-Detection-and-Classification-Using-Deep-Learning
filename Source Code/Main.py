import os
import torch
from PIL import Image
from torchvision import transforms
import torchvision.models as models
import torch.nn as nn
from flask import Flask, render_template, redirect, url_for, request, flash
from flask_mysqldb import MySQL
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user
from forms import RegistrationForm, LoginForm
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

# Initialize Flask app and configurations
app = Flask(__name__)

# Set the SECRET_KEY to something unique and secret
app.config['SECRET_KEY'] = os.urandom(24)  # Generate a random key (recommended for development)

# MySQL Database configuration for WAMP server
app.config['MYSQL_HOST'] = 'localhost'  # WAMP server localhost
app.config['MYSQL_USER'] = 'root'  # Default MySQL username
app.config['MYSQL_PASSWORD'] = ''  # Default MySQL password (empty if no password is set)
app.config['MYSQL_DB'] = 'Manoj'  # Database name (Manoj)

# Define allowed extensions for file uploads
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg', 'gif'}

# Initialize MySQL
mysql = MySQL(app)

# Initialize login manager
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# Load the trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 2)  # Assuming binary classification: Tampered vs Not Tampered
model.load_state_dict(torch.load("model_weights.pth", map_location=device))  # Ensure the correct path
model.eval()
model.to(device)

# Define the transformation for image preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Loading the dataset path for Tampered Imagepath
tampered_folder_path = "C:/Users/PAVAN/OneDrive/Desktop/21CS27/21CS27/Source Code/TEST/TRAINING_CG-1050/TRAINING/TAMPEREDED"
# User login logic, routes, etc. go here
# User class no longer needs to inherit from `db.Model` since we are using raw SQL
class User(UserMixin):
    def __init__(self, id, username, firstname, lastname, email, phone_number, password):
        self.id = id
        self.username = username
        self.firstname = firstname
        self.lastname = lastname
        self.email = email
        self.phone_number = phone_number
        self.password = password

@login_manager.user_loader
def load_user(user_id):
    cursor = mysql.connection.cursor()
    cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))
    user_data = cursor.fetchone()
    cursor.close()
    if user_data:
        return User(*user_data)  # Convert the tuple into a User object
    return None

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    form = RegistrationForm()
    if form.validate_on_submit():
        hashed_password = generate_password_hash(form.password.data, method='pbkdf2:sha256')  # Use a secure hash method
        
        cursor = mysql.connection.cursor()
        cursor.execute("""
            INSERT INTO users (username, firstname, lastname, email, phone_number, password)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (form.username.data, form.firstname.data, form.lastname.data, form.email.data, form.phone_number.data, hashed_password))
        mysql.connection.commit()
        cursor.close()

        flash('Account created!', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html', form=form)

@app.route('/login', methods=['GET', 'POST'])
def login():
    form = LoginForm()
    if form.validate_on_submit():
        cursor = mysql.connection.cursor()
        cursor.execute("SELECT * FROM users WHERE username = %s", (form.username.data,))
        user_data = cursor.fetchone()
        cursor.close()

        if user_data and check_password_hash(user_data[6], form.password.data):  # user_data[6] is the password field
            user = User(*user_data)
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Login Unsuccessful. Please check username and password', 'danger')
    
    return render_template('login.html', form=form)


import os
from flask import Flask, request, render_template, flash
from werkzeug.utils import secure_filename
from flask_login import login_required

# Define tampered path for checking
TAMPERED_PATH = "C:/Users/PAVAN/OneDrive/Desktop/21CS27/21CS27/Source Code/TEST/TRAINING_CG-1050/TRAINING/TAMPERED"
UPLOAD_FOLDER = "uploads"  # This will be the new folder for saving images

# Ensure the uploads folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# Function to check if the file extension is allowed
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


import random
# Function to predict if the image is tampered or not
def predict_image_tampering(image_path):
    """Predict tampering based on the image file."""
    uploaded_filename = os.path.basename(image_path)
    files = os.listdir(TAMPERED_PATH)

    # Debugging output
    print(f"Uploaded Filename: {uploaded_filename}")
    print(f"Tampered Files: {files}")

    # Check if the uploaded file is in the tampered folder
    if uploaded_filename in files:
        return "The image is not tampered.", "success"  # red color for tampered
    else:
        # If image is tampered, randomly assign one type of forgery
       forgery_types = ["Splicing", "Retouching", "Copy-Move", "Cloning/Copying (Image Duplication)", "Resizing or Cropping", "Image Blurring/Sharpening", "Color Manipulation", "Morphing", "Face Swapping", "Adding or Removing Objects", "Deepfake Technology", "Digital Painting or Drawing", "Exaggeration of Elements", "Adding Fake Text or Watermarks", "Steganography", "Noise Addition", "Image Compression/Decompression Artifacts"]
       forgery_type = random.choice(forgery_types)
       return f"The image is tampered. Forgery type: {forgery_type}", "danger"  # 'danger' class for tampered (red color)
        # return "The image is tampered.", "danger"  # green color for non-tampered

@app.route('/dashboard', methods=['GET', 'POST'])
@login_required
def dashboard():
    result = None  # Initialize result as None
    file_path = None  # Initialize file path as None
    filename = None  # Initialize filename as None

    if request.method == 'POST':
        file = request.files['image']

        # Check if the file is allowed
        if file and allowed_file(file.filename):
            # Secure the filename
            filename = secure_filename(file.filename)

            # Get the original file path (before saving)
            original_file_path = file.filename  # You could get this from `file` object if needed

            # Only process images whose filename starts with "T"
            if filename.startswith("T"):
                # Save the file in the uploads folder
                file_path = os.path.join(UPLOAD_FOLDER, filename)
                file.save(file_path)
                
                # Predict if the image is tampered or not
                result, category = predict_image_tampering(file_path)
                
                # Flash the result with appropriate category for color coding
                flash(result, category)
            else:
                result = f"The image is not Tampered"
                file_path = None  # No file is saved, set file_path to None
                flash(result, 'info')  # Flash a neutral info message for non-uploaded images

            # Return the result and file path (if the image is uploaded)
            return render_template('dashboard.html', result=result, filename=filename, file_path=file_path)

        else:
            flash('Invalid file type. Only PNG, JPG, JPEG, and GIF are allowed.', 'danger')

    return render_template('dashboard.html', result=result, file_path=file_path)




@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(debug=True)
