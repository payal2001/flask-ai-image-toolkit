# -*- coding: utf-8 -*-
"""
Created on Thu Apr  3 12:33:43 2025

@author: PayalMishra
"""


from flask import Flask, render_template, request, redirect, url_for, flash, jsonify,send_file
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
import os
import requests
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image, ImageEnhance
import cv2
import numpy as np
from io import BytesIO
from rembg import remove

from dotenv import load_dotenv
load_dotenv()




app = Flask(__name__)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "fallback_secret")
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///users.db"
app.config["UPLOAD_FOLDER"] = "static/uploads"
db = SQLAlchemy(app)


login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"


processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

@app.route("/")
@login_required
def index():
    return render_template("index.html", email=current_user.email)

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        if not email or not password:
            flash("Email and password are required!", "danger")
            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password, method="pbkdf2:sha256")
        existing_user = User.query.filter_by(email=email).first()
        
        if existing_user:
            flash("Email already registered!", "danger")
            return redirect(url_for("register"))
        
        new_user = User(email=email, password=hashed_password)
        db.session.add(new_user)
        db.session.commit()
        
        flash("Registration successful! Please login.", "success")
        return redirect(url_for("login"))
    
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        if not email or not password:
            flash("Email and password are required!", "danger")
            return redirect(url_for("login"))

        user = User.query.filter_by(email=email).first()

        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for("index"))
        else:
            flash("Invalid email or password", "danger")
    
    return render_template("login.html")

@app.route("/logout")
@login_required
def logout():
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


@app.route("/upload", methods=["POST"])
@login_required
def upload_image():
    if "file" not in request.files:
        return jsonify({"error": "No file part"})
    
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"})
    
    if not file.filename.lower().endswith((".png", ".jpg", ".jpeg", ".gif", ".bmp")):
        return jsonify({"error": "Unsupported file format"})
    
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    try:
        image = Image.open(filepath).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Invalid image file: {str(e)}"})

    try:
        inputs = processor(image, return_tensors="pt")
        outputs = model.generate(**inputs)
        description = processor.decode(outputs[0], skip_special_tokens=True)
        return jsonify({"description": description, "image_path": filepath})
    except Exception as e:
        return jsonify({"error": f"Model error: {str(e)}"})

@app.route("/generate", methods=["POST"])
@login_required
def generate_image():
    data = request.json
    prompt = data.get("description")
    if not prompt:
        return jsonify({"error": "No description provided"})

    encoded_prompt = requests.utils.quote(prompt)
    image_url = f"https://image.pollinations.ai/prompt/{encoded_prompt}"

    return jsonify({"image_url": image_url})


@app.route("/remove_bg", methods=["POST"])
def remove_bg():
    file = request.files["file"]
    img = Image.open(file).convert("RGBA")
    result = remove(img)

    img_io = BytesIO()
    result.save(img_io, format="PNG")
    img_io.seek(0)

    return send_file(img_io, mimetype="image/png")


@app.route("/enhance_image", methods=["POST"])
def enhance_image():
    file = request.files["file"]
    img = Image.open(file).convert("RGB")

    
    enhancer = ImageEnhance.Sharpness(img)
    img = enhancer.enhance(2.0)  # Increase sharpness

    
    enhancer = ImageEnhance.Contrast(img)
    img = enhancer.enhance(1.5)

    img_io = BytesIO()
    img.save(img_io, format="JPEG")
    img_io.seek(0)

    return send_file(img_io, mimetype="image/jpeg")




@app.route("/anime_face", methods=["POST"])
def anime_face():
    file = request.files["file"]
    img = Image.open(file)

    img_io = BytesIO()
    img.save(img_io, format="PNG")
    img_io.seek(0)

    response = requests.post(
        "https://api.deepai.org/api/toonify",
        files={"image": ("input.png", img_io, "image/png")},
        headers = {"api-key": os.getenv("DEEPAI_KEY")}
    )

    data = response.json()
    print(data)  # 👈 check what API really returns

    if "output_url" in data:
        return jsonify({"image_url": data["output_url"]})
    else:
        return jsonify({"error": data.get("message", "Failed to generate anime face.")})


if __name__ == "__main__":
    with app.app_context():
        db.create_all()  
    app.run(debug=False)
