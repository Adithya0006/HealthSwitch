# --- START OF FILE app.py ---

import json
from flask import Flask, render_template, request, redirect, session, url_for, flash, send_from_directory
import sqlite3
import pickle
import pandas as pd
import numpy as np
import os
from werkzeug.utils import secure_filename
from train_model import train_and_save_model
import datetime

app = Flask(__name__)
app.secret_key = 'your_secret_key_change_me'

ADMIN_USERNAME = 'admin'
ADMIN_PASSWORD = 'adminpass' 

DB_NAME = 'users.db'

def _initialize_database(): 
    conn = sqlite3.connect(DB_NAME) 
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password TEXT NOT NULL)''')
    c.execute('''CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    comment TEXT NOT NULL)''')
    c.execute('''CREATE TABLE IF NOT EXISTS model_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    notes TEXT)''')
    conn.commit()
    conn.close()

_initialize_database()

try:
    if not os.path.exists('medicine_data.pkl') or not os.path.exists('similarity.pkl'):
        raise FileNotFoundError("Missing required files (medicine_data.pkl or similarity.pkl). Please train the model via the Admin Panel.")
    medicines = pd.read_pickle("medicine_data.pkl")
    similarity = pickle.load(open("similarity.pkl", "rb"))
    medicines.reset_index(drop=True, inplace=True)
except Exception as e:
    print(f"Error loading model data on startup: {e}")
    medicines = pd.DataFrame(columns=["Drug_Name", "Form", "Reason"])
    similarity = None

def is_similar_form(form1, form2):
    similar_groups = [
        {"tablet", "capsule"},
        {"syrup", "drops"},
        {"cream", "ointment"},
        {"gel"}, {"soap"}, {"injection"}
    ]
    form1_lower = str(form1).lower()
    form2_lower = str(form2).lower()
    for group in similar_groups:
        if form1_lower in group and form2_lower in group:
            return True
    return form1_lower == form2_lower

def recommend(medicine, threshold=0.4, max_results=5):
    if similarity is None or medicines.empty:
        return ["Error: Medicine data unavailable. Please train the model via the admin panel."]

    medicine_input = medicine.lower().strip()
    medicines_temp_lower_name = medicines['Drug_Name'].str.lower().str.strip()
    matches = medicines.where(medicines_temp_lower_name == medicine_input).dropna()
    
    if not matches.empty:
        medicine_index = matches.index[0]
    else:
        partial_matches = medicines.where(medicines_temp_lower_name.str.contains(medicine_input)).dropna()
        if partial_matches.empty:
            return ["Medicine not found in the database"]
        medicine_index = partial_matches.index[0]

    medicine_form = medicines.loc[medicine_index, 'Form']
    medicine_reason = medicines.loc[medicine_index, 'Reason']
    distances = similarity[medicine_index]
    sorted_indices = np.argsort(-distances)

    recommended = []
    for i in sorted_indices:
        if len(recommended) >= max_results: break
        if i == medicine_index or distances[i] < threshold: continue
        common_reasons = medicine_reason.intersection(medicines.iloc[i].Reason)
        if is_similar_form(medicine_form, medicines.iloc[i].Form) and common_reasons:
            drug_name = medicines.iloc[i].Drug_Name.strip().title()
            reason_text = f"Common use: {', '.join(common_reasons)}"
            sim_score = f"(Similarity: {distances[i]:.2f})"
            recommended.append(f"{drug_name} - <b>{reason_text}</b> {sim_score}")

    return recommended if recommended else ["No very close alternatives found"]

@app.route('/')
def home():
    if 'username' in session:
        if session['username'] == ADMIN_USERNAME:
            return redirect(url_for('admin_dashboard'))
        else:
            return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username == ADMIN_USERNAME:
            flash('This username is reserved.', 'danger')
            return redirect(url_for('signup'))
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        try:
            c.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
            conn.commit()
            flash('Account created successfully. Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username already exists.', 'danger')
        conn.close()
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session['username'] = ADMIN_USERNAME
            flash('Admin logged in!', 'success')
            return redirect(url_for('admin_dashboard'))

        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, password))
        user = c.fetchone()
        conn.close()
        if user:
            session['username'] = username
            flash('Logged in successfully!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password.', 'danger')
    return render_template('login.html')

@app.route('/dashboard', methods=['GET', 'POST'])
def dashboard():
    if 'username' not in session or session['username'] == ADMIN_USERNAME:
        flash('Please login as a user.', 'danger')
        return redirect(url_for('login'))

    recommendations = []
    selected_medicine_name = None

    if request.method == 'POST':
        selected_medicine_name = request.form['medicine']
        recommendations = recommend(selected_medicine_name)

    medicine_names_for_dropdown = []
    if not medicines.empty and 'Drug_Name' in medicines.columns:
        medicine_names_for_dropdown = sorted(medicines['Drug_Name'].str.title().tolist())

    current_year = datetime.datetime.now().year

    return render_template(
        'index.html',
        medicines=medicine_names_for_dropdown,
        recommendations=recommendations,
        selected_medicine_name=selected_medicine_name,
        username=session['username'],
        current_year=current_year
    )

@app.route('/feedback', methods=['GET', 'POST'])
def feedback():
    if 'username' not in session or session['username'] == ADMIN_USERNAME:
        flash('Login as a user to give feedback.', 'danger')
        return redirect(url_for('login'))

    if request.method == 'POST':
        comment = request.form['feedback']
        if not comment.strip():
            flash('Feedback cannot be empty.', 'warning')
            return redirect(url_for('feedback'))
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("INSERT INTO feedback (username, comment) VALUES (?, ?)", (session['username'], comment))
        conn.commit()
        conn.close()
        flash('Thanks for your feedback!', 'success')
        return redirect(url_for('dashboard'))

    return render_template('feedback.html', username=session['username'])

@app.route('/admin')
def admin_dashboard():
    if 'username' not in session or session['username'] != ADMIN_USERNAME:
        flash('Admin access only.', 'danger')
        return redirect(url_for('login'))

    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT COUNT(id) FROM users WHERE username != ?", (ADMIN_USERNAME,))
    user_count = c.fetchone()[0]
    c.execute("SELECT username, comment FROM feedback ORDER BY id DESC")
    feedbacks = c.fetchall()
    c.execute("SELECT timestamp, metric_name, metric_value FROM model_metrics WHERE metric_name LIKE 'Eval:%' AND metric_value IN (0.0, 1.0) ORDER BY timestamp ASC")
    recent_successful_evaluations_raw = c.fetchall()
    c.execute("SELECT timestamp, metric_name, metric_value, notes FROM model_metrics ORDER BY timestamp DESC LIMIT 20")
    model_metrics_table_display = c.fetchall()
    c.execute("SELECT timestamp, metric_value FROM model_metrics WHERE metric_name = 'Best Alpha' ORDER BY timestamp ASC")
    alpha_drift_data = c.fetchall()
    conn.close()

    form_counts = {}
    if not medicines.empty and 'Form' in medicines.columns:
        form_counts = medicines['Form'].value_counts().to_dict()

    return render_template('admin.html', 
                           user_count=user_count, 
                           feedbacks=feedbacks, 
                           model_metrics=model_metrics_table_display,
                           recent_successful_evaluations_for_plot=recent_successful_evaluations_raw,
                           form_counts=form_counts,
                           alpha_drift_data=alpha_drift_data)

@app.route('/upload_and_retrain', methods=['POST'])
def upload_and_retrain():
    if 'username' not in session or session['username'] != ADMIN_USERNAME:
        flash('Admin access only.', 'danger')
        return redirect(url_for('admin_dashboard'))

    if 'medicines_file' not in request.files:
        flash('No file part in the request.', 'danger')
        return redirect(url_for('admin_dashboard'))

    file = request.files['medicines_file']
    if file.filename == '':
        flash('No file selected.', 'warning')
        return redirect(url_for('admin_dashboard'))

    if file and file.filename.endswith('.csv'):
        filename = secure_filename(file.filename)
        upload_folder = 'uploads'
        os.makedirs(upload_folder, exist_ok=True)
        temp_csv_path = os.path.join(upload_folder, filename)
        
        try:
            file.save(temp_csv_path)
            # The training script will automatically look for 'manual_corrections.csv'
            success, message = train_and_save_model(data_path=temp_csv_path)

            if success:
                flash(f'Success: {message}', 'success')
                flash('The application must be restarted for the new model to take effect.', 'info')
            else:
                flash(f'Error: {message}', 'danger')

        except Exception as e:
            flash(f'An unexpected error occurred during training: {e}', 'danger')
        finally:
            if os.path.exists(temp_csv_path):
                os.remove(temp_csv_path)

        return redirect(url_for('admin_dashboard'))
    else:
        flash('Invalid file type. Please upload a .csv file.', 'danger')
        return redirect(url_for('admin_dashboard'))

@app.route('/download_missed_predictions')
def download_missed_predictions():
    if 'username' not in session or session['username'] != ADMIN_USERNAME:
        flash('Admin access only.', 'danger')
        return redirect(url_for('login'))

    static_folder = os.path.join(app.root_path, 'static')
    filename = 'missed_predictions.csv'
    filepath = os.path.join(static_folder, filename)

    if os.path.exists(filepath):
        try:
            return send_from_directory(directory=static_folder, path=filename, as_attachment=True)
        except Exception as e:
            flash(f"Error sending file: {e}", 'danger')
            return redirect(url_for('admin_dashboard'))
    else:
        flash('Missed predictions file not found. Please retrain the model to generate it.', 'warning')
        return redirect(url_for('admin_dashboard'))

@app.route('/download_feedback')
def download_feedback():
    import csv
    from io import StringIO
    from flask import Response

    if 'username' not in session or session['username'] != ADMIN_USERNAME:
        flash('Admin access only.', 'danger')
        return redirect(url_for('login'))

    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT username, comment FROM feedback ORDER BY id DESC")
    feedback_data = c.fetchall()
    conn.close()

    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(['Username', 'Feedback'])
    writer.writerows(feedback_data)

    response = Response(output.getvalue(), mimetype='text/csv')
    response.headers['Content-Disposition'] = 'attachment; filename=feedback.csv'
    return response

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully.', 'success')
    return redirect(url_for('login'))

@app.errorhandler(404)
def not_found(e):
    return render_template("404.html"), 404

if __name__ == '__main__':
    app.run(debug=True)