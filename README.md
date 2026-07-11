# SentinelAI: AI-Based Malicious URL Detection Using Machine Learning

## Project Overview

SentinelAI is a Machine Learning-based web application that checks whether a website URL is safe or malicious.

A user enters a URL into the web page, and the system predicts the type of URL using a trained Machine Learning model. The URL can be classified into one of the following categories:

- Benign: A safe website
- Phishing: A fake website that may steal personal information
- Malware: A website that may contain harmful software
- Defacement: A website that may have been modified or attacked

This project is useful for learning how Machine Learning can be used in cybersecurity to detect harmful links.

---

## Main Objective

The main objective of this project is to build a web application that can detect malicious URLs and help users avoid unsafe websites.

The project combines:

- Machine Learning
- Web development
- Data processing
- Cybersecurity concepts

---

## Features

- Detects whether a URL is safe or malicious
- Classifies URLs into different categories
- Provides fast prediction results
- Uses a simple web interface
- Trains multiple Machine Learning models
- Selects the best-performing model
- Saves the trained model for future use
- Displays results clearly to the user

---

## Technologies Used

### Programming Language

- Python

### Machine Learning Library

- Scikit-learn

### Data Processing Libraries

- Pandas
- NumPy

### Web Framework

- Flask

### Frontend Technologies

- HTML
- CSS
- JavaScript

### Model Saving

- Joblib

### Data Visualization

- Matplotlib
- Seaborn

---

## Project Structure

```text
Malicious_URL_Detection/

|-- app/
|   |-- app.py
|   |-- templates/
|   |   |-- index.html
|   |
|   |-- static/
|       |-- css/
|       |   |-- style.css
|       |
|       |-- js/
|           |-- main.js
|
|-- data/
|   |-- malicious_phish.csv
|   |-- cleaned_malicious_phish.csv
|
|-- models/
|   |-- model.pkl
|   |-- vectorizer.pkl
|
|-- src/
|   |-- __init__.py
|   |-- feature_extraction.py
|
|-- train_model.py
|-- requirements.txt
|-- README.md
```

---

## Folder and File Explanation

### app/

This folder contains the Flask web application.

### app/app.py

This file starts the Flask server and connects the trained model with the web page.

### app/templates/index.html

This file contains the HTML structure of the web page.

### app/static/css/style.css

This file contains the design and styling of the web page.

### app/static/js/main.js

This file handles user actions on the web page, such as sending the URL for prediction.

### data/

This folder stores the dataset files.

### data/malicious_phish.csv

This is the original dataset downloaded from Kaggle.

### data/cleaned_malicious_phish.csv

This is the cleaned dataset generated after preprocessing.

### models/

This folder stores the trained Machine Learning model and vectorizer.

### models/model.pkl

This file stores the trained Machine Learning model.

### models/vectorizer.pkl

This file stores the vectorizer used to convert URLs into numerical features.

### src/feature_extraction.py

This file contains code for extracting useful features from URLs.

### train_model.py

This file is used to clean the data, train the models, compare performance, and save the best model.

### requirements.txt

This file contains the list of Python libraries required to run the project.

---

## How the Project Works

The project works in the following steps:

1. A dataset containing different types of URLs is collected.
2. The dataset is cleaned and prepared for training.
3. The URLs are converted into numerical features.
4. Multiple Machine Learning models are trained.
5. The models are compared based on performance.
6. The best model is saved.
7. The Flask web application loads the saved model.
8. The user enters a URL in the web page.
9. The model predicts the category of the URL.
10. The prediction result is displayed to the user.

---

## Workflow

```text
Dataset
   |
   v
Data Cleaning
   |
   v
Feature Extraction
   |
   v
Train Machine Learning Models
   |
   v
Compare Model Performance
   |
   v
Select Best Model
   |
   v
Save Model and Vectorizer
   |
   v
Start Flask Web Application
   |
   v
User Enters URL
   |
   v
Model Predicts URL Category
   |
   v
Display Result to User
```

---

## Machine Learning Algorithms Used

The following Machine Learning algorithms are trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Naive Bayes

After training, the model with the best performance is selected and saved for prediction.

---

## Installation Guide

Follow these steps to install and run the project on your computer.

---

### Step 1: Install Python

Download and install Python from the official website:

```text
https://www.python.org/downloads/
```

During installation, make sure to select the option:

```text
Add Python to PATH
```

To check if Python is installed, open Command Prompt or Terminal and run:

```bash
python --version
```

If Python is installed correctly, it will show the installed Python version.

---

### Step 2: Clone or Download the Project

You can clone the project using Git:

```bash
git clone https://github.com/your-username/Malicious_URL_Detection.git
```

Or you can download the project as a ZIP file and extract it.

---

### Step 3: Open the Project Folder

Move into the project folder:

```bash
cd Malicious_URL_Detection
```

---

### Step 4: Create a Virtual Environment

Creating a virtual environment is recommended because it keeps project libraries separate from other Python projects.

For Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

For macOS or Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

After activation, you should see `(venv)` in your terminal.

---

### Step 5: Install Required Libraries

Install all required Python libraries using:

```bash
pip install -r requirements.txt
```

This command installs all dependencies needed for the project.

---

### Step 6: Download the Dataset

Download the Malicious URLs Dataset from Kaggle:

```text
https://www.kaggle.com/datasets/sid321ax2/malicious-urls-dataset
```

After downloading the dataset:

1. Create a folder named `data` if it does not already exist.
2. Place the dataset file inside the `data` folder.
3. Rename the file as:

```text
malicious_phish.csv
```

The final path should be:

```text
data/malicious_phish.csv
```

---

### Step 7: Train the Machine Learning Model

Run the training script:

```bash
python train_model.py
```

This command will:

- Load the dataset
- Clean the data
- Extract features from URLs
- Train Machine Learning models
- Compare model performance
- Save the best model
- Generate performance charts

---

### Step 8: Run the Flask Application

Start the web application using:

```bash
python app/app.py
```

If the application starts successfully, you will see a local server address in the terminal.

---

### Step 9: Open the Web Application

Open your browser and visit:

```text
http://localhost:5000
```

Enter a URL and click the Analyze button to check whether the URL is safe or malicious.

---

## Example Usage

### Example 1

Input:

```text
https://www.google.com
```

Output:

```text
Safe Website
Category: Benign
```

---

### Example 2

Input:

```text
http://paypal-security-login.com
```

Output:

```text
Malicious Website
Category: Phishing
```

---

## Generated Files

After running the training script, the following files may be created:

```text
models/model.pkl
models/vectorizer.pkl
accuracy_graph.png
confusion_matrix.png
feature_importance.png
```

### Description of Generated Files

- `model.pkl`: Stores the trained Machine Learning model
- `vectorizer.pkl`: Stores the URL feature extraction method
- `accuracy_graph.png`: Shows model accuracy comparison
- `confusion_matrix.png`: Shows prediction performance
- `feature_importance.png`: Shows important URL features used by the model

---

## Common Problems and Solutions

### Problem: Python is not recognized

Solution:

Make sure Python is installed and added to PATH. Reinstall Python if needed and select `Add Python to PATH` during installation.

---

### Problem: Module not found error

Solution:

Install the required libraries again:

```bash
pip install -r requirements.txt
```

---

### Problem: Dataset file not found

Solution:

Make sure the dataset is placed inside the `data` folder with this exact name:

```text
malicious_phish.csv
```

---

### Problem: Web page is not opening

Solution:

Make sure the Flask app is running. Run:

```bash
python app/app.py
```

Then open:

```text
http://localhost:5000
```

---

## Future Enhancements

This project can be improved in the future by adding:

- Browser extension support
- Mobile application
- Deep Learning models
- Real-time URL monitoring
- Cloud deployment
- API integration
- Blacklist database checking
- User login system
- Detailed threat report

---

## Conclusion

SentinelAI is a Machine Learning-based cybersecurity project that detects malicious URLs. It helps users understand how Machine Learning can be applied to real-world online safety problems.

This project is suitable for beginners who want to learn about Machine Learning, Flask web applications, and cybersecurity-based URL detection.

---

## License
This project is developed for educational and academic purposes.

---

## Author

Project Title:

```text
SentinelAI: AI-Based Malicious URL Detection Using Machine Learning
```

Developed By:

```text
Musaddiq
```
Course:

```text
Bachelor of Technology in Computer Science Engineering
```

