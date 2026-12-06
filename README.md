# 🚀 Agile Sprint – AI Sprint Collapse Early Warning System

## 📌 About the Project

Agile Sprint is an AI-powered early warning system designed to predict potential sprint failures in Agile software development.

It analyzes sprint-related parameters such as planned days, current progress, bugs, and story completion to identify risks and help teams take preventive action before a sprint collapses.

## 🎯 Problem Statement

In Agile development, teams may face unexpected delays, increasing bugs, and incomplete user stories. These problems can lead to sprint failure.

Agile Sprint helps identify these risks early using machine learning so teams can make better decisions and improve sprint planning.

## ✨ Key Features

- **Sprint Risk Prediction:** Predicts potential sprint failure using a trained machine learning model.
- **Early Warning System:** Identifies warning signs before sprint completion.
- **Sprint Analysis:** Analyzes sprint progress and development parameters.
- **Risk Assessment:** Helps teams understand potential sprint risks.
- **Interactive Dashboard:** Displays sprint information and prediction results.
- **Data-Driven Insights:** Uses historical sprint data for model training and prediction.

## 🛠️ Technologies Used

**Backend**
- Python
- Flask

**Machine Learning**
- Scikit-learn
- Pandas
- NumPy
- Pickle

**Frontend**
- HTML
- CSS
- JavaScript
- Flask Templates

**Data**
- CSV datasets

## 📂 Project Structure

```text
Agile-Sprint/
│
├── app.py
├── train_model.py
├── sprint_model.pkl
├── requirements.txt
│
├── data/
│   └── sprints.csv
│
├── templates/
│   └── HTML templates
│
├── static/
│   ├── CSS
│   └── JavaScript
│
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/yatharthgharde-jpg/Agile-Sprint.git
cd Agile-Sprint
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
```

### 3. Activate Virtual Environment

**Mac/Linux**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Train the Model (Optional)

```bash
python train_model.py
```

### 6. Run the Application

```bash
python app.py
```

Open the local URL displayed in your terminal in your browser.

## 🤖 How It Works

1. Sprint-related data is collected.
2. The input data is processed.
3. The trained machine learning model analyzes the sprint parameters.
4. The system predicts potential sprint failure risk.
5. Results are displayed through the web application.

## 🚀 Future Enhancements

- More accurate sprint failure predictions.
- Real-time sprint monitoring.
- Advanced analytics and visualizations.
- Integration with Agile project management tools.

## 👨‍💻 Developer

**Yatharth Gharde**

GitHub: [yatharthgharde-jpg](https://github.com/yatharthgharde-jpg)

Project: [Agile-Sprint](https://github.com/yatharthgharde-jpg/Agile-Sprint)

---

*Agile Sprint – Predict Risks Early, Deliver Better.*
