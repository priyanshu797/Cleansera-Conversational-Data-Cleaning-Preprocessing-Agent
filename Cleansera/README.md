Data Cleaning Chatbot
Project Overview

Data Cleaning Chatbot is an intelligent, Flask-based web application designed to automate and simplify the process of cleaning and preprocessing datasets.
It acts as an AI-powered data assistant, allowing users to upload raw CSV files, explore dataset columns, clean data interactively, and download the refined version — all through an intuitive chat-style interface.

This project brings together data engineering, AI, and UI automation principles to streamline tedious data preparation workflows in a user-friendly manner.

✨ Features

File Upload Support – Upload raw CSV datasets directly from your computer.

Data Column Overview – Automatically lists column names and basic info.

Data Cleaning Options – Detect and handle missing values, duplicates, or invalid data.

Undo Action – Revert the most recent cleaning step.

Download Cleaned File – Export cleaned datasets as CSV files.

AI Chat Interface – Interact with the assistant to request cleaning tasks.

Gemini AI Integration – Backend logic powered by Gemini for contextual data understanding.

Smart Logging – Track every cleaning action for transparency.

Responsive UI – Built with HTML, CSS, and JavaScript (no React) for fast and lightweight interaction.

Tech Stack
Component	Technology
Backend Framework	Flask (Python)
Frontend	HTML, CSS, JavaScript
AI Engine	Gemini API (for natural-language understanding)
File Handling	Pandas
Data Storage	Local temporary storage (uploads/, processed/)
Runtime Environment	Python 3.9+
Deployment Ready	Docker-compatible & Render-ready

Project Structure
Data-Cleaning-Chatbot/
│
├── app.py
├── requirements.txt
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── app.js
│   └── img/
│       └── cleansera-logo.png
│
├── uploads/                # Temporarily stores uploaded files
├── processed/              # Stores cleaned output files
└── README.md

⚙️ Setup Instructions
1️⃣ Clone the Repository
git clone https://github.com/your-username/Data-Cleaning-Chatbot.git
cd Data-Cleaning-Chatbot

2️⃣ Create and Activate a Virtual Environment
python -m venv venv
# On Windows
venv\Scripts\activate
# On Mac/Linux
source venv/bin/activate

3️⃣ Install Required Dependencies
pip install -r requirements.txt

4️⃣ Run the Flask Application
python main.py

5️⃣ Open the App

Visit:

http://127.0.0.1:5000/

Deploying on Render
-------------------

The repository includes a `render.yaml` blueprint and a `Procfile`, so Render
can deploy the app with no manual configuration.

1. Push the repository to GitHub.
2. In Render, choose **New → Blueprint** and select the repository (or create a
   **Web Service** manually with the settings below).
3. Set the following environment variables in the Render dashboard:
   - `GROQ_API_KEY` — your Groq key (`gsk_...`). Never commit this to Git.
   - `GROQ_MODEL` — defaults to `openai/gpt-oss-120b`.
4. Deploy.

Manual Web Service settings (if not using the blueprint):

| Setting        | Value                                                                 |
| -------------- | --------------------------------------------------------------------- |
| Root Directory | `Data-Cleaning-Chatbot`                                               |
| Build Command  | `pip install -r requirements.txt`                                     |
| Start Command  | `gunicorn main:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180` |
| Health Check   | `/api/health`                                                         |

Notes:
- Keep `--workers 1`: sessions are stored in memory, so multiple workers would
  not share uploaded datasets.
- The free plan uses an ephemeral filesystem and spins down after inactivity,
  so uploaded files and chat sessions reset after a restart.
- `.env` is git-ignored; configure secrets through Render's environment
  variables instead.
