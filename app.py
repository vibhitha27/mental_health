from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import pandas as pd
import numpy as np
import pickle
from gtts import gTTS
import os
from googletrans import Translator

app = Flask(__name__)

# Load the pre-trained model and data
try:
    with open('model/rf_model.pkl', 'rb') as model_file:
        model_data = pickle.load(model_file)
        model = model_data['model']
        feature_columns = model_data['features']
except FileNotFoundError:
    model = None
    feature_columns = None
    print("Warning: rf_model.pkl not found. Prediction functionality will be limited.")

suggestions_df = pd.read_csv('data/Combined_Mental_Health_Predictions_and_Suggestions.csv')
translator = Translator()

def analyze_other_symptoms(text):
    """
    Analyze free text input for mental health keywords.
    Returns a list of problem keywords found in the text.
    """
    # Define keyword mappings for common symptoms to our problem categories
    keyword_mappings = {
        'stress': ['stress', 'pressure', 'overwhelmed', 'tension', 'strained', 'burdened'],
        'anxiety': ['anxiety', 'worry', 'fear', 'panic', 'nervous', 'anxious', 'restless', 'uneasy'],
        'depression': ['depression', 'sad', 'hopeless', 'unhappy', 'miserable', 'worthless', 'despair'],
        'burnout': ['burnout', 'exhausted', 'tired', 'fatigue', 'drained', 'overworked'],
        'isolation': ['lonely', 'alone', 'isolated', 'disconnected', 'withdrawal', 'detached'],
        'anger': ['anger', 'angry', 'irritable', 'frustrated', 'rage', 'hostile'],
        'trauma': ['trauma', 'ptsd', 'flashback', 'nightmare', 'abuse', 'assault', 'violence']
    }
    
    # Convert to lowercase for matching
    text_lower = text.lower()
    
    # Find matches
    found_keywords = []
    for category, keywords in keyword_mappings.items():
        for keyword in keywords:
            if keyword in text_lower:
                found_keywords.append(category)
                break  # Only add each category once
    
    return found_keywords

def generate_audio(text, lang, filename):
    """Generates and saves audio from text."""
    # Ensure the directory for the audio file exists
    audio_dir = os.path.dirname(filename)
    if not os.path.exists(audio_dir):
        os.makedirs(audio_dir)
    
    # Always regenerate the audio file to ensure it matches the current text
    if os.path.exists(filename):
        os.remove(filename)
    
    # Generate the audio file
    tts = gTTS(text=text, lang=lang)
    tts.save(filename)
    return filename

@app.route('/favicon.ico')
def favicon():
    return send_from_directory(os.path.join(app.root_path, 'static'),
                               'favicon.ico', mimetype='image/vnd.microsoft.icon')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/language', methods=['GET', 'POST'])
def language_selection():
    if request.method == 'POST':
        language = request.form['language']
        return redirect(url_for('about', lang=language))
    return render_template('language.html')

@app.route('/about')
def about():
    lang = request.args.get('lang', 'en')
    about_text_en = "Welcome to FeelWell. This website is designed to help you assess your mental wellness. It uses a questionnaire and a machine learning model to provide you with personalized suggestions."
    about_text = translator.translate(about_text_en, dest=lang).text
    audio_file_path = generate_audio(about_text, lang, os.path.join('static', 'audio', f'about_{lang}.mp3'))
    audio_file_url = os.path.join('audio', f'about_{lang}.mp3').replace('\\', '/')
    return render_template('about.html', about_text=about_text, audio_file=audio_file_url, lang=lang)

@app.route('/questionnaire')
def questionnaire():
    lang = request.args.get('lang', 'en')
    questions_en = [
        'Are you currently experiencing a lot of stress?',  # Growing_Stress
        'Have you noticed changes in your daily habits?',   # Changes_Habits
        'Do you have a family history of mental illness?',  # family_history
        'Have you sought treatment for a mental health condition in the past?',  # treatment
        'Are you struggling to cope with day-to-day challenges?',  # Coping_Struggles
        'Have you lost interest in your work recently?',  # Work_Interest
        'Do you find it difficult to socialize with others?',  # Social_Weakness
        'Have you been spending most of your time indoors for more than 2 weeks?',  # Days_Indoors
        'Do you have a history of mental health conditions?',  # Mental_Health_History
        'Have you been experiencing mood swings recently?',  # Mood_Swings
        'Would you be comfortable discussing mental health in an interview?',  # mental_health_interview
        'Do you know where to find mental health care options?'  # care_options
    ]
    
    questions = {}
    audio_files = {}
    
    questions_dir = os.path.join('static', 'audio', 'questions')
    
    for i, q_en in enumerate(questions_en):
        # Use a consistent key for each question
        question_key = f'q_{i}'
        
        # First translate the question
        q_translated = translator.translate(q_en, dest=lang).text
        # Store both the original and translated versions
        questions[question_key] = {'en': q_en, 'translated': q_translated}
        
        # Generate audio from exactly the same translated text
        audio_file_path = generate_audio(q_translated, lang, os.path.join(questions_dir, f'{question_key}_{lang}.mp3'))
        # Store the audio file path using the same key
        audio_files[question_key] = os.path.join('audio', 'questions', f'{question_key}_{lang}.mp3').replace('\\', '/')
    
    # Add the "Other" field label
    other_label_en = "Please describe any other mental health concerns or symptoms you're experiencing:"
    other_label = translator.translate(other_label_en, dest=lang).text
        
    return render_template('questionnaire.html', questions=questions, audio_files=audio_files, 
                          other_label=other_label, lang=lang)

@app.route('/predict', methods=['POST'])
def predict():
    lang = request.form.get('lang', 'en')
    user_responses = request.form.getlist('symptoms')
    other_symptoms = request.form.get('other_symptoms', '').strip()
    
    problem_keywords = []
    
    # Map user responses to problem keywords for tailored suggestions
    if 'Are you currently experiencing a lot of stress?' in user_responses:
        problem_keywords.append('stress')
    if 'Are you struggling to cope with day-to-day challenges?' in user_responses:
        problem_keywords.append('anxiety')
    if 'Do you find it difficult to socialize with others?' in user_responses:
        problem_keywords.append('anxiety')
    if 'Have you lost interest in your work recently?' in user_responses:
        problem_keywords.append('burnout')
    if 'Have you been experiencing mood swings recently?' in user_responses:
        problem_keywords.append('depression')
    if 'Have you been spending most of your time indoors for more than 2 weeks?' in user_responses:
        problem_keywords.append('isolation')
    if 'Do you have a history of mental health conditions?' in user_responses:
        problem_keywords.append('anxiety')
        
    # Process the "Other" field input
    if other_symptoms:
        # Translate other symptoms to English for processing if not in English
        if lang != 'en':
            other_symptoms_en = translator.translate(other_symptoms, src=lang, dest='en').text
        else:
            other_symptoms_en = other_symptoms
            
        # Simple keyword-based analysis for other symptoms
        other_keywords = analyze_other_symptoms(other_symptoms_en)
        problem_keywords.extend(other_keywords)

    # Use the ML model to predict the overall risk
    risk_predicted = False
    if model and feature_columns:
        input_data = pd.DataFrame(columns=feature_columns)
        input_data.loc[0] = 0  # Initialize with zeros

        # Map user responses to the model's feature columns
        response_map = {
            'Are you currently experiencing a lot of stress?': 'Growing_Stress',
            'Have you noticed changes in your daily habits?': 'Changes_Habits',
            'Do you have a family history of mental illness?': 'family_history',
            'Have you sought treatment for a mental health condition in the past?': 'treatment',
            'Are you struggling to cope with day-to-day challenges?': 'Coping_Struggles',
            'Have you lost interest in your work recently?': 'Work_Interest',
            'Do you find it difficult to socialize with others?': 'Social_Weakness',
            'Have you been spending most of your time indoors for more than 2 weeks?': 'Days_Indoors',
            'Do you have a history of mental health conditions?': 'Mental_Health_History',
            'Have you been experiencing mood swings recently?': 'Mood_Swings',
            'Would you be comfortable discussing mental health in an interview?': 'mental_health_interview',
            'Do you know where to find mental health care options?': 'care_options'
        }
        for response in user_responses:
            if response in response_map:
                feature = response_map[response]
                if feature in input_data.columns:
                    input_data[feature] = 1
        
        # Ensure all feature columns are present and in the correct order
        input_data = input_data.reindex(columns=feature_columns, fill_value=0)

        try:
            prediction = model.predict(input_data)
            risk_predicted = prediction[0] == 1
        except Exception as e:
            print(f"Error during model prediction: {e}")
            # Fallback to rule-based prediction if model fails
            if problem_keywords:
                risk_predicted = True
    else:
        # Fallback to rule-based prediction if model is not loaded
        if problem_keywords:
            risk_predicted = True
        
    result_text_en = ""
    if risk_predicted:
        result_text_en = "Based on your responses, there is a possibility of a mental health risk."
    else:
        result_text_en = "Based on your responses, there is no immediate indication of a mental health risk. Keep up with your positive mental health practices!"
    
    # Get the exact translated text
    result_text = translator.translate(result_text_en, dest=lang).text
    # Use exactly the same text for the audio generation
    result_audio_path = generate_audio(result_text, lang, os.path.join('static', 'audio', f'result_{lang}.mp3'))
    result_audio_url = os.path.join('audio', f'result_{lang}.mp3').replace('\\', '/')
    
    # Store the user's other symptoms to display in results
    other_symptoms_display = other_symptoms if other_symptoms else None
    
    suggestions_list = []
    suggestion_audios = {}
    if risk_predicted and problem_keywords:
        suggestions_dir = os.path.join('static', 'audio', 'suggestions')
        if not os.path.exists(suggestions_dir):
            os.makedirs(suggestions_dir)
            
        # Enhanced suggestion mapping based on specific responses
        enhanced_suggestions = {
            'stress': [
                "Practice deep breathing or mindfulness daily.",
                "Take short breaks during work to relax your mind.",
                "Consider regular physical exercise to reduce stress levels."
            ],
            'anxiety': [
                "Try guided meditation for 10 minutes.",
                "Practice progressive muscle relaxation techniques.",
                "Consider talking to a therapist about cognitive behavioral therapy."
            ],
            'depression': [
                "Maintain a regular sleep schedule.",
                "Set small, achievable goals each day.",
                "Consider reaching out to a mental health professional."
            ],
            'burnout': [
                "Avoid overcommitting and take regular breaks.",
                "Set boundaries between work and personal life.",
                "Prioritize self-care activities you enjoy."
            ],
            'isolation': [
                "Schedule regular social interactions, even if brief.",
                "Consider joining a community group or class.",
                "Maintain connections through video calls if in-person meetings are difficult."
            ],
            'anger': [
                "Practice time-outs when you feel anger rising.",
                "Identify your anger triggers and plan responses.",
                "Consider anger management techniques or counseling."
            ],
            'trauma': [
                "Be gentle with yourself and practice self-compassion.",
                "Consider trauma-focused therapy with a specialist.",
                "Establish routines that help you feel safe and in control."
            ]
        }
        
        # Map specific questions to more targeted suggestions
        question_specific_suggestions = {}
        
        if 'Have you lost interest in your work recently?' in user_responses:
            question_specific_suggestions["Consider activities that previously brought you joy, even if they don't feel appealing right now."] = 'burnout'
            
        if 'Do you find it difficult to socialize with others?' in user_responses:
            question_specific_suggestions["Start with small, comfortable social interactions and gradually increase duration and frequency."] = 'anxiety'
            
        if 'Are you currently experiencing a lot of stress?' in user_responses and 'Are you struggling to cope with day-to-day challenges?' in user_responses:
            question_specific_suggestions["Consider consulting with a mental health professional about stress management techniques."] = 'stress'
            
        if 'Have you been experiencing mood swings recently?' in user_responses:
            question_specific_suggestions["Track your mood patterns in a journal to identify triggers and patterns."] = 'depression'
            
        if 'Have you been spending most of your time indoors for more than 2 weeks?' in user_responses:
            question_specific_suggestions["Try to spend at least 30 minutes outdoors each day, preferably in natural settings."] = 'isolation'
            
        if 'Do you know where to find mental health care options?' not in user_responses:
            question_specific_suggestions["Contact your healthcare provider for mental health referrals or resources."] = 'general'
            
        # Add enhanced suggestions based on identified problem keywords
        for keyword in list(set(problem_keywords)):
            if keyword in enhanced_suggestions:
                # Use all suggestions for this keyword
                for suggestion_text in enhanced_suggestions[keyword]:
                    translated_suggestion = translator.translate(suggestion_text, dest=lang).text
                    suggestions_list.append(translated_suggestion)
                    
                    # Generate audio for each suggestion
                    suggestion_id = f"{keyword}_{len(suggestions_list)}"
                    audio_file_path = generate_audio(translated_suggestion, lang, 
                                                   os.path.join(suggestions_dir, f'suggestion_{suggestion_id}_{lang}.mp3'))
                    suggestion_audios[translated_suggestion] = os.path.join('audio', 'suggestions', 
                                                                          f'suggestion_{suggestion_id}_{lang}.mp3').replace('\\', '/')
        
        # Add question-specific suggestions
        for suggestion_text, keyword in question_specific_suggestions.items():
            translated_suggestion = translator.translate(suggestion_text, dest=lang).text
            suggestions_list.append(translated_suggestion)
            
            # Generate audio for question-specific suggestion
            suggestion_id = f"{keyword}_specific_{len(suggestions_list)}"
            audio_file_path = generate_audio(translated_suggestion, lang, 
                                           os.path.join(suggestions_dir, f'suggestion_{suggestion_id}_{lang}.mp3'))
            suggestion_audios[translated_suggestion] = os.path.join('audio', 'suggestions', 
                                                                  f'suggestion_{suggestion_id}_{lang}.mp3').replace('\\', '/')
                
        # Limit to a reasonable number of suggestions to avoid overwhelming the user
        if len(suggestions_list) > 7:
            suggestions_list = suggestions_list[:7]
            # Adjust the suggestion_audios dictionary to only include entries for suggestions that are kept
            suggestion_audios = {k: v for k, v in suggestion_audios.items() if k in suggestions_list}

    return render_template('results.html', result_text=result_text, result_audio=result_audio_url,
                           suggestions=suggestions_list, suggestion_audios=suggestion_audios,
                           other_symptoms=other_symptoms_display,
                           lang=lang, show_suggestions=risk_predicted and suggestions_list)

if __name__ == '__main__':
    app.run(debug=True)