# Diabetes Prediction System

## Project Overview

This project is a machine learning-based diabetes prediction system that takes information about a patient and predicts whether the patient is likely to have diabetes or not. In addition to the predicted class, the system provides an estimated probability of diabetes using the model's probability predictions.

The project uses a **class-weighted Logistic Regression model** and a Streamlit interface through which users can enter patient information and receive predictions.

The input features include:

- Age
- Sex
- BMI
- Fasting Glucose
- HbA1c
- Systolic Blood Pressure
- Diastolic Blood Pressure
- Physical Activity
- Family History
- Smoking Status

`Patient_ID` was excluded from the model because it serves as an identifier rather than a meaningful predictive feature.

## Important Notice: Educational Purpose Only

**THIS PROJECT IS STRICTLY FOR EDUCATIONAL AND MACHINE LEARNING EXPERIMENTATION PURPOSES.**

**The model was trained using synthetic data, not real patient records. Its predictions have not been clinically validated and must NOT be used to diagnose diabetes, make treatment decisions, or guide actual healthcare decisions. It is not intended for use in hospitals, clinics, or other healthcare settings.**

The purpose of this project is to explore the machine learning process, understand classification problems, evaluate model performance, and examine the decisions involved in selecting a suitable classification model.

## Why This Project?

I wanted to go beyond simply training a classification model and obtaining an accuracy score. I wanted to understand what happens when a model is trained on an imbalanced dataset, how that affects its predictions, and how we can make better decisions when evaluating its performance.

In healthcare-related classification problems, the consequences of different prediction errors are not necessarily equal. For example, incorrectly predicting that a patient does not have diabetes when they actually do is a different kind of error from flagging someone who does not have diabetes as potentially diabetic.

This made model evaluation particularly important to me. I wanted to understand which metrics were more meaningful for this problem and why accuracy alone might not tell the full story.

## Model Development and Decision-Making

### 1. Starting with Logistic Regression

I started with a baseline Logistic Regression model.

The initial evaluation showed that the model performed reasonably well in predicting the negative class (No Diabetes), but struggled to identify positive cases (Yes Diabetes).

The results were:

| Metric | Baseline Model |
|---|---:|
| Accuracy | 80% |
| Precision | 67% |
| Recall | 26% |
| F1-score | 38% |

Although the model achieved 80% accuracy, its recall for the positive class was only 26%.

This meant that it was missing a considerable number of actual positive cases. Out of the 23 actual positive cases in the test set, it correctly identified only 6.

This made me question whether accuracy was giving me a complete picture of the model's performance.

### 2. Addressing Class Imbalance with Class Weighting

One of the challenges in classification problems, particularly in healthcare-related datasets, is class imbalance. The number of positive cases may be considerably smaller than the number of negative cases.

A model can achieve seemingly good accuracy by favouring the majority class while performing poorly on the minority class.

To address this, I experimented with class weighting by introducing `class_weight='balanced'` into Logistic Regression.

Rather than changing the number of observations in each class, this approach adjusts the importance assigned to the classes during model training. It makes errors involving the minority class more costly to the learning process.

The results changed considerably:

| Metric | Baseline | Weighted Model |
|---|---:|---:|
| Accuracy | 80% | 74% |
| Precision | 67% | 46% |
| Recall | 26% | 74% |
| F1-score | 38% | 57% |

The weighted model reduced false negatives from 17 to 6, meaning it identified more of the actual positive cases.

However, this improvement came with a trade-off. False positives increased from 3 to 20, and accuracy decreased.

This was an important lesson for me: improving a model's ability to identify the minority class does not necessarily mean its overall accuracy will increase.

### 3. Experimenting with Probability Thresholds

After introducing class weighting, I wanted to understand how changing the probability threshold would affect the model's predictions.

By default, a classification model commonly uses 0.5 as its decision threshold. However, this threshold can be adjusted depending on the problem and the relative importance of different prediction errors.

I experimented with thresholds ranging from 0.2 to 0.7.

The results showed the expected trade-off: lowering the threshold generally made the model more likely to classify observations as positive, increasing recall but potentially reducing precision. Increasing the threshold generally made positive predictions more selective.

After examining the results, I decided to pay particular attention to two thresholds: 0.5 and 0.7.

| Metric | Threshold 0.5 | Threshold 0.7 |
|---|---:|---:|
| Accuracy | 74% | 82% |
| Precision | 46% | 65% |
| Recall | 74% | 48% |
| F1-score | 57% | 55% |

The 0.7 threshold achieved higher accuracy and precision. However, its recall was considerably lower.

At 0.7, the model correctly identified 11 out of the 23 actual positive cases, missing 12.

At 0.5, it correctly identified 17 out of the 23 actual positive cases, missing only 6.

The confusion matrices also made the trade-off clearer:

**Threshold 0.5**

- True Negatives: 57
- False Positives: 20
- False Negatives: 6
- True Positives: 17

**Threshold 0.7**

- True Negatives: 71
- False Positives: 6
- False Negatives: 12
- True Positives: 11

### 4. Why I Chose the 0.5 Threshold

This was probably the most important decision in the project.

Although the 0.7 threshold produced higher accuracy and precision, I eventually favoured the 0.5 threshold because of the nature of the problem I was trying to solve.

My reasoning was that, for a preliminary diabetes screening experiment, missing an actual positive case could be more concerning than incorrectly flagging a negative case for further assessment.

I was therefore more interested in the model's ability to identify actual positive cases than in maximising accuracy.

The 0.5 threshold gave me a recall of 74%, compared with 48% at 0.7. It identified six more actual positive cases in the test set.

I was willing to accept more false positives in exchange for fewer false negatives.

This does not mean that false positives are unimportant. They have consequences too, and a model that flags too many people can create unnecessary concern and additional testing. It simply means that, for this particular educational experiment, I considered the ability to identify positive cases a higher priority.

The decision also highlighted an important lesson: **the model with the highest accuracy is not automatically the most suitable model for a particular problem.**

The choice of evaluation metrics and decision threshold should depend on what we are trying to achieve and the consequences of getting predictions wrong.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit

## Application Features

- Patient information input form.
- Categorical and numerical input fields.
- Automated preprocessing through the saved Scikit-learn pipeline.
- Diabetes prediction (Yes or No).
- Estimated probability of diabetes.
- Interactive web interface built with Streamlit.

## Model Saving and Deployment

The final class-weighted Logistic Regression model was saved together with its preprocessing pipeline using Joblib.

Combining preprocessing and classification into one pipeline allows new patient information to pass through the same imputation, encoding, and scaling procedures used during training.

The saved pipeline is loaded into the Streamlit application to generate predictions from user inputs.

## Limitations

- The model was trained using synthetic data, so its performance cannot be assumed to represent real-world clinical performance.
- The dataset may not capture the complexity and variability of actual patient populations.
- The model has not undergone clinical validation or external validation on real-world patient data.
- Probability predictions are model estimates, not verified individual medical risks.
- The selected threshold reflects an educational experiment and has not been established as an appropriate clinical decision threshold.

## What I Learned

This project helped me understand that machine learning is not just about selecting an algorithm, fitting it to data, and checking its accuracy.

The decisions made before, during, and after training matter just as much.

I learned how class imbalance can influence predictions, how class weighting can improve minority-class recall, and how changing a probability threshold affects precision and recall.

Most importantly, I learned to question accuracy rather than accepting it as the only measure of a model's performance.

A model can achieve a higher accuracy score and still be less useful for the particular problem we want it to solve.

That is the thinking I wanted to explore through this project.

---

**Disclaimer:** This project is an educational demonstration using synthetic data. It is not a medical device, diagnostic tool, or substitute for professional medical assessment.
