#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import streamlit as st
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load cleaned data
@st.cache_data
def load_data():
    df = pd.read_csv("prediction_JL_cleaned.csv", parse_dates=['Create Date', 'Payment Received Date '])
    df = df.dropna(subset=['Age', 'Number of times contacted', 'Number of Sales Activities', 'Payment Received Date '])
    df['Conversion_Days'] = (df['Payment Received Date '] - df['Create Date']).dt.days
    return df

df = load_data()

# Encode categorical variables
df_encoded = pd.get_dummies(df[['Country', 'JetLearn Deal Source']], drop_first=True)
features = pd.concat([df_encoded, df[['Age']]], axis=1)
target_contacted = df['Number of times contacted']
target_activities = df['Number of Sales Activities']
target_conversion_days = df['Conversion_Days']

# Train models
X_train, X_test, y_contact_train, y_contact_test = train_test_split(features, target_contacted, test_size=0.2, random_state=42)
_, _, y_activity_train, y_activity_test = train_test_split(features, target_activities, test_size=0.2, random_state=42)
_, _, y_days_train, y_days_test = train_test_split(features, target_conversion_days, test_size=0.2, random_state=42)

model_contact = RandomForestRegressor(random_state=42)
model_activity = RandomForestRegressor(random_state=42)
model_days = RandomForestRegressor(random_state=42)

model_contact.fit(X_train, y_contact_train)
model_activity.fit(X_train, y_activity_train)
model_days.fit(X_train, y_days_train)

# Accuracy
accuracy_contact = r2_score(y_contact_test, model_contact.predict(X_test))
accuracy_activity = r2_score(y_activity_test, model_activity.predict(X_test))
accuracy_days = r2_score(y_days_test, model_days.predict(X_test))

# --- Streamlit UI ---
st.title("🔮 JetLearn Enrolment Predictability Tool")

country_input = st.selectbox("Country", df['Country'].dropna().unique())
source_input = st.selectbox("JetLearn Deal Source", df['JetLearn Deal Source'].dropna().unique())
age_input = st.slider("Age", min_value=5.0, max_value=18.0, step=0.5)
create_date_input = st.date_input("Create Date", datetime.today())

# Encode input
input_df = pd.DataFrame(columns=features.columns)
input_df.loc[0] = 0
input_df.loc[0, 'Age'] = age_input
if f"Country_{country_input}" in input_df.columns:
    input_df.loc[0, f"Country_{country_input}"] = 1
if f"JetLearn Deal Source_{source_input}" in input_df.columns:
    input_df.loc[0, f"JetLearn Deal Source_{source_input}"] = 1

# Prediction
predicted_contacts = model_contact.predict(input_df)[0]
predicted_activities = model_activity.predict(input_df)[0]
predicted_days = model_days.predict(input_df)[0]
predicted_conversion_date = create_date_input + timedelta(days=int(predicted_days))

# Output
st.subheader("📈 Prediction Results")
st.write(f"**Optimum Number of Times Contacted:** {predicted_contacts:.0f} (Accuracy: {accuracy_contact:.2%})")
st.write(f"**Optimum Number of Sales Activities:** {predicted_activities:.0f} (Accuracy: {accuracy_activity:.2%})")
st.write(f"**Estimated Conversion Date:** {predicted_conversion_date.strftime('%d-%b-%Y')} (Accuracy: {accuracy_days:.2%})")


# In[ ]:




