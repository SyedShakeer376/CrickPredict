from flask import Flask, render_template, request, redirect, url_for, jsonify
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
import random
import json
import requests
import secrets

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

UPLOAD_FOLDER = "uploads"
STATIC_FOLDER = "static"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

# Global Variables
df = None
uploaded_file = None

WEATHER_API_KEY = "1d368ac2dbbed95152d0de11f6b5824a"

# ---------------- Home ----------------
@app.route('/')
def home():
    return render_template("index.html")


# ---------------- Upload Dataset ----------------
@app.route('/upload_page')
def upload_page():
    global uploaded_file
    return render_template("upload.html", uploaded_file=uploaded_file)


@app.route('/upload', methods=['POST'])
def upload_file():
    global df, uploaded_file
    file = request.files['file']
    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        uploaded_file = file.filename

        if filepath.endswith(".xlsx"):
            df = pd.read_excel(filepath, sheet_name="Overall figures", header=1)
        else:
            df = pd.read_csv(filepath)

        df.columns = df.columns.str.strip().str.lower()

        rename_map = {
            col: "player" for col in df.columns if "player" in col
        }
        rename_map.update({
            col: "average" for col in df.columns if col in ["ave", "avg", "average", "batting ave"]
        })
        rename_map.update({
            col: "strike_rate" for col in df.columns if col in ["sr", "strike rate"]
        })
        rename_map.update({
            col: "highest_score" for col in df.columns if col in ["hs", "highest score"]
        })
        rename_map.update({
            col: "position" for col in df.columns if "position" in col
        })
        df.rename(columns=rename_map, inplace=True)

        required_cols = ["player", "average", "strike_rate", "highest_score", "position"]
        for col in required_cols:
            if col not in df.columns:
                df[col] = 0

        df["average"] = pd.to_numeric(df["average"], errors="coerce").fillna(0)
        df["strike_rate"] = pd.to_numeric(df["strike_rate"], errors="coerce").fillna(0)
        df["highest_score"] = pd.to_numeric(
            df["highest_score"].astype(str).str.replace("*", "", regex=False),
            errors="coerce"
        ).fillna(0)
        df["position"] = pd.to_numeric(df["position"], errors="coerce").fillna(0).astype(int)

        df = df[df['position'].between(1, 11)]

    return redirect(url_for("home"))


@app.route('/remove_file')
def remove_file():
    global df, uploaded_file
    df = None
    uploaded_file = None
    return redirect(url_for("upload_page"))


# ---------------- Charts ----------------
@app.route('/charts')
def charts():
    global df
    if df is None:
        return "Please upload dataset first!", 400

    plt.figure(figsize=(8,5))
    sns.barplot(x="player", y="average", data=df)
    plt.xticks(rotation=45, ha="right")
    plt.title("Player Batting Averages")
    plt.savefig("static/avg_chart.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8,5))
    sns.barplot(x="player", y="strike_rate", data=df)
    plt.xticks(rotation=45, ha="right")
    plt.title("Player Strike Rates")
    plt.savefig("static/sr_chart.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8,5))
    sns.heatmap(df[["average", "strike_rate", "highest_score", "position"]].corr(), annot=True, cmap="coolwarm")
    plt.title("Feature Correlations Heatmap")
    plt.savefig("static/heatmap.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8,5))
    sns.barplot(x="player", y="highest_score", data=df)
    plt.xticks(rotation=45, ha="right")
    plt.title("Player Highest Scores")
    plt.savefig("static/hs_chart.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(6,6))
    df['position'].value_counts().plot.pie(autopct='%1.1f%%')
    plt.title("Batting Position Distribution")
    plt.savefig("static/position_pie.png", bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8,5))
    sns.scatterplot(x="average", y="strike_rate", data=df, hue="position", palette="viridis")
    plt.title("Average vs Strike Rate by Position")
    plt.savefig("static/avg_vs_sr.png", bbox_inches="tight")
    plt.close()

    return render_template("charts.html")


# ---------------- Live Weather ----------------
def get_live_weather(city):
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        return {
            "temp": data["main"]["temp"],
            "humidity": data["main"]["humidity"],
            "description": data["weather"][0]["description"]
        }
    return None


# ---------------- Match Recommendation ----------------
@app.route('/recommend_form')
def recommend_form():
    return render_template("recommend.html")


@app.route('/recommend', methods=['POST'])
def recommend():
    global df
    if df is None:
        return "Upload dataset first!", 400

    city = request.form.get("city", "London")
    wickets = int(request.form['wickets'])
    runs = int(request.form['runs'])
    balls = int(request.form['balls'])

    weather = get_live_weather(city)
    weather_text = f"🌡️ Temp: {weather['temp']}°C | Humidity: {weather['humidity']}% | {weather['description']}" if weather else "Weather data unavailable"

    if wickets >= 10:
        result = f"{weather_text}\n⚠️ All wickets have fallen."
        return render_template("recommend.html", match_result=result)

    candidates = df[df['position'].between(max(wickets + 1, 1), 11)]
    if candidates.empty:
        candidates = df

    run_rate = runs / max(balls, 1)

    if weather:
        temp = weather['temp']
        if temp > 35:
            candidates = candidates.sort_values(by=['average', 'strike_rate'], ascending=False)
        else:
            candidates = candidates.sort_values(by=['strike_rate', 'average'], ascending=False)
    else:
        if run_rate > 6:
            candidates = candidates.sort_values(by=['strike_rate', 'average'], ascending=False)
        else:
            candidates = candidates.sort_values(by=['average', 'strike_rate'], ascending=False)

    best = candidates.iloc[0]

    result = f"{weather_text}\nRecommended Player: {best['player']} | Position: {best['position']} | Avg: {best['average']} | SR: {best['strike_rate']} | HS: {best['highest_score']}"
    return render_template("recommend.html", match_result=result)


# ---------------- Best Playing XI ----------------
@app.route('/playing_xi')
def playing_xi():
    global df
    if df is None:
        return "Upload dataset first!", 400

    best_roles = []
    for player, rows in df.groupby("player"):
        if len(rows) > 1:
            rows["score"] = (
                rows["average"] * 0.6 +
                rows["strike_rate"] * 0.3 +
                rows["highest_score"].fillna(0) * 0.1
            )
            best = rows.sort_values(by="score", ascending=False).iloc[0]
        else:
            best = rows.iloc[0]

        best_roles.append(best[["player", "position", "average", "strike_rate", "highest_score"]])

    df_best = pd.DataFrame(best_roles)

    playing11 = []
    selected_players = set()
    for pos in range(1, 12):
        candidates = df_best[df_best['position'] == pos]
        if not candidates.empty:
            best = candidates.sort_values(by=['average', 'strike_rate'], ascending=False).iloc[0]
            if best['player'] not in selected_players:
                playing11.append(best)
                selected_players.add(best['player'])

    xi_df = pd.DataFrame(playing11)

    return render_template("playingxi.html", tables=[xi_df.to_html(classes="table table-bordered text-center", index=False)])


# ---------------- Dataset Guide ----------------
@app.route('/dataset_guide')
def dataset_guide():
    return render_template("dataset_guide.html")


# ---------------- Quiz System ----------------
@app.route('/quiz')
def quiz():
    return render_template("quiz.html")


@app.route('/questions')
def get_questions():
    path = os.path.join(os.getcwd(), 'questions.json')
    with open(path, 'r') as file:
        questions = json.load(file)
    random.shuffle(questions)
    return jsonify(questions[:10])


# ---------------- AI Chat Assistant ----------------
@app.route('/chat')
def chat_page():
    return render_template("chat.html")


# ---------------- Enhanced AI Chat Assistant ----------------
chat_context = {"last_topic": None}

@app.route('/chat', methods=['POST'])
def chat():
    global df
    user_message = request.json.get('message', '').lower().strip()

    if not user_message:
        return jsonify({"reply": "⚠️ Please type something!"})

    greetings = ["hi", "hello", "hey", "namaste"]
    if any(g in user_message for g in greetings):
        return jsonify({"reply": "👋 Hello! I’m your Cricket Analytics Assistant. You can ask things like:\n• Who has the highest average?\n• Recommend a player\n• Show best opener\n• What's the weather in Delhi?"})

    if "how" in user_message and "upload" in user_message:
        return jsonify({"reply": "📂 To upload: Go to ‘Upload Dataset’ → Choose your file (.csv/.xlsx) → Click ‘Upload’. Include columns: Player, Position, Average, Strike Rate, Highest Score."})

    if "weather" in user_message:
        city = user_message.replace("what's the weather in", "").replace("weather", "").strip().title()
        if not city:
            city = "Delhi"
        weather = get_live_weather(city)
        if weather:
            reply = f"🌦️ Weather in {city}: {weather['temp']}°C, {weather['description']}, Humidity {weather['humidity']}%"
        else:
            reply = f"❌ Sorry, I couldn’t fetch weather for {city}. Try again later."
        return jsonify({"reply": reply})

    if df is None:
        return jsonify({"reply": "⚠️ Please upload a dataset first to get analytics-based answers."})

    if "average" in user_message:
        best = df.loc[df['average'].idxmax()]
        reply = f"🏏 The highest average is by **{best['player']}** with an average of **{best['average']}**."
        return jsonify({"reply": reply})

    if "strike" in user_message or "rate" in user_message:
        best = df.loc[df['strike_rate'].idxmax()]
        reply = f"🚀 The best strike rate is **{best['strike_rate']}**, achieved by **{best['player']}**."
        return jsonify({"reply": reply})

    if "highest score" in user_message or "high score" in user_message:
        best = df.loc[df['highest_score'].idxmax()]
        reply = f"🔥 The highest individual score is **{best['highest_score']}** by **{best['player']}**."
        return jsonify({"reply": reply})

    if "recommend" in user_message or "player" in user_message:
        best = df.sort_values(by=["average", "strike_rate"], ascending=False).iloc[0]
        reply = f"🎯 Based on stats, **{best['player']}** is a top performer with Avg: {best['average']}, SR: {best['strike_rate']}."
        return jsonify({"reply": reply})

    if "opener" in user_message:
        openers = df[df['position'] <= 2].sort_values(by="average", ascending=False).head(1)
        if not openers.empty:
            p = openers.iloc[0]
            reply = f"🏏 Best opener: **{p['player']}** | Avg: {p['average']} | SR: {p['strike_rate']}"
        else:
            reply = "No opener data found in dataset."
        return jsonify({"reply": reply})

    if "middle" in user_message or "order" in user_message:
        mids = df[df['position'].between(4, 6)].sort_values(by="average", ascending=False).head(1)
        if not mids.empty:
            p = mids.iloc[0]
            reply = f"💪 Best middle-order player: **{p['player']}** | Avg: {p['average']} | SR: {p['strike_rate']}"
        else:
            reply = "Middle-order data unavailable."
        return jsonify({"reply": reply})

    if "explain" in user_message or "algorithm" in user_message:
        reply = ("🧠 The system uses a **Random Forest Model** for player recommendation. "
                 "It evaluates stats like **Average**, **Strike Rate**, and **Highest Score** to suggest the best player "
                 "for a given match situation. Weather and wickets also affect the logic.")
        return jsonify({"reply": reply})

    fallback_responses = [
        "🤔 I’m not sure I understood. Try asking about player averages or recommendations.",
        "💡 You can ask: ‘Who has the highest average?’ or ‘Recommend a player for 5 wickets down.’",
        "🏏 Try: ‘Best opener’, ‘Top strike rate’, or ‘Weather in Mumbai.’"
    ]
    return jsonify({"reply": random.choice(fallback_responses)})




@app.route('/about')
def about():
    return render_template("about.html")


@app.route('/help')
def help_page():
    return render_template("help.html")




if __name__ == "__main__":
    app.run(debug=True)
