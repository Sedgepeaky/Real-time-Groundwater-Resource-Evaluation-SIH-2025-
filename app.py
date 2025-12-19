
from flask import Flask, render_template, send_file, request, url_for
import pandas as pd
import plotly.graph_objs as go
import plotly.io as pio
import joblib, os

app = Flask(__name__)


df = pd.read_csv("data.csv", parse_dates=["Date"])
df.columns = df.columns.str.strip()
df = df.sort_values("Date").reset_index(drop=True)


numeric_cols = ["Water_Level_m", "Temperature_C", "Rainfall_mm", "pH", "Dissolved_Oxygen_mg_L"]
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["Date", "Water_Level_m"])


sarimax_model = joblib.load("sarimax_model.pkl")
lgb_model = joblib.load("lgb_model.pkl")
exog_cols = joblib.load("exog_cols.pkl")
weights = joblib.load("ensemble_weights.pkl")
wl_range = joblib.load("wl_range.pkl")   


@app.route("/")
def home():
    return render_template("index.html")
@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/dashboard")
def dashboard():
    fig_list = []

    # 1. Water Level vs Rainfall
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=df["Date"], y=df["Water_Level_m"],
                              mode="lines", name="Water Level (m)", line=dict(color="blue")))
    fig1.add_trace(go.Scatter(x=df["Date"], y=df["Rainfall_mm"],
                              mode="lines", name="Rainfall (mm)", yaxis="y2", line=dict(color="green")))
    fig1.update_layout(
        title="Groundwater vs Rainfall (2023)",
        xaxis=dict(title="Date"),
        yaxis=dict(title="Water Level (m)", range=[2, 5]),
        yaxis2=dict(title="Rainfall (mm)", overlaying="y", side="right", range=[0, 320])
    )
    fig_list.append(pio.to_html(fig1, full_html=False))

    # 2. Water Level vs Temperature
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=df["Date"], y=df["Water_Level_m"],
                              mode="lines", name="Water Level (m)", line=dict(color="blue")))
    fig2.add_trace(go.Scatter(x=df["Date"], y=df["Temperature_C"],
                              mode="lines", name="Temperature (°C)", yaxis="y2", line=dict(color="red")))
    fig2.update_layout(
        title="Groundwater vs Temperature (2023)",
        xaxis=dict(title="Date"),
        yaxis=dict(title="Water Level (m)", range=[2, 5]),
        yaxis2=dict(title="Temperature (°C)", overlaying="y", side="right", range=[-2, 30])
    )
    fig_list.append(pio.to_html(fig2, full_html=False))

    # 3. Water Level vs pH
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=df["Date"], y=df["Water_Level_m"],
                              mode="lines", name="Water Level (m)", line=dict(color="blue")))
    fig3.add_trace(go.Scatter(x=df["Date"], y=df["pH"],
                              mode="lines", name="pH", yaxis="y2", line=dict(color="purple")))
    fig3.update_layout(
        title="Groundwater vs pH (2023)",
        xaxis=dict(title="Date"),
        yaxis=dict(title="Water Level (m)", range=[2, 5]),
        yaxis2=dict(title="pH", overlaying="y", side="right", range=[5, 12])
    )
    fig_list.append(pio.to_html(fig3, full_html=False))

    # 4. Water Level vs Dissolved Oxygen
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=df["Date"], y=df["Water_Level_m"],
                              mode="lines", name="Water Level (m)", line=dict(color="blue")))
    fig4.add_trace(go.Scatter(x=df["Date"], y=df["Dissolved_Oxygen_mg_L"],
                              mode="lines", name="Dissolved Oxygen (mg/L)", yaxis="y2", line=dict(color="orange")))
    fig4.update_layout(
        title="Groundwater vs Dissolved Oxygen (2023)",
        xaxis=dict(title="Date"),
        yaxis=dict(title="Water Level (m)", range=[2, 5]),
        yaxis2=dict(title="Dissolved Oxygen (mg/L)", overlaying="y", side="right", range=[6, 12])
    )
    fig_list.append(pio.to_html(fig4, full_html=False))

    return render_template("dashboard.html", graphs=fig_list)


@app.route("/forecast", methods=["GET", "POST"])
def forecast():
    prediction, error_msg = None, None

    if request.method == "POST":
        try:
           
            rainfall = float(request.form["rainfall"])
            temp = float(request.form["temperature"])
            ph = float(request.form["ph"])
            do = float(request.form["do"])

            X_new = pd.DataFrame([[rainfall, temp, ph, do]], columns=exog_cols)

            lgb_pred = float(lgb_model.predict(X_new)[0])

          
            try:
                sar_pred = float(sarimax_model.forecast(steps=1, exog=X_new)[0])
            except Exception as e:
            
                print("SARIMAX forecast failed, error:", e)
                sar_pred = lgb_pred 

         
            final_pred = weights["sarimax"] * sar_pred + weights["lgb"] * lgb_pred

            final_pred = max(wl_range["min"], min(wl_range["max"], final_pred))

            prediction = round(float(final_pred), 3)

         
            print(f"Inputs: {rainfall}, {temp}, {ph}, {do}")
            print(f"LGBM Pred: {lgb_pred}, SARIMAX Pred: {sar_pred}, Final: {final_pred}")

        except Exception as e:
            import traceback
            error_msg = f"⚠️ Error: {str(e)}"
            print("Forecast error traceback:\n", traceback.format_exc())

    return render_template("forecast.html", prediction=prediction, error=error_msg)



@app.route("/model_performance")
def model_performance():
    if not os.path.exists("static/model_performance.png"):
        return "⚠️ Model performance plot not found. Run train_model.py first."
    return render_template("model_performance.html",
                           plot_url=url_for('static', filename='model_performance.png'))



@app.route("/download-forecast-7")
def download_forecast_7():
    return send_file("forecast_7.csv", as_attachment=True)

@app.route("/download-forecast-30")
def download_forecast_30():
    return send_file("forecast_30.csv", as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)
