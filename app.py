from flask import Flask, render_template, request
import pandas as pd
import matplotlib.pyplot as plt
from google import genai
import os

# ==========================
# Gemini API Key
# ==========================




client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
# ==========================

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
CHART_FOLDER = "static/charts"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CHART_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():

    file = request.files["file"]

    filepath = os.path.join(
        app.config["UPLOAD_FOLDER"],
        "uploaded.csv"
    )

    file.save(filepath)

    df = pd.read_csv(filepath)

    # Remove unwanted columns
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    rows = df.shape[0]
    cols = df.shape[1]

    # ==========================
    # Business KPIs
    # ==========================

    total_sales = df["Sales"].sum()

    total_profit = df["Profit"].sum()

    average_sales = round(df["Sales"].mean(), 2)

    best_product = (
        df.groupby("Product")["Sales"]
        .sum()
        .idxmax()
    )

    best_region = (
        df.groupby("Region")["Sales"]
        .sum()
        .idxmax()
    )

    # ==========================
    # Bar Chart
    # ==========================

    product_sales = (
        df.groupby("Product")["Sales"]
        .sum()
    )

    plt.figure(figsize=(6,4))

    product_sales.plot(
        kind="bar",
        color="skyblue"
    )

    plt.title("Sales by Product")

    plt.ylabel("Sales")

    plt.tight_layout()

    bar_path = os.path.join(CHART_FOLDER, "bar.png")
    plt.savefig(bar_path)

    plt.close()

    # ==========================
    # Pie Chart
    # ==========================

    region_sales = (
        df.groupby("Region")["Sales"]
        .sum()
    )

    plt.figure(figsize=(5,5))

    region_sales.plot(
        kind="pie",
        autopct="%1.1f%%"
    )

    plt.ylabel("")

    plt.title("Sales by Region")

    plt.tight_layout()

    pie_path = os.path.join(CHART_FOLDER, "pie.png")
    plt.savefig(pie_path)

    plt.close()

    # ==========================
    # AI Prompt
    # ==========================

    prompt = f"""

You are a Business Intelligence Analyst.

Analyze the following business statistics.

Total Sales : {total_sales}

Total Profit : {total_profit}

Average Sales : {average_sales}

Best Selling Product : {best_product}

Best Region : {best_region}

Generate

1 Executive Summary

2 Key Insights

3 Recommendations

4 Conclusion

Keep it professional and concise.

"""

    response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents=prompt
)

    ai_report = response.text

    table = df.head().to_html(
        classes="table",
        index=False
    )

    return render_template(

        "result.html",

        rows=rows,

        cols=cols,

        total_sales=total_sales,

        total_profit=total_profit,

        average_sales=average_sales,

        best_product=best_product,

        best_region=best_region,

        tables=table,

        ai_report=ai_report

    )


if __name__ == "__main__":
    app.run(debug=True)