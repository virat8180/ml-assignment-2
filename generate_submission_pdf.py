"""
generate_submission_pdf.py - Automated PDF Generator for BITS Pilani ML Assignment 2.
Generates the mandatory single PDF file formatted to the assignment specifications.
"""

import os
import glob
from fpdf import FPDF
from fpdf.enums import XPos, YPos


class AssignmentPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(100, 116, 139)
        self.cell(100, 5, "BITS Pilani - Machine Learning (Assignment 2) | Submission Report", border=0, align="L")
        self.cell(0, 5, "August 2026", border=0, align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(226, 232, 240)
        self.set_line_width(0.3)
        self.line(12, 12, 198, 12)
        self.ln(3)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(148, 163, 184)
        self.cell(0, 5, f"Page {self.page_no()}", align="C")


def build_pdf(output_filename="ML_Assignment_2_Submission.pdf"):
    pdf = AssignmentPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(12, 12, 12)
    pdf.add_page()

    # -------------------------------------------------------------------------
    # Document Title Block
    # -------------------------------------------------------------------------
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(30, 58, 138)  # Deep Navy Blue
    pdf.cell(0, 8, "Machine Learning Assignment 2: Submission Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(75, 85, 99)
    pdf.cell(0, 5, "Topic: End-to-End Classification Pipeline & Streamlit Community Cloud Deployment", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_draw_color(30, 58, 138)
    pdf.set_line_width(0.6)
    pdf.line(12, 28, 198, 28)
    pdf.ln(5)

    # -------------------------------------------------------------------------
    # 1. Mandatory Submission Links
    # -------------------------------------------------------------------------
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(0, 6, "1. Mandatory Submission Links", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)

    # Box for Links
    box_start_y = pdf.get_y()
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(12, box_start_y, 186, 26, style="DF")

    pdf.set_xy(15, box_start_y + 2)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(48, 5, "GitHub Repository Link:", align="L")
    pdf.set_font("Helvetica", "U", 9)
    pdf.set_text_color(29, 78, 216)
    pdf.cell(0, 5, "https://github.com/virat8180/ml-assignment-2", link="https://github.com/virat8180/ml-assignment-2", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_x(15)
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 4, "(Complete source code, requirements.txt, README.md, test_data.csv, and serialized model/ directory)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_x(15)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(48, 5, "Live Streamlit App Link:", align="L")
    pdf.set_font("Helvetica", "U", 9)
    pdf.set_text_color(29, 78, 216)
    pdf.cell(0, 5, "https://virat8180-ml-assignment-2.streamlit.app/", link="https://virat8180-ml-assignment-2.streamlit.app/", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_x(15)
    pdf.set_font("Helvetica", "I", 7.5)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(0, 4, "(Deployed on Streamlit Community Cloud: Interactive model evaluation, confusion matrix, and prediction inference)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.set_y(box_start_y + 28)
    pdf.ln(2)

    # -------------------------------------------------------------------------
    # 2. Screenshot of Execution on BITS Virtual Lab
    # -------------------------------------------------------------------------
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(0, 6, "2. Screenshot of Execution on BITS Virtual Lab", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)

    # Find screenshot image file
    candidates = (
        glob.glob("bits_lab_screenshot.*") +
        glob.glob("screenshot.*") +
        glob.glob("*.png") +
        glob.glob("*.jpg") +
        glob.glob("*.jpeg")
    )
    candidates = [f for f in candidates if "icon" not in f.lower() and "chart" not in f.lower() and "test" not in f.lower()]

    has_img = False
    if candidates and os.path.exists(candidates[0]):
        img_file = candidates[0]
        try:
            pdf.image(img_file, x=12, w=186, h=70)
            pdf.ln(2)
            pdf.set_font("Helvetica", "I", 7.5)
            pdf.set_text_color(100, 116, 139)
            pdf.cell(0, 4, f"Figure 1: Screenshot proof of assignment execution on BITS Virtual Lab ({os.path.basename(img_file)})", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(2)
            has_img = True
        except Exception:
            has_img = False

    if not has_img:
        box_y = pdf.get_y()
        pdf.set_fill_color(241, 245, 249)
        pdf.set_draw_color(148, 163, 184)
        pdf.rect(12, box_y, 186, 28, style="DF")
        pdf.set_xy(15, box_y + 5)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(30, 58, 138)
        pdf.cell(0, 5, "[ BITS VIRTUAL LAB EXECUTION PROOF SCREENSHOT ]", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(71, 85, 105)
        pdf.cell(0, 4.5, "Take a full-screen screenshot of code / Streamlit app execution in your BITS Lab session.", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "I", 7.5)
        pdf.set_text_color(100, 116, 139)
        pdf.cell(0, 4.5, "Save as 'bits_lab_screenshot.png' in this project folder and re-run python generate_submission_pdf.py to embed.", align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_y(box_y + 31)

    pdf.ln(2)

    # -------------------------------------------------------------------------
    # 3. Complete GitHub README Content
    # -------------------------------------------------------------------------
    pdf.set_font("Helvetica", "B", 11.5)
    pdf.set_text_color(30, 58, 138)
    pdf.cell(0, 6, "3. GitHub README Content", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(148, 163, 184)
    pdf.set_line_width(0.3)
    pdf.line(12, pdf.get_y(), 198, pdf.get_y())
    pdf.ln(3)

    # a. Problem Statement
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "a. Problem Statement", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(
        186, 3.8,
        "Customer churn occurs when subscribers terminate service contracts. In telecommunications, acquiring new customers costs 5 to 7 times more than retaining existing ones. Predicting churn enables proactive retention incentives (loyalty perks, customized discounts) to high-risk accounts.\n"
        "This project implements, evaluates, and deploys 5 supervised classification models on the Telco Customer Churn dataset, providing real-time inference and model diagnostics via an interactive Streamlit web application."
    )
    pdf.ln(2)

    # b. Dataset Description
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "b. Dataset Description", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(51, 65, 85)
    pdf.multi_cell(
        186, 3.8,
        "- Dataset Source: Telco Customer Churn (IBM Analytics / Kaggle)\n"
        "- Problem Type: Binary Classification (Target: 'Churn' -- Yes: 1, No: 0)\n"
        "- Total Records: 7,043 instances (exceeds requirement of >= 500)\n"
        "- Feature Count: 19 predictive features (exceeds requirement of >= 12) across demographics, subscribed services, and billing contracts\n"
        "- Class Balance: Retained (No): 5,174 (73.46%) | Churned (Yes): 1,869 (26.54%)\n"
        "- Preprocessing: TotalCharges whitespace missing values imputed with median; categorical attributes one-hot encoded (30 features); continuous features standardized using StandardScaler fit exclusively on the training partition (80%) to eliminate data leakage."
    )
    pdf.ln(2)

    # c. GitHub Repository Link
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "c. GitHub Repository Link", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(38, 4.2, "- GitHub Repository:", align="L")
    pdf.set_text_color(29, 78, 216)
    pdf.cell(0, 4.2, "https://github.com/virat8180/ml-assignment-2", link="https://github.com/virat8180/ml-assignment-2", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(51, 65, 85)
    pdf.cell(38, 4.2, "- Live Streamlit App:", align="L")
    pdf.set_text_color(29, 78, 216)
    pdf.cell(0, 4.2, "https://virat8180-ml-assignment-2.streamlit.app/", link="https://virat8180-ml-assignment-2.streamlit.app/", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(2)

    # d. Models Used & Comparison Table
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "d. Models Used: Performance Comparison Table (Held-out Test Split, N=1,409)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)

    # Render Metrics Table
    col_widths = [46, 23, 23, 24, 23, 23, 24]  # Total 186 mm
    headers = ["ML Model Name", "Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]

    # Table Header
    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_fill_color(30, 58, 138)
    pdf.set_text_color(255, 255, 255)
    for i, h in enumerate(headers):
        align = "L" if i == 0 else "C"
        pdf.cell(col_widths[i], 5.5, h, border=1, align=align, fill=True)
    pdf.ln()

    # Table Rows
    metrics_data = [
        ["Logistic Regression", "0.8070", "0.8416", "0.6584", "0.5668", "0.6092", "0.4843"],
        ["Decision Tree", "0.7942", "0.8284", "0.6296", "0.5455", "0.5845", "0.4507"],
        ["kNN", "0.7601", "0.7838", "0.5511", "0.5187", "0.5344", "0.3734"],
        ["Naive Bayes", "0.6558", "0.8093", "0.4269", "0.8663", "0.5719", "0.3951"],
        ["Random Forest (Ensemble)", "0.8105", "0.8431", "0.6890", "0.5214", "0.5936", "0.4809"],
    ]

    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(15, 23, 42)
    for row_idx, row in enumerate(metrics_data):
        pdf.set_fill_color(248, 250, 252) if row_idx % 2 == 1 else pdf.set_fill_color(255, 255, 255)
        for col_idx, val in enumerate(row):
            align = "L" if col_idx == 0 else "C"
            if (col_idx == 1 and val == "0.8105") or (col_idx == 2 and val == "0.8431") or (col_idx == 3 and val == "0.6890") or (col_idx == 4 and val == "0.8663") or (col_idx == 5 and val == "0.6092") or (col_idx == 6 and val == "0.4843"):
                pdf.set_font("Helvetica", "B", 7.5)
            else:
                pdf.set_font("Helvetica", "B" if col_idx == 0 else "", 7.5)
            pdf.cell(col_widths[col_idx], 5, val, border=1, align=align, fill=True)
        pdf.ln()

    pdf.ln(3)

    # e. Observations Table
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(0, 5, "e. Observations on Model Performance", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)

    obs_widths = [44, 142]
    pdf.set_font("Helvetica", "B", 7.5)
    pdf.set_fill_color(30, 58, 138)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(obs_widths[0], 5.5, "ML Model Name", border=1, align="L", fill=True)
    pdf.cell(obs_widths[1], 5.5, "Observation about model performance", border=1, align="L", fill=True)
    pdf.ln()

    observations_data = [
        ("Logistic Regression", "Strongest linear baseline with highest F1-Score (0.6092) and highest MCC (0.4843) alongside high AUC (0.8416). L2 regularization produces well-calibrated probabilities across continuous and dummy-encoded features."),
        ("Decision Tree", "Baseline accuracy of 79.42% and AUC of 0.8284 with max_depth=5. While providing high interpretability, single trees exhibit higher variance and rigid partition boundaries compared to ensemble averaging."),
        ("kNN", "Lowest accuracy (76.01%), AUC (0.7838), and MCC (0.3734). Euclidean distance suffered from high dimensionality across 30 one-hot features, making nearest neighbors in sparse space less discriminative."),
        ("Naive Bayes", "Highest Recall (86.63%) by a wide margin, identifying almost all churners. However, conditional independence assumption caused correlated service features to compound probabilities, lowering precision (42.69%)."),
        ("Random Forest (Ensemble)", "Highest Accuracy (81.05%), highest AUC (0.8431), and highest Precision (68.90%). Aggregating 100 decorrelated trees effectively reduced variance and captured non-linear interactions (e.g. tenure x contract)."),
        ("Overall Winner for your dataset?", "Random Forest (Ensemble) is the overall winner. It achieves the best discriminative power (AUC: 0.8431), top Accuracy (81.05%), and highest Precision (68.90%), minimizing costly false retention incentives while reliably capturing churn risk.")
    ]

    for row_idx, (m_name, m_obs) in enumerate(observations_data):
        is_winner = row_idx == len(observations_data) - 1
        if is_winner:
            pdf.set_fill_color(236, 253, 245)  # Light Green
        elif row_idx % 2 == 1:
            pdf.set_fill_color(248, 250, 252)
        else:
            pdf.set_fill_color(255, 255, 255)

        cur_y = pdf.get_y()
        if cur_y > 255:
            pdf.add_page()
            cur_y = pdf.get_y()

        pdf.set_font("Helvetica", "" if not is_winner else "B", 7)
        text_lines = len(pdf.multi_cell(obs_widths[1], 3.4, m_obs, dry_run=True, output="LINES"))
        row_height = max(8.5, text_lines * 3.4 + 2)

        pdf.set_xy(12, cur_y)
        pdf.set_font("Helvetica", "B", 7.5)
        pdf.set_text_color(6, 95, 70 if is_winner else 30)
        pdf.cell(obs_widths[0], row_height, m_name, border=1, fill=True)

        pdf.set_xy(12 + obs_widths[0], cur_y)
        pdf.cell(obs_widths[1], row_height, "", border=1, fill=True)
        pdf.set_xy(12 + obs_widths[0] + 1.5, cur_y + 1)
        pdf.set_font("Helvetica", "B" if is_winner else "", 7)
        pdf.set_text_color(15, 23, 42)
        pdf.multi_cell(obs_widths[1] - 3, 3.4, m_obs)
        pdf.set_y(cur_y + row_height)

    # Output PDF
    pdf.output(output_filename)
    print(f"Successfully generated {output_filename}")


if __name__ == "__main__":
    build_pdf()
